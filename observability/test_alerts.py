import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import alerts


class ProvisioningTests(unittest.TestCase):
    def test_file_provisioning_and_dashboard(self):
        provision = alerts.provisioning()
        json.dumps(provision)
        group, = provision['groups']
        self.assertEqual(provision['apiVersion'], 1)
        self.assertEqual((group['folder'], group['name'], group['interval']),
                         ('Strata', 'strata-local', '1m'))
        self.assertEqual(len({rule['uid'] for rule in group['rules']}), len(alerts.RULES))
        for rule in group['rules']:
            self.assertEqual(rule['condition'], 'B')
            self.assertEqual(rule['data'][0]['datasourceUid'], alerts.DATASOURCE)
            self.assertEqual(rule['data'][1]['datasourceUid'], '__expr__')
            self.assertEqual(rule['noDataState'], 'OK')
            self.assertEqual(rule['execErrState'], 'Error')
            self.assertTrue(rule['annotations']['description'])
        dashboard = alerts.dashboard()
        json.dumps(dashboard)
        self.assertEqual(dashboard['uid'], 'strata-alerts')
        self.assertEqual(dashboard['panels'][0]['type'], 'alertlist')
        self.assertFalse(dashboard['panels'][0]['options']['dashboardAlerts'])
        self.assertIn('Approximation', dashboard['panels'][1]['options']['content'])


@unittest.skipUnless(shutil.which('promtool'), 'promtool is not on PATH')
class PromQLTests(unittest.TestCase):
    def test_behavior(self):
        expressions = {rule['uid'].removeprefix('strata-'): rule['data'][0]['model']['expr']
                       for rule in alerts.provisioning()['groups'][0]['rules']}
        picker = '{job="sealed-picker",instance="picker"}'
        native = '{job="strata",instance="worker",model_name="strata-worker"}'
        base = {
            'up' + picker: '1x40',
            'picker_expected_local' + picker: '1x40',
            'picker_expected_native' + picker: '1x40',
            'picker_handoff' + picker: '0x40',
            'picker_generation_changed_seconds' + picker: '1200x40',
            'picker_slots_up' + picker: '1x40',
            'picker_gpu_free' + picker: '2147483648x40',
            'up' + native: '1x40',
            'vllm:generation_tokens_total' + native: '0x40',
            'strata:totals_decode_seconds_total' + native: '0x40',
            'vllm:num_requests_waiting' + native: '0x40',
            'vllm:request_success_total' + native: '0x40',
            'vllm:prefix_cache_queries_total' + native: '0x40',
            'vllm:prefix_cache_hits_total' + native: '0x40',
            'vllm:time_to_first_token_seconds_count' + native: '0x40',
            'vllm:time_to_first_token_seconds_bucket' + native[:-1] + ',le="30"}': '0x40',
            'vllm:time_to_first_token_seconds_bucket' + native[:-1] + ',le="60"}': '0x40',
            'vllm:time_to_first_token_seconds_bucket' + native[:-1] + ',le="+Inf"}': '0x40',
        }
        cases = []

        def case(changes, expected, omit=(), duration='10m'):
            series = {**base, **changes}
            for key in omit:
                series.pop(key)
            tests = []
            for name, expr in expressions.items():
                tests.append({'expr': f'count(({expr}) > 0) or vector(0)', 'eval_time': duration,
                              'exp_samples': [{'labels': '{}', 'value': int(name in expected)}]})
            cases.append({'interval': '15s', 'input_series': [
                {'series': key, 'values': value} for key, value in series.items()],
                'promql_expr_test': tests})

        case({}, set())  # Idle never fires throughput, cache or latency alerts.
        case({'up' + picker: '0x40'}, {'exporter-down'})
        case({}, {'exporter-down'}, omit=('up' + picker,))
        case({'picker_slots_up' + picker: '0x40', 'up' + native: '0x40'},
             {'worker-down', 'native-down'})
        case({'picker_slots_up' + picker: '0x40', 'up' + native: '0x40',
              'picker_handoff' + picker: '1x40'}, set())
        case({'picker_slots_up' + picker: '0x40', 'up' + native: '0x40',
              'picker_expected_local' + picker: '0x40'}, set())
        case({'picker_slots_up' + picker: '0x40', 'up' + native: '0x40',
              'picker_generation_changed_seconds' + picker: '100x40'}, set())
        case({'picker_gpu_free' + picker: '0x40'}, {'low-vram'})
        case({'vllm:generation_tokens_total' + native: '0+10x40',
              'strata:totals_decode_seconds_total' + native: '0+2x40'}, {'slow-decode'})
        case({'vllm:generation_tokens_total' + native: '0+10x40',
              'strata:totals_decode_seconds_total' + native: '0+2x40',
              'picker_generation_changed_seconds' + picker: '400x40'}, set())
        case({'vllm:time_to_first_token_seconds_count' + native: '0+1x40',
              'vllm:time_to_first_token_seconds_bucket' + native[:-1] + ',le="60"}': '0+1x40',
              'vllm:time_to_first_token_seconds_bucket' + native[:-1] + ',le="+Inf"}': '0+1x40'}, {'high-ttft'})
        case({'vllm:num_requests_waiting' + native: '3x40',
              'vllm:request_success_total' + native: '0+1x40'}, {'queue-wait'})
        case({'vllm:num_requests_waiting' + native: '2x40'}, {'queue-stalled'})
        case({'vllm:num_requests_waiting' + native: '2x40'}, set(),
             omit=('vllm:request_success_total' + native,))
        case({'vllm:prefix_cache_queries_total' + native: '0+100x40'}, {'cache-regression'})
        case({'vllm:prefix_cache_queries_total' + native: '0+100x40',
              'vllm:prefix_cache_hits_total' + native: '0+50x40'}, set())
        changes = {key: value.replace('x40', 'x160') for key, value in base.items()}
        changes.update({
            'picker_generation_changed_seconds' + picker: '3600x160',
            'vllm:generation_tokens_total' + native: '0+100x120 12050+50x39',
            'strata:totals_decode_seconds_total' + native: '0+1x160',
            'vllm:prefix_cache_queries_total' + native: '0+100x160',
            'vllm:prefix_cache_hits_total' + native: '0+80x120 9640+40x39',
        })
        case(changes, {'cache-drop', 'decode-drop'}, duration='40m')
        changes['picker_generation_changed_seconds' + picker] = '900x160'
        case(changes, set(), duration='40m')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'cases.json'
            path.write_text(json.dumps({'evaluation_interval': '15s', 'tests': cases}))
            result = subprocess.run(['promtool', 'test', 'rules', str(path)],
                                    text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
