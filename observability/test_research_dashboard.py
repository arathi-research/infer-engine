import csv
import io
import json
import re
import unittest

from research_dashboard import dashboard


def _panel(doc, title):
    return next(panel for panel in doc['panels'] if panel['title'] == title)


def _records(panel):
    return list(csv.DictReader(io.StringIO(panel['targets'][0]['csvContent'])))


class ResearchDashboardTests(unittest.TestCase):
    def test_table_keeps_sparse_evidence_without_copying_private_fields(self):
        data = dashboard([
            {'Epoch': 15, 'Run': '00000123', 'Experiment': 'Research, "trial"', 'Decision': 'Blocked',
             'Preset': None, 'Arm': 'A1', 'Recovery': 'Restored', 'Integrity': 'Unverified',
             'Decode (tok/s)': None, 'Raw receipt': '/private/owner/prompt.json'},
            {'Epoch': 14, 'Run': '00098765', 'Experiment': 'Latency', 'Decision': 'Incomplete',
             'TTFT (s)': 0, 'Quality correct': False, 'Cold 128K TTFT (s)': 8.5, 'Adapter (ms)': 1.25},
            {'Run': '00010203', 'Experiment': 'Parallel trial', 'Preset': '4x64k',
             'Decision': 'Recorded fail', 'Decode (tok/s)': 53.75},
        ])
        blocked, incomplete, pre_epoch = _records(_panel(data, 'All experiment evidence'))
        self.assertEqual((blocked['Experiment'], blocked['Decision'], blocked['Recovery'], blocked['Run']),
                         ('Research, "trial"', 'Blocked', 'Restored', '#00000123'))
        self.assertEqual((incomplete['Decision'], incomplete['TTFT (s)'], incomplete['Quality correct']),
                         ('Incomplete', '0', 'No'))
        self.assertEqual((incomplete['Cold 128K TTFT (s)'], incomplete['Adapter (ms)']), ('8.5', '1.25'))
        self.assertEqual((pre_epoch['Epoch'], pre_epoch['Decision'], pre_epoch['Aggregate decode (tok/s)']),
                         ('', 'Recorded fail', '53.75'))
        self.assertEqual(blocked['Aggregate decode (tok/s)'], '')
        self.assertNotIn('/private/owner/prompt.json', json.dumps(data, allow_nan=False))

    def test_throughputs_with_different_meanings_are_not_the_same_series(self):
        rows = [
            {'Epoch': 7, 'Experiment': 'Continuation', 'Preset': '256K', 'Decode (tok/s)': 14.25,
             'Code decode (tok/s)': 21, 'Decode (tok/s) samples': 3},
            {'Experiment': 'Parallel', 'Preset': '2x128K', 'Decode (tok/s)': 35.5},
            {'Experiment': 'Generic', 'Decode (tok/s)': 8},
            {'Experiment': 'No measurement', 'Decision': 'Blocked'},
        ]
        doc = dashboard(rows)
        measurements = {r['Experiment']: r for r in _records(_panel(doc, 'Decode throughput'))}
        self.assertEqual(set(measurements), {'Continuation', 'Parallel', 'Generic'})
        continuation, parallel, generic = (measurements[name] for name in ('Continuation', 'Parallel', 'Generic'))
        self.assertEqual((continuation['256K continuation decode (tok/s)'], continuation['Code decode (tok/s)']),
                         ('14.25', '21'))
        self.assertEqual((continuation['Decode (tok/s)'], continuation['Aggregate decode (tok/s)']), ('', ''))
        self.assertEqual((parallel['Aggregate decode (tok/s)'], parallel['Decode (tok/s)']), ('35.5', ''))
        self.assertEqual(generic['Decode (tok/s)'], '8')
        self.assertEqual(_records(_panel(doc, 'All experiment evidence'))[0]['256K continuation decode (tok/s) samples'],
                         '3')
        self.assertEqual(rows[0]['Decode (tok/s)'], 14.25)

    def test_plot_scope_separates_comparisons_and_admits_new_epochs(self):
        common = {'Epoch': 7, 'Run': '1234abcd', 'Comparison': 1, 'Experiment': 'Trial, long'}
        rows = [dict(common, Arm=arm, **{'Decode (tok/s)': rate, 'TTFT (s)': 1, 'Quality passed': 0})
                for arm, rate in [('A1', 18), ('B', 19)]]
        rows += [dict(common, Epoch=8, Arm='A2', **{'Decode (tok/s)': 21}),
                 dict(common, Comparison=2, Arm='B', **{'Decode (tok/s)': 22}),
                 dict(common, Experiment='Other', Arm='B', **{'Decode (tok/s)': 23})]

        original = dashboard(rows[:-1])
        doc = dashboard(rows)
        selector = doc['templating']['list'][0]
        panel = _panel(doc, 'Decode throughput')
        pattern = panel['transformations'][0]['options']['filters'][0]
        expression = pattern['config']['options']['value'].replace('${comparison_scope:regex}',
                                                                   re.escape(selector['current']['value'][0]))
        selected = [r for r in _records(panel) if re.search(expression, r[pattern['fieldName']])]
        self.assertEqual([r['Decode (tok/s)'] for r in selected], ['18', '19'])
        self.assertIn(r'Trial\, long', selector['query'])
        self.assertNotIn('Other', original['templating']['list'][0]['query'])
        self.assertIn('Other', selector['query'])
        self.assertEqual({r['Epoch'] for r in _records(_panel(doc, 'All experiment evidence'))}, {'7', '8'})

    def test_same_preset_and_arm_on_different_levers_stay_distinguishable(self):
        rows = [{'Experiment': name, 'Arm': 'B', 'Preset': '4x128K', 'Run': '0123456789',
                 'Decode (tok/s)': 300} for name in ('V1a VRAM reserve', 'V1b KV Q4_0')]
        records = _records(_panel(dashboard(rows), 'Decode throughput'))
        self.assertIn('V1a', records[0]['Recorded arm'])
        self.assertIn('V1b', records[1]['Recorded arm'])

    def test_empty_and_unmeasured_states_do_not_invent_observations(self):
        empty = dashboard([])
        self.assertIn('No experiment evidence available', [panel['title'] for panel in empty['panels']])
        self.assertFalse(any(panel.get('targets') for panel in empty['panels']))
        unmeasured = dashboard([{'Experiment': 'Campaign', 'Decision': 'Incomplete'}])
        self.assertEqual(_records(_panel(unmeasured, 'All experiment evidence')),
                         [{'Experiment': 'Campaign', 'Decision': 'Incomplete'}])
        self.assertFalse(any(panel['type'] == 'barchart' for panel in unmeasured['panels']))


if __name__ == '__main__':
    unittest.main()
