import json
import tempfile
import unittest
from pathlib import Path

from omp_wave import _REVIEWS, _diagnose, _grade, _handoff, _port, _score, run_wave


_URL = 'http://127.0.0.1:49157/v1'


def _events(task, answer, model='glimmer'):
    def message(stop, block):
        return {'type': 'message_end', 'message': {
            'role': 'assistant', 'provider': 'wave', 'model': model, 'api': 'openai-completions',
            'stopReason': stop, 'content': [{'type': 'thinking', 'thinking': ''}, block]}}

    return [message('toolUse', {'type': 'toolCall', 'id': 'r1', 'name': 'read', 'arguments': {'path': task.file}}),
            {'type': 'tool_execution_end', 'toolName': 'read', 'toolCallId': 'r1', 'isError': False,
             'result': {'content': [{'type': 'text', 'text': task.source}]}},
            message('stop', {'type': 'text', 'text': answer})]


def _stream(events):
    return b'\n'.join(json.dumps(ev).encode() for ev in events)


class Isolation(unittest.TestCase):
    def test_diagnostics_redact_both_streams_and_are_owner_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _diagnose(work, _REVIEWS[0], 'local-token', b'error: local-token', b'event: local-token')
            log, = work.iterdir()
            self.assertEqual(log.stat().st_mode & 0o777, 0o600)
            text = log.read_text()
            self.assertNotIn('local-token', text)
            self.assertIn('error: [redacted]', text)
            self.assertIn('event: [redacted]', text)

    def test_only_canonical_ephemeral_loopback(self):
        self.assertEqual(_port(_URL), '49157')
        for host in ('localhost', '127.1', '127.0.0.2', '0.0.0.0', '10.0.0.1',
                     '[::1]', '127.0.0.1@example.org', '127.0.0.1.example.org'):
            with self.subTest(host=host), self.assertRaises(ValueError):
                _port(_URL.replace('127.0.0.1', host))
        for port in ('0', '8080', '8090', '18080', '32767', '65536', '049157', '+49157'):
            with self.subTest(port=port), self.assertRaises(ValueError):
                _port(_URL.replace('49157', port))
        for url in (_URL[:-3], _URL + '/', _URL + '?to=8090', _URL + '#', _URL + '\n',
                    _URL.replace('http:', 'https:')):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _port(url)

    def test_reject_ambient_credentials_and_nonprivate_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / 'work'
            work.mkdir(mode=0o700)
            for model, key in [('infer/glimmer', 'local'), ('glimmer', ''), ('glimmer', '!command'),
                               ('glimmer', 'token\nHeader'), ('qwen4-iq4-xs', ''),
                               ('qwen4-iq4-xs:low', 'local'), ('infer/qwen4-iq4-xs', 'local')]:
                with self.assertRaises(ValueError):
                    run_wave(_URL, model, key, work)
            link = root / 'link'
            link.symlink_to(work)
            with self.assertRaises(ValueError):
                run_wave(_URL, 'glimmer', 'local', link)
            work.chmod(0o755)
            with self.assertRaises(ValueError):
                run_wave(_URL, 'glimmer', 'local', work)
            work.chmod(0o700)
            (work / 'existing').touch()
            with self.assertRaises(ValueError):
                run_wave(_URL, 'glimmer', 'local', work)


class Grading(unittest.TestCase):
    def test_worker_and_coordinator_must_use_selected_model_on_both_turns(self):
        merge = _handoff(['kite:12', 'reed:8', 'pine:15', 'elm:10'])
        for task in (_REVIEWS[0], merge):
            for selected, other in [('glimmer', 'qwen4-iq4-xs'), ('qwen4-iq4-xs', 'glimmer'),
                                    ('qwen4-strata-256k', 'qwen4-iq4-xs')]:
                events = _events(task, task.answer, selected)
                self.assertEqual(_grade(_stream(events), task, selected), ('ok', task.answer))
                self.assertEqual(_grade(_stream(events), task, other), ('wrong_model', None))
                for turn in (0, 2):
                    mixed = _events(task, task.answer, selected)
                    mixed[turn]['message']['model'] = other
                    self.assertEqual(_grade(_stream(mixed), task, selected), ('wrong_model', None))

    def test_raw_read_and_optional_intent_still_need_full_file(self):
        task = _REVIEWS[0]
        events = _events(task, 'kite:12')
        args = events[0]['message']['content'][1]['arguments']
        args.update(path='ingest.py:raw', i='Reading queue logic')
        self.assertEqual(_grade(_stream(events), task, 'glimmer'), ('ok', 'kite:12'))
        args['path'] = 'ingest.py:1-2'
        self.assertIsNone(_grade(_stream(events), task, 'glimmer')[1])
        args['path'] = task.file
        events[1]['result']['content'][0]['text'] = task.source.split('    return')[0]
        self.assertEqual(_grade(_stream(events), task, 'glimmer'), ('wrong_evidence', None))

    def test_requires_matching_executed_read_not_just_exact_answer(self):
        task = _REVIEWS[0]
        events = _events(task, 'kite:12')
        self.assertEqual(_grade(_stream(events), task, 'glimmer'), ('ok', 'kite:12'))
        for altered in ([events[-1]], events[:1] + events[-1:], events + [events[1]],
                        events[:1] + events[1:2] * 2 + events[-1:],
                        [{'type': 'tool_execution_start', 'toolName': 'bash', 'toolCallId': 'other'}] + events,
                        [{'type': 'message_update', 'assistantMessageEvent': {'type': 'error'}}] + events):
            self.assertIsNone(_grade(_stream(altered), task, 'glimmer')[1])
        for bad in ({'isError': True}, {'toolCallId': 'other'}, {'toolName': 'bash'},
                    {'result': {'content': [{'type': 'text', 'text': _REVIEWS[2].source}]}}):
            self.assertIsNone(_grade(_stream([events[0], events[1] | bad, events[2]]), task, 'glimmer')[1])
        events[0]['message']['content'][1]['arguments']['path'] = '../ingest.py'
        self.assertIsNone(_grade(_stream(events), task, 'glimmer')[1])
        events = _events(task, 'kite:12')
        events[2]['message']['provider'] = 'other'
        self.assertIsNone(_grade(_stream(events), task, 'glimmer')[1])
        self.assertIsNone(_grade(b'{bad event}', task, 'glimmer')[1])

    def test_handoff_carries_actual_results_without_correcting_them(self):
        answers = ['kite:11', 'reed:8', 'pine:15', 'elm:10']
        worker = _REVIEWS[0]
        status, answers[0] = _grade(_stream(_events(worker, answers[0])), worker, 'glimmer')
        self.assertEqual(status, 'wrong_answer')
        merge = _handoff(answers)
        self.assertIn('kite:11\n', merge.source)
        self.assertNotIn('kite:12', merge.source)
        for malformed in (None, '', 'kite:12\nread more', 'kite:12; extra', 'kite:12 is correct'):
            self.assertIsNone(_handoff([malformed, *answers[1:]]))
        self.assertIsNone(_handoff(answers[:3]))

    def test_distinguish_faithful_merge_from_verified_task_time(self):
        def score(answers, final):
            workers = [{'ok': _grade(_stream(_events(t, a)), t, 'glimmer')[0] == 'ok'}
                       for t, a in zip(_REVIEWS, answers)]
            task = _handoff(answers)
            status, text = _grade(_stream(_events(task, final)), task, 'glimmer')
            return _score('glimmer', 2, workers, answers, 6, {'ok': status == 'ok'}, text, 10)

        answers = ['kite:12', 'reed:8', 'pine:15', 'elm:10']
        good = 'reed:8,elm:10,kite:12,pine:15'
        self.assertEqual(score(answers, good)['verified_task_wall_s'], 10)
        incorrect_order = score(answers, ','.join(answers))
        self.assertTrue(incorrect_order['handoff_fidelity'])
        self.assertIsNone(incorrect_order['verified_task_wall_s'])
        answers[0] = 'kite:11'
        propagated = score(answers, 'reed:8,elm:10,kite:11,pine:15')
        self.assertTrue(propagated['handoff_fidelity'])
        self.assertIsNone(propagated['verified_task_wall_s'])
        corrected = score(answers, good)
        self.assertFalse(corrected['handoff_fidelity'])
        self.assertIsNone(corrected['verified_task_wall_s'])

    def test_coordinator_needs_exact_numeric_order_and_complete_evidence(self):
        task = _handoff(['kite:12', 'reed:8', 'pine:15', 'elm:10'])
        good = 'reed:8,elm:10,kite:12,pine:15'
        self.assertEqual(_grade(_stream(_events(task, good)), task, 'glimmer')[0], 'ok')
        for answer in ('elm:10,kite:12,pine:15,reed:8', 'reed:8,elm:10,kite:12,kite:12',
                       'reed:8,elm:10,kite:12', 'Result: ' + good):
            self.assertEqual(_grade(_stream(_events(task, answer)), task, 'glimmer')[0], 'wrong_answer')
        events = _events(task, good)
        events[1]['result']['content'][0]['text'] = task.source.splitlines()[0]
        self.assertIsNone(_grade(_stream(events), task, 'glimmer')[1])


if __name__ == '__main__':
    unittest.main()
