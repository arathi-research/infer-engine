"""CPU-only; execution cases require the real networkless quality sandbox."""
import json
import unittest

import deep256_repairs as repairs


class Repairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = {task.name: task for task in repairs.tasks()}

    def test_controls_and_public_manifest(self):
        # In particular the mutants must reach comparison, not fail to compile.
        manifest = repairs.preflight()
        rows = manifest['tasks']
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({(r['source'], r['function']) for r in rows}), 8)
        self.assertEqual([r['name'] for r in rows], list(self.tasks))
        self.assertTrue(all(r['gold_ok'] and not r['broken_ok'] for r in rows))
        self.assertNotIn('[remainder omitted: byte limit]', json.dumps(manifest, allow_nan=False))

    def test_extended_controls_survive_stream_and_sandbox_grading(self):
        rows = repairs.preflight(expanded=True)['tasks']
        self.assertEqual(len({r['name'] for r in rows}), 16)
        self.assertTrue(all(r['gold_ok'] and not r['broken_ok'] for r in rows))

    def test_strict_envelope(self):
        task = self.tasks['writer-overlap']
        code = 'def overlap(jobs, what):\n    return []'
        block = '```python\n' + code + '\n```'
        for reply in (code, 'Result:\n' + block, block + '\nDone', block * 2, block.replace('python', 'js')):
            with self.subTest(reply=reply):
                self.assertFalse(repairs.grade(task, reply)['ok'])

    def test_no_false_success_or_untrusted_feedback(self):
        task = self.tasks['utf8-clipping']
        for body in ('print("PASS")', 'import os; os._exit(0)', 'raise SystemExit(0)',
                     'return open("/input/cases.json").read()', 'return clipped.__globals__',
                     'raise ValueError("PROMPT_INJECTION")', 'return "PROMPT_INJECTION"',
                     'return text\n\nprint("PASS")', 'return text\n\ndef second(): pass'):
            with self.subTest(body=body):
                result = repairs.grade(task, '```python\ndef clipped(text, limit):\n    ' + body + '\n```')
                self.assertFalse(result['ok'])
                self.assertNotIn('PROMPT_INJECTION', result['reason'])
                self.assertNotIn('PASS', result['reason'])

    def test_wrong_types_and_mutation_do_not_pass(self):
        task = self.tasks['recursive-schema']
        # The right truth values as integers still violate the bool API.
        numeric = '''```python
def matches(value, schema):
    types = {'integer': int, 'number': (int, float), 'string': str, 'boolean': bool, 'object': dict}
    kind = schema['type']
    if type(value) is bool and kind != 'boolean' or not isinstance(value, types[kind]):
        return 0
    if schema.get('const', value) != value or value not in schema.get('enum', [value]):
        return 0
    if kind == 'object':
        props = schema['properties']
        return int(value.keys() == props.keys() and all(matches(value[k], props[k]) for k in props))
    return 1
```'''
        self.assertEqual(repairs.grade(task, numeric), dict(ok=False, reason=repairs.MISMATCH))
        mutating = '```python\ndef matches(value, schema):\n    value.update(extra=1); return True\n```'
        self.assertEqual(repairs.grade(task, mutating), dict(ok=False, reason=repairs.FAILURES['mutation']))

    def test_alternative_correct_implementation(self):
        reply = r'''```python
def clipped(text, limit):
    raw = text.encode('utf-8')
    if len(raw) > limit:
        mark = '\n[remainder omitted: byte limit]'
        return raw[:limit - len(mark)].decode('utf-8', 'ignore') + mark
    return text
```'''
        self.assertTrue(repairs.grade(self.tasks['utf8-clipping'], reply)['ok'])


if __name__ == '__main__':
    unittest.main()
