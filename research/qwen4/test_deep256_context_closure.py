from pathlib import Path
import unittest

import deep256_context_closure as closure
from deep256_panel import Invalid


class ContextClosureTests(unittest.TestCase):
    def test_instruction_and_transitive_dependencies_preserve_file_order(self):
        files = {
            'unrelated': 'OTHER = 9\n',
            'policy': 'BASE_LIMIT = 4\nFINAL_LIMIT = BASE_LIMIT\n',
            'helper': 'def helper(x):\n    return x + FINAL_LIMIT\n',
        }
        broken = 'def target(x):\n    return helper(x)\n'
        self.assertEqual(closure.select('Use BASE_LIMIT.', broken, files), ('policy', 'helper'))
        self.assertEqual(closure.select('Use helper.', 'def target(x):\n    return x\n', files), ('policy', 'helper'))

    def test_cross_file_arithmetic_and_missing_definition(self):
        files = {'derived': 'TIME_LIMIT = BASE_UNIT * 4 + 1\n', 'base': 'BASE_UNIT = 12\n',
                 'extra': 'OTHER = 4\n'}
        target = 'def f(x):\n    return x * 4\n'
        self.assertEqual(closure.select('Apply TIME_LIMIT.', target, files), ('derived', 'base'))
        del files['base']
        self.assertEqual(closure.select('Apply TIME_LIMIT.', target, files), ('derived', 'extra'))

    def test_local_and_normal_prose(self):
        files = {'policy': 'MAX_VALUE = 2\n'}
        self.assertEqual(closure.select('No Python I/O required.', 'def target(x):\n    return len(x)\n', files), ())
        self.assertEqual(closure.select('Use MAX_VALUE.', 'def target(x):\n    return x\n', files), ('policy',))
        self.assertEqual(closure.select('Use MISSING_VALUE.', 'def target(x):\n    return x\n', files), ('policy',))

    def test_ambiguity_fails_closed(self):
        target = 'def target(x):\n    return x\n'
        examples = [
            {'a': 'VALUE = 1\n', 'b': 'VALUE = 2\n'},
            {'a': 'ONE_VALUE = TWO_VALUE\n', 'b': 'TWO_VALUE = ONE_VALUE\n'},
            {'a': 'def helper(x):\n    return unknown(x)\n', 'b': 'VALUE = 2\n'},
            {'a': 'def helper(x):\n    return getattr(x, "field")\n', 'b': 'VALUE = 2\n'},
            {'a': 'VALUE = [\n', 'b': 'VALUE = 2\n'},
            {'a': 'VALUE = make_value()\n', 'b': 'OTHER = 2\n'},
        ]
        for files in examples:
            with self.subTest(files=files):
                instructions = 'Use ONE_VALUE.' if 'ONE_VALUE' in files['a'] else ('Use helper.' if 'helper' in files['a'] else '')
                self.assertEqual(closure.select(instructions, target, files), tuple(files))
        files = {'a': 'VALUE = 1\n', 'b': 'OTHER = 2\n'}
        self.assertEqual(closure.select('', 'def target(:\n', files), tuple(files))
        self.assertEqual(closure.select('', 'def target(x):\n    return unknown(x)\n', files), tuple(files))
        self.assertEqual(closure.select('', 'def target(x):\n    return globals()[x]\n', files), tuple(files))
        cyclic = {'a': 'FIRST_VALUE = SECOND_VALUE\n', 'b': 'SECOND_VALUE = FIRST_VALUE\n'}
        self.assertEqual(closure.select('', target, cyclic), tuple(cyclic))
        unknown = {'a': 'def helper(x):\n    return missing(x)\n', 'b': 'VALUE = 1\n'}
        self.assertEqual(closure.select('', target, unknown), tuple(unknown))

    def test_nested_scope_and_builtins(self):
        files = {'a': 'BASE = 3\n', 'b': 'UNUSED = 4\n'}
        target = 'def target(rows):\n    return [x + BASE for x in rows if len(rows)]\n'
        self.assertEqual(closure.select('', target, files), ('a',))

    def test_missing_repository_input(self):
        with self.assertRaises(Invalid):
            closure.study(Path(__file__) / 'missing')


if __name__ == '__main__':
    unittest.main()
