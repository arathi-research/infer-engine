"""Portable checks for the exact comparison deltas, independent of host artifacts."""
import unittest

from deep256_nano_profiles import MODES67, arms, context, is_qwen, slots, variant


BASE = ('--offline', '-np', '1', '-c', '131072', '--moe-cache-mib', '10240', '-m', 'main.gguf',
        '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '--spec-draft-sampling', 'greedy',
        '--temp', '0', '-md', 'draft.gguf', '--jinja')


def changed(*pairs):
    expected = list(BASE)
    for flag, value in pairs:
        expected[expected.index(flag) + 1] = value
    return expected


class NanoProfiles(unittest.TestCase):
    def test_256k_profiles_and_partitioning(self):
        brackets = {
            'stack': ('C1', 'ngram', 'plus11', 'plus12', 'C2'),
            'stack11': ('C1', 'ngram', 'plus11', 'C2'),
            'reach': ('Q1', 'plus11', 'Q2'),
            'plainreach': ('Q1', 'C1', 'Q2'),
            'expanded': ('Q1', 'C1', 'plus11', 'Q2'),
        }
        self.assertEqual(MODES67, tuple(brackets))
        ngram, ngram_env = variant(list(BASE), 'ngram', 'ngram')
        for mode, labels in brackets.items():
            self.assertEqual(arms(mode), labels)
            for label in labels:
                with self.subTest(mode=mode, label=label):
                    self.assertEqual(slots(label), 1)
                    self.assertEqual(context(mode, label), 262144)
                    self.assertEqual(is_qwen(label), label in ('Q1', 'Q2'))
                    if is_qwen(label):
                        with self.assertRaises(ValueError):
                            variant(list(BASE), mode, label)
                        continue
                    expected = ngram.copy() if label in ('ngram', 'plus11', 'plus12') else list(BASE)
                    expected[expected.index('-c') + 1] = '262144'
                    if label in ('plus11', 'plus12'):
                        expected[expected.index('--moe-cache-mib') + 1] = (
                            '11264' if label == 'plus11' else '12288')
                    self.assertEqual(variant(list(BASE), mode, label),
                                     (expected, ngram_env if label in ('ngram', 'plus11', 'plus12') else {}))
        self.assertEqual(context('agents', 'dual'), 131072)
        self.assertEqual(context('match', 'qwen'), 262144)
        self.assertTrue(is_qwen('qwen'))
        for mode, label in (('stack11', 'plus12'), ('reach', 'C1'),
                            ('plainreach', 'plus11'), ('stack', 'Q1'), ('bad', 'C1')):
            with self.subTest(mode=mode, label=label):
                with self.assertRaises(ValueError):
                    context(mode, label)
                with self.assertRaises(ValueError):
                    variant(list(BASE), mode, label)
        for args in (changed(('-np', '2')), changed(('-c', '262144')),
                     list(BASE) + ['--spec-rs-seq-max', '31'],
                     list(BASE) + ['--unexpected', '1']):
            with self.subTest(args=args), self.assertRaises(ValueError):
                variant(args, 'stack', 'C1')

    def test_isolated_and_combined_brackets(self):
        args = list(BASE)
        self.assertEqual(arms('tune'), ('C1', 'cache', 'mtp4', 'ngram', 'C2'))
        self.assertEqual(arms('match'), ('C1', 'qwen', 'C2'))
        self.assertEqual(slots('qwen'), 1)
        for label, expected in (
            ('cache', changed(('--moe-cache-mib', '12288'))),
            ('mtp4', changed(('--spec-draft-n-max', '4'))),
            ('ngram', changed(('--spec-type', 'ngram-mod,draft-mtp')) + [
                '--spec-rs-seq-max', '31', '--spec-ngram-mod-n-max', '31',
                '--spec-ngram-mod-n-min', '2', '--spec-ngram-mod-n-match', '12']),
        ):
            self.assertEqual(arms(label), ('C1', label, 'C2'))
            self.assertEqual(slots(label), 1)
            env = {'LLAMA_SPEC_WIDE_VERIFY': '1', 'LLAMA_SPEC_NGRAM_EXACT': '1',
                   'LLAMA_SPEC_NGRAM_SCOPE': 'session', 'LLAMA_SPEC_VERIFY_BUCKETS': '1,2,4,8,16,24,31',
                   'LLAMA_SPEC_MTP_BUCKETS': '1,2'} if label == 'ngram' else {}
            for mode in ('tune', label):
                with self.subTest(mode=mode, label=label):
                    result, extra = variant(args, mode, label)
                    self.assertEqual((result, extra), (expected, env))
                    extra['unexpected'] = '1'
                    self.assertEqual(args, list(BASE))
        for mode in ('match', 'tune', 'cache', 'mtp4', 'ngram'):
            for control in ('C1', 'C2'):
                result, env = variant(args, mode, control)
                self.assertEqual((result, env), (list(BASE), {}))
                self.assertIsNot(result, args)

    def test_equal_cache_and_per_slot_context(self):
        args = list(BASE)
        for mode, cache in (('agents', '10240'), ('agents8', '8192')):
            self.assertEqual(arms(mode), ('C1', 'dual', 'C2'))
            for label, count in (('C1', 1), ('dual', 2), ('C2', 1)):
                with self.subTest(mode=mode, label=label):
                    self.assertEqual(slots(label), count)
                    expected = changed(('--moe-cache-mib', cache), ('-np', str(count)), ('-c', str(131072 * count)))
                    self.assertEqual(variant(args, mode, label), (expected, {}))
                    self.assertEqual(args, list(BASE))

    def test_reject_crossovers_and_non_nano_launch(self):
        for mode, label in (('unknown', 'C1'), ('agents', 'cache'), ('tune', 'dual'), ('agents8', 'mtp4'),
                            ('match', 'qwen'), ('cache', 'ngram'), ('mtp4', 'cache'), ('ngram', 'unknown')):
            with self.subTest(mode=mode, label=label), self.assertRaises(ValueError):
                variant(list(BASE), mode, label)
        with self.assertRaises(ValueError):
            slots('unknown')
        with self.assertRaises(ValueError):
            arms('dual')

    def test_reject_malformed_or_modified_base_even_for_controls(self):
        for args in (None, BASE, [], list(BASE[3:]), list(BASE) + ['-c'], list(BASE) + ['--offline'],
                     list(BASE) + ['-np', '1'], list(BASE) + ['--spec-ngram-mod-n-min', '2'],
                     list(BASE) + ['--override', '1'], list(BASE) + ['--seed', '--slots'],
                     changed(('-m', None)), changed(('-m', 'bad\x00name')), changed(('-c', '262144')),
                     changed(('--spec-draft-sampling', 'random')), changed(('--temp', '1')),
                     *(variant(list(BASE), 'tune', label)[0] for label in ('cache', 'mtp4', 'ngram'))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                variant(args, 'tune', 'C1')
