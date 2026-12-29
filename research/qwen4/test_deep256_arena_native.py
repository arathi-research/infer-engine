import unittest

from deep256_arena_native import native
from deep256_panel import Invalid
from test_deep256_revision_evidence import fixture


def sample(candidate):
    lines, rows = fixture()
    lines = [line for line in lines if not line.startswith('native dense:')]
    lines += [
        'native dense: STRATA_Q8_INPLACE=1 packed 190 Q8_0 matrices in-place (658.8 MiB, +0.0 MiB VRAM)',
        'strata generate: profile sample: 10240 ranked pairs, built for 10240 slots',
        'strata: prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels.',
        'strata generate: PLE table loaded (not locked) (--ple-io ram) in 0.0 s',
        'strata generate: PLE on, table 160003584 rows of sample',
    ]
    if candidate:
        lines += ['strata generate: expert arena: cudaHostRegister PORTABLE ok; using 4 KB pages',
                  'strata generate: loaded 16.25 GiB at 2.00 GiB/s']
    else:
        lines += ['strata generate: experts via mmap (--mmap-experts; the GGUF shards in place, no experts.bin)',
                  'FileExpertSource: mapped pinned cache complement ready: resident 10.16 GiB, pinned 10.16 GiB in 3 s; page-locked and mapped',
                  'strata generate: resident RAM mode: 10.16 GiB of experts in RAM (page-locked), 9400 in the GPU cache; adaptive swaps exchange them with the GPU cache (no file reads)']
    return lines, rows


class ArenaNativeTest(unittest.TestCase):
    def test_both_backings_and_request_exposure(self):
        for candidate in (False, True):
            lines, rows = sample(candidate)
            result = native('\n'.join(lines), rows, candidate=candidate)
            self.assertTrue(result['matched'], result['reasons'])
            self.assertEqual(result['expert_slots'], 9400)
            self.assertEqual(result['writer_offered'], 6)
            self.assertEqual(result['writer_suffix_offered'], 2)
            self.assertEqual(result['backing'], 'arena' if candidate else 'complement')
            self.assertEqual(result['backing_bytes'], round((16.25 if candidate else 10.16) * (1 << 30)))
            self.assertTrue(result['fully_pinned'])

    def test_armed_is_not_switched_and_reversion_is_not_retention(self):
        lines, rows = sample(True)
        lines.append('strata serve: adaptive tier: blocking, and the asynchronous tier is tried once the session shows stalls')
        audit = native('\n'.join(lines), rows, candidate=True)
        self.assertTrue(audit['adaptive']['auto_armed'])
        self.assertFalse(audit['adaptive']['trial'])
        lines += ['strata serve: adaptive tier: the swaps held the windows up by 5%: trying the asynchronous tier for a while',
                  'strata serve: adaptive tier: the asynchronous tier was slower: back to the blocking tier for this session']
        audit = native('\n'.join(lines), rows, candidate=True)
        self.assertTrue(audit['adaptive']['trial'])
        self.assertTrue(audit['adaptive']['reverted'])
        self.assertFalse(audit['adaptive']['retained'])
        lines.append('strata serve: adaptive tier: the asynchronous tier stays on')
        self.assertFalse(native('\n'.join(lines), rows, candidate=True)['matched'])

    def test_declined_share_preserves_request_evidence(self):
        lines, rows = sample(True)
        lines = [line for line in lines if not line.startswith('prefill: the CPU share is ON')]
        lines += ['strata: the CPU prefill share is not armed by default: not enough memory. STRATA_PREFILL_CPU_SHARE=auto turns it on anyway']
        result = native('\n'.join(lines), rows, candidate=True)
        self.assertFalse(result['matched'])
        self.assertEqual(result['prefill_share'], 'declined')
        self.assertEqual(result['writer_offered'], 6)
        self.assertEqual(result['expert_slots'], 9400)

    def test_offload_and_partial_pin_are_visible(self):
        lines, rows = sample(True)
        index = next(i for i, line in enumerate(lines) if 'decode expert cache hit rate' in line)
        lines[index] += '; 100 more read by the GPU over PCIe or from another GPU (50.0% of all 200 routed)'
        index = next(i for i, line in enumerate(lines) if line.startswith('strata generate: expert arena:'))
        lines[index] = 'strata generate: expert arena: cudaHostRegister of the whole arena FAILED (error); 8 slices pinned (3 GiB); using 4 KB pages'
        result = native('\n'.join(lines), rows, candidate=True)
        self.assertFalse(result['matched'])
        self.assertEqual(result['offloaded'], 100)
        self.assertFalse(result['fully_pinned'])

    def test_wrong_payload_and_contradiction_do_not_pass(self):
        lines, rows = sample(True)
        lines = [line.replace('loaded 16.25 GiB', 'loaded 15.00 GiB') for line in lines]
        lines.append('strata generate: experts via mmap (--mmap-experts; file)')
        result = native('\n'.join(lines), rows, candidate=True)
        self.assertFalse(result['matched'])
        self.assertEqual(result['backing_bytes'], 15 * (1 << 30))
        self.assertGreaterEqual(len(result['reasons']), 2)

    def test_invalid_request_is_not_hidden_by_policy_mismatch(self):
        lines, rows = sample(True)
        rows[1]['native']['predicted_n'] += 1
        lines = [line for line in lines if 'expert cache auto:' not in line]
        with self.assertRaises(Invalid):
            native('\n'.join(lines), rows, candidate=True)
