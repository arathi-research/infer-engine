from io import BytesIO
import unittest

from deep256_panel import Invalid
from deep256_replay_routes import replay
from deep256_route_boundaries import split

_HEADER = 'strata serve: window warm-up: ms per width 1:13 2:19 3:17 4:20 5:11 6:15 12:23, total 384 ms'
_STARTUP = (1, 2, 3, 4, 5, 6, 12)
_WRITERS = [(1, 2, 3), (1, 1, 1), (1, 1), (1,)] + [(1, 3)] * 18
_TOOL = (1, 2, 3)


def _cycle(width, misses):
    if width == 12:
        return b''.join(line * 2 for line in _cycle(6, misses).splitlines(keepends=True))
    body = ''.join(f' {i}:{width}:{int(i >= misses)}' for i in range(8))
    return ''.join(f'{layer} {width} 8 {misses} |{body}\n' for layer in range(40)).encode('ascii')


def _region(widths, misses):
    return b''.join(_cycle(width, misses) for width in widths)


def _receipt(widths):
    offered = sum(width - 1 for width in widths)
    accepted = offered // 2
    native = dict(draft_n=offered, draft_n_accepted=accepted) if offered else {}
    return dict(out=len(widths) + accepted, native=native)


def _panel(*, startup=_STARTUP, warm=(1, 4), writers=_WRITERS, tool=_TOOL):
    shapes = [warm, *writers, tool]
    rows = [_receipt(widths) for widths in shapes]
    rows[0]['n'] = 28
    chunks = [_region(startup, 8), _region((12, 12, 3), 7) + _region(warm, 7)]
    chunks.extend(_region(widths, i % 6) for i, widths in enumerate(writers))
    chunks.append(_region(tool, 6))
    return rows, chunks


def _offsets(chunks):
    result = []
    end = 0
    for chunk in chunks:
        end += len(chunk)
        result.append(end)
    return result


def _split(rows, chunks, offsets=None, log=_HEADER):
    return split(BytesIO(b''.join(chunks)), rows, _offsets(chunks) if offsets is None else offsets, log)


class RouteBoundariesTest(unittest.TestCase):
    def test_scored_byte_range_and_unmodified_reports(self):
        rows, chunks = _panel()
        exact = _offsets(chunks)
        observed = [n - n % 4096 for n in exact]
        start, end, reports = _split(rows, chunks, observed, f'unrelated native stderr\n{_HEADER}\nmore\n')
        self.assertEqual((start, end), (exact[1], exact[-2]))
        self.assertEqual(reports, [replay(chunk.decode('ascii').splitlines(keepends=True), fraction=0.15)
                                   for chunk in chunks[2:-1]])
        self.assertNotIn('6', reports[-1]['miss_histogram'])
        self.assertNotIn('7', reports[0]['miss_histogram'])
        self.assertNotIn('8', reports[0]['miss_histogram'])

    def test_prompt_and_decode_split_windows_have_independent_boundaries(self):
        rows, chunks = _panel(writers=[(1, 12, 6)] * 22, tool=(1, 12))
        start, end, reports = _split(rows, chunks)
        self.assertEqual((start, end), (_offsets(chunks)[1], _offsets(chunks)[-2]))
        self.assertEqual(reports[1]['windows'], 3)
        self.assertEqual(reports[1]['widths'], {'1': 1, '12': 1, '6': 1})
        self.assertEqual(reports[1]['miss_histogram'], {'1': 160})
        self.assertEqual(reports[1]['policies']['fraction_min1']['entries']['pcie'], 0)
        # A dropped half, or treating the short prompt as decode, cannot be
        # repaired by accepting another cycle of equal width later.
        for replacement in (_region((12, 3, 12, 1, 4), 7), _region((1, 4), 7)):
            with self.assertRaises(Invalid):
                _split(rows, [chunks[0], replacement, *chunks[2:]])
        with self.assertRaises(Invalid):
            _split([dict(rows[0], n=27), *rows[1:]], chunks)
        lines = chunks[2].splitlines(keepends=True)
        with self.assertRaises(Invalid):
            _split(rows, [*chunks[:2], b''.join(lines[:63] + lines[64:]), *chunks[3:]])
        # Last unscored tool group partially buffered, either side of a pair.
        for cut in (1, 70, 650, 2000):
            self.assertEqual(_split(rows, [*chunks[:-1], chunks[-1][:-cut]])[:2], (start, end))

    def test_flushed_witness_requires_every_exact_cut_including_the_terminal_split(self):
        rows, chunks = _panel(tool=(1, 12))
        offsets = _offsets(chunks)
        raw = b''.join(chunks)
        start, end, reports = split(BytesIO(raw), rows, offsets, _HEADER, flushed=True)
        self.assertEqual((start, end), (offsets[1], offsets[23]))
        self.assertEqual(reports[0]['widths'], {'1': 1, '4': 1})
        self.assertEqual(reports[23]['layer_windows'], 120)
        for i in (0, 1, 9, 23, 24):
            stale = offsets.copy()
            stale[i] -= 1
            with self.assertRaises(Invalid):
                split(BytesIO(raw), rows, stale, _HEADER, flushed=True)
        with self.assertRaises(Invalid):
            split(BytesIO(raw[:-1]), rows, [*offsets[:-1], len(raw)-1], _HEADER, flushed=True)

    def test_equal_adjacent_byte_sizes_do_not_merge_or_reorder(self):
        rows, chunks = _panel(writers=[(1,)] * 22)
        exact = _offsets(chunks)
        observed = [n - n % 4096 for n in exact]
        self.assertEqual(len(chunks[2]), len(chunks[3]))
        self.assertLess(len(set(observed)), len(observed))
        start, end, reports = _split(rows, chunks, observed)
        self.assertEqual(end - start, 22 * len(chunks[2]))
        self.assertEqual([report['miss_histogram'] for report in reports],
                         [{str(i % 6): 40} for i in range(22)])

    def test_observations_are_directional_independent_bounds(self):
        rows, chunks = _panel()
        exact = _offsets(chunks)
        self.assertEqual(_split(rows, chunks, [n - 4096 for n in exact])[:2], (exact[1], exact[-2]))
        for offsets in ([n - 4097 for n in exact], [n + 1 for n in exact], exact[:-1],
                        [*exact[:9], exact[9] + 1, *exact[10:]],
                        [*exact[:8], exact[7] - 1, *exact[9:]], [False, *exact[1:]],
                        [*exact[:-1], exact[-1] + 1]):
            with self.subTest(offsets=offsets), self.assertRaises(Invalid):
                _split(rows, chunks, offsets)

    def test_adjacent_receipt_counts_and_widths_are_bound_separately(self):
        rows, chunks = _panel()
        for a, b in ((1, 2), (3, 4)):
            swapped = rows.copy()
            swapped[a], swapped[b] = swapped[b], swapped[a]
            # The first swap preserves count and byte cuts but not summed widths.
            with self.subTest(pair=(a, b)), self.assertRaises(Invalid):
                _split(swapped, chunks)
        for bad in (dict(out=True, native={}), dict(out=2, native={'draft_n': 0}),
                    dict(out=2, native={'draft_n': True, 'draft_n_accepted': 0}),
                    dict(out=2, native={'draft_n': 0, 'draft_n_accepted': 1}),
                    dict(out=2, native={'draft_n': 2, 'draft_n_accepted': 2}),
                    dict(out=1, native={'draft_n': 1, 'draft_n_accepted': 0})):
            with self.subTest(receipt=bad), self.assertRaises(Invalid):
                _split([rows[0], bad, *rows[2:]], chunks)

    def test_exact_startup_header_and_cycles_are_required(self):
        rows, chunks = _panel()
        for log in ('', f'{_HEADER}\n{_HEADER}', f'{_HEADER}; a window failed: secret',
                    f'{_HEADER}\nstrata serve: window warm-up: malformed',
                    _HEADER.replace('12:23', '11:23'), _HEADER.replace('4:20 ', ''),
                    _HEADER.replace('total 384', 'total -1')):
            with self.subTest(log=log), self.assertRaisesRegex(Invalid, '^missing or malformed route startup header$'):
                _split(rows, chunks, log=log)
        for startup in (b'', _region(_STARTUP[1:], 8), _region((*_STARTUP, 1), 8),
                        _region((1, 2, 3, 4, 5, 12, 6), 8), b'invalid prefix\n' + chunks[0]):
            with self.subTest(length=len(startup)), self.assertRaises(Invalid):
                _split(rows, [startup, *chunks[1:]])

    def test_malformed_interior_and_incomplete_writers_never_score(self):
        rows, chunks = _panel()
        lines = chunks[2].splitlines(keepends=True)
        invalid = [lines[:12] + lines[13:], lines[:13] + lines[12:],
                   [*lines[:12], lines[12].replace(b'12 1 ', b'12 2 ', 1), *lines[13:]],
                   [*lines[:12], lines[12].replace(b' 7:1:1', b' 6:1:1'), *lines[13:]],
                   [*lines[:12], b'\xff\n', *lines[13:]],
                   [*lines[:12], b' ' * 1201 + b'\n', *lines[13:]],
                   [*lines[:-1], lines[-1][:-1]], lines[40:] + lines[:40]]
        for i, variant in enumerate(invalid):
            with self.subTest(variant=i), self.assertRaises(Invalid):
                _split(rows, [*chunks[:2], b''.join(variant), *chunks[3:]])

    def test_no_skipped_entries_even_in_unscored_windows(self):
        rows, chunks = _panel()
        for i in (0, 1, 2, -1):
            changed = list(chunks)
            if i == 0:
                changed[i] = changed[i].replace(b'8 8 |', b'8 7 |', 1).replace(b' 7:1:0', b' 7:1:2', 1)
            else:
                changed[i] = changed[i].replace(b' 7:1:1', b' 7:1:2', 1)
            with self.subTest(region=i), self.assertRaises(Invalid):
                _split(rows, changed)

    def test_emitted_tool_delimiter_is_required(self):
        rows, chunks = _panel()
        exact = _offsets(chunks)
        complete_first = exact[-2] + len(_cycle(1, 6))
        for observed in (exact[-2], complete_first - 1):
            # EOF includes the complete first window within the byte allowance,
            # but that entire window wasn't witnessed during the tool call.
            short_rows = [*rows[:-1], _receipt((1,))]
            short_chunks = [*chunks[:-1], _cycle(1, 6)]
            with self.subTest(observed=observed), self.assertRaisesRegex(Invalid, '^missing emitted tool delimiter$'):
                _split(short_rows, short_chunks, [*exact[:-1], observed])
        for tool in (b'', _cycle(1, 6)[:-1], _region((2, 1, 3), 6), chunks[-1] + _cycle(1, 6)):
            with self.subTest(length=len(tool)), self.assertRaises(Invalid):
                _split(rows, [*chunks[:-1], tool])

    def test_only_tool_accepts_unflushed_final_lines(self):
        rows, chunks = _panel()
        first = len(_cycle(1, 6))
        last_lines = chunks[-1][first:].splitlines(keepends=True)
        exact = _offsets(chunks)
        for index in (29, 39, 40, 77, 79):
            base = chunks[-1][:first] + b''.join(last_lines[:index])
            # Exercise EOF between lines and in each field of the final line.
            for cut in (0, 1, 2, 4, 7, 9, 10, 15, len(last_lines[index]) - 1):
                with self.subTest(line=index, cut=cut):
                    tool = base + last_lines[index][:cut]
                    self.assertEqual(_split(rows, [*chunks[:-1], tool])[:2], (exact[1], exact[-2]))
        short_rows = [*rows[:-1], _receipt((1, 2))]
        self.assertEqual(_split(short_rows, [*chunks[:-1], chunks[-1][:first]])[:2], (exact[1], exact[-2]))
        self.assertEqual(_split(rows, chunks, [*exact[:-1], exact[-1] - 4096])[:2], (exact[1], exact[-2]))

    def test_partial_tool_must_be_native_and_within_buffer(self):
        rows, chunks = _panel()
        first = _cycle(1, 6)
        prefix = _cycle(2, 6).splitlines(keepends=True)
        for tail in (b'garbage', b'1 2', b'0 2 8 6 | 0:2:2', b'0 2 8 6 | 0:2:0 0:',
                     b'0 2 8 7 | 0:2:1 1:2:1', b'0 2 8 6 | 0:2:0 1:3',
                     b''.join(prefix[:35]) + b'35 3 ',
                     b''.join(prefix[:35]) + prefix[35].replace(b' 7:2:1', b' 6:2:1'),
                     _cycle(12, 6) + b'0 1', b'0 2 8 6 | 0:2:\xff'):
            with self.subTest(tail=tail[-20:]), self.assertRaises(Invalid):
                _split(rows, [*chunks[:-1], first + tail])
        with self.assertRaisesRegex(Invalid, '^tool route tail exceeds buffering$'):
            _split(rows, [*chunks[:-1], first])
        partial = [*chunks[:-1], chunks[-1][:-1]]
        observed = _offsets(partial)
        observed[-1] -= 1
        with self.assertRaisesRegex(Invalid, '^partial tool route after final observation$'):
            _split(rows, partial, observed)


if __name__ == '__main__':
    unittest.main()
