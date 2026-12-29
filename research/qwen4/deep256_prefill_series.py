"""Reduce private prefill captures and gate the fixed verifier series."""
from copy import deepcopy
from struct import Struct

from deep256_panel import Invalid, need
from deep256_verifier_rows import _fingerprint, compare

ORDER = ('D1', 'D2', 'A1', 'A2', 'B1', 'B2', 'A3')
_HEADER = Struct('<4sIII')
_ROW_BYTES = 4 * 2048 * 4
_HEX = frozenset('0123456789abcdef')


def reduce_prompt(stream):
    """Fingerprint each complete position without publishing residual values."""
    try:
        header = stream.read(_HEADER.size)
        need(type(header) is bytes and len(header) == _HEADER.size, 'truncated prefill header')
        need(_HEADER.unpack(header) == (b'PRF1', 192, 2048, 4), 'wrong prefill header')
        result = []
        for _ in range(192):
            row = stream.read(_ROW_BYTES)
            need(type(row) is bytes and len(row) == _ROW_BYTES, 'truncated prefill row')
            result.append(_fingerprint(row))
        need(stream.read(1) == b'', 'trailing prefill data')
        return result
    except (OSError, ValueError, OverflowError):
        raise Invalid('unreadable prefill capture') from None


def _comparison(a, b):
    prompt_a, receipt_a = a
    prompt_b, receipt_b = b
    changed = [i for i, (x, y) in enumerate(zip(prompt_a, prompt_b)) if x != y]
    verifier = compare(receipt_a, receipt_b)
    need(verifier['counts']['input'] == 0, 'different verifier input work')
    choices = dict(committed=0, rejected=0)
    for wa, wb in zip(receipt_a['windows'], receipt_b['windows']):
        for i, (ra, rb) in enumerate(zip(wa['rows'], wb['rows'])):
            if ra['pick_sha256'] != rb['pick_sha256']:
                choices['committed' if i < wa['k'] else 'rejected'] += 1
    return dict(same=not changed and verifier['same'],
                prompt=dict(count=len(changed), first=changed[0] if changed else None),
                verifier=verifier, choices=choices)


class Series:
    def __init__(self):
        self._reference = None
        self._next = 0
        self._exposed = True
        self._comparisons = {}
        self._slots = None
        self._status = None
        self._stopped = None

    def add(self, label, prompt, receipt, proof):
        need(self._status is None and label == ORDER[self._next], 'out-of-order or completed series')
        need(type(prompt) is list and len(prompt) == 192 and
             all(type(h) is str and len(h) == 64 and set(h) <= _HEX for h in prompt),
             'invalid prefill fingerprints')
        need(type(proof) is dict and type(proof.get('expert_slots')) is int and
             proof['expert_slots'] > 0 and type(proof.get('prefill')) is dict, 'invalid proof')
        slots = proof['expert_slots']
        need(self._slots is None or slots == self._slots, 'different expert capacity')
        prefill = proof['prefill']
        fields = ('cpu', 'tokens', 'chunks', 'resident', 'streamed', 'dma', 'readings')
        need(all(type(prefill.get(k)) is int and prefill[k] >= 0 for k in fields) and
             prefill['tokens'] == 192 and prefill['chunks'] > 0 and
             prefill.get('mode') == ('auto' if label[0] == 'D' else 'off') and
             (prefill['mode'] != 'off' or prefill['cpu'] == 0), 'invalid prefill proof')
        # The native audit has validated the tape. Only the two reference
        # arms outlive this call, and D1 can be discarded once A1 is compared.
        if self._reference is not None:
            base = 'D1' if label in ('D2', 'A1') else 'A1'
            delta = _comparison(self._reference, (prompt, receipt))
            self._comparisons[base+':'+label] = delta
            if base == 'A1' and not delta['same']:
                self._status, self._stopped = 'mismatch', label
        if label in ('D1', 'A1'):
            self._reference = (list(prompt), deepcopy(receipt))
        if label.startswith('D'):
            self._exposed &= prefill['cpu'] > 0
        elif label == 'A2' and not self._exposed:
            self._status, self._stopped = 'no_exposure', label
        elif label == 'A3' and self._status is None:
            self._status = 'matched'
        self._slots = slots
        self._next += 1
        return self._status is not None

    def result(self):
        need(self._status is not None, 'incomplete series')
        return dict(status=self._status, stopped=self._stopped,
                    comparisons=deepcopy(self._comparisons), expert_slots=self._slots)
