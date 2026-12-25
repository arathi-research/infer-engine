"""Epoch 9: change only the final user instruction, never the grader or answers."""
from statistics import median

import deep256_panel as p


TRACE = ('\nFor each example independently, trace the exact function you wrote with those inputs. '
         'Check every intermediate integer, branch, boundary and cap before writing its result. '
         'Do not extrapolate from neighboring rows. Keep this check private; output only the two requested blocks.')


class TracePanel(p._Panel):
    def measure(self, name, req, **kwargs):
        if not name or not name.startswith('holdout-'):
            return super().measure(name, req, **kwargs)
        messages = req['messages']
        last = messages[-1]
        task = self.f.holdouts[name.removeprefix('holdout-')]
        p.need(last == p._user(p._challenge(task)), 'unexpected challenge')
        original, _ = self.f.measure(req)
        changed = dict(req, messages=[*messages[:-1], p._user(last['content'] + TRACE)])
        row = super().measure(name, changed, **kwargs)
        p.need(self.samples[-1]['prompt_sha256'] != original, 'instruction not rendered')
        self.samples[-1]['original_sha256'] = original
        return row


def run_panel(chat, fixtures, *, full, primary):
    """Campaign adapter. Retain raw answers without running the unrelated release panel."""
    p.need(full and primary in ('control', 'trace'), 'expected control or trace with receipts')
    panel = (TracePanel if primary == 'trace' else p._Panel)(chat, fixtures)
    panel.grow()
    return dict(samples=panel.samples, fingerprints=panel.fingerprints, holdouts=panel.holdouts,
                fixtures_sha256=fixtures.digest, treatment=primary, full=False)


def compare(left, trial, right):
    arms = (left, trial, right)
    expected = {'holdout-' + name for name in p._holdouts()}
    pairs, solved, walls, rates = [], [], [], []
    for arm, label in zip(arms, ('control', 'trace', 'control')):
        p.need(arm['treatment'] == label and arm['fixtures_sha256'] == left['fixtures_sha256'],
               'wrong arm or fixtures')
        samples = arm['samples']
        tasks = [s for s in samples if s['name'] in expected]
        p.need(arm['safety_ok'] and len(samples) == len(p.GROWTH) + 3 + len(expected)
               and len(tasks) == len(expected) and {s['name'] for s in tasks} == expected
               and all(s['correct'] for s in samples if s['name'] not in expected), 'invalid arm')
        pairs.append([(s['name'], s.get('original_sha256', s['prompt_sha256']), s['budget'], s['cache'])
                      for s in samples])
        p.need(all(('original_sha256' in s) == (label == 'trace') and s['cached_tokens'] >= 220000
                   and s['finish'] == 'stop' for s in tasks), 'invalid treatment or cache')
        solved.append({s['name'] for s in tasks if s['correct']})
        walls.append(median(s['wall_s'] for s in tasks))
        rates.append(median(s['wall_decode_tps'] for s in tasks))
    p.need(pairs[0] == pairs[1] == pairs[2], 'unpaired workload')
    losses = (solved[0] | solved[2]) - solved[1]
    functions_ok = all(s['semantic'].get('passed') == s['semantic'].get('case_count', -1)
                       for s in trial['samples'] if s['name'] in expected)
    gain = not losses and functions_ok and len(solved[1]) > max(len(solved[0]), len(solved[2]))
    secondary = walls[1] <= 1.03 * min(walls[0], walls[2]) and rates[1] >= .97 * max(rates[0], rates[2])
    return dict(solved=list(map(len, solved)), losses=sorted(losses), functions_ok=functions_ok,
                wall_s=walls, decode_tps=rates, quality_gain=gain, secondary_ok=secondary, passed=gain and secondary)
