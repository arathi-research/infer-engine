# Public 46 · Can a static profile explain the coding control?

[Protocol](https://github.com/arathi-research/infer-engine/issues/46) · [Gate decision](https://github.com/arathi-research/infer-engine/issues/46#issuecomment-8109081869) · [Control rejection](public-43.md) · [Original capture](public-37.md)

## Decision rule

The live screen requires a valid static control, a frozen training-only
ranking and agreement with every short control route. Public 43 failed
before training. No GPU work, timing or qualification. The registered
upper bound would require knowing which pairs are resident throughout
replay. Skip it when that premise fails. The alternative below counts
only events observed in the original run; it never learns a profile.

## How to read the diagnostic

Authenticate the original native capture and STRP, check the prefix and
scan the 22 writers in order. Separate two questions:

- Did a routing flag disagree with membership among the first 9,400
  ranks? This can happen on a pair's first observation.
- Did the same layer and expert actually appear both resident and absent?
  Count changes between consecutive observations of that pair, within a
  writer or across writers. A gap does not imply eviction. Count a pair
  only once in the distinct both-states total, even if it changes back.

The observations are physical dispatches, not repeated token rows. For
each writer and in aggregate, match the recorded distinct and weighted
misses, dispatches, rows and number of groups with misses. Do not mix in
startup, the short prompt, warm decode or the tool tail. A change does not
identify the exact time, number of copies, trigger or replacement victim.
