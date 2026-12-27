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

## Result · static control impossible on these flags

**All 22 writers** had at least one pair change status within the request.
The startup profile agreed with all 10,225 pre-writer flags. Writer 1's
first disagreement at dispatch 1,177 was a miss on a startup resident.
At dispatch 2,213 a pair seen as a miss earlier in that same writer
reappeared as a hit. These are different tests, not necessarily the same
pair. Dispatch ordinals are one-based.

| Native observation | Count |
|---|---:|
| Layer–expert pairs observed among 10,240 | 9,815 |
| Pairs observed in both states | 1,329 |
| Successive observations with changed state, same writer | 833 |
| Successive observations with changed state, different writers | 545 |
| Dispatches with an initial nonresident now recorded as a hit | 99,751 |
| Dispatches with an initial resident now recorded as a miss | 3,930 |

| Control work | With a miss | Total |
|---|---:|---:|
| Distinct expert dispatches | 7,110 | 1,245,484 |
| Rows on those dispatches | 8,157 | 1,910,720 |
| Physical layer groups | 5,841 | 44,840 |

The transition counts come from consecutive observations, not the
startup ranking. The disagreement counts include repeated use of the
same pair. They are **not** saved dispatches or an estimate of speedup.
No single static assignment can reproduce even one pair observed in both
states. Changing the slot count or breaking ties differently cannot fix
that contradiction.

**Retain stock.** No trained ranking, transfer score, opportunity bound
or live profile comparison. The next useful measurement is a trace of
when native swaps are chosen, evicted and made visible to the next
verification window. Reconcile that timeline against the observed flags
before changing admission or decay. Keep the warm stop check from
[public 41](public-41.md): moving computation can change token decisions.

## Verification

[Source](https://github.com/arathi-research/infer-engine/commit/cc9e224eb653a56de2547279884c2c03717c7497) · [Offline diagnostic](../../../research/qwen4/README.md)

An independent pass used inverse ranks, native header misses and the
per-request weighted row budgets rather than logical window cuts. It
matched both first events, all 22 per-writer records, pair totals and the
end of the authenticated writer interval. The command reports
`screen=false`, `bounds_available=false` and `deployment=false`. It did
not acquire a GPU lease. The profile, native image and ledger remained
unchanged.

| Binding | SHA-256 |
|---|---|
| Writer range | `7d0f973bc420c1768ab44db9323a7a050f7ba554d499743a8a80ee706e153a01` |
| Static rejection | `451a90a953f375c6d9e8cbccbe1b5c2af79d7630d239d20c4cb27b30540cfbd5` |
| Aggregate check | `9a732b95233b1854560fb9f5bead91ff8a31404d0980ae49633e5add4275571d` |
| Replay | `4731cdcd54eb72b11c911c97ba6c90caae31eab7354d331464e6955cbfa331b6` |
| Private proof | `800dbad477403be4cc1cf8104279b197b032388c1e279ed1bdbde4255fd0a64b` |
