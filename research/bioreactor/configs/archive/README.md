# Archived bioreactor configs

These are the configs behind the earlier `full*` runs (`full2`–`full17`, `full7-1`). They are kept only as a record of what was run (decision D5, [#90](https://github.com/MaruStalmach/Cellular-Automata/issues/90)).

- Their results are archived on the [`results`](https://github.com/MaruStalmach/Cellular-Automata/tree/results) branch, under `bioreactor/`. They predate the fixes in #36/#37, so those results are treated as invalid.
- They are **not maintained**: the test suite doesn't build them, so they may stop working as the code changes. To rerun one, copy the differences into a new config in `configs/` that `extends` `base.json`, as `full18.json` does.
