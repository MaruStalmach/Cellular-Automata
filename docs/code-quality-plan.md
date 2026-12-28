# Code Quality Review & Improvement Plan

Branch: `refactor/code-quality-plan` (based on `refactor/repo-structure`, PR #33)
Scope: `src/cellular_automata/`, `tests/`, `examples/`, `research/bioreactor/scripts/`, `tools/`, all configs, and the unmerged `gut-experiments` branch (reviewed at `e3d7313`).
Date: initial review 2026-11-06 (updated for `gut-experiments` commit `e3d7313`; full re-review at #65 on 2026-11-25, with new findings in [section 10](#10-review-of-2026-11-25)). Statuses checked against `main` through merged PR #84 on 2026-12-11.
Historical implementation/status record through #65: fixes from #36 and #37 (Phase 0-2), #39-#44 (seeding and ARCH-1), #46 and #48-#51 (rendering, model/config fixes and ARCH-5/6), #52-#65 (landing those changes, tests, cleanup, performance, research scripts, typing and formatting) are merged to `main`. Experiment results were moved off the code branches to the orphan [`results`](https://github.com/MaruStalmach/Cellular-Automata/tree/results) branch in #33 ([HYG-5](#hyg-5)).

Status reviewed 2026-12-11 against `main`: #69-#73 are merged (RES-5, RES-6, BUG-13-17); #75 landed the #53-#65 stack; #77-#81 are merged (HYG-6, BUG-18, TEST-4, expanded HYG-4 typing, HYG-7); and #82 landed the plan update while #83 and #84 fixed BUG-12 and added configurable biofilm walls. Only findings whose stated scope is fully resolved are struck through; remaining decisions and partial fixes are still open.

---

## How to read this document

Each finding has an **ID** (e.g. `BUG-3`), a **severity**, a location, and a fix. The [step-by-step plan](#step-by-step-plan) at the end orders them into small, reviewable PRs.

| Severity | Meaning |
|---|---|
| **Critical** | Broken today, or silently produces wrong scientific results |
| **High** | Will bite users or block planned work (e.g. gut features) |
| **Medium** | Maintainability / clarity problem with real cost |
| **Low** | Polish |

**Status.** A struck-through heading means the finding is fixed; the **Status** line under it links the PR. **Partly fixed** findings say what is still open. Findings without a Status line are open.

**Evidence.** Findings marked ✅ were confirmed by running code on tiny inputs (no full simulations) or by static checks (signature comparison, imports, `ruff`). Everything else comes from reading the code and cites file and line.

---

## Summary - the top 10

| # | ID | Severity | Problem | Status |
|---|---|---|---|---|
| 1 | [BROKEN-1](#broken-1) | Critical ✅ | ~~3 example scripts crash on start (`from cellular_automata.rules import X` imports a *module*)~~ | Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36) |
| 2 | [BROKEN-2](#broken-2) | Critical ✅ | ~~3 of 8 example configs are missing the required `time_step` and fail to parse~~ | Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36) |
| 3 | [BUG-1](#bug-1) | Critical ✅ | ~~`int8` overflow in `Rule.neighborhood_count`: dense substrate gives **negative** neighbour counts~~ | Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37) |
| 4 | [REPRO-1](#repro-1) | Critical | Simulation rules and screening now support seeded runs; gut multiprocessing still needs independent child RNG streams | Mostly fixed in [#39](https://github.com/MaruStalmach/Cellular-Automata/pull/39), [#40](https://github.com/MaruStalmach/Cellular-Automata/pull/40), [#70](https://github.com/MaruStalmach/Cellular-Automata/pull/70) |
| 5 | [ARCH-1](#arch-1) | High | ~~Rules are looked up through `globals()` + wildcard imports, which has no validation and hides typos~~ | Fixed in [#41](https://github.com/MaruStalmach/Cellular-Automata/pull/41), [#43](https://github.com/MaruStalmach/Cellular-Automata/pull/43), [#44](https://github.com/MaruStalmach/Cellular-Automata/pull/44) |
| 6 | [ARCH-2](#arch-2) | High | State keys (`"biofilm"`, `"floating_bacteria"`) and the "wall" axis are still hard-coded in some rules, and gut and bioreactor rules disagree on the wall axis | Walls and flow axis fixed in [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95) (D2 decided in [#86](https://github.com/MaruStalmach/Cellular-Automata/issues/86)); hard-coded keys remain. `"alive"` fixed in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48) |
| 7 | [ARCH-4](#arch-4) / [RES-1](#res-1) | High | Two incompatible config formats (Parser vs `gut-experiments`), and the README documents the wrong one. `gut-experiments` no longer merges cleanly (12 conflicts) | Open |
| 8 | [TEST-1](#test-1) | High ✅ | ~~4 tests fail because they are out of sync with the code (2 need a modelling decision)~~ | Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36) (the 2 D1 tests were rewritten once D1 was decided in [#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)) |
| 9 | [HYG-1](#hyg-1) | High | ~~No `LICENSE`, so nobody else may legally use the code~~ | Code licence: MIT in [#96](https://github.com/MaruStalmach/Cellular-Automata/pull/96) (D6, [#91](https://github.com/MaruStalmach/Cellular-Automata/issues/91)); data sources to be cited ([#101](https://github.com/MaruStalmach/Cellular-Automata/issues/101)) |
| 10 | [ARCH-3](#arch-3) | High | ~~Rendering (OpenGL/GLFW) is a hard dependency of the config parser, and the renderer calls `quit()`~~ | Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36), [#46](https://github.com/MaruStalmach/Cellular-Automata/pull/46), [#50](https://github.com/MaruStalmach/Cellular-Automata/pull/50) |

**Added on 2026-11-25** (details in [section 10](#10-review-of-2026-11-25)): [BUG-12](#bug-12), where `BiofilmDetachment` re-attached cells it had just detached, and [RES-5](#res-5), where the BO surrogate wasn't scaled to the scores. BUG-12 is fixed in #83; #69 fixes the core RES-5 surrogate, Sobol and resume issues, with a candidate-search limitation still open. The later findings in section 10 are also updated through #84.

---

## 1. Broken right now

<a id="broken-1"></a>
### ~~BROKEN-1 - Example scripts import modules instead of classes (Critical ✅)~~

> **Status:** Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36). `rules/__init__.py` exports the classes; each example exposes `build_sim(size)` and has a smoke test. Still to do: `gut-experiments: mocks/CA_neighbourhoods.py`, when it is ported (step 20).

- **Where:**
  - `examples/sim_no_render.py:1`
  - `examples/CA_diffusion.py:1`
  - `examples/CA_interaction.py:1`
  - `gut-experiments: mocks/CA_neighbourhoods.py:20`, `:95` (new in `e3d7313`): `super().__init__(geometry)` without `time_step`, and `renderer.run(update_callback=...)`
- **What:** `from cellular_automata.rules import GameOfLife3D` gives the *module* `GameOfLife3D.py`, because `rules/` has no `__init__.py` exporting classes. Calling it raises `TypeError: 'module' object is not callable` (verified).
- **More breakage in the same files:**
  - `renderer.run(update_callback=...)`: `CARenderer.run()` takes no arguments.
  - `SpeciesInteraction(geometry, ic)` passes the interactions dict as `time_step`.
  - `Diffusion(geometry, a=6, p=0.08)` has no `time_step`.
  - `GameOfLife3D(geometry, 2, 3, 3, 3)` passes `time_step=2, eb=3, ...`, which is not the intended rule.
  - `tools/profiling/monitoring_sim.py` launches the broken `sim_no_render.py`.
- **Fix:** add `rules/__init__.py` (see [ARCH-1](#arch-1)), use keyword arguments everywhere, pass the callback via the constructor. Add a smoke test that imports every example and builds (not runs) its simulation.

<a id="broken-2"></a>
### ~~BROKEN-2 - Example configs missing required arguments (Critical ✅)~~

> **Status:** Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36), with a test that builds every config in the repo.

- **Where:**
  - `configs/examples/diffusion_utilization.json`: `Diffusion`, `Utilization`
  - `configs/examples/growth_decay.json`: `Diffusion`, `BacteriaGrowth`, `BacteriaDecay`
  - `configs/examples/growth_test.json`: `Diffusion`, `BacteriaGrowth`
- **What:** `time_step` became a required constructor argument, but these configs were never updated. `parse_json` raises `TypeError`.
- **Fix:** add `time_step`. Add a test that runs `parse_json` on every config in the repo with `render` forced off.

<a id="broken-3"></a>
### ~~BROKEN-3 - `CA_sim.py` uses an exception for control flow; headless loop is unreachable when rendering (High)~~

> **Status:** Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).

- **Where:** `examples/CA_sim.py:24-34`, `rendering/Renderer.py:736-737`
- **What:**
  - With `render: false`, `parse_json` returns `renderer=None`. `renderer.run()` then raises `AttributeError`, which is caught and printed as `"Attribute error in CA_SIM"`, and *then* the headless loop runs. Any genuine `AttributeError` inside the renderer is swallowed the same way.
  - With `render: true`, `CARenderer.run()` ends with `quit()`, killing the process. The tracker is never saved for rendered runs.
- **Fix:** `if renderer is None: run_headless(sim) else: renderer.run()`. Remove `quit()` from the library (call `glfw.terminate()` and return).

<a id="broken-4"></a>
### ~~BROKEN-4 - Parser crashes on valid-looking renderer blocks (High)~~

> **Status:** Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36), with tests.

- **Where:** `config/Parser.py:177-181`
- **What:**
  - With no `callback` in the `renderer` block, it calls `Callback()` with no arguments, which is a `TypeError`.
  - `cb_args = {} or callback_data.get("args", None)` always evaluates to `callback_data.get("args")`. With no `args`, `**None` raises `TypeError`.
- **Fix:** `callback = Callback(key, ca_sim)` and `cb_args = callback_data.get("args") or {}`.

---

## 2. Correctness bugs in the model

<a id="bug-1"></a>
### ~~BUG-1 - `int8` overflow in neighbour counting (Critical ✅)~~

> **Status:** Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37), with a regression test. All earlier results are treated as invalid and will be redone (no comparison run needed).

- **Where:**
  - `Rule.py:52`: `astype(np.int8)`
  - `Rule.py:56`: `count = np.zeros_like(..., dtype=np.int8)`
  - `BacteriaGrowth.py:58`, `Utilization.py:132`: `.astype(np.int8)`
- **What:** with multi-layer keys (substrate has 6 layers) a 3D Moore neighbourhood can hold 26 × 6 = 156 particles. `int8` wraps: a fully surrounded cell reports **-100** (verified). Growth and uptake probabilities are then clipped to 0, so bacteria in the *richest* regions stop growing or eating. Single-layer keys overflow above 127 too, e.g. with a radius > 1 neighbourhood.
- **Fix:** count in `np.int32` (or `np.uint16`), and remove the `int8` casts in the rules. Add a regression test using the 3×3×3×6 all-ones case.
- **Note:** results produced with dense substrate may be affected. **Decision (2026-11-06):** all earlier results are treated as invalid and will be redone rather than re-checked. All archived bioreactor results predate this fix and are flagged as such on the `results` branch ([HYG-5](#hyg-5)).

<a id="bug-2"></a>
### ~~BUG-2 - `_shift_for_offset` shifts in opposite directions on periodic vs non-periodic axes (Medium ✅)~~

> **Status:** Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37). Both branches now return `result[i] == grid[i + offset]`; the unused copy in `Utilization` is deleted.

- **Where:** `Rule.py:17-47` (duplicated in `Utilization.py:29-57`)
- **What:** `np.roll(shift=+1)` moves data *forward*, but the pad-and-slice branch moves it *backward* (verified: the same offset `(+1,0,0)` moves a cell to index 2 on a periodic axis and to index 0 on a non-periodic one). Neighbour *counts* are still correct only because Moore and von Neumann offsets are symmetric. Any directional use (drift, chemotaxis, asymmetric neighbourhoods) would silently be wrong.
- **Fix:** pick one convention (`result[i] = grid[i + offset]`), implement both branches to match, and test it on both axis types.

<a id="bug-3"></a>
### ~~BUG-3 - `MooreNeighbourhood` with `radius > 1` skips cells (Medium)~~

> **Status:** Fixed. Part 1 in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37): `_shift_for_offset` now pads by the offset size, so offsets > 1 work on non-periodic axes. **D9 decided ([#89](https://github.com/MaruStalmach/Cellular-Automata/issues/89)): filled.** Fixed in [#100](https://github.com/MaruStalmach/Cellular-Automata/pull/100): radius `r` takes every cell within Chebyshev (Moore) or Manhattan (von Neumann) distance `r`, `Geometry` and `sim.radius` pass it through, and radius 1 keeps the same offsets in the same order, so no run changes.

- **Where:** `neighbourhoods/MooreNeighbourhood.py:12`
- **What:** `product((-radius, 0, radius))` gives only the corners, faces and edges at exactly ±radius. For radius 2 it misses the ±1 cells. Also, `Geometry` never passes `radius`, so it is always 1 today.
- **Fix:** `product(range(-radius, radius + 1), repeat=ndim)`. Either expose `radius` through `Geometry` and the config or remove the parameter.

<a id="bug-4"></a>
### ~~BUG-4 - Cell-wise rule path is dead and would crash (Medium)~~

> **Status:** Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37). `_apply_cellwise` and `Rule.apply` are deleted. [#56](https://github.com/MaruStalmach/Cellular-Automata/pull/56): `Rule` is an `abc.ABC` and `apply_state` is abstract, so a rule without it fails when built.

- **Where:** `Sim.py:113-116`, `Rule.py:63-68`
- **What:** `hasattr(rule, "apply_state")` is always `True`, because the base class defines it (raising `NotImplementedError`). So `_apply_cellwise` is never used, and a rule that only implements `apply()` crashes.
- **Fix:** delete the cell-wise path (it is also O(N) Python and would be unusably slow) and make `apply_state` an abstract method. Or keep it and check `type(rule).apply_state is Rule.apply_state`.

<a id="bug-5"></a>
### ~~BUG-5 - Rule scheduling is undocumented and silently capped (High)~~

> **Status:** Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37). The time model is documented in the README ([#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36)). The scheduler warns when the 500 cap applies or a ratio is not whole, and float ratios are no longer floored (`10 // 0.1 == 99`). Run counts of existing configs are unchanged. **New finding (D10):** every bioreactor config with Diffusion hits the cap: Diffusion and Utilization at `dt=0.01` under an 1800 s step run 500 of 180,000 intended times (0.28%), and `full2`/`full3` (43,200 s steps) 500 of 4,320,000. See [#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87). **D10 decided ([#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87)):** the cap is intentional; it is documented and configurable (`sim.max_runs_per_step`) in [#97](https://github.com/MaruStalmach/Cellular-Automata/pull/97).

- **Where:** `Sim.py:37-52`, `Sim.py:108-117`
- **What:**
  - One "step" lasts `max_dt` (the comment says "smallest dt"; the code takes the largest).
  - Each rule runs `max_dt // rule.dt` times, **clipped to 500** with no warning. For example, diffusion at `dt=0.01` under a `dt=1800` rule would need 180,000 runs per step, but runs 500, so the effective diffusion speed is silently wrong.
  - Rules are interleaved round-robin, so order matters and is invisible to the user.
  - `max_dt // rule.dt` floors non-integer ratios.
- **Fix:** document the time model in the README. Warn or raise when the cap is hit (or make it configurable). Validate that the ratios are integers.

<a id="bug-6"></a>
### ~~BUG-6 - `BioreactorBiofilmDetachment` key handling (Medium)~~

> **Status:** Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37), with tests. The fix also covers a worse bug found while fixing this one: `biofilm_grid & (chances < p)` is a `uint8` array, so `biofilm_grid[mask] = 0` used integer indexing and cleared the whole x=0 slab every step (and x=1 whenever anything detached), even at a detachment rate of 0. 18 bioreactor configs use this rule; their earlier results are treated as invalid and will be redone. This should have been rated **Critical**.

- **Where:** `rules/BioreactorBiofilmDetachment.py:17`, `:40`
- **What:**
  - `self.required_keys.extend(self.target_key)` extends with a *string*, so it adds `"b","i","o",...` as keys.
  - It reads `state[biofilm_key]` but writes `state["biofilm"]`, so a custom key name is ignored on write.
- **Fix:** `append(biofilm_key)` and `state[self.target_key] = ...`.

<a id="bug-7"></a>
### BUG-7 - Diffusion mass "restoration" is non-physical and can crash (Medium)

> **Status:** Partly fixed in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48): the refill places only as many particles as there are empty slots (the rest stay pending) instead of raising, and the dead code is deleted. **D4 decided ([#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87)):** keep the stochastic refill; the threshold and the refill face are `Diffusion` arguments, and the boundaries are documented, in [#97](https://github.com/MaruStalmach/Cellular-Automata/pull/97).

- **Where:** `rules/Diffusion.py:186-195`, `:214-231`
- **What:**
  - Colliding particles are deleted. Once 100 are lost (`RESTORE_THRESHOLD`, hard-coded), 100 new ones are placed at random in the top z-layer. Mass is conserved only on average, and the source location is fixed to "max z" regardless of the experiment.
  - `np.random.choice(..., replace=False)` raises if fewer than 100 empty slots exist at max z.
  - `_restore_deterministic` is unused.
  - The comment at `:185` ("deal with collisions >1 values ... idk") and the commented-out block at `:162-177` show this was a stopgap.
- ~~**Found 2026-12-18:** on non-periodic axes, particles that walk off the grid edge vanish without being counted in `lost_particles`, so they are never refilled.~~ **Wrong (corrected 2026-12-28):** `Diffusion` turns a particle heading out of the grid around before it moves, so non-periodic edges reflect and nothing leaves through them; only collisions lose particles. A test in [#97](https://github.com/MaruStalmach/Cellular-Automata/pull/97) checks this; the correction is on [#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87).
- **Fix:** make the boundary or source behaviour an explicit, configurable choice (reflecting walls, inflow boundary, or an `Inoculation` rule). Guard against too few empty cells. Delete the dead code.

<a id="bug-8"></a>
### BUG-8 - `AntibioticEffect` has hidden constants and odd maths (Medium)

> **Status:** Mostly fixed in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48): float64 probabilities, the time scale is `time_step / reference_time_step` (not floored), the wall and neighbourhood constants come from the geometry, `effectiveness` scales the probability explicitly, the dosing end is no longer stored lazily, and arguments are validated. float16 had stored `base_prob` 1.041e-6 as 1.013e-6, so 13 bioreactor configs now kill ~2.7% more per dosed step. The wall faces come from `sim.walls` or the rule's `walls` since [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95) (D2). Still open: the `dose_start`/`dose_end` rename. `required_keys` is declared in [#49](https://github.com/MaruStalmach/Cellular-Automata/pull/49).

- **Where:** `rules/AntibioticEffect.py:6`, `:18`, `:32-36`, `:40-41`
- **What:**
  - `DIFFUSION_TIME_STEP = 0.01` is a hard-coded coupling to another rule's `dt`.
  - `time_step // 0.01` floors.
  - `[:, :, 0] += 9` assumes the wall is at z = 0.
  - `/27` assumes 3D Moore.
  - Probabilities are `float16` (3 significant digits).
  - `effectiveness` divides the *random roll* rather than scaling the probability.
  - `inoculation_start/end` really means dosing window, and `self.end` is mutated lazily.
  - It doesn't declare `required_keys`.
- **Fix:** take the wall axis and side from geometry ([ARCH-2](#arch-2)), use `len(geometry._offsets) + 1`, `float32` everywhere, `p_death = base * scale * (1 + effectiveness) / protection`, and rename to `dose_start/dose_end`.

<a id="bug-9"></a>
### BUG-9 - Parser config handling hides errors (Medium)

> **Status:** Mostly fixed. [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36): an unknown `neighbourhood` raises `ValueError` listing the known names. [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48): `sim.render` defaults to false, `"random"` must be a boolean and come with `"random_func"`, and the axes follow `sim.size`, so 1D and 2D configs build (rules written for 3D still need 3D). The bare `RuntimeError` is already gone. Still open: up-front validation of the whole config ([ARCH-4](#arch-4)).

- **Where:** `config/Parser.py:73-77`, `:80`, `:99`, `:132-138`, `:165`
- **What:**
  - A bare `except` turns a typo in `neighbourhood` into a silent fallback to Moore.
  - `axes="xyz"` is hard-coded, so 2D configs are impossible.
  - `sim.render` is required (`KeyError` if missing).
  - `RuntimeError` is raised without a message.
  - A state key with `"random": true` but no `random_func` silently stays all zeros (`State.py:80`).
- **Fix:** validate the config up front with clear messages ([ARCH-4](#arch-4)).

<a id="bug-10"></a>
### ~~BUG-10 - `StateTracker` ignores its `keys` argument and loses data on interrupt (Medium)~~

> **Status:** Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37) and [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54). [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37): the tracker records only its keys, `save`/`load` resolve paths the same way, and `CellularAutomaton.save_tracker()` (called by `CA_sim.py` when a run stops early) saves partial history. [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54): `record_every` (plus the first and last step), and saved runs list the step number of each frame. Streaming to disk remains a possible later improvement.

- **Where:** `tracking/StateTracker.py:57-63` (`record_step`), `:65-91` (`save`), `:96-128` (`load`); `Sim.py:123-124`
- **What:**
  - `record_step` iterates *all* state keys, so passing a subset of `keys` gives a `KeyError`.
  - The whole history is kept in RAM and saved only when `step_no == max_steps`, so Ctrl-C or a crash loses everything.
  - `save()` always writes under `output_files/tracked_simulations/` relative to the CWD and ignores absolute paths, while `load()` accepts them.
- **Fix:** record only the tracked keys. Add an optional `record_every` stride. Save on interrupt (`try/finally`) or stream to disk. Make `save`/`load` path handling symmetric.

<a id="bug-11"></a>
### ~~BUG-11 - Bare dtype names silently gave float64 arrays (Medium)~~

> **Status:** Fixed in [#43](https://github.com/MaruStalmach/Cellular-Automata/pull/43), with regression tests.

- **Where:** `config/Parser.py` (`getnestedattr`), `State.py`
- **What:** a dtype without the `np.` prefix (`"uint8"`, per key or as `sim.dtype`) resolved to `None`, so `State` built **float64** arrays instead of uint8. Affected keys: `alive` in `configs/examples/draft.json`, and `bacteria` in `configs/examples/growth_decay.json`, `growth_test.json` and `research/bioreactor/configs/fast.json`. Results from these configs are already treated as invalid.
- **Fix (done):** `parse_dtype` accepts `"np.uint8"` and `"uint8"` alike and rejects non-numeric or unknown types.

---

## 3. Reproducibility

<a id="repro-1"></a>
### REPRO-1 - No seeding; global `np.random` everywhere (Critical)

> **Status:** Mostly fixed in [#39](https://github.com/MaruStalmach/Cellular-Automata/pull/39) and [#40](https://github.com/MaruStalmach/Cellular-Automata/pull/40): `sim.seed` in the config, a seeded generator per rule (`rule.rng`) and for the initial state, and every built-in rule draws from `self.rng`. The same seed gives identical tracker output (tiny-grid test). Unseeded runs report and save the seed they used. BO seeds its simulations through the config. **Correction (2026-11-25):** screening was not seeded; [#70](https://github.com/MaruStalmach/Cellular-Automata/pull/70) now records a shared simulation seed in each trial config. [#63](https://github.com/MaruStalmach/Cellular-Automata/pull/63) adds multi-seed BO trials; [#69](https://github.com/MaruStalmach/Cellular-Automata/pull/69) fits the GP noise variance rather than fixing it at `1e-6`. Still open: independent `SeedSequence.spawn` streams for the gut MC search (step 21).

- **Where:** every rule (including the new `SpontaneousSpawn`, which uses `np.random.shuffle` / `np.random.random`); `State.py:69`; `gut-experiments: experiments/data_preparation.py:264`
- **What:**
  - There is no `seed` in configs, and the library uses the global legacy RNG. Two runs of the same config give different results and can't be reproduced, which matters for a scientific tool and for calibration.
  - `data_preparation.py` runs simulations in a `ProcessPoolExecutor`. With the Linux `fork` start method, every worker inherits the *same* global RNG state, so parallel "independent" simulations likely reuse the same random streams.
  - `bayesian_optimization.py:119` reseeds globally before each trial (good for common random numbers), but scores a stochastic simulation from **one** realisation with GP noise `1e-6`. That treats noisy RMSE as exact.
- **Fix:**
  - Add `sim.seed` to the config. Create one `np.random.Generator` in `CellularAutomaton` and pass it to rules (`rule.rng`).
  - In parallel code, derive child seeds with `np.random.SeedSequence(seed).spawn(n)`.
  - For BO, average several seeds per point or use a realistic noise term.

---

## 4. Architecture & design

<a id="arch-1"></a>
### ~~ARCH-1 - Rule lookup through `globals()` and wildcard imports (High)~~

> **Status:** Fixed in [#41](https://github.com/MaruStalmach/Cellular-Automata/pull/41), [#43](https://github.com/MaruStalmach/Cellular-Automata/pull/43) and [#44](https://github.com/MaruStalmach/Cellular-Automata/pull/44).
> - [#41](https://github.com/MaruStalmach/Cellular-Automata/pull/41): `cellular_automata.registry` with `@register_rule` / `@register_neighbourhood`. The `rules` and `neighbourhoods` packages import every module in them, so a new rule needs only a new file. Unknown names raise `ValueError` listing the known ones.
> - [#43](https://github.com/MaruStalmach/Cellular-Automata/pull/43): trackers, callbacks and `random_func` initialisers go through registries, and `dtype` through `parse_dtype` ([BUG-11](#bug-11)). The parser has no wildcard imports or `globals()` lookups left.
> - [#44](https://github.com/MaruStalmach/Cellular-Automata/pull/44): explicit OpenGL imports in `rendering/`; no per-file ruff ignores remain and `ruff` F403/F405 is zero.
> - Trackers, callbacks and initialisers still have to live in, or be imported by, a module the parser imports; "only a new file" covers rules and neighbourhoods.

- **Where:** `config/Parser.py:6-30` (21 `import *`; `BacteriaDecay` imported twice), `:34-45`, `:73`, `:132`, `:150`, `:181`
- **What:**
  - Any global name in `Parser.py` can be instantiated from a config (`"name": "Path"` would work).
  - Adding a rule means editing the Parser.
  - Typos only fail late with `KeyError`.
  - `ruff` reports 358 `F403`/`F405` findings from this pattern.
  - The `gut-experiments` branch already built a cleaner explicit `RULE_REGISTRY`.
- **Fix:**
  - Add `rules/__init__.py` with explicit exports and a registry (e.g. a `@register_rule` decorator, or a dict built from `Rule.__subclasses__()`).
  - Use the same idea for neighbourhoods, trackers, callbacks and the allowed `random_func` (`np.random.choice`, `init_block`, `random_seeds`).
  - Unknown names raise `ValueError("Unknown rule 'X'. Known: [...]")`.
  - New gut rules then need **one file, no Parser edit**.

<a id="arch-2"></a>
### ARCH-2 - Hard-coded state keys and inconsistent "wall" axis (High)

> **Status:** Walls and flow axis fixed in [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95), after D2 was decided in [#86](https://github.com/MaruStalmach/Cellular-Automata/issues/86): `sim.walls` and `sim.flow_axis` live on `Geometry`, every wall or flow rule and `random_seeds` read them, and each accepts its own `walls` / `flow_axis` to override them. Without them each rule keeps its old default, so existing configs give identical results. [#84](https://github.com/MaruStalmach/Cellular-Automata/pull/84) had already made `BiofilmDetachment` configurable. **Still open:** the hard-coded keys (`"biofilm"`, `"floating_bacteria"` in `BiofilmDetachment` and `SpeciesInteraction`), and the gut seeding in [#42](https://github.com/MaruStalmach/Cellular-Automata/pull/42), which should read `sim.walls`.

- **What:** rules assume key names and geometry instead of taking them as parameters, and different rules disagree on which axis is the wall.

| Rule | Hard-coded | Wall / flow axis |
|---|---|---|
| `BiofilmDetachment` (gut) | `"biofilm"`, `"floating_bacteria"` (`:23`, `:41-42`, `:94-95`) | Configurable wall faces since [#84](https://github.com/MaruStalmach/Cellular-Automata/pull/84); default is **y-** |
| `BioreactorBiofilmDetachment` | writes `"biofilm"` (`:40`) | **z** = last axis (`:24-26`) |
| `GutDrift` | - | flow along **z** (last axis, `:29`) |
| `AntibioticEffect` | - | wall at **z = 0** (`:32`) |
| `SpeciesInteraction` | clears `"biofilm"`, `"floating_bacteria"` on death (`:113`) | - |
| `GameOfLife3D` | ~~ignores `target_key`, uses `"alive"`~~ fixed in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48) | - |
| `util.random_seeds` | 3D only, seeds at z = 0 | **z** |
| `gut-experiments` `seed_biofilm` | - | **z** |

The wall and flow columns describe the code before [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95); every one of them now reads `sim.walls` / `sim.flow_axis` (or its own argument), with the old value as the default.

- **Fix:** add `wall_axis` and `wall_side` (and optionally `flow_axis`) to `Geometry`, set in the config. Every rule that needs a wall reads them from there. All key names become constructor parameters with today's names as defaults, so existing configs keep working.

<a id="arch-3"></a>
### ~~ARCH-3 - Simulation core is coupled to rendering (High)~~

> **Status:** Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36), [#46](https://github.com/MaruStalmach/Cellular-Automata/pull/46) and [#50](https://github.com/MaruStalmach/Cellular-Automata/pull/50).
> - [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36): `quit()` is gone from the renderer, a failed window creation raises, and the examples import the renderer lazily.
> - [#46](https://github.com/MaruStalmach/Cellular-Automata/pull/46): `parse_json` is split into `build_simulation` and `build_renderer`, which imports the renderer lazily and explains how to install it. glfw, PyOpenGL and PyGLM are in an optional `render` extra. CI runs the tests without OpenGL or libGL and checks renderer imports in a separate job. The README documents the OpenGL 4.3 requirement.
> - [#50](https://github.com/MaruStalmach/Cellular-Automata/pull/50): shader compile and link errors (and unreadable shader files) raise `ShaderError` naming the stage, file and log, instead of being printed; the renderer terminates GLFW before re-raising.

- **Where:** `config/Parser.py:29` imports `CARenderer` (`glfw`, `OpenGL`) at module level; `Renderer.py:113-115`, `:736-737`; `Shader.py:86-107`
- **What:**
  - Headless runs on clusters or CI still need OpenGL and GLFW installed and importable.
  - If window creation fails, it carries on with `window=None`.
  - Shader compile and link errors are only printed (and the fragment-shader error is mislabelled "Vertex Shader Error").
  - It needs OpenGL ≥ 4.3 (SSBO), which is undocumented.
- **Fix:**
  - Split `parse_json` into `build_simulation(config)` (core only) and `build_renderer(config, sim)` (imports rendering lazily).
  - Move `glfw`/`pyopengl`/`pyglm` to an optional `render` extra.
  - Raise on window or shader failures.
  - Document the OpenGL requirement.

<a id="arch-4"></a>
### ARCH-4 - Two config formats; no schema; 25 near-duplicate configs (High)

- **What:**
  - **Format A** (Parser, used by examples and bioreactor): `{"sim": {...}, "state_keys": [...], "rules": [{"name": "BiofilmDetachment", "args": {...}}], "tracker", "renderer"}`.
  - **Format B** (`gut-experiments/experiments/mc_config.json`): snake_case rule names, `"params"`, per-rule `"time_step"`, `"additional_keys"`, `"abundances"`, `"mc_search"`. It is built by a separate `build_rules` that injects `geometry/time_step/species_keys/interactions` by reflection.
  - ~~The README's "Example configuration" documents **format B**, so it doesn't work with `CA_sim.py`.~~ Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).
  - The Parser also accepts aliases (`neighbourhood`/`neighborhood`, `name`/`type`, `save_as`/`filename`).
  - ~~`research/bioreactor/configs/` has 23 configs of about 290 lines that differ by 24-280 lines each (`full2`…`full18`, `bo`, `screen*`, `*antib*`). Changes have to be copied by hand.~~ D5 decided in [#90](https://github.com/MaruStalmach/Cellular-Automata/issues/90): since [#98](https://github.com/MaruStalmach/Cellular-Automata/pull/98), 14 old `fullN` configs are archived and 6 configs extend `research/bioreactor/configs/base.json` (55-111 lines each).
- **Fix:**
  - Define one schema (a `dataclass` or `pydantic` model) for format A, validate on load, and drop the aliases.
  - Port format B's useful ideas into it: a per-rule `time_step`, an optional `initial_conditions` / `abundances` block, an optional `experiment` block for MC/BO settings.
  - ~~Support `"extends": "base.json"` + overrides so `fullN` configs become small diffs.~~ Done in [#98](https://github.com/MaruStalmach/Cellular-Automata/pull/98) (`load_config`).
  - ~~Fix the README example.~~ Done in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).

<a id="arch-5"></a>
### ARCH-5 - `State` API is fragile (Medium)

> **Status:** Mostly fixed in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48) and [#51](https://github.com/MaruStalmach/Cellular-Automata/pull/51).
> - [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48): `key_layers` accepts any iterable and must match the keys, and `copy()` is tested (its TODO is gone).
> - [#51](https://github.com/MaruStalmach/Cellular-Automata/pull/51): every `random_func` is called as `func(size=shape, **random_args)` and cast to the key's dtype (no `TypeError` guessing; integer overflow raises); rules get a `StepContext` as `apply_state(state, ctx)` instead of the `state.sim` back-reference; `_pad_data` is deleted. The `== None` was already gone.
> - [#64](https://github.com/MaruStalmach/Cellular-Automata/pull/64): the `data` setter scrambled layered keys (it moved the first grid axis to the end); fixed, with a round-trip test. Nothing in the repo used it.
> - Still open: the `data` property copies on every access (performance), and the `ndim` branching for single- vs multi-layer keys.

- **Where:** `State.py`
- **What:**
  - `:47-48`: `key_layers.copy()` fails for tuples.
  - `:80-92`: a nested `try/except TypeError` guesses the call signature of `random_func` and can hide real `TypeError`s.
  - `:80`: `== None`.
  - `:110-125`: the `data` property copies and restacks every key on each access (used by the dead cell-wise path and the examples).
  - `:153-154`: `copy()` is marked `TODO: FIX THIS`.
  - `:167-193`: `_pad_data` is used only by a test and has unreachable comment lines after `return`.
  - `:218`: `_get_sim_reference` *sets* a back-reference `state.sim`, which `AntibioticEffect` uses to read `step_no`. That creates a circular State↔Sim dependency.
  - Single-layer keys are squeezed to the grid shape while multi-layer keys keep a trailing axis, so every rule has to branch on `ndim` (see `_cell_mask`, `CreateBiofilm:31`, `GutDrift:70`, `Inoculation:18`).
- **Fix:**
  - Accept any iterable for `key_layers`.
  - Make the initialiser explicit: a registry of init functions with known signatures.
  - Pass simulation context (step number, time, rng) to `apply_state(state, ctx)` instead of the back-reference.
  - Fix or test `copy()`.
  - Longer term, consider always keeping the layer axis (shape `(*grid, layers)`) to remove the `ndim` branching.

<a id="arch-6"></a>
### ARCH-6 - Rule interface is inconsistent (Medium)

> **Status:** Partly fixed in [#49](https://github.com/MaruStalmach/Cellular-Automata/pull/49):
> - Every rule declares `required_keys`; a test runs all 13 built-in rules on a key-recording state and checks declared == used.
> - `CellularAutomaton` raises `ValueError` naming each rule and missing key (the always-printed "soft error" is gone).
> - `ValueError`/`TypeError` instead of `assert` in the library, with a test that keeps asserts out.
> - 3D-only rules reject other grids when built.
> - `Inoculation` takes a `layer` and works on any number of axes.
>
> Still open: consistent parameter names (breaks configs, so with [ARCH-4](#arch-4)/D5), docstrings with units, the magic `27` in `Utilization`, and an `Inoculation` interval or dosing window (`time_step` can't space it out: every rule runs at least once per step).

- **What:**
  - Parameter names vary for the same concept: `bacteria_keys` / `species_keys` / `target_keys` / `b_keys`, and `target_key` / `biofilm_key` / `sub_key`.
  - Physical parameters have opaque names and defaults: `Yca=6.94e-6`, `time_scale=4320000`, `scaling`, `substitute_constant=0.37`, plus magic `27` in `Utilization.py:139`.
  - Validation uses `assert`, which is stripped with `python -O`.
  - `required_keys` is not declared by `AntibioticEffect`, `BacteriaDecay`, `Inoculation` or `Diffusion`. The auto-created state in `Sim.py:64` is therefore incomplete, and the key check in `Sim.py:56-62` always prints a mismatch anyway (list vs tuple, noted in a TODO).
  - `Inoculation` is 3D only, writes only layer 0, and fires every step.
- **Fix:**
  - Standardise names (`species_keys`, `substrate_key`, `biofilm_key`, `floating_key`).
  - Docstrings with units and a reference for every physical parameter.
  - `ValueError` instead of `assert`.
  - Every rule declares `required_keys`, and `Sim` validates them against the state with a clear error.
  - Give `Inoculation` an interval and a layer.

---

## 5. Tests

<a id="test-1"></a>
### ~~TEST-1 - 4 failing tests are out of sync with the code (High ✅)~~

> **Status:** Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36). The two `SpeciesInteraction` tests were a non-strict `xfail` until D1. D1 was decided in [#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88) (keep the code); they were rewritten to check the per-neighbour kill rate, spawning into empty cells only, and a full grid staying full.

All four fail identically on `main` and `bioreactor`; this branch didn't cause them.

| Test | Cause | Action |
|---|---|---|
| `test_sim.py::test_gol_correctness` | `GameOfLife3D(g, 2, 3, 3, 3)` predates `time_step`, so args shift (`time_step=2, eb=3`) | Fix the test: `GameOfLife3D(g, time_step=1, eb=2, eh=3, fb=3, fh=3)` |
| `test_sim.py::test_bacteria_growth_consumes_only_one_substrate_particle_per_cell` | Growth no longer consumes substrate; that moved to `Utilization` (branch `split_growth_utilization`) | Rewrite as a `Utilization` test |
| `test_species_interaction_rule.py::test_destructive_interaction` | Test expects coeff −1 to *guarantee* a kill; code uses `|coeff| × n_neighbours / 8` (one neighbour gives 12.5%) | **D1: keep the code**; test rewritten ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)) |
| `test_species_interaction_rule.py::test_symbiotic_interaction` | Test expects B to *overwrite* A's cell; code only spawns into empty cells | **D1: keep the code**; test rewritten ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)) |

<a id="test-2"></a>
### TEST-2 - Large coverage gaps (High)

> **Status:** Partly fixed. [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36): every config builds, every example imports and builds, parser renderer and neighbourhood handling, the README config. [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37): the scheduler, `BioreactorBiofilmDetachment`, the tracker key/path handling, and regression tests for BUG-1, BUG-2 and BUG-6. [#39](https://github.com/MaruStalmach/Cellular-Automata/pull/39)/[#40](https://github.com/MaruStalmach/Cellular-Automata/pull/40): seeded runs are reproducible and every rule draws from its own generator. [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48): `AntibioticEffect`, the Diffusion refill, `GameOfLife3D` keys, parser and `State` regressions. [#49](https://github.com/MaruStalmach/Cellular-Automata/pull/49): every rule's declared keys equal the keys it uses, and argument validation. [#50](https://github.com/MaruStalmach/Cellular-Automata/pull/50): shader errors with fake OpenGL. [#51](https://github.com/MaruStalmach/Cellular-Automata/pull/51): the initialiser contract and step context. [#53](https://github.com/MaruStalmach/Cellular-Automata/pull/53): behaviour and invariant tests for `BacteriaGrowth`, `Utilization`, `Diffusion`, `GutDrift`, `BiofilmDetachment` and `BacteriaDecay` (particles accounted for, no double occupancy, nothing created from nothing, forced outcomes at probabilities 0 and 1), checked by breaking the code by hand. D1 is decided and `SpeciesInteraction` has behaviour tests ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)). Still open: `CreateBiofilm` beyond its current test, and `Inoculation`. The gaps found on 2026-11-25 are listed in [TEST-4](#test-4).

There are 28 test functions. **No tests** exist for:
- rules: `Diffusion`, `Utilization`, `BacteriaDecay`, `AntibioticEffect`, `GutDrift`, `BiofilmDetachment`, `BioreactorBiofilmDetachment`, `Inoculation`
- the Parser and config loading
- `StateTracker` save/load round trip with layers
- the scheduler (`Sim.step` with mixed `dt`)

`tests/__init__.py` is unnecessary with the pytest `pythonpath` setting.

**Fix, in priority order:**
1. A test that loads every config.
2. Example smoke tests (build, don't run).
3. Per-rule invariant tests on tiny grids with a seeded RNG, for example:
   - diffusion conserves particles
   - drift moves floating cells by `drift_speed`
   - detachment never creates biofilm
   - no cell is occupied by two species
4. Regression tests for BUG-1, BUG-2 and BUG-6.

<a id="test-3"></a>
### ~~TEST-3 - Tests rely on monkeypatching the global RNG (Medium)~~

> **Status:** Fixed in [#40](https://github.com/MaruStalmach/Cellular-Automata/pull/40). Tests inject a generator. The two D1 xfails were seeded and `strict=True` until D1 was decided ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)).

- **Where:** `test_sim.py:170-182`; `test_species_interaction_rule.py` uses `np.random.seed(42)`
- **What:** patching `np.random.random` with call counting (`if self.calls == 3`) breaks whenever a rule's internal order of random calls changes.
- **Fix:** once rules take an injected `rng` ([REPRO-1](#repro-1)), tests can pass a seeded or stub generator.

---

## 6. Duplication & dead code (Medium)

| Item | Where | Action | Status |
|---|---|---|---|
| `_shift_spatial`, a copy of `Rule._shift_for_offset` | `Utilization.py:29-57` | Delete (unused) | Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37) |
| `_neighbour_candidates` copied in 2 rules (unused in `Utilization`) | `BacteriaGrowth.py:29-46`, `Utilization.py:59-76` | Move to `Geometry.neighbours_of(coords)` or vectorise ([PERF-1](#perf-1)) | Fixed in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54) as `Geometry.neighbours_of`. Since [#61](https://github.com/MaruStalmach/Cellular-Automata/pull/61) no library code calls it (only tests do); see [HYG-6](#hyg-6) |
| `_get_neighbour_counts`, a copy of `neighborhood_count` | `SpeciesInteraction.py:43-50` | Use the base method | Fixed in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54) |
| Pointless `apply` override | `Utilization.py:118-119` | Delete | Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37) |
| `_restore_deterministic`, commented-out wall block, alternative collision code | `Diffusion.py:119-121`, `:162-177`, `:200-212` | Delete | Fixed in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48) |
| Unused `self.buff` | `BacteriaDecay.py:14,21-23`, `AntibioticEffect.py:20` | Delete | `AntibioticEffect` fixed in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48); `BacteriaDecay` in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54) |
| `_apply_cellwise`, `Rule.apply` | `Sim.py:71-98`, `Rule.py:63-64` | See [BUG-4](#bug-4) | Fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37) |
| Unused `shifted` parameter | `Geometry.py:42,46` | Remove | Fixed in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54) |
| `_parse_keys` / `_frame_for_keys` duplicated | `examples/Replay_sim.py`, `examples/generate_gif.py` | Move into `tracking/playback.py` | Fixed in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54) |
| `sys.path` hack (no longer needed with an installed package) | `examples/CA_drift_sim.py:1-7`, `gut-experiments: data_preparation.py:11-17` | Delete | `CA_drift_sim.py` fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36); gut file open |
| `BASE_INTERACTIONS` hard-coded in the script, duplicating config content | `research/bioreactor/scripts/screening.py:32-45` | Read from the base config | Fixed in [#60](https://github.com/MaruStalmach/Cellular-Automata/pull/60) (it was identical to `configs/screen.json`) |
| `Renderer` `__main__` demo + commented arrays | `Renderer.py:741-752` | Move to `examples/` or delete | Deleted in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54) |
| Claimed-particle check, redundant: eating a particle twice sets the same slot to 0 twice (found by [#53](https://github.com/MaruStalmach/Cellular-Automata/pull/53)) | `Utilization.py` (`claimed_substrate_targets`) | Delete, or keep only if consumption gets a per-bacterium effect | Fixed in [#58](https://github.com/MaruStalmach/Cellular-Automata/pull/58) (same statistics; seeded runs differ draw-for-draw) |

---

## 7. Performance (Medium)

<a id="perf-1"></a>
### ~~PERF-1 - Python loops over cells in hot rules~~

> **Status:** Fixed in [#61](https://github.com/MaruStalmach/Cellular-Automata/pull/61): neighbour choice and conflict resolution are array operations (`Rule._neighbour_coords`, `_pick_uniform`, `_first_claims`) with the same probabilities, checked against the old code over 300 seeds per case and by fairness tests. 40³ grid: growth 1411 → 32 ms, utilization 889 → 21 ms per call. Seeded runs differ draw-for-draw.

- **Where:**
  - `BacteriaGrowth.py:74-98`: per dividing cell, it builds a Python list of neighbours and sorts the proposals.
  - `Utilization.py:158-178`: same pattern per consuming cell.
- **What:** these scale with the number of active cells in pure Python and will dominate run time on 250×250×100 grids (the size in `mc_config.json`).
- **Fix:** vectorise conflict resolution:
  1. Draw a random target offset per active cell.
  2. Compute target linear indices.
  3. Resolve ties with `np.unique(..., return_index=True)` after a random permutation.

  Measure with `tools/profiling` before and after.

### PERF-2 - Smaller items

- ~~`Diffusion.py:96` re-allocates `self.rolls` every call (defeating the preallocated buffer), and `rolls` / `layers` are `float64` where `uint8` would do. That is 6 × grid × 8 bytes, twice.~~ Fixed in [#57](https://github.com/MaruStalmach/Cellular-Automata/pull/57): in-place rotation and `uint8` buffers, bit-identical output; on a 60³ grid 110 → 77 ms per call and 22.5 → 2.8 MB.
- ~~`Renderer.set_ca_state` calls `glBufferData` with a fresh `flatten()` copy every frame; use `glBufferSubData` on a persistent buffer.~~ Fixed in [#62](https://github.com/MaruStalmach/Cellular-Automata/pull/62). Correction: uploads happen on key presses (step, cross-section), not every frame. The same PR fixes four cross-section bugs: stepping uploaded the whole grid, X left `grid_size` stale, and the instance count and layer limit used the last axis instead of the cut one.
- `StateTracker` keeps every frame in RAM (see [BUG-10](#bug-10)); `record_every` ([#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54)) reduces this. The bioreactor scoring runs don't use it yet: about 1.2 GB per run, see [RES-6](#res-6).

---

## 8. Research scripts & `gut-experiments`

<a id="res-1"></a>
### RES-1 - What `gut-experiments` contains (and what to do with it) (High)

As of `e3d7313` the branch has 4 commits not on the restructure branch.

**`ddae2e8` and earlier:**
- `experiments/data_preparation.py`, a parallel Monte Carlo search for interaction coefficients against before/after abundances
- `experiments/mc_config.json`
- `experiments/output.json` (a result)
- a one-line `Geometry` change: `generate_offsets(ndim=self.ndim)`, already compatible

The commit message "first iteration of tests" is misleading: that commit adds no tests.

**`e3d7313` "chore: preserve Python branch changes"** (17 files, +1114 / −101). This commit **copied** files from `main` instead of merging `main`, so a plain `git merge` now gives **12 conflicts**, mostly add/add and file-location conflicts caused by the `libs/` → `src/` and `mocks/` → `examples/` moves. Comparing each file against the restructure branch (with `libs.` mapped to `cellular_automata.`):

| File on `gut-experiments` | Compared with the restructure branch | Action |
|---|---|---|
| `libs/rules/CreateBiofilm.py`, `libs/rules/Inoculation.py`, `libs/rules/BiofilmDetachment.py`, `libs/tracking/StateTracker.py`, `tests/test_create_biofilm.py`, `tests/test_state_tracker.py`, `libs/rendering/Renderer.py` | **Identical** | Nothing to bring over |
| `libs/Sim.py` | **Older:** `step()` still calls `quit()` at `max_steps`, so any script calling `step()` in a loop kills the process; no `state.sim` back-reference | Keep the restructure version |
| `libs/config/Parser.py` | **Older:** no `AntibioticEffect` / `BioreactorBiofilmDetachment` imports, old package-relative config path, **and no `SpontaneousSpawn` import** | Keep the restructure version, then register `SpontaneousSpawn` ([RES-3](#res-3)) |
| `mocks/Replay_sim.py`, `mocks/generate_gif.py` | **Older:** no `--stride`, old paths | Keep the restructure version |
| `libs/State.py` | **Older:** no `sim` back-reference | Keep the restructure version |
| `libs/rules/SpontaneousSpawn.py` | **New** | Port → [RES-3](#res-3) |
| `experiments/scripts/{check_occupancy,compare_to_reference,print_ratios}.py` | **New** | Port → [RES-4](#res-4) |
| `mocks/CA_neighbourhoods.py` | **New** (Moore vs von Neumann demo) | Port to `examples/`, fix → [BROKEN-1](#broken-1) |

**Merge strategy:** don't merge the branch as-is. Port the *new* files into the new layout (`git checkout origin/gut-experiments -- <file>` + `git mv` + an import rewrite), take the restructure version for every shared file, and then retire the branch. A full `git merge` would mean resolving 12 conflicts that are all "ours", with a real risk of reintroducing the `quit()` in `Sim.step()`.

**What to adopt:**
- the explicit `RULE_REGISTRY` → [ARCH-1](#arch-1)
- runtime injection of shared parameters (`species_keys`, `interactions`) → a cleaner way to share parameters across rules in [ARCH-4](#arch-4)
- `build_species_grid` (initialising from abundances) → a reusable initialiser in the library
- checkpointing → reuse in BO and screening

**What to fix:**
- RNG under `fork` ([REPRO-1](#repro-1))
- wall axis: `seed_biofilm` uses z while `BiofilmDetachment` uses y ([ARCH-2](#arch-2)). Since [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95) the gut seeding should read `sim.walls`
- `build_species_grid` assigns the rounding remainder to the largest species (fine, but document it)
- `output.json` is archived on the `results` branch (`gut/mc-search/`), so it isn't ported. The checkpoint (`best_coeffs_checkpoint.json`, written to the CWD today) should be written to `research/gut/results/`, which is git-ignored

**Plan:** move it to `research/gut/scripts/mc_search.py` and `research/gut/configs/`, rewrite it on top of the unified config + registry, and delete the parallel `build_rules`.

### RES-2 - Bioreactor scripts (Medium)

- ~~`screening.py:62-63`: `calc_rmse` assumes **1 step = 30 min** (`time * 2`), silently tied to `time_step: 1800` in the configs. It raises `IndexError` if a run is shorter than the data. Derive this from the config's `dt` and check the length.~~ Fixed in [#59](https://github.com/MaruStalmach/Cellular-Automata/pull/59): the step length comes from `ca_sim.max_dt` and frames from `tracker.steps`, with clear errors; same RMSE as before on the bioreactor data.
- ~~`screening.py:70-71`: renames `Other_bacteria` to `"Rest"` inline. Put the mapping in one place, next to the data.~~ `DATA_COLUMNS` in `screening.py` since [#59](https://github.com/MaruStalmach/Cellular-Automata/pull/59); a per-dataset mapping file is still part of step 22.
- `bayesian_optimization.py`: the hand-rolled GP/EI has a fixed length scale of 0.35, no hyperparameter fitting, and assumes RMSE is noiseless ([REPRO-1](#repro-1)). That's acceptable for exploration, but document it or use `scikit-optimize` / `optuna`. **2026-11-25:** it is worse than that. The scores aren't standardised, so the GP favours points far from the data. See [RES-5](#res-5).
- ~~`bayesian_optimization.py:16` and `screening.py:10`: both define `STUDY_DIR`. Put shared helpers in `research/bioreactor/scripts/common.py`.~~ Fixed in [#60](https://github.com/MaruStalmach/Cellular-Automata/pull/60) as `bioreactor_common.py` (`common` could shadow another module on `sys.path`).
- ~~Constants (`SAMPLE_RUNS`, `BIO_NUMBER`, `SELECTED_PAIRS`, bounds) are hard-coded. Move them to CLI arguments or an experiment config.~~ Command-line options in [#63](https://github.com/MaruStalmach/Cellular-Automata/pull/63), defaulting to the old values; `SELECTED_PAIRS` stays in the script (an experiment config would fit it, with [ARCH-4](#arch-4)).
- ~~`analyze_screening.py` read `screening_result.csv`, but `screening.py` writes `screening_results.csv`, so the two scripts didn't connect. `screening.py` also crashed if `results/` didn't exist.~~ Fixed in #33: `analyze_screening.py` takes `--input`/`--output` and defaults to what `screening.py` writes, and both scripts create `results/`.

<a id="res-3"></a>
### RES-3 - New `SpontaneousSpawn` rule (gut) (Medium)

- **Where:** `gut-experiments: libs/rules/SpontaneousSpawn.py`
- **What it does:** lets species with zero or locally absent abundance appear in empty cells (an independent Bernoulli draw per species per step, in shuffled species order). The design is sound and the docstring is good.
- **Problems:**
  - It is **not registered in the Parser** (no import), so configs can't use it. This is exactly the friction [ARCH-1](#arch-1) removes.
  - It uses the global RNG ([REPRO-1](#repro-1)).
  - It assumes single-layer species (`spawn_mask.reshape(state[sp].shape)` fails for layered keys).
  - It has no tests.
  - Like the symbiotic spawn in `SpeciesInteraction`, it can only place into empty cells. `check_occupancy.py` exists because the grid saturates and both spawn mechanisms then "freeze". That is a modelling issue: there is no turnover once the grid is full. **D1** and **D7** were decided in [#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88): spawning into empty cells only is intended, and a full grid is meant to stay full.
- **Fix:** port to `src/cellular_automata/rules/`, register it, add `rng`, tests (empty-only placement, no double occupancy, probability 0 never spawns, seeded determinism), and an example config.

<a id="res-4"></a>
### RES-4 - Gut analysis scripts depend on things that aren't in the repo (High)

- **Where:** `gut-experiments: experiments/scripts/check_occupancy.py`, `compare_to_reference.py`, `print_ratios.py`
- **What:**
  - **Missing producer:** `check_occupancy.py` and `compare_to_reference.py` read a `ratios.csv` with `step`, per-family columns, `occupied_cells` and `total_cells`, "from the patched `experiment.py`". **No `experiment.py` exists on any branch**, so the pipeline that produced the gut results isn't committed.
  - **Format mismatch:** `print_ratios.py` expects one `step_XXXX.npz` per step. `StateTracker` writes one `.npz` with stacked history plus a `__state_tracker_metadata__` entry, so running `print_ratios.py` on tracker output would average over all steps and treat the metadata as a species.
  - **External data:** `compare_to_reference.py` defaults to `./dynamo_data/male_taxonomy_for_plot.csv` (the "dynamo repo" male donor dataset), which isn't in the repo. The old `cleanup/repository-structure` branch had LFS rules for `experiments/dynamo_data/**`.
  - **Three species naming schemes for the gut:**
    - `mc_config.json` uses codes (`BBBBB`, `BFCLL`, …)
    - `compare_to_reference.py` uses 8 family names (`Bacteroidaceae`, `Oscillospiraceae_88309`, `Peptoniphilaceae`, …)
    - the bioreactor uses 12 different families with `Other_bacteria`/`Rest`
  - **Three separate error metrics:** `screening.calc_rmse` (RMSE over aligned times), `data_preparation.evaluate_guess` (sum of squared errors of the *final* proportions), and `compare_to_reference` (per-family MSE, `--steps-per-day` collapsed).
  - **Unknown time mapping:** the step-to-real-time mapping is "not yet confirmed" (`--steps-per-day`). This is the same hidden coupling as `time * 2` in [RES-2](#res-2---bioreactor-scripts-medium).
  - `print_ratios.py` uses `np.load(..., allow_pickle=True)` (unnecessary; it runs arbitrary code from untrusted files) and wraps every error in a generic `RuntimeError`.
  - Outputs (`*_occupancy.png`, `*_mse_by_family.png`) are written next to the input CSV.
- **Fix:**
  - Commit `experiment.py` (or have it produce its output through `StateTracker`).
  - Add one `analysis` module that turns tracker output into an abundance table (`step, time, <species…>, occupied_cells, total_cells`) and one metric module (RMSE/MSE per species and over time), used by both studies.
  - Keep a species-name mapping file per dataset in `research/<study>/data/`.
  - Document where `dynamo_data` comes from and its licence (**D6**: keep the data and cite sources; collected in [#101](https://github.com/MaruStalmach/Cellular-Automata/issues/101)). Fetch it with a script rather than committing it.
  - Drop `allow_pickle`.
  - Write outputs to `research/gut/results/` (git-ignored), and archive the ones worth keeping on the `results` branch ([HYG-5](#hyg-5)).

---

## 9. Project hygiene

<a id="hyg-1"></a>
### ~~HYG-1 - No LICENSE (High)~~

> **Status:** The code is MIT-licensed in [#96](https://github.com/MaruStalmach/Cellular-Automata/pull/96): D6 was answered A (MIT) in [#91](https://github.com/MaruStalmach/Cellular-Automata/issues/91). The data in `research/` comes from external sources, so the licence doesn't cover it; the decision is to keep it and cite its sources, which are being collected in [#101](https://github.com/MaruStalmach/Cellular-Automata/issues/101).

Without a licence nobody else may legally use, modify or redistribute the code. Add `LICENSE` (MIT or BSD-3 are common for research code; check AGH/co-author requirements) and `license` in `pyproject.toml`. Also check that the OTU/ASV data in `research/bioreactor/data/` may be redistributed, and cite its source in the study README.

### ~~HYG-2 - No CI, no lint configuration (High)~~

> **Status:** Fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36) and [#65](https://github.com/MaruStalmach/Cellular-Automata/pull/65). [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36): GitHub Actions runs `pytest` and `ruff check` (`E,F,I,B`), both blocking, and all ruff findings are fixed. [#65](https://github.com/MaruStalmach/Cellular-Automata/pull/65): the repo is `ruff format`ted (43 files, same syntax trees), CI runs `ruff format --check`, and `.git-blame-ignore-revs` hides the formatting commit. `mypy` runs in CI since [#64](https://github.com/MaruStalmach/Cellular-Automata/pull/64).

There is no `.github/workflows`. `ruff` is a dev dependency but has no config, and it reports **374** findings. Most are `import *` (F403/F405), plus a bare `except`, `== None`, `== True`, unused imports and a redefinition.

**Fix:** add `[tool.ruff]` (start with `E,F,I,B`), fix the findings, and add a GitHub Actions job running `uv sync`, `ruff check`, `ruff format --check` and `pytest` on push and PR.

### HYG-3 - Naming & layout (Medium)

- Module files are CamelCase (`Sim.py`, `State.py`, `GutDrift.py`) and the examples use `CA_sim.py`. PEP 8 wants `snake_case` modules.
- Subpackages have no `__init__.py`, and the package root exports nothing. The intended public API is unclear, and this is the root cause of [BROKEN-1](#broken-1).
- `Sim.py` contains `CellularAutomaton`; module and class names don't match.

**Fix:** rename modules (`sim.py`, `state.py`, `rules/gut_drift.py`, …), add `__init__.py` files that re-export the public classes (`from cellular_automata import CellularAutomaton, Geometry, State`), and add a CLI entry point `ca-sim = cellular_automata.cli:main` to replace `examples/CA_sim.py`.

This is a breaking import change, so do it once, together with ARCH-1.

**Found 2026-11-23:** the root re-exports can't be added before the rename. A module named like its class (`Geometry.py`, `State.py`, `Rule.py`, `Neighbourhood.py`) becomes the package attribute of that name as soon as it is imported, so `from cellular_automata import Geometry` would return the module instead of the class. Add the exports in the same PR as the snake_case rename.

<a id="hyg-5"></a>
### ~~HYG-5 - Experiment results committed next to the code (High)~~

> **Status:** Fixed in #33. Results now live only on the orphan [`results`](https://github.com/MaruStalmach/Cellular-Automata/tree/results) branch, and `research/*/results/` is git-ignored.

- **What:**
  - `research/bioreactor/results/` (screening and BO CSVs) was committed with the code. It had no record of which code or config produced each file, and every file predates [BUG-1](#bug-1) and [BUG-6](#bug-6).
  - Tracked simulations (`.npz`, about 70 MB) were committed on `main` and `bioreactor`. #33 had already removed them from the tree and ignores `*.npz`.
  - The gut MC search output (`experiments/output.json`) was only on `gut-experiments`.
- **Fix (done):**
  - An orphan `results` branch shares no history with `main` and holds only outputs: 8 bioreactor CSVs, 17 bioreactor `.npz` runs, the gut `output.json` and `mc_search_run.npz`.
  - Its README records the producing commit, date, author and config for each file, and flags that all of them predate the #37 fixes and were unseeded ([REPRO-1](#repro-1)).
  - The copies are byte-identical to the committed files. History isn't rewritten, so the originals stay reachable on the old branches.
- **Found while archiving:**
  - **`mc_search_run.npz` (gut) is corrupted in git**, and only one version was ever committed. 7 of its 9 arrays fail to decompress; only `biofilm` and `floating_bacteria` can be read. If the original is still on someone's disk, replace it on the `results` branch.
  - **`output.json` was not produced by `mc_config.json`.** The config was added later (`ddae2e8`). `output.json` came from settings hard-coded in `data_preparation.py` at `1250f5f`: a 100×100×50 grid, 50 steps, 1000 iterations.
  - Several bioreactor runs can't be matched to an exact config, because `save_as` was edited by hand between runs.
- **Rule from now on:** scripts write to `research/<study>/results/` (ignored). Results worth keeping go on the `results` branch, with a provenance row: commit, config, seed and date.

### HYG-4 - Logging, typing, docs (Low)

> **Status:** Partly fixed in [#55](https://github.com/MaruStalmach/Cellular-Automata/pull/55): no `print` in the library (a test keeps it that way); callbacks check their keys when built and let errors propagate; an incomplete framebuffer raises; the end-of-run and no-tracker messages use `logging`. [#64](https://github.com/MaruStalmach/Cellular-Automata/pull/64): `mypy` runs on the library in CI and its 26 errors are fixed (one was a real `State.data` bug). [#79](https://github.com/MaruStalmach/Cellular-Automata/pull/79) extends type-checking to tests, examples, research scripts and tools, and fixes a test that passed the fixture function instead of the geometry. Still open: stricter settings after the [HYG-3](#hyg-3---naming--layout-medium) rename.

- `print` is used throughout the library (including `"RENDERER ERROR"` and `"ERROR IN MULTICALLBACK"`, which swallow exceptions in `Callback.py:25-29`, `:52-55`, `:76-80`). Use `logging`, and let real errors propagate.
- Type hints are partial; some are wrong (`state: State = None`, `callable` instead of `Callable`). Add hints and consider `mypy` or `pyright` in CI later.
- README items (**fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36)**, including a test that keeps the example config valid):
  - the controls description: W/S/A/D actually translate the camera rather than zoom or rotate
  - `G` (save GIF) is undocumented
  - the example JSON uses the wrong format ([ARCH-4](#arch-4))
- `requires-python = ">=3.12"`: `np.unstack` (`State.py:122`) requires NumPy ≥ 2.1, which is fine with the current pins. Note it.

---

## 10. Review of 2026-11-25

A second full review of the code at [#65](https://github.com/MaruStalmach/Cellular-Automata/pull/65) (`chore/ruff-format`) and of the open PRs. At that commit: 440 tests pass, 2 xfail, and `ruff check`, `ruff format --check` and `mypy` are clean. Statuses in this section were checked against merged PRs through #84 on 2026-12-11. ✅ means the finding was reproduced on a tiny grid (4×4×4 or smaller) or with a small snippet; no full simulations were run. Items already open above (D1-D10, ARCH-2, ARCH-4, BUG-3) are not repeated.

<a id="bug-12"></a>
### ~~BUG-12 - `BiofilmDetachment` re-attaches the cells it just detached (High ✅)~~

> **Status:** Fixed in [#83](https://github.com/MaruStalmach/Cellular-Automata/pull/83): the attachment pass uses the pre-detachment biofilm and excludes cells detached in the same step. [#84](https://github.com/MaruStalmach/Cellular-Automata/pull/84) subsequently added configurable walls and related detachment behavior; other rules' wall-axis assumptions remain under [ARCH-2](#arch-2).

- **Where:** `rules/BiofilmDetachment.py:48-87`
- **What:** the attachment pass runs after detachment and reads the biofilm grid that detachment has already changed. A cell that has just detached, and has biofilm below it, is an attachment candidate straight away, so it re-attaches and its `floating_bacteria` flag is cleared. With the default `attachment_probability=1.0`, a cell stays detached only if the cell below it detached in the same call, so `detachment_rate` has almost no effect.
- **Reproduced:** 4×4×4 grid, biofilm and species A at y=0..1, `detachment_rate=1`, `scaling=1`, `species_keys=["A"]`. After one call, all 16 cells at y=1 were still biofilm and none were floating.
- **Who is affected:** at the review baseline, no config on `main` used the rule. The gut workflow on `gut-experiments` did (`data_preparation.build_rules` always passed `species_keys` and never set `attachment_probability`), so those gut results were affected. The fix is merged in #83, before the current gut port in open PR #42.
- **Why tests missed it:** the detachment tests run without `species_keys`, and the attachment test uses `detachment_rate=0`.
- **Fix:** compute `below_is_biofilm` and the candidates from the biofilm grid as it was before detachment, and leave out cells that detached in this call (or run attachment first). Add a test with `rate=1`, `species_keys` set and full columns that asserts the y≥1 cells end up floating. Whether a detached cell may re-attach in the same step is a modelling choice, so record it in the docstring.

<a id="bug-13"></a>
### ~~BUG-13 - `StateTracker` takes a frame index where it says step number (Medium ✅)~~

> **Status:** Fixed in [#72](https://github.com/MaruStalmach/Cellular-Automata/pull/72): tracker and playback lookups resolve recorded simulation step numbers, and unrecorded steps raise.

- **Where:** `tracking/StateTracker.py` (`frame(step_no)`, `to_state(step_no)`), `tracking/playback.py` (`TrackedStatePlayback(step_no=..., stride=...)`)
- **What:** since `record_every` ([#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54)), recorded frames are no longer one per step, but these functions still index the list of frames. With `steps=[0, 5, 10, 12]`, `to_state(step_no=2)` returns step 10. The replay `stride` also counts frames.
- **Fix:** either rename the parameter to `frame_idx` and document it, or look the step up with `self.steps.index(step_no)` and raise if it wasn't recorded. Test with `record_every > 1` (the current test records only steps 0 and 1, where the two are the same).

<a id="bug-14"></a>
### ~~BUG-14 - Multi-layer species or biofilm keys crash `GutDrift` and `Diffusion` (Medium ✅)~~

> **Status:** Fixed in [#71](https://github.com/MaruStalmach/Cellular-Automata/pull/71), with layered-key fixtures and tests for the reported `GutDrift` and `Diffusion` failures.

- **Where:** `rules/GutDrift.py:61`, `rules/Diffusion.py:86-88`
- **What:**
  - `GutDrift`: `state[sp].astype(bool) & ~floating_mask` combines a 4D array with a 3D one, which raises `ValueError: operands could not be broadcast`, although lines 69-76 are written to handle layered species.
  - `Diffusion`: `bio_mask[..., None]` on a layered biofilm key gives a 5D array, which also raises `ValueError`.
- **Fix:** use `self._cell_mask(...)` in both places. Add fixtures with layered species and biofilm keys (today only substrate is layered in the tests).

<a id="bug-15"></a>
### BUG-15 - Values wrap silently when written to integer keys (Medium ✅)

> **Status:** Partly fixed in [#73](https://github.com/MaruStalmach/Cellular-Automata/pull/73): initialisers, `state[key] = ...` and the `data` setter now check ranges before writing. In-place NumPy mutation (for example `state[key][idx] = ...`) still bypasses those checks, as documented in the README.

- **Where:** `State.py:96-100` (`_check_fits`), `State.py` `__setitem__`
- **What:**
  - `_check_fits` returns early for float results, so a float initialiser on a `uint8` key wraps (`-1.0 → 255`, `300.7 → 44`). The README and [ARCH-5](#arch-5) say overflow raises.
  - `state[key] = arr` casts with `target[...] = arr`, so an `int64` value of 256 written to a `uint8` key becomes 0.
- **Fix:** for floats, check for NaN and for the target range before casting. In `__setitem__`, use `np.copyto(..., casting="same_kind")` plus a range check, or document that writes wrap.

<a id="bug-16"></a>
### ~~BUG-16 - Inputs that are never validated (Medium ✅)~~

> **Status:** Fixed in [#73](https://github.com/MaruStalmach/Cellular-Automata/pull/73): the inputs listed below are now validated at construction or before use.

Each of these fails late, with a confusing error, or silently does the wrong thing:

| Where | Input | What happens | Fix |
|---|---|---|---|
| `Rule.__init__` | `time_step <= 0` or not finite | `0` → bare `ZeroDivisionError` in the scheduler; negative → silently one run per step | Raise `ValueError` unless finite and > 0 |
| `Sim.py` `check_required_keys` | State or rule built for a different grid size | A 2×2×2 state is accepted by a 4×4×4 sim | Compare `state.geometry.size` and each `rule.geometry.size` with the sim's |
| `Geometry.__init__` | `periodicity` letters, `len(axes) != len(size)` | `periodicity="true"` silently gives a closed box | Reject unknown letters and length mismatches |
| `Diffusion.__init__` | `p > 0.25` (or a bad `_calc_a_prim` result) | Negative probabilities; `rng.choice` raises on the first step | Check every entry is ≥ 0 and the sum is 1 |
| `Inoculation.__init__` | A box partly or fully outside the grid | `location=[-1,0,0]` writes nothing; a box past the edge is clipped | Raise unless the box fits the grid |
| `Callback.__init__` | A list of keys with no callback block in the config | Accepted, then `TypeError` on the first frame | Reject non-`str` keys or build a `MultiKeyCallback` |
| `screening.get_real_data` | `--bio-number` with no data | `IndexError: arrays used as indices must be of integer type` in `calc_rmse` | Raise `ValueError` when no rows match |

<a id="bug-17"></a>
### ~~BUG-17 - Tracker save/load edge cases (Low ✅)~~

> **Status:** Fixed in [#72](https://github.com/MaruStalmach/Cellular-Automata/pull/72), including zero-step saves, explicit load names and neighbourhood metadata.

- `Sim.step()` returns `-1` immediately when `max_steps=0` and never calls `save_tracker()`, so no file is written.
- `StateTracker.save()` adds a timestamp when no name is given, but `load()` with no name looks for `tracked_simulation.npz`, which gives `FileNotFoundError`. Drop the default in `load()`.
- `StateTracker.load()` rebuilds the geometry without its neighbourhood (always Moore). Save the neighbourhood name in the metadata.

<a id="bug-18"></a>
### ~~BUG-18 - GIFs are written with 0 ms frames (Low ✅)~~

> **Status:** Fixed in [#78](https://github.com/MaruStalmach/Cellular-Automata/pull/78), with a test that reads the written frame duration back.

- **Where:** `examples/generate_gif.py:88-96`
- **What:** the frame duration is computed in seconds (`1 / fps`), but the imageio pillow GIF writer expects milliseconds, so `duration=0.1` is stored as 0 ms and the GIF plays as fast as the viewer allows.
- **Fix:** multiply by 1000; add a test that reads back the frame duration.

<a id="res-5"></a>
### RES-5 - Bayesian optimisation behaves like random search (High ✅)

> **Status:** Partly fixed in [#69](https://github.com/MaruStalmach/Cellular-Automata/pull/69): scores are standardised for GP fitting, the length scale/noise are fitted, Sobol sampling continues on resume, configs are unique per seed, and resume settings are checked. The toy-function test confirms EI is higher near the best observed point. The candidate proposal still takes the best of 4000 uniform samples, which the PR notes may rarely land near the best region in 10 dimensions; this remaining optimizer limitation is not crossed out.

- **Where:** `research/bioreactor/scripts/bayesian_optimization.py:98-113` (GP/EI), `:252-253` (initial points), `:155-170` (configs), `:231-249` (resume)
- **What:**
  - **Unscaled surrogate:** the GP assumes the scores have mean 0 and variance 1, with a fixed length scale of 0.35 in 10 dimensions, but RMSE sits around 0.2. Far from the data the predicted RMSE is about 0, so expected improvement is highest at the points furthest from the data. With 15 observations scoring 0.20-0.25, EI next to the best point was 0.036 and at a far corner 0.507. `--bo-runs` therefore buys about the same as random sampling.
  - **Initial points:** every Sobol point comes from a new sampler (`seed=args.seed + len(results)`), so each is a single uniform random point and the even coverage that Sobol is used for is lost.
  - **Configs:** all seeds of one trial write to the same `bo_{run_no}.json`, so the `config_path` in the CSV holds only the last seed's config.
  - **Resume:** resuming never compares `--seeds`, `--config`, `--bio-number` or `--radius` with the existing CSV, so one GP can mix 1-seed and 3-seed means, or fits to different bioreactors.
- **Fix:** [#69](https://github.com/MaruStalmach/Cellular-Automata/pull/69) standardises scores, fits the length scale and noise, uses one Sobol sampler with resume support, gives each seed a distinct config, and validates saved run settings on resume. The PR's remaining candidate-sampling limitation is noted above.

<a id="res-6"></a>
### ~~RES-6 - Screening runs: reproducibility, memory and generated files (Medium)~~

> **Status:** Fixed in [#70](https://github.com/MaruStalmach/Cellular-Automata/pull/70): simulation seeds are saved and reused, tracking is limited to the required keys and steps, and generated configs are ignored.

- **No simulation seed** (`screening.py:214`): `run_screening_trial` calls `save_screening_config` without `seed=`, so each simulation draws a new seed. Re-running a saved `config_path` gives a different RMSE, and simulation noise is mixed into the ranking that `analyze_screening.py` makes. Fix: pass one fixed seed for all trials (as BO does) or derive one per trial from `rng`.
- **Memory** ✅ (`screening.py:116-121`, `configs/bo.json`): the tracker records all 14 keys at all 1249 steps (about 593 MB, then `np.stack` copies it, so about 1.2 GB peak) in order to use 12 keys at 25 steps. Fix: set the tracker `keys` to `BACTERIA_KEYS` and `record_every: 2` (every measurement time is a multiple of 2 steps), or count abundances during the run.
- **Generated configs in git** ✅: `research/bioreactor/configs/screening_runs/` holds two tracked generated files (`bo_9.json`, `full18_8.json`) and isn't git-ignored, so every script run dirties the tree. Fix: ignore the folder and `git rm --cached` the two files. If they are worth keeping, they belong on the `results` branch ([HYG-5](#hyg-5)).

<a id="hyg-6"></a>
### ~~HYG-6 - Unused code and dependencies (Low ✅)~~

> **Status:** Fixed in [#77](https://github.com/MaruStalmach/Cellular-Automata/pull/77): the dead `Geometry` helpers are deleted; `h5py` is dropped and `matplotlib` moves to the `research` extra. `scipy` stays a core dependency because `BiofilmDetachment` uses `scipy.ndimage` and `scipy.sparse` since [#84](https://github.com/MaruStalmach/Cellular-Automata/pull/84).

- `Geometry.neighbours_of` (`Geometry.py:37`) and `Geometry.generate_neighbourhood_matrix` (`:76`) are used only by tests since [#61](https://github.com/MaruStalmach/Cellular-Automata/pull/61). `generate_neighbourhood_matrix` is the only reason `Geometry` imports `scipy`. Delete them with their tests, or mark them as public API on purpose.
- `pyproject.toml`: nothing imports `h5py`, and only `tools/profiling/monitoring_sim.py` uses `matplotlib`. Drop `h5py` and move `matplotlib` to the `research` extra.

<a id="hyg-7"></a>
### ~~HYG-7 - `Renderer.py` does too much (Low)~~

> **Status:** Fixed in [#81](https://github.com/MaruStalmach/Cellular-Automata/pull/81): renderer data and setup are split into helpers, cross-section logic is independently testable, and keys work without an update callback. Validation used mocked GL/GLFW; it has not been tried with a real window.

- **Where:** `rendering/Renderer.py` (745 lines)
- **What:**
  - One class holds about 200 lines of cube vertex data, the transparency framebuffer setup, uniforms, key handling and the main loop.
  - `__init__` repeats the `grid_size`/`Ualpha` setup that `_show()` now does.
  - The C/J/L/X/G keys only work when an `update_callback` is set; every current caller sets one, so nothing breaks today.
- **Fix:**
  - Move the vertex data to a module constant.
  - Move the framebuffer setup into a helper.
  - Make the slice and grid-shape computation in `_show` a pure function so it can be tested without OpenGL.
  - Call `_show()` from `__init__`.
  - Handle the keys whether or not there is a callback.

<a id="test-4"></a>
### ~~TEST-4 - Test gaps found on 2026-11-25 (Medium)~~

> **Status:** Completed across [#71](https://github.com/MaruStalmach/Cellular-Automata/pull/71), [#72](https://github.com/MaruStalmach/Cellular-Automata/pull/72), [#80](https://github.com/MaruStalmach/Cellular-Automata/pull/80) and [#83](https://github.com/MaruStalmach/Cellular-Automata/pull/83): layered-key and tracker fixtures, detachment coverage, scheduler-order assertions, seeded fixtures, the `_layer_count` docstring and fairness-test notes are in place.

- Detachment with `species_keys` is covered by the regression test in [#83](https://github.com/MaruStalmach/Cellular-Automata/pull/83) ([BUG-12](#bug-12)).
- Layered species and biofilm keys have fixtures and tests in [#71](https://github.com/MaruStalmach/Cellular-Automata/pull/71) ([BUG-14](#bug-14)).
- `StateTracker` lookups with `record_every > 1` are covered in [#72](https://github.com/MaruStalmach/Cellular-Automata/pull/72) ([BUG-13](#bug-13)).
- Scheduler order (including both rule-list orders) is pinned by [#80](https://github.com/MaruStalmach/Cellular-Automata/pull/80).
- The neighbour-count asymmetry is documented on `Rule._layer_count` in [#80](https://github.com/MaruStalmach/Cellular-Automata/pull/80).
- Seeded fixtures in [#80](https://github.com/MaruStalmach/Cellular-Automata/pull/80) reduced warnings from 106 to 63; the remaining warnings are reported in that PR.
- Fairness-test notes in [#80](https://github.com/MaruStalmach/Cellular-Automata/pull/80) document the bias each statistical test can detect; tolerances were not changed.

<a id="proc-1"></a>
### PROC-1 - PR stack and landing history (Medium)

- **Historical stack issue (resolved):** #52 initially lacked `7127cd5` (`.gitattributes`); #75 later landed the #53-#65 stack on `main`. The blame-ignore hashes were corrected in #82.
- **Plan commits in every PR:** each of #53-#65 included updates to this file, making rebases conflict-prone. The plan was later updated separately in #67 and landed via #82; this update likewise records already-merged work and avoids marking unmerged changes as complete.
- **Historical labels:** #62's commit is tagged PERF-2 but is mostly cross-section fixes; HYG-4 is used by both #55 and #64; #54 and #64 each bundle a second topic. Their descriptions disclose this.
- **What happened on 2026-12-04:**
  - #53-#65 again merged into their parent branches. #75 then landed them on `main` with new commit hashes, so `.git-blame-ignore-revs` pointed at a commit `main` doesn't have. [#82](https://github.com/MaruStalmach/Cellular-Automata/pull/82) fixed the hash when it brought this plan to `main`.
  - #67 (this plan update) stayed behind on `chore/ruff-format`.
  - PRs #69-#73 were rebased onto `main` and merged; #83 and #84 replaced stacked PRs #66 and #68 and are also merged to `main`.
- **#42 remains open:** its current scope is a single-run gut simulation, data, and the gut search port—not merely the TSVs described in the original review. The title now reflects that scope, the TSVs are under `research/gut/data/`, and a data README is present. The PR body still lists D6 (data source/licence), D8 (species-code and abundance provenance), and modelling points as open; do not mark the gut port complete until those are resolved and the PR is merged.

---

## Decisions needed before fixing

These are modelling or product choices, not code questions. Each has a GitHub issue with the background and options, so it can be answered without this document; [#93](https://github.com/MaruStalmach/Cellular-Automata/issues/93) tracks them all.

| ID | Question | Options |
|---|---|---|
| **D1** ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)) | `SpeciesInteraction` semantics: should a negative coefficient be a per-neighbour kill probability (current: `|c| · n/8`) or a guaranteed kill at `|c| = 1`? Can a symbiotic spawn overwrite an occupied cell? | ~~Keep the code and update the tests, *or* change the model and keep the tests~~ **Decided 2026-12-21 ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)): keep the code.** Kill probability is `|c| · (A neighbours) / (neighbourhood size)`; spawns go only into empty cells next to both species; coefficients are directional. The tests now check this |
| **D2** ([#86](https://github.com/MaruStalmach/Cellular-Automata/issues/86)) | What is the wall convention across rules? [#84](https://github.com/MaruStalmach/Cellular-Automata/pull/84) adds configurable walls to `BiofilmDetachment` (default `y-`); `AntibioticEffect` and `random_seeds` still assume `z = 0` | ~~Pick one convention per study and make it consistent/configurable across rules~~ **Decided ([#86](https://github.com/MaruStalmach/Cellular-Automata/issues/86)): option A.** `Geometry` holds `walls` and `flow_axis` (set in `sim`), every rule reads them, and a rule can override them with its own argument. Done in [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95) |
| **D3** ([#86](https://github.com/MaruStalmach/Cellular-Automata/issues/86)) | Should the two `BiofilmDetachment` rules be merged now that the keys and axis are parameters? | ~~One rule with `floating_key=None` (just remove) and `attachment_probability=0`, *or* keep two~~ **Decided ([#86](https://github.com/MaruStalmach/Cellular-Automata/issues/86)): keep two.** They are different models (normalised vs raw distance, sandwich protection, floating vs removed); both docstrings say so |
| **D4** ([#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87)) | Diffusion boundary: what should happen to particles lost in collisions? | ~~Reflecting walls + exact conservation, explicit inflow boundary, or keep the stochastic refill (documented)~~ **Decided ([#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87)): keep the stochastic refill, documented.** Edges reflect (they always have); collision losses are refilled in batches. `restore_threshold` and `restore_face` are now `Diffusion` arguments (defaults 100 and `"z+"`), in [#97](https://github.com/MaruStalmach/Cellular-Automata/pull/97) |
| **D5** ([#90](https://github.com/MaruStalmach/Cellular-Automata/issues/90)) | Do the old `fullN` configs need to stay runnable, or are they an archive of past runs? | ~~Archive (freeze + README), *or* migrate to `extends` + overrides~~ **Decided ([#90](https://github.com/MaruStalmach/Cellular-Automata/issues/90)): both.** Old `fullN` configs are archived in `configs/archive/`; the configs that stay extend `base.json`, in [#98](https://github.com/MaruStalmach/Cellular-Automata/pull/98) |
| **D6** ([#91](https://github.com/MaruStalmach/Cellular-Automata/issues/91)) | Licence choice and data redistribution rights ([HYG-1](#hyg-1)), including the external `dynamo_data` reference set ([RES-4](#res-4)) | **Decided ([#91](https://github.com/MaruStalmach/Cellular-Automata/issues/91)): MIT for the code**, done in [#96](https://github.com/MaruStalmach/Cellular-Automata/pull/96). The data stays in the repo with its sources cited ([#101](https://github.com/MaruStalmach/Cellular-Automata/issues/101)) |
| **D7** ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)) | Grid saturation in the gut model: once every cell is occupied, `SpontaneousSpawn` and the symbiotic spawn can't place anything and the community freezes ([RES-3](#res-3)). Is that intended? | ~~Add turnover, allow displacement, or cap density~~ **Decided 2026-12-21 ([#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)): intended.** A full grid is a steady state; only deaths, detachment and drift change it. Watch for early saturation when calibrating |
| **D8** ([#92](https://github.com/MaruStalmach/Cellular-Automata/issues/92)) | Where is the `experiment.py` that produces `ratios.csv` for the gut runs, and which species naming is canonical for the gut dataset? ([RES-4](#res-4)) | Commit it as `research/gut/scripts/`; choose one name mapping |
| **D9** ([#89](https://github.com/MaruStalmach/Cellular-Automata/issues/89)) | Neighbourhood `radius`: should radius *r* include every cell within *r* (filled), or only cells at exactly ±*r* (dilated, which `test_radius_scaling_3d` asserts today)? ([BUG-3](#bug-3)) | ~~Filled (change the generators and the test), *or* dilated (document it, rename to `dilation`)~~ **Decided ([#89](https://github.com/MaruStalmach/Cellular-Automata/issues/89)): filled**, done in [#100](https://github.com/MaruStalmach/Cellular-Automata/pull/100) |
| **D10** ([#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87)) | Every bioreactor config caps Diffusion/Utilization at 500 of 180,000 runs per step ([BUG-5](#bug-5)). Is the model calibrated around this? | ~~Keep the cap and document it as an effective diffusion rate, raise `dt` for diffusion, or make the cap configurable~~ **Decided ([#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87)): keep the cap, on purpose** (more runs change the result little). Documented, and configurable as `sim.max_runs_per_step` (default 500; an explicit value silences the warning) in [#97](https://github.com/MaruStalmach/Cellular-Automata/pull/97) |

---

## Step-by-step plan

Each step is meant to be **one small PR** that keeps tests green. Steps within a phase can be reordered; phases mostly can't.

### Phase 0 - Safety net (do first)

1. **Licence + CI skeleton.** Add `LICENSE`, `[tool.ruff]`, and a GitHub Actions workflow running `ruff` (non-blocking at first) and `pytest`. *Done when:* CI runs on PRs. *Status: CI fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36); the code licence is MIT since [#96](https://github.com/MaruStalmach/Cellular-Automata/pull/96) (D6); data sources are collected in [#101](https://github.com/MaruStalmach/Cellular-Automata/issues/101).*
2. **Fix the stale tests.** Fix `test_gol_correctness` and rewrite the growth test as a `Utilization` test. Mark the two `SpeciesInteraction` tests `xfail(reason="D1")` until D1 is decided. *Done when:* CI is green. *Status: fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).*
3. **Config and example smoke tests.** Parametrised tests that `parse_json` every config (render forced off) and import every example. They will fail first, then pass after Phase 1. *Done when:* the tests exist and failures are listed. *Status: fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).*

### Phase 1 - Make it work as advertised

4. **[BROKEN-2](#broken-2):** add `time_step` to the 3 example configs. *Status: fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).*
5. **[BROKEN-1](#broken-1):** add `rules/__init__.py` exporting the classes. Fix the constructor calls and `renderer.run()` in the examples. Fix `monitoring_sim.py`. *Status: fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).*
6. **[BROKEN-3](#broken-3) / [BROKEN-4](#broken-4):** explicit headless/rendered branch in `CA_sim.py`; remove `quit()` from `Renderer`; fix the callback defaults in the Parser. *Status: fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).*
7. **README:** fix the example JSON, controls and `G` key; document the time model ([BUG-5](#bug-5)). *Phase done when:* all smoke tests pass and every example starts. *Status: fixed in [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36).*

### Phase 2 - Correctness and reproducibility

8. **[BUG-1](#bug-1):** `int32` neighbour counts + regression test. *Status: fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37). No comparison run: all earlier results are treated as invalid and will be redone after REPRO-1 and D10 (decided in [#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87): the cap stays).*
9. **[REPRO-1](#repro-1):** `sim.seed` in the config, a `Generator` in `CellularAutomaton`, `rule.rng` in every rule, and tests switched to an injected rng ([TEST-3](#test-3)). *Done when:* two runs with the same seed produce identical tracker output (tiny grid test). *Status: core seeding fixed in [#39](https://github.com/MaruStalmach/Cellular-Automata/pull/39) and [#40](https://github.com/MaruStalmach/Cellular-Automata/pull/40); screening seeding fixed in [#70](https://github.com/MaruStalmach/Cellular-Automata/pull/70), and BO noise variance is fitted in [#69](https://github.com/MaruStalmach/Cellular-Automata/pull/69). Independent gut-search `SeedSequence.spawn` streams (step 21) remain.*
10. **[BUG-2](#bug-2), [BUG-3](#bug-3), [BUG-6](#bug-6):** shift convention, Moore radius, bioreactor detachment keys, each with a test. *Status: BUG-2 and BUG-6 fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37); BUG-3 fixed in [#100](https://github.com/MaruStalmach/Cellular-Automata/pull/100) after D9 was decided ([#89](https://github.com/MaruStalmach/Cellular-Automata/issues/89)).*
11. **[BUG-4](#bug-4) / [BUG-5](#bug-5):** remove the cell-wise path; abstract `apply_state`; warn when the 500 cap is hit; validate `dt` ratios. *Status: fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37).*
12. **[BUG-10](#bug-10):** tracker records only the selected keys; `record_every`; save on interrupt; symmetric paths. *Status: fixed in [#37](https://github.com/MaruStalmach/Cellular-Automata/pull/37); `record_every` in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54). Step done.*

### Phase 2b - Fixes from the 2026-11-25 review

These are numbered after the existing steps so earlier references stay valid. None of them needs a decision, and they can be done before Phase 3. Steps 27-29 come first: they change results or block the gut work.

27. **[BUG-12](#bug-12):** `BiofilmDetachment` attachment reads the biofilm as it was before detachment, plus a test with species and rate 1. Do this before step 19. *Done when:* the new test fails on the old code and passes. *Status: done in [#83](https://github.com/MaruStalmach/Cellular-Automata/pull/83).*
28. **[RES-5](#res-5):** standardise the GP scores and fit the length scale and noise (or switch to `optuna`/`scikit-optimize`), use one Sobol sampler, put the seed in the config name, and check settings on resume. *Done when:* a test on a toy function shows EI is highest near the best observed point. *Status: the stated surrogate, Sobol, config and resume fixes are in [#69](https://github.com/MaruStalmach/Cellular-Automata/pull/69), with the toy-function test. The candidate search still samples 4000 uniform points; see the remaining limitation under RES-5.*
29. **[RES-6](#res-6):** seeded screening trials, a tracker limited to the bacteria keys with `record_every: 2`, and `configs/screening_runs/` git-ignored. *Status: done in [#70](https://github.com/MaruStalmach/Cellular-Automata/pull/70).*
30. **[BUG-14](#bug-14) + [TEST-4](#test-4) layered-key fixtures:** `_cell_mask` in `GutDrift` and `Diffusion`; rule fixtures with layered species and biofilm keys. *Status: done in [#71](https://github.com/MaruStalmach/Cellular-Automata/pull/71).*
31. **[BUG-13](#bug-13) + [BUG-17](#bug-17):** tracker step lookup, saving when `max_steps=0`, the `load()` default, and the neighbourhood in the metadata. *Status: done in [#72](https://github.com/MaruStalmach/Cellular-Automata/pull/72).*
32. **[BUG-15](#bug-15) + [BUG-16](#bug-16):** range checks on writes and initialisers; input validation in `Rule`, `Sim`, `Geometry`, `Diffusion`, `Inoculation`, `Callback` and `get_real_data`. *Status: input validation (BUG-16) is done in [#73](https://github.com/MaruStalmach/Cellular-Automata/pull/73); range checks cover initialisers, whole-key writes and the `data` setter, but in-place NumPy mutation still bypasses them (BUG-15).*
33. **Small items:** [BUG-18](#bug-18) GIF duration, [HYG-6](#hyg-6) unused code and dependencies, and the rest of [TEST-4](#test-4) (scheduler order, seeded fixtures, the `_layer_count` docstring). *Status: done in [#78](https://github.com/MaruStalmach/Cellular-Automata/pull/78), [#77](https://github.com/MaruStalmach/Cellular-Automata/pull/77) and [#80](https://github.com/MaruStalmach/Cellular-Automata/pull/80).*
34. **[HYG-7](#hyg-7):** split `Renderer.py`. *Status: done in [#81](https://github.com/MaruStalmach/Cellular-Automata/pull/81); validated with mocked GL/GLFW, not a real window.*

Process for these PRs ([PROC-1](#proc-1)): one topic per PR, and each PR updates this plan for what it changes. PRs that change neighbouring lines of the plan (such as rows of the decisions table) are chained in merge order, each containing the previous one.

### Phase 3 - Architecture for extensibility (unblocks gut work)

13. **[ARCH-1](#arch-1): registry.** `@register_rule` plus registries for neighbourhoods, trackers, callbacks and init functions; remove wildcard imports and `globals()` lookups. *Done when:* adding a rule needs only a new file, and `ruff` F403/F405 is zero. *Status: rules and neighbourhoods in [#41](https://github.com/MaruStalmach/Cellular-Automata/pull/41), so a new rule needs only a new file; trackers, callbacks, initialisers and dtypes in [#43](https://github.com/MaruStalmach/Cellular-Automata/pull/43). F403/F405 is zero after [#44](https://github.com/MaruStalmach/Cellular-Automata/pull/44). Step done.*
14. **[ARCH-3](#arch-3): decouple rendering.** `build_simulation` vs `build_renderer`; lazy GL import; `render` optional extra. *Done when:* `pytest` passes in an environment without `glfw`/`pyopengl`. *Status: done in [#46](https://github.com/MaruStalmach/Cellular-Automata/pull/46); CI runs the tests that way. Shader errors raise since [#50](https://github.com/MaruStalmach/Cellular-Automata/pull/50). Step done.*
15. **[ARCH-2](#arch-2): geometry wall/flow axis + parameterised keys** (after **D2**). Update `BiofilmDetachment`, `BioreactorBiofilmDetachment`, `GutDrift`, `AntibioticEffect`, `SpeciesInteraction`, `GameOfLife3D`, `random_seeds`. *Status: walls and flow axis done in [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95) (D2 = A, D3 = keep two rules, both decided in [#86](https://github.com/MaruStalmach/Cellular-Automata/issues/86)); the hard-coded keys remain, so the step is still partly open.*
16. **[ARCH-6](#arch-6): rule interface cleanup.** Consistent parameter names, `required_keys` everywhere, `ValueError` instead of `assert`, docstrings with units. Add a rule-authoring guide in the README. *Status: `required_keys`, key validation and `ValueError` in [#49](https://github.com/MaruStalmach/Cellular-Automata/pull/49); names, docstrings, the guide and the `Inoculation` window remain.*
17. **[ARCH-5](#arch-5): State cleanup.** Explicit initialisers, a `ctx` argument replacing `state.sim`, a fixed `copy()`. *Status: done in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48) and [#51](https://github.com/MaruStalmach/Cellular-Automata/pull/51); the `data` copy and the layer-axis question remain as later polish.*
18. **[ARCH-4](#arch-4): config schema.** Dataclass/pydantic model, validation errors, `extends` support; migrate configs (after **D5**). *Status: D5 decided ([#90](https://github.com/MaruStalmach/Cellular-Automata/issues/90)); `extends` and the config migration are in [#98](https://github.com/MaruStalmach/Cellular-Automata/pull/98). The schema and validation remain.*

### Phase 4 - Bring in `gut-experiments`

19. **Port, don't merge** ([RES-1](#res-1)). Take only the new files from `origin/gut-experiments`:
    - `SpontaneousSpawn.py` → `src/cellular_automata/rules/`
    - `CA_neighbourhoods.py` → `examples/`
    - `experiments/scripts/*`, `data_preparation.py` → `research/gut/scripts/`
    - `mc_config.json` → `research/gut/configs/`
    - `output.json`: not ported, already archived on the `results` branch ([HYG-5](#hyg-5))

    Rewrite imports to `cellular_automata.` and keep the restructure version of every shared file. Commit `experiment.py` (**D8**). *Status: the current gut simulation/data port is in open PR [#42](https://github.com/MaruStalmach/Cellular-Automata/pull/42), not merged; the PR still lists D6 and D8 plus modelling points as open.* *Done when:* the branch can be deleted with nothing lost.
20. **`SpontaneousSpawn` in the library** ([RES-3](#res-3)): register it, add the injected `rng`, declare `required_keys`, give `apply_state` the `ctx` parameter ([#51](https://github.com/MaruStalmach/Cellular-Automata/pull/51)), tests and an example gut config. Fix `CA_neighbourhoods.py` with the other examples.
21. **Gut search on the shared stack:** rewrite `data_preparation.py` → `mc_search.py` on the registry + unified config. Fix the RNG under multiprocessing with `SeedSequence.spawn`. Move `build_species_grid` into the library as an initialiser.
22. **Shared analysis + metrics** ([RES-2](#res-2---bioreactor-scripts-medium), [RES-4](#res-4)): one tracker → abundance-table function, one metrics module (RMSE/MSE per species and over time, explicit step→time mapping from the config `dt`), and per-dataset species-name mapping files. Port `check_occupancy`, `compare_to_reference` and `print_ratios` onto it, and the bioreactor `screening.py` / `bayesian_optimization.py` too. **D7** is decided (a full grid stays full, [#88](https://github.com/MaruStalmach/Cellular-Automata/issues/88)); check for early saturation when calibrating against `dynamo_data`.

### Phase 5 - Naming, performance, polish

23. **[HYG-3](#hyg-3---naming--layout-medium):** snake_case modules, public `__init__` exports, a `ca-sim` CLI entry point. One breaking release; note it in a CHANGELOG.
24. **[PERF-1](#perf-1):** vectorise `BacteriaGrowth` / `Utilization` conflict resolution; profile before and after with `tools/profiling`. *Status: done in [#61](https://github.com/MaruStalmach/Cellular-Automata/pull/61) (micro-benchmarks instead of full-run profiling).*
25. **[PERF-2](#perf-2---smaller-items), [BUG-7](#bug-7), [BUG-8](#bug-8)** (after **D4**): Diffusion buffers and boundary model; antibiotic maths and constants. *Status: D4 decided ([#87](https://github.com/MaruStalmach/Cellular-Automata/issues/87)): the refill stays, configurable and documented in [#97](https://github.com/MaruStalmach/Cellular-Automata/pull/97). Diffusion buffers done in [#57](https://github.com/MaruStalmach/Cellular-Automata/pull/57), renderer uploads in [#62](https://github.com/MaruStalmach/Cellular-Automata/pull/62). everything that needs no decision is in [#48](https://github.com/MaruStalmach/Cellular-Automata/pull/48); the wall faces are configurable since [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95); the boundary model (D4) remains.*
26. **[HYG-4](#hyg-4---logging-typing-docs-low)** and the dead-code table in [section 6](#6-duplication--dead-code-medium): logging, type hints, `mypy`, make `ruff` blocking in CI. *Status: `ruff` has been blocking since [#36](https://github.com/MaruStalmach/Cellular-Automata/pull/36); the section 6 table is done in [#54](https://github.com/MaruStalmach/Cellular-Automata/pull/54) except the gut `sys.path` hack, `BASE_INTERACTIONS` in `screening.py` (fixed in [#60](https://github.com/MaruStalmach/Cellular-Automata/pull/60)) and the redundant `Utilization` check (fixed in [#58](https://github.com/MaruStalmach/Cellular-Automata/pull/58)); logging and error propagation in [#55](https://github.com/MaruStalmach/Cellular-Automata/pull/55). `mypy` runs in CI since [#64](https://github.com/MaruStalmach/Cellular-Automata/pull/64) and covers tests, examples, research scripts and tools since [#79](https://github.com/MaruStalmach/Cellular-Automata/pull/79); stricter typing remains.*

### Suggested branch / PR sequence

```text
main
 └─ refactor/repo-structure (PR #33)
     └─ fix/phase-0-safety-net (PR #36: Phases 0 and 1)
         └─ fix/phase-2-correctness-repro (PR #37: Phase 2 without REPRO-1)
             └─ fix/repro-seeding (PR #39: REPRO-1 part 1)
                 └─ fix/repro-rules-rng (PR #40: REPRO-1 part 2, TEST-3)
                     └─ refactor/rule-registry (PR #41: ARCH-1 part 1)
                         ├─ feat/phase-4-gut-experiments (PR #42: gut datasets, merges on its own; needs changes, see PROC-1)
                         └─ refactor/config-registries (PR #43: ARCH-1 part 2)
                             └─ refactor/explicit-gl-imports (PR #44: ARCH-1 part 3)
                                 └─ refactor/optional-rendering (PR #46: ARCH-3 part 1)
                                     └─ fix/model-config-bugs (PR #48: bugs needing no decision)
                                         └─ refactor/rule-validation (PR #49: ARCH-6 part 1)
                                             └─ fix/shader-errors (PR #50: ARCH-3 part 2)
                                                 └─ refactor/state-cleanup (PR #51: ARCH-5; PR #52 lands #44-#51 on main)
                                                     └─ test/rule-behaviour (PR #53: TEST-2)
                                                         └─ refactor/dead-code (PR #54: section 6, BUG-10 record_every)
                                                             └─ refactor/logging (PR #55: HYG-4 logging and errors)
                                                                 └─ refactor/abstract-rule (PR #56: BUG-4 abstract Rule)
                                                                     └─ perf/diffusion-buffers (PR #57: PERF-2 Diffusion)
                                                                         └─ refactor/utilization-claims (PR #58: redundant claim ordering)
                                                                             └─ fix/screening-time-mapping (PR #59: RES-2 step length)
                                                                                 └─ refactor/bioreactor-common (PR #60: shared script helpers)
                                                                                     └─ perf/vectorise-growth (PR #61: PERF-1)
                                                                                         └─ perf/renderer-buffer (PR #62: renderer uploads, cross-section fixes)
                                                                                             └─ feat/script-cli (PR #63: script options, BO seeds)
                                                                                                 └─ chore/mypy (PR #64: mypy in CI)
                                                                                                     └─ chore/ruff-format (PR #65: ruff format, enforced)
                                                                                                         ├─ docs/plan-review-2026-11-25 (this review)
                                                                                                         │   └─ (Phase 2b fixes, steps 27-34)
                                                                                                         └─ refactor/phase-3-geometry
                                                                                                             └─ (Phase 4 code)
                                                                                                                 └─ refactor/phase-5-naming-perf
```

The ARCH-2 milestone in step 15 is partly done: walls and the flow axis are set once per experiment since [#95](https://github.com/MaruStalmach/Cellular-Automata/pull/95); the hard-coded keys remain.

Step 19 is being handled in the open [#42](https://github.com/MaruStalmach/Cellular-Automata/pull/42); it is not complete until that PR is merged and its remaining data/licence, provenance and modelling points are settled. With [#41](https://github.com/MaruStalmach/Cellular-Automata/pull/41), `SpontaneousSpawn` only needs `@register_rule` to be usable from configs.
