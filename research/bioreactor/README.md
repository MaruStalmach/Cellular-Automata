# Bioreactor study

Calibration of the cellular automaton against bioreactor community data: species-interaction screening, Bayesian optimisation of interaction strengths, and antibiotic experiments.

| Folder | Contents |
|---|---|
| `configs/` | Simulation configs for this study. `base.json` holds the shared model (grid, state keys, rules); `screen.json`, `screen2.json`, `bo.json`, `full18.json`, `calibrated_antib.json` and `precal_antib.json` each `extends` it and list only what differs (interactions, an antibiotic rule, the tracker name). `antibiotic.json`, `fast.json` and `diffusion_in_biofilm.json` are standalone. `configs/archive/` keeps the old `full*` configs as a record; they aren't maintained (see its README). `configs/screening_runs/` holds the config of each scoring run the screening / BO scripts make (fully resolved); it is git-ignored. |
| `data/` | Input community data (OTU / ASV tables, metadata, filtered families). |
| `notebooks/` | Data exploration and result visualisation. |
| `scripts/` | `screening.py`, `bayesian_optimization.py`, `analyze_screening.py`; `bioreactor_common.py` holds the shared paths and reads the base interactions from a config. |
| `results/` | Created by the scripts; git-ignored. `screening.py` writes `screening_results.csv`, `bayesian_optimization.py` writes (and resumes from) `bo_results.csv`, `analyze_screening.py` writes `screening_pair_analysis.csv`. |

Run scripts from the repository root, e.g.:

```bash
python research/bioreactor/scripts/screening.py
python research/bioreactor/scripts/bayesian_optimization.py
python research/bioreactor/scripts/analyze_screening.py            # or: --input <csv> --output <csv>
python examples/CA_sim.py -f research/bioreactor/configs/full18.json
```

Both `screening.py` and `bayesian_optimization.py` take `--help`. Their defaults match the earlier hard-coded settings, so they still run without options. Useful ones:

- `--config <name>` and `--bio-number <n>` choose the base config in `configs/` and the bioreactor to fit.
- `screening.py --seed <n>` seeds the random perturbations and every trial's simulation. All trials share one simulation seed, so the RMSE ranking compares interactions, not simulation noise. Without `--seed` a fresh seed is drawn; either way the results CSV records it in the `seed` column, and `--seed <that seed>` repeats the screening (as does running a trial's `config_path`, which holds the seed as `sim.seed`).
- `bayesian_optimization.py --seeds <n>` scores each point by the mean RMSE of `n` simulations (seeds `--seed`, `--seed`+1, …) instead of one. The results CSV records the standard deviation and the number of seeds.
- The generated configs track only the 12 bacteria keys, every 2nd step (one frame per simulated hour, which covers every measurement time), instead of every key at every step, to keep a scoring run's memory low.
- `bayesian_optimization.py` stores its settings in `bo_results.settings.json` next to `bo_results.csv` (base config and a hash of its file, `--bio-number`, `--seed`, `--seeds`, `--radius`, the coefficients searched). It resumes an existing CSV only with the same settings and stops with a list of the differences otherwise; pass another `--results` to start a new run. `--initial-runs` and `--bo-runs` can grow on resume, and a resumed run picks the same points as an uninterrupted one. The CSV's `method` column says how each point was chosen (`baseline`, `sobol` or `ei`). Each simulation gets its own config, `configs/screening_runs/<results stem>/bo_<run>_seed<seed>.json`; the CSV names the first seed's. The usual rule of thumb is about 2 × 10 = 20 initial points for the 10 coefficients searched, more than the default `--initial-runs 5`.

The scripts need the optional research dependencies (`uv sync --extra research` or `pip install -e ".[research]"`).

Biofilm detachment in these configs uses the `BioreactorBiofilmDetachment` rule.

## Past results

Earlier screening and BO tables and the tracked simulations (`full*`, `bo2*`, `precal*`) are archived on the orphan [`results`](https://github.com/MaruStalmach/Cellular-Automata/tree/results) branch, under `bioreactor/`. Its README lists the commit and config behind each file.

To analyse an archived screening run:

```bash
git show origin/results:bioreactor/screening/screening_result.csv > /tmp/screening_result.csv
python research/bioreactor/scripts/analyze_screening.py --input /tmp/screening_result.csv
```

Don't copy an archived `bo_results.csv` into `results/` to resume a search: the archived scores come from code before the neighbour-count and detachment fixes, so they aren't comparable with new runs.
