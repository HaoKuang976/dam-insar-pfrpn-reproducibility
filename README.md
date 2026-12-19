# Dual-track InSAR and PFRPN dam-site screening

Python source for retrospective deformation screening at three mountain dam sites in Tibet. The workflow fits historical Sentinel-1 line-of-sight displacement baselines, combines the resulting evidence in a Pythagorean fuzzy reasoning Petri net, and identifies site zones and months for priority review.

## Source layout

| Path | Contents |
| --- | --- |
| `code/pfrpn/` | InSAR inversion, baseline fitting, PFRPN scoring, screening, sensitivity tests and audit |
| `code/validation/` | External source archive checks and regeneration of supporting tables |
| `code/figures/plot8.py` | English and Chinese Figure 8 export |
| `code/reproduce_summary.py` | Summary of the archived screening decisions and product inventory |

## Run with the study archive

Use Python 3.12. The repository contains source code. Supply a separate copy of the study reproduction archive with the numbered reference CSVs at its root and the `cache/`, `inputs/` and `results/` subdirectories. Replace `path/to/reproduction` with that directory.

```bash
python -m pip install -r requirements.txt
python -X utf8 code/pfrpn/verify.py "path/to/reproduction"
python -X utf8 code/reproduce_summary.py "path/to/reproduction"
```

These two scripts use NumPy and pandas. The summary command prints 72 core-zone site-months, 13 core-zone priority site-months, 27 adjacent-only site-months and 107 priority zone-months. To save the summary, pass `--output` with a filename.

```bash
python code/pfrpn/run.py tables --archive "path/to/reproduction"
python code/pfrpn/run.py grids --archive "path/to/reproduction"
python code/pfrpn/run.py full --archive "path/to/reproduction" --source "path/to/processed-source"
python -X utf8 code/validation/recompute_support.py "path/to/reproduction" "path/to/new-output"
python -X utf8 code/figures/plot8.py "path/to/reproduction/results/baseline_decisions.csv" "path/to/figures"
```

Run the `run.py` stages on a working copy of the archive because they write tables and, for the `full` stage, new cached grids. The `tables` stage checks geometry and sampling using archive results and caches. The `grids` stage repeats analyses using the cached displacement grids. The `full` stage starts from processed radar crops and optical band windows in a source archive that includes its own `SHA256SUMS.txt`. Figure 8 uses Arial and Microsoft YaHei.

The screening labels indicate the priority for reviewing past observations. The reported synthetic tests use controlled perturbations of observed series.
