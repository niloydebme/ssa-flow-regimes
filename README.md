### Singular Spectrum Analysis for Pressure Transients

**Paper**

> N. Deb and M. M. Rahman, *Calibrated detection and derivative-free identification of flow regimes by singular spectrum analysis of pressure transients in logarithmic time*.

This repository contains the code, data, and figures for the paper above. The code applies singular spectrum analysis (SSA) to a well-test pressure record sampled uniformly in log time. Each classical flow regime is a series of rank at most two, whereas a transition between regimes is not. Optional filters first remove spikes and correlated gauge noise. An SSA change-point statistic then tests each position in the record for a break in this low rank, with a threshold calibrated by Monte Carlo simulation for a 5% false-alarm probability. Each regime between the detected changes is labeled from the recurrence root of its window, and radial flow gives kh = 70.6 qBμ/m′ without computing a pressure derivative. The repository also includes the finite-volume simulator, the 11 simulated cases, and the scripts that reproduce every table and figure in the paper.

### Contents

| Folder | Contents |
| --- | --- |
| `code/` | detector, simulator, studies, and figure scripts |
| `data/results/` | results of every study, as read by the figure scripts |
| `data/field/` | transcribed field table of Bourdet et al. (1983) |
| `figures/` | Figs. 1–12 and the graphical abstract |

The main modules in `code/` are

| Module | Contents |
| --- | --- |
| `detect.py` | statistic of Eq. (1), calibrated two-sided detector (`SSADetector2`), identification (`identify2`), and the baselines |
| `fom.py` | finite-volume simulator of single-well transients |
| `analytic.py` | Laplace-space solutions with storage and skin, Stehfest inversion |
| `ext_methods.py` | gauge noise, Hampel filter, AR(1) prewhitening, regime-model PELT, and confirmation of detections |
| `transitions.py` | transition intervals from the noise-free derivative |
| `tikzfig.py` | figure frame in pgfplots |

### Setup

```bash
conda env create -f environment.yml
conda activate ssa-flow-regimes
```

The figures need `pdflatex` with the `pgfplots` and `standalone` packages (TeX Live or MiKTeX). All scripts are run from `code/`.

### Reproducing the paper

Every study writes its results to `data/results/`. The stored results are those of the paper, so the figures can be rebuilt without rerunning any study.

```bash
cd code
python make_figures.py
```

The studies are run in the order below. Long studies keep each finished cell in a subfolder of `data/results/` and skip it when restarted. The number of worker processes is set by `WORKERS` at the top of each script.

| Step | Script | Output | Used in |
| ---: | --- | --- | --- |
| 1 | `base_cases.py` | `base_cases.npz` | cases H1–H3, F, C (Table 1) |
| 2 | `ext_cases.py` | `ext_cases.npz` | cases CH, FI, FF, DP, BH, BF (Table 1) |
| 3 | `analytic_check.py` | `analytic_check.json` | simulator against analytic solutions (Sec. 3.1) |
| 4 | `theory_checks.py` | `theory_checks.json` | Figs. 3 and 6 |
| 5 | `exponent_check.py` | `exponent_check.json` | Fig. 4 |
| 6 | `extra_figdata.py` | `extra_figdata.json` | Figs. 5 and 6 |
| 7 | `ext_study.py` | `ext_study.json` | Figs. 8, 9, and 11, Tables 2 and 3 |
| 8 | `confirm_study.py` | `confirm_study.json` | Figs. 6 and 9, Table 3 |
| 9 | `despike_study.py` | `despike_study.json` | Figs. 9 and 11, Table 3 |
| 10 | `ar1_time_study.py` | `ar1_time_study.json` | noise correlated in physical time (Sec. 3.4) |
| 11 | `detectability.py` | `detectability.json` | Fig. 7 |
| 12 | `identification_examples.py` | `identification_examples.json` | Fig. 10 |
| 13 | `sens_study.py` | `sens_study.json` | Table 4 |
| 14 | `field_tests_binned.py` | `field_tests_binned.json` | Fig. 12a,b |
| 15 | `field_test_drawdown.py` | `field_tests_drawdown.json` | Fig. 12c |
| 16 | `field_tests.py` | `field_tests.json` | Fig. 12d |
| 17 | `sparse_analog.py` | `sparse_analog.json` | synthetic copies of the acidized-well buildup (Sec. 4) |
| 18 | `make_figures.py` | `figures/*.pdf` | Figs. 1–12, graphical abstract |

`run_all.sh` and `run_all.bat` run all steps in this order. Steps 7–13 are the longest.

### Field data

`data/field/bourdet1983_example2_buildup.csv` is the acidized-well buildup of Example 2 in Bourdet, Whittle, Douglas, and Pirard (1983), *A new set of type curves simplifies well test analysis*, World Oil 196(6), 95–106, transcribed from the printed table.

The stimulated-well buildup (Test 1), the falloff (Test 15), and the finite-conductivity fracture drawdown (Sec. 8.4.1) are distributed with R. N. Horne (1995), *Modern Well Test Analysis: A Computer-Aided Approach*, 2nd ed., Petroway, and are not included here. Steps 14, 15, and 18 read them as two-column files `dt_hr,dp_psi` with one header line, placed as

```text
data/field/horne1995/test1_stimulated_well_buildup.csv
data/field/horne1995/test15_falloff.csv
data/field/horne1995/fracture_drawdown.csv
```

### License

The code is released under the MIT License (`LICENSE`).
