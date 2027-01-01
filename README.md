### Flow regimes by SSA in log time

Code and data of the paper by N. Deb and M. M. Rahman, *Calibrated detection and derivative-free identification of flow regimes by singular spectrum analysis of pressure transients in logarithmic time*.

A well-test pressure record sampled uniformly in log time is a series of rank at most two within each classical flow regime, and a transition between regimes breaks this low rank. The paper detects these breaks with a singular spectrum analysis (SSA) change-point statistic, calibrated by Monte Carlo simulation for a 5% false-alarm probability. Each detected regime is labelled from the recurrence root of its window, and radial flow gives kh without a pressure derivative. The method is tested on 11 simulated cases with five types of gauge noise and on published field buildups.

### Files

- `code/` detector, simulator, studies and figure script
- `data/results/` results of the paper
- `data/field/` buildup of Bourdet et al. (1983)
- `figures/` Figs. 1 to 12 and the graphical abstract
- `run_all.sh`, `run_all.bat` rerun of all studies in order
- `environment.yml` Python environment

The detector and the identification are in `detect.py`, and the simulator in `fom.py`. The top of each study script says what it computes and the part of the paper it belongs to.

### Reproduction

The figures are rebuilt from the stored results with

```bash
cd code
python make_figures.py
```

This needs Python 3.11 with NumPy and SciPy and pdflatex with pgfplots. In a full rerun the long studies keep each finished cell and skip it when restarted. The simulated study and the sensitivity runs take the longest.

### Field data

The acidised-well buildup in `data/field/` is transcribed from Example 2 of Bourdet, Whittle, Douglas and Pirard (1983), A new set of type curves simplifies well test analysis, World Oil 196(6), 95–106.

The stimulated-well buildup, the falloff and the fracture drawdown come with Horne (1995), Modern Well Test Analysis, 2nd ed., Petroway, and are not included. To rerun those fits, place them as two-column files `dt_hr,dp_psi` with one header line in `data/field/horne1995/` as `test1_stimulated_well_buildup.csv`, `test15_falloff.csv` and `fracture_drawdown.csv`.

### License

MIT
