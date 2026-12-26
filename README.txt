# Bandwidth and Information Theory

Simulation code for the EEE419 Communication Electronics end-of-term project (Topic 6), Gazi University, December 2026.

## Contents

| Folder | Contents |
|---|---|
| `python/` | `make_figures.py` (main simulations), `extra_studies.py` (mutual information, sigma-delta, receiver noise, filter tolerance), `draw_schematics.py` (circuit diagrams) |
| `spice/` | ngspice netlists: fifth-order anti-aliasing filter (AC and transient) and sample-and-hold circuit |
| `figs/` | Figures used in the report |

## How to run

Requirements: Python 3, ngspice 42.

```bash
pip install -r requirements.txt
cd spice
ngspice -b aaf5.cir
ngspice -b aaf5_tran.cir
ngspice -b sh.cir
cd ../python
python3 make_figures.py
python3 extra_studies.py
python3 draw_schematics.py
```

Run the netlists first: `make_figures.py` reads their output files. The figures are written to `figs/` and the numerical results are printed.
