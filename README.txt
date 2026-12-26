Supplementary files - EEE419 Topic 6: Bandwidth and Information Theory

latex/   main.tex and figures (IEEEtran journal class; compile with pdfLaTeX, e.g. in Overleaf)
spice/   ngspice netlists (aaf5.cir, aaf5_tran.cir, sh.cir)
python/  simulation, figure and schematic scripts

How to reproduce the results
1. In spice/:   ngspice -b aaf5.cir ; ngspice -b aaf5_tran.cir ; ngspice -b sh.cir
2. In python/:  python3 make_figures.py ; python3 extra_studies.py ; python3 draw_schematics.py
   (requires numpy, scipy, matplotlib, schemdraw; run step 1 first)
The figures are written to figs/ and the numerical results are printed.
