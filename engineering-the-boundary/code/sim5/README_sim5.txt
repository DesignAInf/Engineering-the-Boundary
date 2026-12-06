Simulation 5 (pavilion in random weather): run order, from the repository root, with
OMP_NUM_THREADS=1 (and OPENBLAS/MKL/VECLIB threads = 1) and ETB_WORKERS = number of worker processes (default 3):

  python code/sim5/sim5_driver.py code/sim5/out        # main condition, oracles, sensitivity, sweep, Occam, local search
  python code/sim5/sim5_extra.py code/sim5/out         # robustness of the optimised fixed layout
  python code/sim5/sim5_analysis.py code/sim5/out      # -> out/sim5_summary.json, out/sim5_table.md
  python code/sim5/sim5_extra_analysis.py code/sim5/out   # -> out/sim5_optlayout_summary.json, out/sim5_optlayout_table.md
  python code/figures/fig_sim5_pavilion.py             # -> out/fig_sim5_pavilion.pdf/.png

The model is code/sim5_pavilion.py; sim5_protocol.py adds option hooks around its run() and reproduces it
bit for bit with default hooks (verify()). Runs that involve the BE agent are sensitive to floating-point
tie-breaking in discrete reconfiguration decisions, which can differ between platforms (for example, seed 13 of
the main condition makes 27 or 28 moves); this can shift summary percentages by up to about 0.3 percentage points.
