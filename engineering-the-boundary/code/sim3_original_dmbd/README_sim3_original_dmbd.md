# Simulation 3 with the ORIGINAL dynamic Markov blanket detection code (Beck & Ramstead 2025)

The original code was installed and run unmodified.

## Environment (as used)
- macOS (arm64), 8 cores, CPU only. conda env `dmbd`: Python 3.11.18, pytorch 2.14.1 (CPU, channels pytorch + conda-forge),
  numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.2.
  `conda create -n dmbd -c pytorch -c conda-forge python=3.11 pytorch numpy scipy matplotlib`
- Original code: `git clone https://github.com/bayesianempirimancer/pyDMBD` (commit e058e9cca8709016c7f7c4eb01b0d432b9f1a067, 27 Mar 2024),
  used UNMODIFIED (`models/DynamicMarkovBlanketDiscovery.py`). Smoke test: the Lorenz example (role_dims 4,4,4; hidden 3,3,3;
  20 epochs) ran; ELBO rose from -1.7e5 to +4.4e4.
- Paper code: this repository (`git clone https://github.com/DesignAInf/Engineering-the-Boundary`);
  the Sim 3 generator `gen` and exact gap `true_cmi` are imported from `code/sim3_inversion.py`, the NumPy detector from `code/mini_dmbd.py`.
- Set `PYDMBD=<path>/pyDMBD`, `EBCODE=<path>/Engineering-the-Boundary/code`, `EBRES=<this dir>/results`,
  `PYTHONPATH=<this dir>`, `MPLBACKEND=Agg`.

## Known problems of the public pyDMBD (not patched)
- `unique_obs=True` (element-specific emissions) crashes: `RuntimeError: The size of tensor a (36) must match the size of tensor b (3)`
  in `MatrixNormalWishart.Elog_like_given_pX_pY` (the role axis is inserted before the element axis, `unsdim = event_dim + 2`).
- `batch_shape=(B,)` (parallel restarts) crashes with the same kind of shape error for obs_dim = 1; restarts were run as separate processes.
- The code prints "ELBO Calculation is Approximate!!! Not Guaranteed to increase!!!"; the ELBO was indeed non-monotone over 200 epochs.

## Files
- `run_original_dmbd_sim3.py` - one fit (one data set, one restart). Protocol of Beck & Ramstead (2025, Sec. 4): full series, lr 0.5,
  50 epochs; hidden_dims (2,2,2); regression_dim -1; control_dim 0; readouts standardised. Stores ELBO trajectory, time-averaged
  q(s,b,z) per element, label time-fractions, and the breach statistic (same formula as mini_dmbd.breach, computed from the original
  detector's latent posterior `model.px`) for the designed and the four recruiting targets in both s/z orientations.
  `--nomask` lifts all blanket masks (subclass overriding `one_object_mask`); `--exchangeable --types {1,2}` = positive controls.
- `sim3_control.py` - control generators (all elements of a class share 1 loading, or alternate between 2) and their exact gaps.
- `numpy_on_control.py` - the paper's NumPy detector on the controls (focused prior as in sim3_inversion.py, and flat prior).
- `aggregate.py` - best-ELBO selection per data set, ARI / accuracy, correlations -> `results/sim3_original_dmbd_results.json`.
- `make_figure.py` -> `fig_sim3_original_dmbd.pdf`.
- `sim3_original_dmbd.tex` - LaTeX of (a) the detector paragraph and (b) the results text, table and figure of this comparison.
- `results/runs/*.json` - every fit (zero-byte files = jobs skipped for compute, see below); `results/pilot/` and
  `results/pilot_role_pools.json` - role-pool pilot (1,1,1 / 4,4,4 / 12,12,12 and mask-lifted, 2 data sets).
- `jobs_*.txt` - the exact command lists (run with `xargs -P 8`).

## What was run
| block | data | config | fits |
|---|---|---|---|
| pilot | Sim 3, no intervention / all shielded, seed 0 | roles 1,4,12 + mask-lifted 4 | 8 |
| grid | Sim 3, 16 shielding options x seeds 0-2 | roles 4,4,4, restart 0 | 48 |
| restarts | Sim 3, none & all-shielded, seed 0 | restarts 1-4 | 8 |
| convergence | Sim 3, none & all-shielded, seed 0 | 200 epochs, restarts 0-1 | 4 |
| ELBO statistic | Sim 3, 8 options, seed 0 | mask-lifted | 8 |
| control 1 | 1 loading/class, 16 options x 3 seeds | roles 1,1,1 | 48 (+16 mask-lifted, seed 0) |
| control 1 extra | none / all shielded | roles 1,1,1 and 4,4,4, restarts 0-1 | 8 |
| control 2 | 2 loadings/class, 16 options x 3 seeds | roles 2,2,2 | 48 (+8 restarts) |
| NumPy | both controls, 16 x 3 | focused (seed 1) and flat (seed 10) | 192 |

Deviation from Beck & Ramstead: they keep the best ELBO of >= 10 runs; here 1 run per data set (5 for the two key Sim 3 data sets and
the two key two-loading control data sets, 2 for the one-loading control with 4 roles). Recruiting options need no separate fits
(same data as no intervention; only the target differs).

## Reproduce
```
xargs -P 8 -I{} bash -c '{}' < jobs.txt         # etc. for jobs_ctrl*.txt (paths relative to the parent of this dir)
NTYPES=1 python numpy_on_control.py; NTYPES=2 python numpy_on_control.py
python aggregate.py; python make_figure.py
```
