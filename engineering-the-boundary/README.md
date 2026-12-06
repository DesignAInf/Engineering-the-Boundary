# Self-Design in Active Inference: Introducing Markov Blanket Engineering

Luca M. Possati, University of Twente

This repository contains the code and the stored results behind every simulation, numerical check and data figure of the paper.

## Summary

In the free energy principle, a Markov blanket is the boundary that separates a system's internal states from the rest of the world; almost all formal treatments fix it in advance. The paper makes the blanket an object of active inference: *blanket engineering* combines detection, by which an agent infers which of its degrees of freedom currently act as its blanket, with inversion, by which it acts to realise a preferred blanket. A misplaced boundary imposes a free-energy floor, a predictive surcharge of at least the conditional mutual information across the boundary, and a thermodynamic price that no belief update, precision setting or model expansion removes. A boundary can be changed by tightening couplings, redrawing the partition or rewiring sensors; a single structure-level objective selects among these operations, and its outcome must be verified on held-out data. Changing the boundary pays only net of an Occam cost and inside a structural horizon that the paper bounds from both sides and tests. The exact results hold for linear-Gaussian couplings; beyond that class the behaviour is characterised numerically and in minimal models.

## Simulations

| | Simulation | Main scripts (in `code/`) |
|---|---|---|
| 1 | **Gaussian fields**: breached and re-engineered blankets in a chain and in random sparse Gaussian fields | `sim1_gaussian_fields.py` |
| 2 | **Slow flow and emergence**: anti-Hebbian tightening, redrawing, Occam cost of relabelling, binary (Ising) systems; implementable tightening (Prop. 8) and the rigidification criterion (Prop. 11) | `sim2_emergence.py`, `implementable_tightening.py`, `analyze_implementable_tightening.py`, `rigidification_criterion.py`, `make_sim2_systems.py`, `independent_checks.py` |
| 3 | **Inversion and verified realisation**: inversion with a DMBD-style detector, verified realisation (Prop. 1), three-tier certification, and the comparison with the original DMBD code of Beck & Ramstead (2025) | `sim3_inversion.py`, `sim3_figure.py`, `sim3_flat_prior.py`, `mini_dmbd.py`, `sim3_verified_realisation.py`, `sim3_vr_postprocess.py`, `sim3_tiered_certification.py`, `sim3_tiered_postprocess.py`, `sim3_figures.py`, `sim3_original_dmbd/`, `original_dmbd/` |
| 4 | **Foraging (main example)**: fixed (FB), adaptive-precision (PA), random (RND), blanket-engineering (BE) and oracle (OR) agents; information-gain and bandit baselines at matched volatility; tuned baselines; **4b** switching volatility with hierarchical hazard inference (Prop. 10) | `sim4_foraging_agents.py` (reference agent module), `sim4_run.py`, `sim4_figures.py`, `sim4_calibration.py`, `sim4/sim4_agents_reimpl.py` (independent re-implementation), `sim4/sim4_validate.py`, `sim4/sim4_baselines.py`, `sim4/sim4_strengthened.py`, `sim4/sim4_strengthened_figure.py` |
| 5 | **Pavilion**: a building envelope on a heat-conducting lattice in random weather | `sim5_pavilion.py` (model), `sim5_run.py`, `sim5_figures.py`, `sim5/` (protocol, driver, analyses), `figures/fig_sim5_pavilion.py` |
| 6 | **Closed loop: tightening vs redrawing**, a detection–inversion–verification loop in which the two operations are complementary, including the variant with **costed access** to structural observations (scripts keep the prefix `sim7_`) | `sim7_redrawing_indispensable.py`, `sim7b_costed_access.py`, `figures/fig_sim6_loop.py`, `figures/fig_sim6_costed.py`; results in `sim6/` |

**Theory checks**: `theory/check_selfevidencing.py` (Prop. 5, Cor. 3), `theory/check_exchange_rate.py` (Thm 4, Cor. 4), `strengthening_checks.py` (Prop. 3, Lemma 4, Thms 1(iv) and 2, Prop. 9, controlled test of the structural horizon, Thm 5), `audit/` (independent checks of Lemma 9, Props. 1, 8 and 11 and of the horizon test).
**Thermodynamics** (Prop. 7, Remark 4, Section 7.2.2): `thermodynamics/thermo_measured.py`, `thermodynamics/an_thermo.py`.
**Non-Gaussian dichotomy** (Section 5, Prop. 6): `nongaussian/` (Ising and Langevin systems, Gaussian reference, fusion check, summary and figure).

## Repository layout

```
README.md, CITATION.cff, LICENSE, CHANGELOG.md
requirements.txt                core dependencies (tested versions)
requirements-optional.txt       PDF tooling and PyTorch (original DMBD comparison only)
run_fast.sh                     fast tier: analyses, checks and figures from stored results (about 5-10 min, one core)
run_full.sh                     full tier: all simulation studies (hours; see runtimes)
results/                        stored results of the Simulation 1-5 reference scripts and of strengthening_checks.py;
                                results/README.md lists every stored result file of the repository
figs/                           figures written by run_fast.sh (not tracked)
code/
  paths.py                      output locations (ETB_RESDIR, ETB_FIGDIR)
  compare_json.py               value-by-value comparison of a regenerated JSON file with the stored one
  sim1_*.py, sim2_*.py, sim3_*.py, sim4_*.py, sim5_*.py, mini_dmbd.py
                                Simulations 1-5 (reference scripts; write to results/)
  sim2_systems.json             the ten binary systems of Simulation 2 (written by make_sim2_systems.py)
  implementable_tightening.py, analyze_implementable_tightening.py, rigidification_criterion.py,
  make_sim2_systems.py, independent_checks.py, strengthening_checks.py
                                Simulation 2 extensions and numerical checks
  sim3_verified_realisation.py, sim3_vr_postprocess.py, sim3_tiered_certification.py,
  sim3_tiered_postprocess.py, sim3_figures.py
                                Simulation 3: verified realisation and certification (results in out/)
  out/                          stored results of the Simulation 3 verification and certification
  sim3_original_dmbd/           Simulation 3 with the original DMBD code: per-fit results, drivers, figure (zip)
  original_dmbd/                driver that repeats the Simulation 3 detection step inside pyDMBD
  sim4/                         Simulation 4 baselines, tuned baselines, Simulation 4b, validation of the re-implementation,
                                and their results
  sim5/                         Simulation 5 protocol, driver and analyses; results in sim5/out/
  sim7_redrawing_indispensable.py, sim7b_costed_access.py
                                Simulation 6 and its costed-access variant
  sim6/                         Simulation 6 results (file names keep the prefix sim7_)
  theory/, thermodynamics/, nongaussian/, audit/
                                theory checks, thermodynamic price, non-Gaussian dichotomy, independent checks
  figures/                      figure style (paper_style.py), figure scripts, TikZ sources, plotted values
```

A detailed map from each script to the result of the paper that it supports is in [`code/README.md`](code/README.md).

## Figures

Figure files carry the names used in the paper. "Fast" means regenerated by `run_fast.sh` from stored results (or from a re-run of a few seconds to about a minute); "full" means that the inputs are produced by `run_full.sh`.

| Figure | Script | Data | Regenerable? |
|---|---|---|---|
| fig_agents, fig_routes | `figures/fig_agents.tex`, `figures/fig_routes.tex` (TikZ, standalone) | none | yes (`pdflatex`) |
| fig_sim1 | `figures/rerun_sims.py sim1` + `figures/make_figures.py` | re-run of `sim1_gaussian_fields.py` (seed 7) | yes, fast |
| fig_sim2 | `figures/rerun_sims.py sim2` + `figures/make_figures.py` | re-run of `sim2_emergence.py` (seed 3) | yes, fast |
| fig_rigidification | `rigidification_criterion.py all` | parts A and B computed; part C needs `sim2_systems.json` (`make_sim2_systems.py`) | full |
| fig_implementable_tightening | no plotting script in this repository | `implementable_tightening.py` + `analyze_implementable_tightening.py` | numbers: full; figure: no |
| fig_homeostasis | no plotting script in this repository | numbers printed by `strengthening_checks.py` (`results/strengthening_checks.json`) | numbers: fast; figure: no |
| fig_dichotomy_nongaussian | `nongaussian/dichotomy_figure.py` | `nongaussian/dichotomy_summary.json`, `dichotomy_ising_results.json`, `fusion_ray_check.json` | yes, fast |
| fig_thermo_measured | no plotting script in this repository | `thermodynamics/thermo_measured_results.json` | numbers: fast; figure: no |
| fig_sim3_breach | `figures/make_figures.py` | `results/inversion_results.json` | yes, fast |
| fig_sim3_verified, fig_sim3_tiered | `sim3_figures.py` | `out/sim3_vr_*.json`, `out/sim3_tiered*.json` | yes, fast |
| fig_sim3_original_dmbd | `make_figure.py` in `sim3_original_dmbd/sim3_original_dmbd_package.zip` | per-fit results in the zip, `results/flat_prior_results.json` | yes, fast |
| fig_sim4_run | `figures/rerun_sims.py sim4trace` + `figures/make_figures.py` | re-run of `run_condition(200, 1.0, [0], 1500)` of `sim4_foraging_agents.py` | yes, fast |
| fig_sim4_summary, fig_sim4_phase | `figures/plot_sim4_summary_phase.py` | `figures/figure_values.json` (from `results/sim4_summary.json`) | yes, fast |
| fig_horizon | `figures/plot_fig_horizon.py` | `figures/fig_horizon_values.json` (agrees with `results/strengthening_checks.json` to within 0.0004) | yes, fast |
| fig_sim4_strengthened | `sim4/sim4_strengthened_figure.py sim4 --fig` | `sim4/sim4_strengthened.json`, `sim4/sim4_strengthened_raw_runs.zip` | yes, fast |
| fig_sim4_baselines | no plotting script in this repository | `sim4/sim4_baselines.json`, `sim4/sim4_baselines_extra.json` | numbers: fast; figure: no |
| fig_sim5_pavilion | `figures/fig_sim5_pavilion.py` | `sim5/out/sim5_runs.jsonl`, `sim5/out/sim5_summary.json` | yes, fast |
| fig_sim6_loop | `figures/fig_sim6_loop.py` | `sim6/sim7_results.json`, `sim6/sim7_runs.csv`, `sim6/sim7_timeline.json` | yes, fast |
| fig_sim6_costed | `figures/fig_sim6_costed.py` | `sim6/sim7b_results.json` | yes, fast |

All data figures use the shared palette of `code/figures/paper_style.py` (FB grey, PA orange, RND purple, BE dark blue, OR green) and are drawn at their printed size, so that text prints at 7 pt or larger.

## How to run

Requirements: Python 3.10 or later (tested with 3.11) and `pip install -r requirements.txt`. The optional packages in `requirements-optional.txt` are needed only for the PDF tools in `code/figures/` and for the original DMBD comparison.

```bash
./run_fast.sh                 # fast tier: about 5-10 minutes on one core; figures in figs/, log in figs/run_fast.log
./run_fast.sh --list          # list the steps; ./run_fast.sh theory horizon runs selected steps
ETB_WORKERS=4 ./run_full.sh   # full tier: every simulation study; overwrites the stored results
./run_full.sh --list          # list the sections; ./run_full.sh sim1 sim2 runs selected sections
```

The fast tier copies `code/` to a scratch directory, runs every analysis there and compares each regenerated JSON file with the stored one value by value (`code/compare_json.py`); nothing in the repository is overwritten. The full tier runs the simulation studies in place. Both scripts set `OMP_NUM_THREADS=1` (and the OpenBLAS, MKL, Accelerate and Numba equivalents): every parallel script uses a process pool whose size is read from `ETB_WORKERS` (default 3), and BLAS threads inside the workers would oversubscribe the cores. To write the reference scripts' outputs elsewhere, set `ETB_RESDIR` and `ETB_FIGDIR`.

### Runtimes

Wall-clock times on a laptop (Apple silicon). "1 core" steps are single-process; steps marked "pool" use `ETB_WORKERS` processes.

| Step | Runtime |
|---|---|
| `run_fast.sh`, all steps | about 4.5 min (1 core) |
| `theory/check_selfevidencing.py` / `theory/check_exchange_rate.py` | 77 s / 3 s (1 core) |
| `strengthening_checks.py` | 14 s (1 core) |
| `sim1_gaussian_fields.py` / `sim2_emergence.py` / `make_sim2_systems.py` | a few seconds / 65 s / 65 s (1 core) |
| `audit/sim4_controlled_repro.py` / `audit/membership_delay_check.py` | 39 s / 33 s (1 core) |
| `sim4/sim4_validate.py` / `sim4/sim4_baselines.py` / `sim4/sim4_baselines.py --extra` | 34 s / 2.9 min / 1.4 min (pool) |
| `sim7_redrawing_indispensable.py` / `sim7b_costed_access.py` (Simulation 6) | 2.0 min / 1.0 min (pool) |
| `sim5/sim5_driver.py` / `sim5/sim5_extra.py` | about 21 min / 11 min (pool of 8) |
| Simulation 1-5 reference scripts (`sim3_inversion.py` ... `sim5_run.py`) | 20-30 min (pool of 2) |
| `rigidification_criterion.py` parts A and B | about 8 min (2 cores) |
| `audit/prop11_rigid_check.py` | more than 10 min (1 core) |
| `sim4/sim4_strengthened.py`, `implementable_tightening.py`, `independent_checks.py`, `rigidification_criterion.py` part C, `thermodynamics/thermo_measured.py`, `nongaussian/dichotomy_ising.py`, `nongaussian/dichotomy_langevin.py` | not timed; the longest steps of the full tier |

## Status of stored results

All results reported in the paper are stored in the repository (a complete list of files is in [`results/README.md`](results/README.md)):

- Simulations 1-3: `results/`, `code/out/`, `code/sim3_original_dmbd/`;
- Simulation 4: `results/sim4_summary.json`, `results/sim4_calibration.json` (main condition, phase diagram, calibration), `code/sim4/sim4_baselines.json`, `sim4_baselines_extra.json` (matched-volatility baselines), `code/sim4/sim4_validation.json` (re-implemented vs reference agent module), `code/sim4/sim4_strengthened.json`, `sim4_strengthened_raw_runs.zip`, `sim4_theory_checks.json` (tuned baselines, Simulation 4b, Prop. 10);
- Simulation 5: `results/thermal_*.json` (reference runs of `sim5_run.py`), `code/sim5/out/` (runs, summary, results table, local search, optimised-layout robustness);
- Simulation 6: `code/sim6/` (`sim7_*` closed loop, `sim7b_*` costed access and break-even prices);
- theory checks, thermodynamic price, non-Gaussian dichotomy and independent checks: `code/theory/`, `code/thermodynamics/`, `code/nongaussian/`, `code/audit/`, `results/strengthening_checks.json`.

Two outputs are produced by `run_full.sh` and are not stored: implementable tightening (Prop. 8; `implementable_tightening_results.json`, `_summary.json`, `_records.npz`) and the 110-system rigidification study (`out/partA.json`, `partB.json`, `partC.json`; its ten Simulation 2 systems are stored in `code/sim2_systems.json`).

**Reproducibility.** The simulations reproduce their stored results exactly at the precision reported in the paper (bit for bit, or, for Simulation 2, up to differences of order 1e-10 in couplings that converge to zero), with one exception. In Simulation 5, runs that involve the BE agent depend on floating-point tie-breaking in discrete reconfiguration decisions, which can differ between platforms (for example, seed 13 of the main condition makes 27 or 28 moves). This can shift Simulation 5 summary percentages by up to about 0.3 percentage points.

**Note on Table 8 (Simulation 4).** The *Adaptation* column is the pooled median over all 945 regime changes, `pooled[agent].median_adapted` in `code/sim4/sim4_baselines.json`, followed by `n_adapted/n_changes`. The field `summary[agent].adapt_med` is a different statistic (the median of per-run medians, infinite when most runs never adapt) and is not the tabulated value.

## Comparison with the original DMBD code

Simulation 3 uses `code/mini_dmbd.py`, a simplified NumPy implementation of the core of dynamic Markov blanket detection. The comparison with the original PyTorch implementation of Beck & Ramstead (2025) is documented in `code/sim3_original_dmbd/README_sim3_original_dmbd.md`; its per-fit results and drivers are in `sim3_original_dmbd_package.zip`. To repeat the detection step inside pyDMBD:

```bash
git clone https://github.com/bayesianempirimancer/pyDMBD
pip install -r requirements-optional.txt
cp code/original_dmbd/run_original_dmbd.py code/sim3_inversion.py code/mini_dmbd.py code/paths.py pyDMBD/
cd pyDMBD && python run_original_dmbd.py
```

## Citation

Please cite the paper as indicated in [`CITATION.cff`](CITATION.cff).

## License

Code: MIT License (see `LICENSE`).
