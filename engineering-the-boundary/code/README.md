# Code for "Self-Design in Active Inference: Introducing Markov Blanket Engineering"

Every script below runs from a clone of this repository with the packages of `requirements.txt`. Scripts in sub-folders find the modules of `code/` themselves; the environment variable `ETB_CODE` overrides the location of `code/` where a script imports from it. Parallel scripts use a process pool of `ETB_WORKERS` processes (default 3); set `OMP_NUM_THREADS=1` when running them by hand (`run_fast.sh` and `run_full.sh` do this). Numbering of results follows the paper.

## Script → result of the paper

| Folder / file | Result in the paper | Stored output |
|---|---|---|
| `paths.py` | output locations of the Simulation 1-5 reference scripts (`ETB_RESDIR`, `ETB_FIGDIR`) | |
| `compare_json.py` | value-by-value comparison of a regenerated JSON file with the stored one (used by `run_fast.sh`) | |
| `sim1_gaussian_fields.py` | Simulation 1 | `results/sim1_summary.json` |
| `sim2_emergence.py` | Simulation 2: tightening (Thm 1), redrawing, Occam cost (Lemma 8), binary systems | `results/emergence_summary.json` |
| `make_sim2_systems.py` | the ten binary systems of Simulation 2, input of `rigidification_criterion.py` part C | `sim2_systems.json` |
| `rigidification_criterion.py` | Prop. 11 (rigidification), Simulation 2 binary systems (110 systems), Fig. rigidification | written to `out/partA.json`, `partB.json`, `partC.json` |
| `implementable_tightening.py`, `analyze_implementable_tightening.py` | Prop. 8 (implementable anti-Hebbian tightening), Simulation 2 | written to `implementable_tightening_results.json`, `_summary.json`, `_records.npz` |
| `strengthening_checks.py` | Prop. 3 (predictive surcharge), Lemma 4 and Thms 1(iv), 2 (homeostatic tightening vs isolation), Prop. 9 (structural flow), controlled test of Thm 5 (structural horizon) | `results/strengthening_checks.json` |
| `independent_checks.py` | binary example of Section 3.1, Lemma 1(b), Thm 1(i), Simulations 1-2, descent on h(B)+Δ without boundary homeostasis (Thm 2; "89 of 100") | printed |
| `theory/check_selfevidencing.py` | Prop. 5, Cor. 3 (self-evidencing implies tightening; prediction-error rule) | `theory/check_selfevidencing.json` |
| `theory/check_exchange_rate.py` | Thm 4 (exchange rate between tightening and redrawing), Cor. 4, Simulation 6 exact values | `theory/check_exchange_rate.json` |
| `thermodynamics/thermo_measured.py`, `an_thermo.py` | Prop. 7 (measured price of factorisation), Remark 4, Section 7.2.2 (thermodynamic price) | `thermodynamics/thermo_measured_results.json` |
| `nongaussian/dichotomy_ising.py`, `dichotomy_langevin.py`, `dichotomy_gaussian_reference.py`, `fusion_check.py`, `an_dichotomy.py`, `dichotomy_figure.py` | Section 5, non-Gaussian dichotomy, Prop. 6 (fusion); `dichotomy_ising_HBX.json` = descent on h(B,X) without homeostat (`RUN_OBJS=HBX_free`) | `nongaussian/*.json` |
| `sim3_inversion.py`, `sim3_figure.py`, `sim3_flat_prior.py`, `mini_dmbd.py` | Simulation 3: inversion with a DMBD-style detector | `results/inversion_*.json`, `results/flat_prior_results.json` |
| `sim3_verified_realisation.py`, `sim3_vr_postprocess.py` | Prop. 1, Definition 4, Simulation 3 (verified realisation) | `out/sim3_vr_results.json`, `sim3_vr_summary.json`, `sim3_vr_post.json` |
| `sim3_tiered_certification.py`, `sim3_tiered_postprocess.py` | Definition 4(iii), Remark 6, Simulation 3 (three-tier certification) | `out/sim3_tiered.json`, `sim3_tiered_post.json` |
| `sim3_figures.py` | Figs. fig_sim3_verified, fig_sim3_tiered | |
| `sim3_original_dmbd/` | Simulation 3 with the original pyDMBD code (commit e058e9c) and controls | `sim3_original_dmbd_results.json`, per-fit results in `sim3_original_dmbd_package.zip` |
| `original_dmbd/run_original_dmbd.py` | repeats the Simulation 3 detection step inside pyDMBD | |
| `sim4_foraging_agents.py` | Simulation 4 world and the FB, PA, RND, BE, OR agents (reference agent module) | |
| `sim4_run.py`, `sim4_figures.py`, `sim4_calibration.py` | Simulation 4 main condition, phase diagram, horizon calibration | `results/sim4_summary.json`, `results/sim4_calibration.json` |
| `sim4/sim4_agents_reimpl.py` | independent re-implementation of the agent module, with switching volatility | |
| `sim4/sim4_validate.py` | agreement of the re-implementation with the reference module on 25 identical worlds | `sim4/sim4_validation.json` |
| `sim4/sim4_baselines.py` | Simulation 4: adaptive-sensor-selection baselines IG, IG-E, dTS and BE(β=0) at matched volatility; BE–IG grid (`--extra`) | `sim4/sim4_baselines.json`, `sim4/sim4_baselines_extra.json` |
| `sim4/sim4_strengthened.py`, `sim4_strengthened_figure.py` | Simulation 4 tuned baselines, Simulation 4b (switching volatility), Prop. 10 | `sim4/sim4_strengthened.json`, `sim4_strengthened_raw_runs.zip`, `sim4_theory_checks.json` |
| `sim5_pavilion.py` | Simulation 5 model (pavilion on a heat-conducting lattice) | |
| `sim5_run.py`, `sim5_figures.py` | Simulation 5 reference runs, Occam study of Section 7.4.1 | `results/thermal_*.json` |
| `sim5/sim5_protocol.py`, `sim5_driver.py`, `sim5_extra.py`, `sim5_analysis.py`, `sim5_extra_analysis.py` | Simulation 5: main condition, oracles, route restriction, local search, sweep, sensitivity, Occam study (see `sim5/README_sim5.txt`) | `sim5/out/` |
| `sim7_redrawing_indispensable.py` | Simulation 6, closed detection–inversion–verification loop (Simulation 6 files keep the prefix `sim7_`) | `sim6/sim7_results.json`, `sim7_runs.csv`, `sim7_grid.csv`, `sim7_timeline.json` |
| `sim7b_costed_access.py` | Simulation 6 with costed access to structural observations; `--breakeven`: break-even probe prices | `sim6/sim7b_results.json`, `sim7b_runs.csv`, `sim7b_grid.csv`, `sim7b_timeline.json`, `sim7b_breakeven.json` |
| `audit/lemma3_cusum_check.py` | independent check of Lemma 9 (CUSUM detection delay) | `audit/lemma3_cusum_check.json` |
| `audit/membership_delay_check.py` | Simulation 4 membership delay (Lemma 9 applied to the BE agent) | `audit/membership_delay_check.json` |
| `audit/prop1_certification_mc.py` | Prop. 1 parts (d)-(h), Remark 6 (finite-sample calibration of tier T2) | `audit/prop1_certification_mc.json` |
| `audit/prop9_identities_check.py`, `audit/prop9_sa_check.py` | Prop. 8 (implementable tightening): identities and stochastic-approximation check | `audit/prop9_*.json` |
| `audit/prop11_rigid_check.py` | Prop. 11 | `audit/prop11_rigid_check.json` |
| `audit/sim4_controlled_repro.py` | controlled horizon test of Thm 5 (re-run of `strengthening_checks.runM`) and resets by false alarms | `audit/sim4_controlled_repro.json` |
| `figures/paper_style.py` | shared palette and print-size style of all figures | |
| `figures/rerun_sims.py`, `figures/make_figures.py` | Figs. fig_sim1, fig_sim2, fig_sim3_breach, fig_sim4_run (and the values behind fig_sim4_summary, fig_sim4_phase) | `figures/figure_values.json` |
| `figures/plot_sim4_summary_phase.py` | Figs. fig_sim4_summary, fig_sim4_phase | |
| `figures/plot_fig_horizon.py`, `figures/extract_fig_horizon_values.py` | Fig. fig_horizon (Thm 5 controlled test) | `figures/fig_horizon_values.json` |
| `figures/fig_sim5_pavilion.py` | Fig. fig_sim5_pavilion (Simulation 5) | |
| `figures/fig_sim6_loop.py`, `figures/fig_sim6_costed.py` | Figs. fig_sim6_loop, fig_sim6_costed (Simulation 6) | |
| `figures/fig_agents.tex`, `figures/fig_routes.tex` | Figs. 1-2 (TikZ, standalone) | |
| `figures/verify_pdfs.py` | text-layer check of the figure PDFs (needs pymupdf, pypdf) | |

The prefixes `lemma3_` and `prop9_` of four audit files and `sim7_` of the Simulation 6 files are file names only; the table gives the result each file belongs to.
