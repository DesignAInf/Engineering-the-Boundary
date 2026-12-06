#!/usr/bin/env bash
# Full tier: every simulation study of the paper, run in place (stored results in results/ and code/ are overwritten).
# Runtimes are wall-clock times on a laptop; where marked (n workers) the step uses a process pool of ETB_WORKERS
# processes, so the time scales roughly with 1/ETB_WORKERS. The whole tier takes several hours.
#
# usage:  ./run_full.sh                  run all sections (sim1 sim2 sim3 sim4 sim5 sim6 theory)
#         ./run_full.sh <section> [...]  run selected sections;  ./run_full.sh --list
# env:    PYTHON (default python3), ETB_WORKERS (process-pool size used by every parallel script, default 3)
# Then:   ./run_fast.sh                  redraws every figure and re-checks the analyses
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg ETB_WORKERS="${ETB_WORKERS:-3}"
unset PYTHONSAFEPATH
PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")" && pwd)"; C="$ROOT/code"
export ETB_CODE="$C"
mkdir -p "$ROOT/figs" "$C/out"
say() { echo; echo "== $(date +%H:%M:%S) $*"; }

sec_sim1() {
  say "Simulation 1: Gaussian fields (seconds)";                     (cd "$C" && "$PY" sim1_gaussian_fields.py)
}
sec_sim2() {
  say "Simulation 2: tightening, redrawing, Occam cost, Ising (about 1 min)"; (cd "$C" && "$PY" sim2_emergence.py)
  say "Simulation 2: the ten Ising systems -> sim2_systems.json (about 1 min)"; (cd "$C" && "$PY" make_sim2_systems.py)
  say "Prop. 11: rigidification criterion, parts A, B, C (A+B about 8 min on 2 cores; C not timed) -> out/part*.json"
  (cd "$C" && "$PY" rigidification_criterion.py all 100)
  say "Prop. 8: implementable tightening (needs numba; not timed)"
  (cd "$C" && "$PY" implementable_tightening.py && "$PY" analyze_implementable_tightening.py)
  say "Independent checks incl. descent on h(B)+Delta, 100 systems (not timed)"; (cd "$C" && "$PY" independent_checks.py)
}
sec_sim3() {
  say "Simulation 3: inversion with the NumPy detector (n workers)"
  (cd "$C" && "$PY" sim3_inversion.py && "$PY" sim3_figure.py && "$PY" sim3_flat_prior.py)
  say "Simulation 3: verified realisation and three-tier certification (n workers) -> out/"
  (cd "$C" && "$PY" sim3_verified_realisation.py && "$PY" sim3_vr_postprocess.py \
           && "$PY" sim3_tiered_certification.py && "$PY" sim3_tiered_postprocess.py)
  echo "   The comparison with the original DMBD code needs PyTorch and pyDMBD; see code/sim3_original_dmbd/README_sim3_original_dmbd.md"
}
sec_sim4() {
  say "Simulation 4: main condition, phase diagram, calibration (n workers)"
  (cd "$C" && "$PY" sim4_run.py && "$PY" sim4_figures.py && "$PY" sim4_calibration.py)
  say "Simulation 4: re-implemented agent module vs reference module, 25 worlds (about 35 s, n workers)"
  (cd "$C" && "$PY" sim4/sim4_validate.py sim4_foraging_agents.py sim4/sim4_agents_reimpl.py sim4/sim4_validation.json)
  say "Simulation 4: matched-volatility baselines (about 3 min, n workers) and extra grid (about 1.5 min)"
  (cd "$C" && "$PY" sim4/sim4_baselines.py sim4 && "$PY" sim4/sim4_baselines.py sim4 --extra)
  say "Simulation 4: tuned baselines and Simulation 4b, switching volatility (not timed, n workers)"
  rm -rf "$C/sim4/strengthened_run"; mkdir -p "$C/sim4/strengthened_run"
  (cd "$C" && "$PY" sim4/sim4_strengthened.py sim4/strengthened_run | tee sim4/strengthened_run/run.log)
  cp "$C/sim4/strengthened_run/sim4_strengthened.json" "$C/sim4/"
  (cd "$C/sim4/strengthened_run" && rm -f ../sim4_strengthened_raw_runs.zip && zip -q ../sim4_strengthened_raw_runs.zip phase_*.json run.log)
  say "Prop. 10 checks -> sim4/sim4_theory_checks.json (n workers)"; (cd "$C" && "$PY" sim4/sim4_strengthened_figure.py sim4)
  say "Membership delay and controlled horizon test (about 1 min)"
  (cd "$C/audit" && "$PY" membership_delay_check.py && "$PY" sim4_controlled_repro.py)
}
sec_sim5() {
  say "Simulation 5: reference runs of sim5_run.py (n workers)"
  (cd "$C" && "$PY" sim5_run.py && "$PY" sim5_run.py --fixed-horizon && "$PY" sim5_figures.py)
  say "Simulation 5: protocol (about 21 min with 8 workers) and optimised-layout robustness (about 11 min with 8 workers)"
  (cd "$C" && "$PY" sim5/sim5_driver.py sim5/out && "$PY" sim5/sim5_extra.py sim5/out)
  say "Simulation 5: statistics and tables (seconds)"
  (cd "$C" && "$PY" sim5/sim5_analysis.py sim5/out && "$PY" sim5/sim5_extra_analysis.py sim5/out)
}
sec_sim6() {
  say "Simulation 6: closed loop, tightening vs redrawing (about 2 min, n workers) -> code/sim6/sim7_*"
  (cd "$C/sim6" && "$PY" ../sim7_redrawing_indispensable.py)
  say "Simulation 6: costed access (about 1 min, n workers) and break-even prices -> code/sim6/sim7b_*"
  (cd "$C/sim6" && "$PY" ../sim7b_costed_access.py && "$PY" ../sim7b_costed_access.py --breakeven)
}
sec_theory() {
  say "Thermodynamic price: measured diffusions (not timed)";        (cd "$C/thermodynamics" && "$PY" thermo_measured.py && "$PY" an_thermo.py)
  say "Non-Gaussian dichotomy: Ising and Langevin systems, Gaussian reference, fusion (not timed, n workers)"
  (cd "$C/nongaussian" && "$PY" dichotomy_ising.py && "$PY" dichotomy_langevin.py && "$PY" dichotomy_gaussian_reference.py \
                       && "$PY" fusion_check.py && "$PY" an_dichotomy.py)
  say "Theory checks (about 1.5 min)";  (cd "$C/theory" && "$PY" check_exchange_rate.py && "$PY" check_selfevidencing.py)
  say "Horizon test and numerical checks (about 15 s)"; (cd "$C" && "$PY" strengthening_checks.py)
  say "Independent checks (Lemma 9, Props. 1, 8, 11; prop11_rigid_check.py takes more than 10 min)"
  (cd "$C/audit" && "$PY" lemma3_cusum_check.py && "$PY" prop9_identities_check.py && "$PY" prop1_certification_mc.py \
                 && "$PY" prop9_sa_check.py 20000 && "$PY" prop9_sa_check.py && "$PY" prop11_rigid_check.py)
}

ALL="sim1 sim2 sim3 sim4 sim5 sim6 theory"
if [ "${1:-}" = "--list" ]; then echo "$ALL"; exit 0; fi
T0=$(date +%s)
for s in ${*:-$ALL}; do "sec_$s"; done
echo; echo "full tier finished in $(( $(date +%s) - T0 )) s; run ./run_fast.sh to redraw the figures and re-check the analyses"
