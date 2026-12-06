#!/usr/bin/env bash
# Fast tier: every analysis, theory check and figure that can be produced from the stored results,
# plus the three short simulation re-runs that the Simulation 1, 2 and 4 figures need.
# About 6-10 minutes on one core. Nothing in code/ or results/ is overwritten: the code tree is copied to a
# scratch directory, every script runs there, and each regenerated JSON file is compared with the stored one.
#
# usage:  ./run_fast.sh                 run all steps
#         ./run_fast.sh <step> [...]    run selected steps (names listed by ./run_fast.sh --list)
# env:    PYTHON (default python3), ETB_WORKERS (default 3), FIGS (default ./figs), KEEP_SCRATCH=1
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg ETB_WORKERS="${ETB_WORKERS:-3}"
unset PYTHONSAFEPATH
PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
STORED="$ROOT/code"
FIGS="${FIGS:-$ROOT/figs}"; mkdir -p "$FIGS"
SCR="$(mktemp -d "${TMPDIR:-/tmp}/etb_fast.XXXXXX")"
cp -R "$STORED" "$SCR/code"; mkdir -p "$SCR/results" "$SCR/simfigs" "$SCR/data"
cp "$ROOT"/results/*.json "$SCR/results/"
S="$SCR/code"
export ETB_CODE="$S" ETB_RESDIR="$SCR/results" ETB_FIGDIR="$SCR/simfigs"
LOGF="$FIGS/run_fast.log"; : > "$LOGF"
FAILED=()

cmpj() {  # stored new
  "$PY" "$STORED/compare_json.py" "$1" "$2" | tee -a "$LOGF" || FAILED+=("$(basename "$2")")
}
run() {   # label, then command
  local label="$1"; shift
  local t0=$(date +%s)
  echo "== $label" | tee -a "$LOGF"
  if "$@" >> "$LOGF" 2>&1; then echo "   ok ($(( $(date +%s) - t0 )) s)" | tee -a "$LOGF"
  else echo "   FAILED ($(( $(date +%s) - t0 )) s), see $LOGF" | tee -a "$LOGF"; FAILED+=("$label"); fi
}

# ------------------------------------------------------------------ steps
step_theory() {             # Prop. 5, Cor. 3, Thm 4, Cor. 4 (about 75 s)
  run "theory/check_exchange_rate.py" bash -c "cd '$S/theory' && '$PY' check_exchange_rate.py"
  cmpj "$STORED/theory/check_exchange_rate.json" "$S/theory/check_exchange_rate.json"
  run "theory/check_selfevidencing.py" bash -c "cd '$S/theory' && '$PY' check_selfevidencing.py"
  cmpj "$STORED/theory/check_selfevidencing.json" "$S/theory/check_selfevidencing.json"
}
step_horizon() {            # Prop. 3, Lemma 4, Thms 1(iv), 2, Prop. 9, Thm 5 controlled test (about 15 s)
  run "strengthening_checks.py" "$PY" "$S/strengthening_checks.py"
  cmpj "$ROOT/results/strengthening_checks.json" "$SCR/results/strengthening_checks.json"
}
step_thermo() {             # Prop. 7, Remark 4, Section 7.2.2 (about 6 s; prints the appendix numbers)
  run "thermodynamics/an_thermo.py" bash -c "cd '$S/thermodynamics' && '$PY' an_thermo.py"
}
step_nongauss() {           # non-Gaussian dichotomy, Prop. 6 (about 1 s)
  run "nongaussian/an_dichotomy.py" bash -c "cd '$S/nongaussian' && '$PY' an_dichotomy.py"
  cmpj "$STORED/nongaussian/dichotomy_summary.json" "$S/nongaussian/dichotomy_summary.json"
}
step_audit() {              # independent checks: Lemma 9, Prop. 8 identities, Thm 5 controlled test
  run "audit/lemma3_cusum_check.py" bash -c "cd '$S/audit' && '$PY' lemma3_cusum_check.py"
  cmpj "$STORED/audit/lemma3_cusum_check.json" "$S/audit/lemma3_cusum_check.json"
  run "audit/prop9_identities_check.py" bash -c "cd '$S/audit' && '$PY' prop9_identities_check.py"
  cmpj "$STORED/audit/prop9_identities_check.json" "$S/audit/prop9_identities_check.json"
  run "audit/sim4_controlled_repro.py" bash -c "cd '$S/audit' && '$PY' sim4_controlled_repro.py"
  cmpj "$STORED/audit/sim4_controlled_repro.json" "$S/audit/sim4_controlled_repro.json"
}
step_membership() {         # Sim 4 membership delay (Lemma 9 / Thm 5 discussion)
  run "audit/membership_delay_check.py" bash -c "cd '$S/audit' && '$PY' membership_delay_check.py"
  cmpj "$STORED/audit/membership_delay_check.json" "$S/audit/membership_delay_check.json"
}
step_sim6_breakeven() {     # Sim 6 costed access: break-even probe prices (about 1 s)
  run "sim7b_costed_access.py --breakeven" bash -c "cd '$S/sim6' && '$PY' ../sim7b_costed_access.py --breakeven"
  cmpj "$STORED/sim6/sim7b_breakeven.json" "$S/sim6/sim7b_breakeven.json"
}
step_sim5_analysis() {      # Sim 5 statistics and optimised-layout tables from the stored runs (a few seconds)
  run "sim5/sim5_analysis.py" "$PY" "$S/sim5/sim5_analysis.py" "$S/sim5/out"
  cmpj "$STORED/sim5/out/sim5_summary.json" "$S/sim5/out/sim5_summary.json"
  run "sim5/sim5_extra_analysis.py" "$PY" "$S/sim5/sim5_extra_analysis.py" "$S/sim5/out"
  cmpj "$STORED/sim5/out/sim5_optlayout_summary.json" "$S/sim5/out/sim5_optlayout_summary.json"
}
step_figs_sims() {          # fig_sim1, fig_sim2, fig_sim3_breach, fig_sim4_run (about 100 s: sim1 and sim2 re-runs)
  run "figures/rerun_sims.py sim1" "$PY" "$S/figures/rerun_sims.py" "$S" sim1 "$SCR/data/sim1.pkl"
  run "figures/rerun_sims.py sim2" "$PY" "$S/figures/rerun_sims.py" "$S" sim2 "$SCR/data/sim2.pkl"
  run "figures/rerun_sims.py sim4trace" "$PY" "$S/figures/rerun_sims.py" "$S" sim4trace "$SCR/data/sim4trace.pkl"
  cmpj "$ROOT/results/sim1_summary.json" "$SCR/results/sim1_summary.json"
  "$PY" "$STORED/compare_json.py" "$ROOT/results/emergence_summary.json" "$SCR/results/emergence_summary.json" 1e-4 1e-9 | tee -a "$LOGF" \
      || FAILED+=("emergence_summary.json")
  run "figures/make_figures.py" "$PY" "$S/figures/make_figures.py" "$ROOT/results" "$SCR/data" "$FIGS"
  for k in fig_sim1 fig_sim2 fig_sim3_breach fig_sim4_run fig_sim4_summary fig_sim4_phase; do
    "$PY" - "$STORED/figures/figure_values.json" "$FIGS/figure_values.json" "$k" >> "$LOGF" 2>&1 <<'EOF' || FAILED+=("plotted values $k")
import json, sys
sys.path.insert(0, sys.argv[1].rsplit("/figures/", 1)[0])
from compare_json import flat
a = dict(flat(json.load(open(sys.argv[1]))[sys.argv[3]])); b = dict(flat(json.load(open(sys.argv[2]))[sys.argv[3]]))
bad = [k for k in a if not (a[k] == b.get(k) or (isinstance(a[k], float) and abs(a[k] - b.get(k, 1e300)) <= 1e-9 * max(1, abs(a[k]))))]
print(sys.argv[3], "plotted values:", "MATCH" if not bad else "DIFFER %s" % bad[:3]); sys.exit(1 if bad else 0)
EOF
  done
}
step_figs_stored() {        # figures drawn from stored results only (a few seconds each)
  run "figures/plot_fig_horizon.py" "$PY" "$S/figures/plot_fig_horizon.py" "$FIGS"
  run "figures/plot_sim4_summary_phase.py" "$PY" "$S/figures/plot_sim4_summary_phase.py" "$FIGS"
  run "sim3_figures.py" "$PY" "$S/sim3_figures.py" "$FIGS"
  run "nongaussian/dichotomy_figure.py" "$PY" "$S/nongaussian/dichotomy_figure.py" "$FIGS"
  run "sim4/sim4_strengthened_figure.py --fig" bash -c "'$PY' '$S/sim4/sim4_strengthened_figure.py' '$S/sim4' --fig && cp '$S/sim4/fig_sim4_strengthened.pdf' '$S/sim4/fig_sim4_strengthened.png' '$FIGS/'"
  run "sim3_original_dmbd make_figure.py" bash -c "mkdir -p '$SCR/dmbd' && cd '$SCR/dmbd' && unzip -q -o '$S/sim3_original_dmbd/sim3_original_dmbd_package.zip' && EBCODE='$S' EBRES='$SCR/dmbd/results' '$PY' make_figure.py && cp fig_sim3_original_dmbd.pdf '$FIGS/'"
  run "figures/fig_sim6_loop.py" "$PY" "$S/figures/fig_sim6_loop.py" "$S/sim6" "$FIGS"
  run "figures/fig_sim6_costed.py" "$PY" "$S/figures/fig_sim6_costed.py" "$S/sim6" "$FIGS"
  run "figures/fig_sim5_pavilion.py" "$PY" "$S/figures/fig_sim5_pavilion.py" "$S/sim5/out" "$FIGS"
}

ALL="theory horizon thermo nongauss audit membership sim6_breakeven sim5_analysis figs_sims figs_stored"
if [ "${1:-}" = "--list" ]; then echo "$ALL"; exit 0; fi
STEPS="${*:-$ALL}"
T0=$(date +%s)
for s in $STEPS; do "step_$s"; done
echo
echo "fast tier finished in $(( $(date +%s) - T0 )) s; figures in $FIGS; log in $LOGF" | tee -a "$LOGF"
[ "${KEEP_SCRATCH:-0}" = "1" ] && echo "scratch kept: $SCR" || rm -rf "$SCR"
if [ ${#FAILED[@]} -gt 0 ]; then echo "FAILED: ${FAILED[*]}" | tee -a "$LOGF"; exit 1; fi
echo "all steps passed" | tee -a "$LOGF"
