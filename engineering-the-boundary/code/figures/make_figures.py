"""Figures fig_sim1.pdf, fig_sim2.pdf, fig_sim3_breach.pdf and fig_sim4_run.pdf of the paper, drawn from data only,
in the shared palette of paper_style.py and at their printed size (include width x 16 cm text width), so that
all text prints at 7 pt or larger.

Data sources:
  fig_sim1         Simulation 1  rerun of code/sim1_gaussian_fields.py (seed 7)       -> <data_dir>/sim1.pkl
  fig_sim2         Simulation 2  rerun of code/sim2_emergence.py (seed 3)             -> <data_dir>/sim2.pkl
  fig_sim3_breach  Simulation 3  stored results/inversion_results.json
  fig_sim4_run     Simulation 4  rerun of run_condition(200, 1.0, [0], 1500) of code/sim4_foraging_agents.py
                                                                                  -> <data_dir>/sim4trace.pkl
The pickles are written by figures/rerun_sims.py (single core: sim1 ~20 s, sim2 ~80 s, sim4trace <1 s).
The values behind fig_sim4_summary.pdf and fig_sim4_phase.pdf (results/sim4_summary.json) are also logged;
those two figures are drawn by plot_sim4_summary_phase.py from figures/figure_values.json.
Every plotted value is written to <out_dir>/figure_values.json.

usage: python make_figures.py <results_dir> <data_dir> <out_dir> [sim1 sim2 sim3_breach sim4_run sim4_values]
"""
import os, sys, json, pickle
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paper_style as PS

RES, DATA, OUT = [a.rstrip("/") + "/" for a in sys.argv[1:4]]
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ shared style
BASE, SEC, TICK = 8, 7, 7          # printed sizes in pt (titles/labels, legends/annotations, ticks)
PS.apply(sizes=(BASE, SEC, TICK))
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.compression": 9,
                     "savefig.bbox": None})   # exact printed size: the PDF width equals the include width
TW = PS.TEXTWIDTH_IN               # 16 cm text width in inches
COL = dict(PS.PAL, grey="#8c8c8c", incl=PS.PAL["OR"], excl=PS.PAL["RND"])

def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left")

def save(fig, name):
    fig.savefig(OUT + name + ".pdf", metadata={"Title": None, "Author": None, "Subject": None,
                                               "Keywords": None, "Creator": None, "Producer": None})
    fig.savefig(OUT + name + ".png", dpi=200)
    plt.close(fig)

LOG = {}

# ================================================================== fig_sim1: Simulation 1
def fig_sim1():
    d = pickle.load(open(DATA + "sim1.pkl", "rb"))
    eps, fixed, eng = d["eps_grid"], np.array(d["fixed"]), np.array(d["eng"])
    gfix, geng = d["gfix"], d["geng"]
    aff = gfix[gfix > 1e-6]
    fig, ax = plt.subplots(1, 2, figsize=(0.85 * TW, 2.5))
    ax[0].plot(eps, fixed, color=COL["FB"], lw=1.8, label=r"fixed blanket $\omega_0=\{4,8\}$")
    ax[0].plot(eps, eng, color=COL["BE"], lw=1.8, ls="--", label="engineered blanket")
    ax[0].set_xlabel("leak strength $\\varepsilon$\n(exterior node 1 $\\leftrightarrow$ interior node 6)")
    ax[0].set_ylabel("factorisation gap $\\Delta(\\omega)$\n[nats $=k_BT$ units]")
    ax[0].legend(loc="upper left")
    ax[0].set_title("Chain with a long-range leak")
    bins = np.linspace(0, aff.max(), 30)
    ax[1].hist(aff, bins=bins, color=COL["FB"], alpha=0.85, label="fixed blanket")
    ax[1].axvline(geng.max(), color=COL["BE"], ls="--", lw=1.8, label="engineered (all trials)")
    ax[1].set_xlabel(r"$\Delta(\omega)$ after environmental change [nats]")
    ax[1].set_ylabel("number of affected systems")
    ax[1].legend(loc="upper right")
    ax[1].set_title("Random GMRFs:\n%d/%d blankets breached" % (len(aff), len(gfix)))
    for a, s in zip(ax, "ab"): letter(a, s)
    fig.tight_layout(w_pad=1.2); save(fig, "fig_sim1")
    sw = [e for e, f, g in zip(eps, fixed, eng) if abs(f - g) > 1e-12]
    LOG["fig_sim1"] = {"gap_fixed_at_eps0.4": float(fixed[-1]), "first_eps_engineered_differs": float(sw[0]) if sw else None,
                        "chosen_blanket_eps0.3": [int(v) for v in d["chosen"][30]], "n_trials": int(len(gfix)),
                        "n_breached": int(len(aff)), "frac_breached": float(len(aff) / len(gfix)),
                        "mean_gap_breached": float(aff.mean()), "max_engineered_gap": float(geng.max()),
                        "blanket_size_before_after": [float(np.mean([r["nB0"] for r in d["res"]])), float(np.mean([r["nB1"] for r in d["res"]]))],
                        "max_excl_incl_discrepancy": float(max(r["excl_err"] for r in d["res"]))}

# ================================================================== fig_sim2: Simulation 2
def fig_sim2():
    d = pickle.load(open(DATA + "sim2.pkl", "rb"))
    fig, axs = plt.subplots(2, 2, figsize=(0.84 * TW, 4.0)); ax = list(axs.ravel())
    for c in d["curves"]:
        ax[0].semilogy(c["ts"], c["V"] / c["V"][0], color=COL["BE"], lw=0.9, alpha=0.85)
        ax[0].semilogy(c["ts"], np.exp(-c["rate"] * c["ts"]), color=COL["grey"], lw=0.6, ls=":")
    ax[0].set_xlabel(r"time $t$ (units of $1/\eta$)"); ax[0].set_ylabel(r"$V(t)/V(0)$; dotted: bound")
    ax[0].set_title("Full control"); ax[0].set_ylim(1e-10, 1.5)
    ax[1].semilogy(d["ts_p"], d["g_p"] + 1e-12, color=COL["FB"], lw=1.4)
    ax[1].axvline(40.0, color="k", ls=":", lw=0.8)
    ax[1].text(42, d["Dres"] * 1.6, "relabel", fontsize=SEC)
    ax[1].set_xlabel("time $t$"); ax[1].set_ylabel(r"gap $\Delta$ [nats]"); ax[1].set_ylim(1e-8, 1)
    ax[1].set_title("Partial control + relabel")
    lnO, med, ns = np.array(d["lnO"]), np.array(d["med"]), d["nstar"]
    ax[2].errorbar(lnO, med, yerr=[med - np.array([x[1] for x in ns]), np.array([x[2] for x in ns]) - med],
                   fmt="o", color=COL["BE"], ms=3, capsize=2, lw=0.9, label="median, IQR")
    ax[2].plot(d["xx"], d["pred_xx"], color=COL["FB"], lw=1.0, ls="--", label="prediction")
    ax[2].plot(d["xx"], np.polyval(d["slope"], d["xx"]), color=COL["BE"], lw=0.8, label="fit")
    ax[2].legend(loc="upper left", fontsize=SEC, handlelength=1.6)
    ax[2].set_xlabel(r"$\ln|\Omega|$ (breadth of structural prior)"); ax[2].set_ylabel(r"samples to relocate $n^\ast$")
    ax[2].set_title("Occam cost of relabelling")
    for name, col in [("inclusive", COL["incl"]), ("exclusive", COL["excl"])]:
        for q_, (tr, Jn) in enumerate(d["ising_traj"][name]):
            ax[3].semilogy(np.asarray(tr) + 1e-12, color=col, lw=0.8, alpha=0.85, label=name if q_ == 0 else None)
    ax[3].set_xlabel("iteration"); ax[3].set_ylabel("gap [nats]"); ax[3].set_title("Binary (Ising) systems")
    ax[3].legend(loc="center right", fontsize=SEC)
    for a, s in zip(ax, "abcd"): letter(a, s, dx=-0.17)
    fig.tight_layout(w_pad=2.0, h_pad=1.4); save(fig, "fig_sim2")
    fc = d["OUT"]["full_control"]; pc = d["OUT"]["partial_control"]; ir = d["ising_res"]
    LOG["fig_sim2"] = {"full_control_initial_gaps": [round(c["g0"], 3) for c in fc],
                        "full_control_final_gap_max": max(c["final_gap"] for c in fc),
                        "all_monotone": all(c["mono"] for c in fc), "all_pd": all(c["pd"] for c in fc),
                        "all_bound_ok": all(c["bound_ok"] for c in fc),
                        "partial_g0": pc["g0"], "plateau": pc["residual_gap"], "after_relabel": pc["after_relabel"], "final": pc["final"],
                        "nstar_median_by_Omega": dict(zip([2, 8, 32, 128, 512, 2048, 8192], [x[0] for x in ns])),
                        "slope": float(d["slope"][0]), "inv_gap": float(1 / (d["I0"] - d["I1"])),
                        "pred": d["pred"],
                        "ising_inclusive_decoupled": int(sum(x["JT"] < 0.05 for x in ir["inclusive"])),
                        "ising_exclusive_decoupled": int(sum(x["JT"] < 0.05 for x in ir["exclusive"])),
                        "ising_exclusive_final_gaps_nondecoupled": [round(x["gT"], 4) for x in ir["exclusive"] if x["JT"] >= 0.05],
                        "ising_exclusive_final_J_nondecoupled": [round(x["JT"], 2) for x in ir["exclusive"] if x["JT"] >= 0.05]}

# ================================================================== fig_sim3_breach: Simulation 3
def fig_sim3_breach():
    r = json.load(open(RES + "inversion_results.json"))
    d = defaultdict(list)
    for x in r: d[(tuple(x["shield"]), tuple(x["relabel"]))].append(x)
    opts = list(d.keys())
    br = {k: np.mean([x["breach"] for x in v]) for k, v in d.items()}
    cmi = {k: v[0]["cmi"] for k, v in d.items()}
    shield_opts = [k for k in opts if not k[1]]
    xs = np.array([cmi[k] for k in shield_opts]); ys = np.array([br[k] for k in shield_opts])
    rcorr = np.corrcoef(xs, ys)[0, 1]
    H = 1000.0; kappas = [1, 5, 10, 20, 50, 100, 200, 500]; choice = []
    for kap in kappas:
        G = {k: H * br[k] + kap * (len(k[0]) + len(k[1])) for k in opts}
        best = min(G, key=G.get); choice.append((kap, best, cmi[best]))
    none = d[((), ())]; best_k = choice[3][1]                       # kappa = 20
    b0 = np.mean([x["breach_leakers"] for x in none], 0); b1 = np.mean([x["breach_leakers"] for x in d[best_k]], 0)
    rec = [br[k] for k in opts if k[1]]
    fig, ax = plt.subplots(1, 3, figsize=(TW, 2.45))
    w = 0.38; xi = np.arange(4)
    ax[0].bar(xi - w / 2, b0, w, color=COL["FB"], label="no intervention")
    ax[0].bar(xi + w / 2, b1, w, color=COL["BE"], label=r"selected ($\kappa$=20)")
    ax[0].axhline(np.mean([x["breach_max_other"] for x in none]), color="k", ls=":", lw=0.8)
    ax[0].set_xticks(xi); ax[0].set_xticklabels(["0.1", "0.4", "0.8", "1.2"])
    ax[0].set_xlabel(r"leak strength $\varepsilon$"); ax[0].set_ylabel("breach [nats/step]")
    ax[0].set_ylim(0, 0.72); ax[0].legend(loc="upper left"); ax[0].set_title("Breach of leaking elements")
    ax[1].scatter(xs, ys, s=11, color=COL["BE"], label="shielding options")
    ax[1].set_xlabel(r"true factorisation gap $G$ [nats]"); ax[1].set_ylabel("detector breach [nats/step]")
    ax[1].set_title("Breach vs gap, r = %.3f" % rcorr); ax[1].set_ylim(0, 0.85)
    ax[1].text(0.03, 0.97, "recruiting options off scale (%.1f\u2013%.1f)" % (min(rec), max(rec)),
               transform=ax[1].transAxes, fontsize=SEC, color="#555555", va="top")
    ax[2].semilogx([c[0] for c in choice], [c[2] for c in choice], "o-", color=COL["BE"], ms=3, lw=1.2)
    prev = None
    for c in choice:
        if c[1] == prev: continue
        prev = c[1]
        ax[2].annotate("{" + ",".join(str(i) for i in c[1][0]) + "}", (c[0], c[2]), fontsize=SEC,
                       xytext=(2, 3), textcoords="offset points")
    ax[2].set_xlabel(r"cost per intervention $\kappa$"); ax[2].set_ylabel("true gap after [nats]")
    ax[2].set_title("Result of the inversion"); ax[2].set_ylim(0.034, 0.158)
    for a, s in zip(ax, "abc"): letter(a, s, dx=-0.24)
    fig.tight_layout(w_pad=0.8); save(fig, "fig_sim3_breach")
    LOG["fig_sim3_breach"] = {"r_breach_cmi": float(rcorr), "recruit_breach_range": [float(min(rec)), float(max(rec))],
                        "choices": [(c[0], list(c[1][0]), list(c[1][1]), round(float(c[2]), 4)) for c in choice],
                        "breach_leakers_none": [round(float(v), 4) for v in b0],
                        "breach_leakers_selected_k20": [round(float(v), 4) for v in b1],
                        "max_other_breach_none": float(np.mean([x["breach_max_other"] for x in none])),
                        "n_other_elements": int(np.size(none[0].get("breach_all", [])) or 0)}

# ================================================================== fig_sim4_run: Simulation 4 trace
def fig_sim4_run():
    d = pickle.load(open(DATA + "sim4trace.pkl", "rb"))
    tr, M, INF = d["tr"], d["M"], d["INF"]
    T = len(tr["reg"]); t = np.arange(T)
    fig, ax = plt.subplots(3, 1, figsize=(0.85 * TW, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1.2, 1.3]))
    for m in range(M):
        inf_mask = np.array([m in INF[r] for r in tr["reg"]])
        ax[0].fill_between(t, m - 0.45, m + 0.45, where=inf_mask, color="#d0d0d0", step="mid", lw=0)
        inS = (tr["BE"]["S"] == m).any(1)
        ax[0].scatter(t[inS], np.full(inS.sum(), m), s=1.6, color=COL["BE"], marker="s", lw=0)
    ax[0].set_yticks(range(M)); ax[0].set_ylabel("channel"); ax[0].set_ylim(-0.6, M - 0.4)
    ax[0].set_title("Grey: informative channels; blue: BE agent's sensory blanket")
    ax[1].imshow(tr["BE"]["w"].T, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=[0, T, M - 0.5, -0.5],
                 interpolation="nearest")
    ax[1].set_yticks(range(M)); ax[1].set_ylabel("channel")
    ax[1].set_title(r"BE agent's belief $q(\iota_m{=}\mathrm{inf})$: perception of blanket membership")
    NAMES = dict(FB="Fixed blanket (FB)", PA="Fixed blanket + adaptive precision (PA)", BE="Blanket engineering (BE)", OR="Oracle (OR)")
    for a in ["FB", "PA", "BE", "OR"]:
        c = np.convolve(tr[a]["reward"], np.ones(50) / 50, mode="valid")
        ax[2].plot(t[49:], c, color=COL[a], lw=1.1, label=NAMES[a])
    ax[2].axhline(0.5, color="k", ls=":", lw=0.8)
    ax[2].set_ylabel("reward rate"); ax[2].set_xlabel("time step"); ax[2].set_ylim(0, 1.05); ax[2].set_xlim(0, T)
    ax[2].legend(fontsize=SEC, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.33))
    ax[2].set_title("50-step reward rate; dotted: viability threshold")
    for a, s in zip(ax, "abc"): letter(a, s, dx=-0.075, dy=1.03)
    for a in ax[:2]: a.spines["right"].set_visible(True); a.spines["top"].set_visible(True)
    fig.tight_layout(h_pad=0.8); save(fig, "fig_sim4_run")
    rr = {a: float(np.mean(tr[a]["reward"])) for a in ["FB", "PA", "BE", "OR"]}
    LOG["fig_sim4_run"] = {"T": T, "mean_reward_in_trace": rr, "n_regime_changes": int(np.sum(np.diff(np.asarray(tr["reg"])) != 0))}

# ================================================================== values of fig_sim4_summary / fig_sim4_phase (Simulation 4)
def values_sim4_summary():
    """Values behind fig_sim4_summary.pdf (drawn by plot_sim4_summary_phase.py)."""
    J = json.load(open(RES + "sim4_summary.json")); S_ = J["summary"]; AG = ["FB", "PA", "RND", "BE", "OR"]
    LOG["fig_sim4_summary"] = {a: {m: [round(v, 4) for v in S_[a][m]] for m in ["net", "surprisal", "viab", "reward", "correctS"]} for a in AG}

def values_sim4_phase():
    """Values behind fig_sim4_phase.pdf (drawn by plot_sim4_summary_phase.py)."""
    J = json.load(open(RES + "sim4_summary.json")); Ls = J["Ls"]; kaps = J["kaps"]
    LOG["fig_sim4_phase"] = {"Ls": Ls, "kaps": kaps, "advPA": np.round(np.array(J["advPA"]), 3).tolist(),
                             "advFB": np.round(np.array(J["advFB"]), 3).tolist()}


FIGS = {"sim1": fig_sim1, "sim2": fig_sim2, "sim3_breach": fig_sim3_breach, "sim4_run": fig_sim4_run,
        "sim4_values": lambda: (values_sim4_summary(), values_sim4_phase())}

if __name__ == "__main__":
    which = sys.argv[4:] or list(FIGS)
    for w in which:
        FIGS[w]()
        print(w, "done")
    old = {}
    try: old = json.load(open(OUT + "figure_values.json"))
    except Exception: pass
    old.update(LOG)
    json.dump(old, open(OUT + "figure_values.json", "w"), indent=1, default=float)
