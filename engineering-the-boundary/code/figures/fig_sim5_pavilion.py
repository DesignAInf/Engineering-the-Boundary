"""Figure fig_sim5_pavilion.pdf: Simulation 5, the pavilion.
Reads sim5_runs.jsonl and sim5_summary.json. Usage: python fig_sim5_pavilion.py [data_dir] [out_dir]
(defaults: code/sim5/out for both)."""
import sys, os, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_style as ps
ps.apply(sizes=(8, 7.5, 7))
from matplotlib.colors import TwoSlopeNorm
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim5", "out")
OUTD = sys.argv[2] if len(sys.argv) > 2 else OUT
runs = [json.loads(l) for l in open(os.path.join(OUT, "sim5_runs.jsonl"))]
S = json.load(open(os.path.join(OUT, "sim5_summary.json")))
def get(tag, seeds, life=1000, kappa=2.0, field="net"):
    m = {r["seed"]: r for r in runs if r["tag"] == tag and r["life"] == life and r["kappa"] == kappa}
    return np.array([m[s][field] for s in seeds], float)
def rel(a, b): return 100 * (a - b) / b
def mci(r): return r.mean(), 1.96 * r.std(ddof=1) / np.sqrt(len(r))
BLUE, GREY, ORANGE, DARK = ps.PAL["BE"], ps.PAL["FB"], ps.PAL["OR"], "#333333"
PACOL = ps.PAL["PA"]
fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.4), gridspec_kw=dict(hspace=0.95, wspace=0.75))
# (a) net cost relative to FB
ax = axs[0, 0]
S50, S30 = range(50), range(30)
fb50, fb30 = get("FB", S50), get("FB", S30)
items = [("Adaptive precision (PA)", rel(get("PA", S50), fb50), PACOL),
         ("Blanket engineering (BE)", rel(get("BE", S50), fb50), BLUE),
         ("BE, shields only", rel(get("BE_shields", S50), fb50), BLUE),
         ("BE, ports only", rel(get("BE_ports", S50), fb50), BLUE),
         ("BE + source oracle (BEO)", rel(get("BEO", S50), fb50), ORANGE),
         ("BE + inflow oracle (BEI*, n=30)", rel(get("BEI[oracle_inflow,beta=0.001]", S30), fb30), ORANGE),
         ("Optimised fixed layout", rel(get("FB_opt", S50), fb50), GREY)]
rng = np.random.default_rng(1)
for i, (lab, r, c) in enumerate(items):
    y = len(items) - 1 - i
    ax.scatter(r, y + rng.uniform(-0.18, 0.18, len(r)), s=3, color=c, alpha=0.25, lw=0, zorder=1)
    m, ci = mci(r)
    ax.errorbar(m, y, xerr=ci, fmt="o", color=c, ms=4, capsize=2, lw=1.2, zorder=3)
ax.axvline(0, color=DARK, lw=0.6, zorder=0)
ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items][::-1])
ax.set_xlabel("Net cost vs best symmetric fixed design (%)")
ax.set_title("Moving shields carries the advantage", loc="left")
ax.text(0.98, 0.98, "lower = better", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=DARK)
# (b) energy and gaps
ax = axs[0, 1]
groups = [("Heater\nenergy", "ctrl"), ("Gap,\nopen loop", "gap"), ("Gap,\nclosed loop", "cl_gap")]
for gi, (lab, fld) in enumerate(groups):
    base = get("FB", S50, field=fld)
    for tag, c, dx in (("PA", PACOL, -0.15), ("BE", BLUE, 0.15)):
        r = rel(get(tag, S50, field=fld), base); m, ci = mci(r)
        ax.errorbar(gi + dx, m, yerr=ci, fmt="o", color=c, ms=4, capsize=2, lw=1.2,
                    label=tag if gi == 0 else None)
ax.axhline(0, color=DARK, lw=0.6)
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups])
ax.set_ylabel("Change vs fixed design (%)")
ax.set_title("BE saves energy and screens better", loc="left")
ax.legend(loc="upper center", ncol=2, frameon=False, handletextpad=0.2)
ax.set_xlim(-0.5, 2.5); yl_ = ax.get_ylim(); ax.set_ylim(yl_[0], 8)
# (c) sweep heat map
ax = axs[1, 0]
taus, kaps = (100, 300, 1000, 3000), (0.5, 4.0, 32.0)
M = np.array([[S["sweep"][f"tau={t},kappa={k}"]["mean"] for t in taus] for k in kaps])
P = np.array([[S["sweep"][f"tau={t},kappa={k}"]["p"] for t in taus] for k in kaps])
lim = np.max(np.abs(M))
im = ax.imshow(M, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto", origin="lower")
for i in range(len(kaps)):
    for j in range(len(taus)):
        ax.text(j, i, f"{M[i, j]:+.0f}{'*' if P[i, j] < 0.05 else ''}", ha="center", va="center", fontsize=7,
                color="white" if abs(M[i, j]) > 0.6 * lim else "black")
ax.set_xticks(range(len(taus))); ax.set_xticklabels([str(t) for t in taus])
ax.set_yticks(range(len(kaps))); ax.set_yticklabels(["0.5", "4", "32"])
ax.set_xlabel("Mean source lifetime τ (steps)"); ax.set_ylabel("Move cost κ")
ax.set_title("Short-lived weather erodes the advantage", loc="left")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("BE vs fixed design (%)", fontsize=7)
cb.ax.tick_params(labelsize=7)
# (d) sensitivity
ax = axs[1, 1]
betas = [0.002, 0.003, 0.0045, 0.007, 0.010]
rhos = [(0.60, 0.45), (0.675, 0.525), (0.75, 0.60), (0.825, 0.675), (0.90, 0.75)]
def sens(tag): return rel(get(tag, S30), fb30)
xs = np.arange(5)
for tags, c, dx, lab in (([f"sens_beta={b}" if b != 0.0045 else "BE" for b in betas], BLUE, -0.12, "value scale β"),
                         ([f"sens_rho=({a},{b})" if (a, b) != (0.75, 0.60) else "BE" for a, b in rhos], ORANGE, 0.12, "screening factors (ρp, ρs)")):
    mm = [mci(sens(t)) for t in tags]
    ax.errorbar(xs + dx, [m for m, _ in mm], yerr=[c_ for _, c_ in mm], fmt="o-", color=c, ms=3.5, capsize=2, lw=1, label=lab)
ax.axhline(0, color=DARK, lw=0.6)
ax.set_xticks(xs); ax.set_xticklabels([f"{b:g}" for b in betas])
ax.set_xlabel("value scale β (blue)")
top = ax.secondary_xaxis("top"); top.set_xticks(xs)
top.set_xticklabels([f"{a:g}/{b:g}" for a, b in rhos], fontsize=7, color=ORANGE, rotation=35, ha="left", rotation_mode="anchor")
top.set_xlabel("screening factors ρp/ρs (green)", fontsize=7.5, color=ORANGE)
ax.set_ylabel("BE vs fixed design (%)")
ax.set_ylim(-28, 2)

ax.legend(loc="lower left", frameon=False, fontsize=7)
for a_, L in zip(axs.flat, "abcd"):
    a_.text(-0.02, 1.47 if L == "d" else 1.13, L, transform=a_.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
fig.savefig(os.path.join(OUTD, "fig_sim5_pavilion.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUTD, "fig_sim5_pavilion.png"), dpi=200, bbox_inches="tight")
