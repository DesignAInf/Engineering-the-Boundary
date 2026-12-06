"""Read the plotted values of a rendered fig_horizon.pdf back from its vector paths and redraw the figure
(controlled horizon test of Theorem 5). This is how figures/fig_horizon_values.json was obtained; those values agree
to <= 0.001 with results/strengthening_checks.json (written by strengthening_checks.py).
usage: python extract_fig_horizon_values.py <fig_horizon.pdf> <out_dir>"""
import json, sys
import numpy as np, pymupdf as fitz
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42
src = sys.argv[1]; out = sys.argv[2]
p = fitz.open(src)[0]; dr = p.get_drawings()
Ls = np.array([10, 20, 40, 80, 160, 320, 640, 1280.0])
x0, dx = 62.4, (281.1 - 62.4) / 7            # display x of L=10 and spacing per octave
y_m06, dy = 165.8, (165.8 - 24.3) / 7       # display y of -0.6 and spacing per 0.2
val = lambda py: -0.6 + (y_m06 - py) / dy * 0.2
Lof = lambda px: 10 * 2 ** ((px - x0) / dx)
def pts(d):
    out = []
    for it in d["items"]:
        for q in it[1:]:
            if hasattr(q, "x"): out.append((q.x, q.y))
    uniq = []
    for q in out:
        if not uniq or abs(uniq[-1][0] - q[0]) > 1e-6 or abs(uniq[-1][1] - q[1]) > 1e-6: uniq.append(q)
    return uniq
lower = [d for d in dr if d.get("dashes") and "3.7" in str(d["dashes"])][0]
upper = [d for d in dr if d.get("dashes") and "1.65" in str(d["dashes"])][0]
obs = [d for d in dr if d.get("width") and abs(d["width"] - 1.4) < 1e-3 and len(d["items"]) == 7][0]
errs = [d for d in dr if d.get("width") and abs(d["width"] - 1.4) < 1e-3 and len(d["items"]) == 1]
lo = [(Lof(x), val(y)) for x, y in pts(lower)]
up = [(Lof(x), val(y)) for x, y in pts(upper)]
ob = [(Lof(x), val(y)) for x, y in pts(obs)]
er = [(Lof(pts(d)[0][0]), val(pts(d)[0][1]), val(pts(d)[1][1])) for d in errs]
rec = {"lower_bound": lo, "upper_bound": up, "observed": ob, "errorbars": er}
json.dump(rec, open(out.replace(".pdf", "_values.json"), "w"), indent=1)
fig, ax = plt.subplots(figsize=(299.24 / 72, 198.88 / 72))
uL, uV = np.array(up).T; lL, lV = np.array(lo).T
lower_on_grid = np.interp(np.log(Ls), np.log(lL), lV, left=-10)
ax.fill_between(Ls, np.maximum(lower_on_grid, -0.6), uV, color="0.88", lw=0)
ax.plot(lL, lV, ls=(0, (3.7, 1.6)), color="0.45", lw=1.0)
ax.plot(uL, uV, ls=(0, (1, 1.65)), color="0.45", lw=1.0)
oL, oV = np.array(ob).T
c = (0.1216, 0.3725, 0.6588)
ax.plot(oL, oV, "-o", color=c, lw=1.4, ms=4)
for L, a, b in er: ax.plot([L, L], [a, b], color=c, lw=1.4)
ax.axhline(0, color="k", lw=0.6)
ax.set_xscale("log", base=2); ax.set_xticks(Ls); ax.set_xticklabels([str(int(v)) for v in Ls])
ax.set_xlim(Lof(51.5), Lof(292.0)); ax.set_ylim(-0.6, val(19.3))
ax.set_xlabel(r"mean regime length $\bar L$ (steps)", fontsize=9)
ax.set_ylabel("advantage of BE over FB\n(net cost per step)", fontsize=9)
ax.tick_params(labelsize=7)
ax.text(11.5, 0.62, "upper bound (universal converse)", fontsize=7.5, color="0.35")
ax.text(170, 0.30, "lower bound (achievability)", fontsize=7.5, color="0.35")
ax.text(11.5, -0.15, "observed", fontsize=7.5, color=c)
ax.set_title("Advantage changes sign inside the predicted band", fontsize=9, loc="left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out)
print(json.dumps({k: [[round(x, 4) for x in t] for t in v] for k, v in rec.items()}))
