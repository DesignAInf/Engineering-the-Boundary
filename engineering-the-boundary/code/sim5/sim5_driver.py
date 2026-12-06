"""Driver for the Simulation 5 protocol (model: code/sim5_pavilion.py). Usage: python sim5_driver.py OUTDIR
Seeds: main/BEI/sensitivity worlds s (world rng 10000+s, agent rng s); sweep s=100..123;
Occam s=200..207; local-search pilot worlds s=20000..20003 (independent of all test worlds)."""
import sys, os, json, time, itertools
import numpy as np
from multiprocessing import Pool
import sim5_protocol as R
th = R.th
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "sim5_runs.jsonl")
T = R.T_MAIN
PILOTS = [20000 + k for k in range(4)]

def job(spec):
    kind, seed, life, kappa, kw, tag = spec["kind"], spec["seed"], spec["life"], spec["kappa"], dict(spec["kw"]), spec["tag"]
    srcs, on = R.world(seed, life, T)
    layout = spec.get("layout", R.LAY)
    if kw.get("perception", "").startswith("oracle_inflow"): kw["srcs"] = srcs
    t0 = time.time()
    r = R.run_main(kind, on, T, layout, np.random.default_rng(seed), kappa=kappa, **kw)
    out = dict(tag=tag, kind=kind, seed=seed, life=life, kappa=kappa,
               kw={k: v for k, v in kw.items() if k not in ("srcs",)},
               cost=r["cost"], ctrl=r["ctrl"], viab=r["viab"], moves=r["moves"],
               net=r["cost"] + kappa * r["moves"] / T,
               gap=float(np.mean(r["gaps"])) if r["gaps"] else None,
               cl_gap=float(np.mean(r["cl_gaps"])) if r["cl_gaps"] else None,
               final_ports=r["ports"], final_shields=r["shields"], secs=time.time() - t0)
    if kw.get("track_delay"):     # identical to sim5_run.py
        onsets = [(t0_, c) for (t0_, t1_, c, a) in srcs if t1_ - t0_ > 150]
        delays = []
        for (t0_, c) in onsets:
            target = th.NEAR_RING[c]; d = None
            for (t, chosen) in r["detections"]:
                if t < t0_: continue
                if t > t0_ + 1000: break
                if any(th._dist(th.RING[th.NEAR_RING[x]], th.RING[target]) <= 1 for x in chosen):
                    d = t - t0_; break
            delays.append(d if d is not None else 1000)
        fa = 0; quiet = 0
        for (t, chosen) in r["detections"]:
            if not on[t]:
                quiet += 1; fa += int(len(chosen) > 0)
        out["delays"] = delays; out["fa_rate"] = fa / max(quiet, 1)
    return out

def pilot_cost(layout, pilots=None):
    c = []
    for s in (PILOTS if pilots is None else pilots):
        srcs, on = R.world(s, 1000, T)
        c.append(th.run("FB", on, T, (list(layout[0]), list(layout[1])), np.random.default_rng(s))["cost"])
    return float(np.mean(c))

def neighbours(lay):
    P, S = list(lay[0]), list(lay[1]); free = [c for c in th.RING if c not in P and c not in S]
    nb = []
    for i in range(len(P)):
        for f in free: P2 = list(P); P2[i] = f; nb.append((tuple(P2), tuple(S)))
    for i in range(len(S)):
        for f in free: S2 = list(S); S2[i] = f; nb.append((tuple(P), tuple(S2)))
    for i in range(len(P)):
        for j in range(len(S)):
            P2 = list(P); S2 = list(S); P2[i], S2[j] = S[j], P[i]; nb.append((tuple(P2), tuple(S2)))
    return nb

def canon(l): return (tuple(sorted(l[0])), tuple(sorted(l[1])))

def local_search(pool, max_evals=800, order_seed=7, pilots=None):
    pilots = PILOTS if pilots is None else pilots
    rng = np.random.default_rng(order_seed)
    cur = canon(R.LAY); seen = {}
    seen[cur] = pool.apply(pilot_cost, (cur, pilots)); trace = [(0, seen[cur])]
    nev = 1; improved = True
    sym = {f"sym{i}": pool.apply_async(pilot_cost, (canon(L), pilots)) for i, L in enumerate(th.layout_candidates())}
    while improved and nev < max_evals:
        improved = False
        nb = [canon(x) for x in neighbours(cur)]
        nb = [nb[i] for i in rng.permutation(len(nb))]
        nb = [x for x in dict.fromkeys(nb) if x not in seen]
        for k in range(0, len(nb), 8):
            chunk = nb[k:k + 8]
            costs = pool.starmap(pilot_cost, [(x, pilots) for x in chunk]); nev += len(chunk)
            for x, c in zip(chunk, costs): seen[x] = c
            better = [(x, c) for x, c in zip(chunk, costs) if c < seen[cur]]
            if better:
                cur = better[0][0]; trace.append((nev, seen[cur])); improved = True
                print(f"  LS eval {nev}: pilot cost {seen[cur]:.4f}", flush=True); break
            if nev >= max_evals: break
    return dict(pilots=list(pilots), order_seed=order_seed, layout=[list(cur[0]), list(cur[1])], pilot_cost=seen[cur], start_pilot_cost=trace[0][1],
                n_evaluated=len(seen), trace=trace, converged=not improved,
                symmetric_pilot_costs={k: v.get() for k, v in sym.items()})

def specs(opt_layout):
    J = []
    G = dict(gap_every=250, cl_gap_every=500)
    for s in range(50):
        for k in ("FB", "PA", "BE"): J.append(dict(tag=k, kind=k, seed=s, life=1000, kappa=2.0, kw=G))
        J.append(dict(tag="BEO", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(perception="oracle_src")))
        J.append(dict(tag="BE_shields", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(moves=("s",))))
        J.append(dict(tag="BE_ports", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(moves=("p",))))
        J.append(dict(tag="FB_opt", kind="FB", seed=s, life=1000, kappa=2.0, kw=G, layout=opt_layout))
    for s in range(30):
        for p, b in itertools.product(("oracle_inflow", "oracle_inflow_cl"), (0.001, 0.0045)):
            J.append(dict(tag=f"BEI[{p},beta={b}]", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(perception=p, beta_val=b)))
        for b in (0.002, 0.003, 0.007, 0.010):
            J.append(dict(tag=f"sens_beta={b}", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(beta_val=b)))
        for rp, rs in ((0.60, 0.45), (0.675, 0.525), (0.825, 0.675), (0.90, 0.75)):
            J.append(dict(tag=f"sens_rho=({rp},{rs})", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(rho_p=rp, rho_s=rs)))
    for life in (100, 300, 1000, 3000):
        for s in range(100, 124):
            J.append(dict(tag="sweep_FB", kind="FB", seed=s, life=life, kappa=0.0, kw={}))
            for kap in (0.5, 4.0, 32.0):
                J.append(dict(tag="sweep_BE", kind="BE", seed=s, life=life, kappa=kap, kw={}))
                J.append(dict(tag="sweep_BE_fixedH", kind="BE", seed=s, life=life, kappa=kap, kw=dict(adapt_H=False)))
    for om in (128, 1012, 10 ** 12):
        for s in range(200, 208):
            J.append(dict(tag=f"occam_{om}", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(omega_size=om, track_delay=True)))
    return J

def key(d): return json.dumps([d["tag"], d["seed"], d["life"], d["kappa"]])

if __name__ == "__main__":
    t_start = time.time()
    with Pool(int(os.environ.get("ETB_WORKERS", "3")), maxtasksperchild=25) as pool:
        lsf = os.path.join(OUT, "sim5_localsearch.json")
        if os.path.exists(lsf): ls = json.load(open(lsf))
        else:
            ver = pool.apply(R.verify, ((0, 1),))
            ls = local_search(pool); ls["verify_run_main_vs_th_run"] = ver
            ls["secs"] = time.time() - t_start
            json.dump(ls, open(lsf, "w"), indent=1)
        print("local search done", ls["n_evaluated"], ls["start_pilot_cost"], ls["pilot_cost"], flush=True)
        J = specs(ls["layout"])
        done = set()
        if os.path.exists(LOG):
            for l in open(LOG): done.add(key(json.loads(l)))
        J = [j for j in J if key(j) not in done]
        w = lambda j: (2 if j["kw"].get("cl_gap_every") else 1) * (1 if j["kind"] == "FB" else 2)
        J.sort(key=w, reverse=True)
        print("jobs remaining", len(J), flush=True)
        with open(LOG, "a") as f:
            for i, res in enumerate(pool.imap_unordered(job, J, chunksize=1)):
                f.write(json.dumps(res) + "\n"); f.flush()
                if i % 200 == 0: print(i, round(time.time() - t_start), flush=True)
    print("total secs", round(time.time() - t_start))
