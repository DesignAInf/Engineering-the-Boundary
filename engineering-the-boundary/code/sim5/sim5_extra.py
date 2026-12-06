"""Extra robustness analysis of the optimised fixed layout (additional robustness analysis):
two further independent first-improvement local searches (pilot worlds 20004-20007 and
20008-20011, neighbour-order seeds 8 and 9), each tested on the 50 main worlds; and BE /
shields-only BE started from each optimised layout. Usage: python sim5_extra.py OUTDIR"""
import sys, os, json, time
from multiprocessing import Pool
import sim5_driver as D
OUT = sys.argv[1]
if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("ETB_WORKERS", "3")), maxtasksperchild=25) as pool:
        lsf = os.path.join(OUT, "sim5_localsearch_extra.json")
        if os.path.exists(lsf): LS = json.load(open(lsf))
        else:
            LS = {"LS1": json.load(open(os.path.join(OUT, "sim5_localsearch.json")))}
            for name, seed, pil in (("LS2", 8, [20004 + k for k in range(4)]), ("LS3", 9, [20008 + k for k in range(4)])):
                LS[name] = D.local_search(pool, order_seed=seed, pilots=pil)
                print(name, LS[name]["n_evaluated"], LS[name]["start_pilot_cost"], LS[name]["pilot_cost"], flush=True)
            json.dump(LS, open(lsf, "w"), indent=1)
        J = []
        for name, ls in LS.items():
            for s in range(50):
                if name != "LS1":
                    J.append(dict(tag=f"FB_opt_{name}", kind="FB", seed=s, life=1000, kappa=2.0, kw={}, layout=ls["layout"]))
                J.append(dict(tag=f"BE_from_{name}", kind="BE", seed=s, life=1000, kappa=2.0, kw={}, layout=ls["layout"]))
                J.append(dict(tag=f"BE_shields_from_{name}", kind="BE", seed=s, life=1000, kappa=2.0, kw=dict(moves=("s",)), layout=ls["layout"]))
        with open(os.path.join(OUT, "sim5_runs_extra.jsonl"), "w") as f:
            for res in pool.imap_unordered(D.job, J):
                f.write(json.dumps(res) + "\n"); f.flush()
    print("secs", round(time.time() - t0))
