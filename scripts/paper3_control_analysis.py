"""Paper 3, amendment 11: summaries of the control world (scripts/paper3_control.py).

  python scripts/paper3_control_analysis.py --runs results/paper3/control --out results/paper3

Writes control_versions.csv (every fit), control_link.csv (rank correlation between forecast error and the error on
new plans over versions, within each world, averaged over seeds, with a 95% bootstrap interval over versions; all 25
versions and the world model's twelve), control_by_model.csv (median over worlds of each shape) and control_pairs.csv
(head-to-head of the models with velocity and rules, the world as the unit, two-sided sign test).
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

WM = [f"wm_d{d}_s{s}_h{h}" for d in (16, 32, 64) for s in (500, 2000) for h in (13, 26)]
LGB = [f"lgb_l{l}_r{r}_m{m}" for l in (7, 31, 127) for r in (100, 500) for m in (20, 100)]
ALL = WM + LGB + ["linear"]


def link(v, names, rng, draws=2000):
    rows = []
    for (shape, k), g in v[v.version.isin(names)].groupby(["shape", "strength"]):
        piv_f = g.pivot(index="version", columns="seed", values="rmsse").dropna()
        piv_e = g.pivot(index="version", columns="seed", values="err_mean").loc[piv_f.index]
        if len(piv_f) < len(names):
            continue

        def stat(idx, f=piv_f, e=piv_e):
            return float(np.mean([spearmanr(f.iloc[idx][s], e.iloc[idx][s])[0] for s in f.columns]))
        n = len(piv_f)
        boots = [stat(rng.integers(0, n, n)) for _ in range(draws)]
        rows.append({"shape": shape, "strength": k, "versions": n, "seeds": piv_f.shape[1], "rho": stat(np.arange(n)),
                     "lo": float(np.nanpercentile(boots, 2.5)), "hi": float(np.nanpercentile(boots, 97.5))})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    v = pd.DataFrame([json.loads(Path(f).read_text()) for f in glob.glob(f"{a.runs}/ctrl_*.json")])
    out = Path(a.out)
    v.to_csv(out / "control_versions.csv", index=False)
    rng = np.random.default_rng(0)
    pd.concat([link(v, ALL, rng).assign(within="all"), link(v, WM, rng).assign(within="world model")]).to_csv(
        out / "control_link.csv", index=False)
    first = v[v.seed <= 103]
    by = first.groupby(["shape", "version"]).agg(err=("err_mean", "median"), forecast=("rmsse", "median"),
                                                 worlds=("seed", "size")).reset_index()
    by.to_csv(out / "control_by_model.csv", index=False)
    rows = []
    for shape, g in v[v.version.isin(["wm_rule", "lgb_rule", "linear_rule"])].groupby("shape"):
        piv = g.pivot_table(index=["strength", "seed"], columns="version", values="err_mean").dropna()
        for other in ("linear_rule", "lgb_rule"):
            d = piv["wm_rule"] - piv[other]
            won = int((d < 0).sum())
            n = int((d != 0).sum())
            rows.append({"shape": shape, "against": other, "worlds": len(d), "won": won,
                         "p": float(binomtest(won, n).pvalue) if n else float("nan"), "median_diff": float(d.median())})
    pd.DataFrame(rows).to_csv(out / "control_pairs.csv", index=False)
    print(by.pivot(index="version", columns="shape", values="err").round(2).to_string())
    print(pd.read_csv(out / "control_link.csv").round(2).to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
