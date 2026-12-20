"""Paper 3: sales error over ALL deep cuts on the Frat, from the saved forecasts (scripts/paper3_real.py).

  python scripts/paper3_real_alldeep.py --real results/paper3/real --out results/paper3

real_groups.csv labels the Frat's deep cuts after amendment 6 splits them: "deep_pure" (no recorded display or
circular support) and "deep" (the rest, with support), so its "deep" rows are not all deep cuts. Each forecast file
still carries the group written at forecast time, where "deep" is every held-out item-week with a cut deeper than
the threshold. This writes real_alldeep.csv: per data set and version, the median over forecast origins of summed
absolute error over summed sales and of summed forecast over summed sales, with the rows and origins scored.
"""
import argparse
import glob
from pathlib import Path

import pandas as pd


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--real", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows = []
    for f in glob.glob(f"{a.real}/**/real_frat_*.csv.gz", recursive=True):
        parts = Path(f).name.replace(".csv.gz", "").split("_")
        data = "frat_d20" if parts[2] == "d20" else "frat"
        origin = next(x for x in parts[2:4] if x.startswith("o"))
        version = "_".join(parts[parts.index(origin) + 1:])
        x = pd.read_csv(f)
        x = x[x.group == "deep"]
        rows.append({"data": data, "version": version, "origin": origin, "rows": len(x),
                     "abs_error": (x.pred - x.units).abs().sum() / x.units.sum(), "bias": x.pred.sum() / x.units.sum()})
    r = pd.DataFrame(rows)
    out = r.groupby(["data", "version"]).agg(abs_error=("abs_error", "median"), bias=("bias", "median"),
                                             rows=("rows", "sum"), origins=("origin", "nunique")).reset_index()
    out.assign(group="deep_all").to_csv(Path(a.out) / "real_alldeep.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
