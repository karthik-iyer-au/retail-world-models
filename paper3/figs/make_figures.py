"""Paper 3 figures, tables and numbers, all read from results/paper3 (scripts/paper3_analysis.py).

  cd paper3/figs && python make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import EDGE, FULL, GRID, INK, MUTED, SINGLE, despine, panel_label, save, use_style

ROOT = Path(__file__).resolve().parents[2]
RES, GEN, FIG = ROOT / "results/paper3", ROOT / "paper3/generated", ROOT / "paper3/figs"
WORDS = "none one two three four five six seven eight nine ten eleven twelve".split()

# the models shown, in order, with one colour each (Okabe-Ito)
M = {
    "wm_d32_s2000_h26": ("World model", "#0072B2", "o"),
    "wm_shape": ("World model with the one-way rule", "#CC79A7", "^"),
    "loglinear_shape": ("Log-linear with the one-way rule", "#009E73", "D"),
    "lgb_shape": ("LightGBM with the one-way rule", "#D55E00", "s"),
}
PLAN_LABEL = {"deeper_50": "Cut 50%", "deeper_60": "Cut 60%", "regular_-10": "Regular $-$10%",
              "regular_-5": "Regular $-$5%", "regular_+5": "Regular +5%", "regular_+10": "Regular +10%",
              "off_pattern": "Off-pattern", "no_plan": "No plan"}
SHAPE = {"loglinear": "log-linear world", "bent": "flattening world", "kinked": "kinked world"}
SHAPES = ("loglinear", "bent", "kinked")
REMEDY = [  # (version, label, group)
    ("wm_d32_s2000_h26", "World model", "World model"),
    ("wm_jepa", "+ JEPA pretraining", "World model"),
    ("wm_latent", "+ latent check", "World model"),
    ("wm_overshoot", "+ latent check 7 ahead", "World model"),
    ("wm_adajepa", "+ adaptation at the plan date", "World model"),
    ("wm_rr", "+ recorded regular price", "World model"),
    ("wm_shape", "+ one-way rule", "Shape"),
    ("wm_ll", "Split: world model + log-linear", "Split"),
    ("lgb_l31_r500_m20", "LightGBM", "LightGBM"),
    ("lgb_rr", "+ recorded regular price", "LightGBM"),
    ("lgb_shape", "+ one-way rule", "Shape"),
    ("lgb_ll", "Split: LightGBM + log-linear", "Split"),
    ("loglinear", "Log-linear", "Log-linear"),
    ("loglinear_rr", "+ recorded regular price", "Log-linear"),
    ("loglinear_shape", "+ one-way rule", "Shape"),
]


def med(d, cols, by=("shape", "version")):
    return d.groupby(list(by))[cols].median()


def fig_ratio(d):
    plans = list(PLAN_LABEL)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.9), sharey=True)
    x = np.arange(len(plans))
    for ax, shape, letter in zip(axes, SHAPES, "abc"):
        g = med(d[d["shape"] == shape], [f"ratio_{p}" for p in plans], by=("version",))
        ax.axhline(1, color=INK, lw=0.7)
        ax.axhspan(0.8, 1.25, color=GRID, alpha=0.5, lw=0)
        for i, (v, (lab, col, mk)) in enumerate(M.items()):
            y = g.loc[v].to_numpy().clip(0.03, 40)
            ax.plot(x + (i - 1.5) * 0.12, y, mk, color=col, ms=4.2, mec="white", mew=0.5, label=lab, ls="none")
        ax.set_yscale("log")
        ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4, 10, 20])
        ax.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "10", "20"])
        ax.set_xticks(x)
        ax.set_xticklabels([PLAN_LABEL[p] for p in plans], rotation=35, ha="right")
        ax.set_title(f"In the {SHAPE[shape]}", fontweight="normal")
        despine(ax)
        panel_label(ax, letter)
    axes[0].set_ylabel("Predicted change / true change")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
    save(fig, FIG / "fig_ratio.pdf")


def fig_shapes():
    """How an action moves the outcome in each generated shape, drawn from the generators' own functions."""
    import sys
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from paper3_control import actuator
    from rwm.data.synthetic_levers import Truth, cut_factor
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.1))
    c = np.linspace(0, 0.6, 241)
    ax = axes[0]
    ax.axvspan(0.10, 0.40, color=GRID, alpha=0.6, lw=0)
    ax.text(0.25, 3.45, "cuts in the history", ha="center", va="top", color=MUTED, fontsize=7.5)
    for x0 in (0.5, 0.6):
        ax.axvline(x0, color=EDGE, lw=0.7, ls=(0, (2, 2)))
    ax.text(0.55, 3.45, "asked\nabout", ha="center", va="top", color=MUTED, fontsize=7.5)
    for shape, lab, col in (("loglinear", "Log-linear: each 1% off the price adds 2.5% to sales (9.9 times at 60%)", "#0072B2"),
                            ("bent", "Flattening: early discounts do most of the work", "#009E73"),
                            ("kinked", "Kinked: nothing below 10%, then a straight rise, flat after 40%", "#D55E00")):
        ax.plot(c, cut_factor(1 - c, Truth(shape=shape)), color=col, lw=1.6, label=lab)
    ax.set_ylim(0.9, 3.5)
    ax.set_xlim(0, 0.6)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xticklabels(["0", "10", "20", "30", "40", "50", "60"])
    ax.set_xlabel("Discount (%)")
    ax.set_ylabel("Sales multiplier")
    ax.set_title("Retail stores", fontweight="normal")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.22), fontsize=7, frameon=False, handlelength=1.4)
    despine(ax)
    panel_label(ax, "a")
    ax = axes[1]
    a = np.linspace(0, 1, 241)
    ax.axvspan(0.1, 0.6, color=GRID, alpha=0.6, lw=0)
    ax.text(0.35, 2.2, "pushes in the history", ha="center", va="top", color=MUTED, fontsize=7.5)
    for x0 in (0.8, 1.0):
        ax.axvline(x0, color=EDGE, lw=0.7, ls=(0, (2, 2)))
    ax.text(0.9, 2.2, "asked\nabout", ha="center", va="top", color=MUTED, fontsize=7.5)
    for shape, lab, col in (("linear", "Linear push: speed added in proportion", "#0072B2"),
                            ("stiction", "Static friction: nothing below 0.1, flat above 0.6", "#D55E00")):
        ax.plot(a, actuator(a, shape), color=col, lw=1.6, label=lab)
    ax.set_ylim(0, 2.2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Push (share of full force)")
    ax.set_ylabel("Speed added per second")
    ax.set_title("Carts", fontweight="normal")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.22), fontsize=7, frameon=False, handlelength=1.4)
    despine(ax)
    panel_label(ax, "b")
    fig.tight_layout(w_pad=2.0, rect=(0, 0.0, 1, 1))
    save(fig, FIG / "fig_shapes.pdf")


def fig_link(d, L):
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.6), gridspec_kw=dict(width_ratios=[1.05, 1, 1]))
    ax = axes[0]
    g = d[(d["shape"] == "bent") & (d.confounding == 1.0) & d.grid]
    for model, col, mk in (("LightGBM", "#D55E00", "s"), ("world model", "#0072B2", "o"), ("log-linear", "#009E73", "D")):
        h = g[g.model == model]
        ax.plot(h.rmsse, h.err_mean, mk, color=col, ms=3.4, mec="white", mew=0.4, ls="none",
                label=model[0].upper() + model[1:])
    ax.set_xlabel("Forecast error on the merchants' plans\n(item-by-store RMSSE)")
    ax.set_ylabel("Lift error on new plans")
    ax.set_title("Flattening world, planning strength 1", fontweight="normal")
    despine(ax)
    panel_label(ax, "a")
    for ax, shape, letter in zip(axes[1:], ("loglinear", "bent"), "bc"):
        h = L[(L["shape"] == shape) & (L.measure == "err_mean")]
        for k, (who, col, mk) in enumerate((("all", INK, "D"), ("LightGBM", "#D55E00", "s"),
                                            ("world model", "#0072B2", "o"))):
            r = h[h.versions_of == who].sort_values("confounding")
            xs = r.confounding.to_numpy() + (k - 1) * 0.07
            ax.errorbar(xs, r.spearman, yerr=[r.spearman - r.lo, r.hi - r.spearman], fmt=mk, color=col, ms=3.6,
                        mec="white", mew=0.4, elinewidth=0.8, capsize=0,
                        label={"all": "All 25 versions", "LightGBM": "LightGBM versions",
                               "world model": "World model versions"}[who])
        ax.axhline(0, color=EDGE, lw=0.7)
        ax.set_ylim(-0.9, 1)
        ax.set_xticks([0, 0.5, 1, 1.5])
        ax.set_xlabel("Planning strength")
        ax.set_title(f"In the {SHAPE[shape]}", fontweight="normal")
        despine(ax)
        panel_label(ax, letter)
    axes[1].set_ylabel("Rank correlation, forecast error\nwith lift error")
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1, ["LightGBM version", "World model version", "Log-linear model"] + l1, loc="lower center",
               ncol=6, bbox_to_anchor=(0.5, -0.02), handletextpad=0.1, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    save(fig, FIG / "fig_link.pdf")


def fig_remedies(d):
    plain, tl = d[d.explore == 0], d[d.explore > 0]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 3.6), sharey=True)
    y = np.arange(len(REMEDY))[::-1]
    for ax, shape, letter in zip(axes, SHAPES, "abc"):
        a = med(plain[plain["shape"] == shape], ["err_mean"], by=("version",))["err_mean"]
        b = med(tl[tl["shape"] == shape], ["err_mean"], by=("version",))["err_mean"]
        for yy, (v, lab, grp) in zip(y, REMEDY):
            col = {"World model": "#0072B2", "Split": "#E69F00", "Shape": "#CC79A7", "LightGBM": "#D55E00",
                   "Log-linear": "#009E73"}[grp]
            if v not in a.index:
                continue
            ax.plot(a[v], yy, "o", color=col, ms=4.4, mec="white", mew=0.5)
            if v in b.index:
                ax.plot(b[v], yy, "o", mfc="white", mec=col, ms=4.4, mew=0.9)
            ax.text(min(a[v], 2.5) + 0.06, yy, f"{a[v]:.2f}", va="center", fontsize=6.2, color=MUTED)
        ax.set_xlim(0, 2.8)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for _, lab, _ in REMEDY])
        ax.set_xlabel("Lift error on new plans")
        ax.set_title(f"In the {SHAPE[shape]}", fontweight="normal")
        ax.grid(axis="x")
        despine(ax)
        panel_label(ax, letter)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", color=INK, ls="none", ms=4, label="Trained on the merchants' history"),
                        Line2D([], [], marker="o", mfc="white", mec=INK, ls="none", ms=4,
                               label="Trained with 5% random test plans added")], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    save(fig, FIG / "fig_remedies.pdf")


def tables(d, L):
    plain = d[d.explore == 0]
    cols = ["rmsse", "err_mean", "regular_loss", "promo_loss", "stock_mean"]
    t = med(plain, cols)
    lines = []
    for v, lab, _ in REMEDY:
        cells = []
        for shape in SHAPES:
            if (shape, v) in t.index:
                r = t.loc[(shape, v)]
                cells += [f"{r.rmsse:.3f}", f"{r.err_mean:.2f}", f"{100 * r.regular_loss:.1f}", f"{r.stock_mean:.2f}"]
            else:
                cells += ["", "", "", ""]
        lines.append((("\\quad " + lab) if lab.startswith("+ ") else lab) + " & " + " & ".join(cells) + r" \\")
    tab = r"""\begin{table*}[!htbp]
\centering
\caption{\textbf{Simulation: lift error, forecast error and decision losses for every model and remedy.} Medians over the 12 worlds of each kind (four planning
strengths, three seeds). Forecast: item-by-store RMSSE on the merchants' own plan in the held-out weeks. Lift: lift error,
mean over the eight held-out plans of $|\log(\text{predicted change}/\text{true change})|$. Price choice: revenue
given up by the regular-price move the model picks, \% of the best. Stock: summed absolute error of ordering to the
forecast, over expected sales. Rows marked + change one thing in the row above; all rows after the first of each
model, and the split rows, were added after the first results (Appendix~\ref{app:plan}). The kinked world was run
for the versions shown.}
\label{tab:remedies}
\footnotesize\setlength{\tabcolsep}{3.2pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lrrrrrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{Log-linear world} & \multicolumn{4}{c}{Flattening world} & \multicolumn{4}{c}{Kinked world} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}
Model & Forecast & Lift & Price & Stock & Forecast & Lift & Price & Stock & Forecast & Lift & Price & Stock \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""
    (GEN / "tab_remedies.tex").write_text(tab)
    # the planned test, all measures
    rows = []
    for shape in ("loglinear", "bent"):
        for c in (0.0, 0.5, 1.0, 1.5):
            cells = []
            for who in ("all", "world model", "LightGBM"):
                for m in ("err_mean", "regular_loss", "stock_mean"):
                    r = L[(L["shape"] == shape) & (L.confounding == c) & (L.versions_of == who) & (L.measure == m)].iloc[0]
                    s = f"{r.spearman:.2f}".replace("-", "$-$") if pd.notna(r.spearman) else "--"
                    if pd.notna(r.spearman) and (r.lo > 0 or r.hi < 0):
                        s = r"\textbf{" + s + "}"
                    cells.append(s)
            rows.append(f"{SHAPE[shape].capitalize() if c == 0 else ''} & {c:g} & " + " & ".join(cells) + r" \\")
    tab = r"""\begin{table*}[!htbp]
\centering
\caption{\textbf{Does better forecasting go with a lower lift error?} Rank correlation, within each world, between
forecast error on the merchants' plans and each measure (higher is worse for every measure, so a positive number
means better forecasters are also better at it), averaged over three seeds. Bold: the 95\% bootstrap interval excludes
zero. --: every version made the same choice, so there is nothing to rank. All versions: the test fixed in the plan (12 world model, 12 LightGBM and the log-linear model). Within a kind of
model: added after the first results.}
\label{tab:link}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llrrrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{All 25 versions} & \multicolumn{3}{c}{World model versions} & \multicolumn{3}{c}{LightGBM versions} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}
World & Planning & Lift & Price choice & Stock & Lift & Price choice & Stock & Lift & Price choice & Stock \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""
    (GEN / "tab_link.tex").write_text(tab)


def table_h2h():
    h = pd.read_csv(RES / "head_to_head.csv")
    name = {"world model": "World model", "log-linear": "Log-linear", "LightGBM": "LightGBM"}
    rows = []
    for shape in SHAPES:
        for (a, b) in (("world model", "log-linear"), ("world model", "LightGBM"), ("log-linear", "LightGBM")):
            cells = []
            for how in ("base", "median", "best"):
                r = h[(h["shape"] == shape) & (h.a == a) & (h.b == b) & (h.how == how)]
                if not len(r):
                    cells.append("")
                    continue
                r = r.iloc[0]
                p = "$<$0.001" if r.sign_p < 0.001 else f"{r.sign_p:.3f}"
                f = lambda x: f"{x:+.2f}".replace("-", "$-$")
                cells.append(f"{int(r.a_ahead)}/{int(r.worlds)} ({p}); {f(r.median_diff)} [{f(r.lo)}, {f(r.hi)}]")
            lab = SHAPE[shape].replace(" world", "").capitalize() if a == "world model" and b == "log-linear" else ""
            rows.append(f"{lab} & {name[a]} vs {name[b]} & " + " & ".join(cells) + r" \\")
    tab = r"""\begin{table*}[!htbp]
\centering
\caption{\textbf{Simulation: the three models with the one-way rule, head to head on lift error, with the world as the unit} (added after the
first results). Each cell: worlds in which the first model has the lower lift error on new plans, of all worlds (two-sided
sign test), then the median paired difference in error (negative favours the first model) with a 95\% interval from
a bootstrap over worlds. Base: one version of each model. Median and best: each model's median and best version on
the held-out plans (best is an oracle check) over 12 world model, 12 LightGBM and 6 log-linear versions. The kinked base comparison has 40
worlds (seeds 101 to 110); the tuned comparisons have 12.}
\label{tab:h2h}
\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lllll}
\toprule
World & Comparison & Base version & Median version & Best version \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""
    (GEN / "tab_h2h.tex").write_text(tab)
    X = {}
    for _, r in h.iterrows():
        tag = {"base": "Base", "median": "Med", "best": "Best"}[r.how] + {"loglinear": "L", "bent": "B", "kinked": "K"}[
            r["shape"]] + {("world model", "log-linear"): "WmLl", ("world model", "LightGBM"): "WmLgb",
                           ("log-linear", "LightGBM"): "LlLgb"}[(r.a, r.b)]
        X[f"hh{tag}Won"] = str(int(r.a_ahead))
        X[f"hh{tag}N"] = str(int(r.worlds))
        X[f"hh{tag}P"] = "below 0.001" if r.sign_p < 0.001 else f"{r.sign_p:.3f}"
        X[f"hh{tag}Diff"] = f"{r.median_diff:.2f}"
        X[f"hh{tag}Ci"] = f"{r.lo:.2f} to {r.hi:.2f}"
        X[f"hh{tag}A"], X[f"hh{tag}B"] = f"{r.a_median:.2f}", f"{r.b_median:.2f}"
    return X


REAL = [("wm_d32_s2000_h26", "World model"), ("wm_rr", "\\quad + recorded regular price"),
        ("wm_shape", "\\quad + one-way rule"), ("lgb_l31_r500_m20", "LightGBM"),
        ("lgb_rr", "\\quad + recorded regular price"), ("lgb_shape", "\\quad + one-way rule"),
        ("loglinear", "Log-linear"), ("loglinear_rr", "\\quad + recorded regular price"),
        ("loglinear_shape", "\\quad + one-way rule")]


def all_deep(s):
    """real_groups.csv's Frat "deep" rows are the deep cuts WITH display or circular support (amendment 6 moved the
    pure ones to "deep_pure"); every deep cut is read from real_alldeep.csv (scripts/paper3_real_alldeep.py)."""
    al = pd.read_csv(RES / "real_alldeep.csv")
    al = al[al.data == "frat"].assign(group="deep")
    return pd.concat([s[~((s.data == "frat") & (s.group == "deep"))], al[s.columns.intersection(al.columns)]],
                     ignore_index=True)


def table_real():
    s = all_deep(pd.read_csv(RES / "real_groups.csv"))
    pr = pd.read_csv(RES / "real_pairs.csv")
    cols = [("frat", "deep"), ("frat", "deep_pure"), ("frat_d20", "deep_pure"), ("cj", "deep_pure"),
            ("frat", "clean_move"), ("m5", "regular_move")]
    get = lambda data, g, v: s[(s.data == data) & (s.group == g) & (s.version == v)].iloc[0]
    lines = []
    for v, lab in REAL:
        lines.append(lab + " & " + " & ".join(f"{get(data, g, v).abs_error:.3f}" for data, g in cols) + r" \\")
    n = lambda data, g: f"{int(s[(s.data == data) & (s.group == g)].rows.max()):,}"
    o = lambda data, g: int(s[(s.data == data) & (s.group == g)].origins.max())
    head = " & ".join(f"{n(data, g)} / {o(data, g)}" for data, g in cols)
    tab = r"""\begin{table*}[!htbp]
\centering
\caption{\textbf{Real data: sales error on the rarest plans that were actually run} (added after the first results;
Appendix~\ref{app:plan}). Summed absolute error over summed sales, median over the forecast origins; lower is
better. Deep cuts: every cut deeper than the threshold (30\% or 20\%) was removed from training and the held-out
weeks with such a cut are scored; pure: no recorded display or circular support.
Lasting moves: on the Frat, a recorded regular price 10\% or more from its last value, steady for four weeks before
the origin and through every held-out week; on M5, a move of 5\% or more in a constructed regular price. These are
sales that happened, not plans never run.}
\label{tab:real}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{4}{c}{Deep cuts never seen in training} & \multicolumn{2}{c}{Lasting regular-price moves} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
 & Frat $>$30\% & Frat $>$30\%, pure & Frat $>$20\%, pure & Complete Journey $>$30\%, pure & Frat & M5 \\
Item-weeks / origins & """ + head + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table*}
"""
    (GEN / "tab_real.tex").write_text(tab)
    X = {}
    dtag = {"frat": "F", "frat_d20": "T", "cj": "C", "m5": "M"}
    gtag = {"deep": "Deep", "deep_pure": "Pure", "clean_move": "Move", "regular_move": "Move", "all": "All",
            "rest": "Rest"}
    vtag = {"wm_d32_s2000_h26": "Wm", "wm_rr": "WmRr", "wm_shape": "WmShape", "lgb_l31_r500_m20": "Lgb",
            "lgb_rr": "LgbRr", "lgb_shape": "LgbShape", "loglinear": "Ll", "loglinear_rr": "LlRr",
            "loglinear_shape": "LlShape"}
    for _, r in s.iterrows():
        if r.group in gtag and not (r.data == "frat" and r.group == "regular_move"):
            X[f"re{dtag[r.data]}{gtag[r.group]}{vtag[r.version]}"] = f"{r.abs_error:.2f}"
    for data, g in cols:
        X[f"rn{dtag[data]}{gtag[g]}"], X[f"ro{dtag[data]}{gtag[g]}"] = n(data, g), WORDS[o(data, g)]
    for _, r in pr.iterrows():
        if r.group not in ("deep", "deep_pure", "clean_move", "regular_move") or \
                (r.data == "frat" and r.group == "regular_move"):
            continue
        tag = dtag[r.data] + gtag[r.group] + vtag[r.a] + "V" + vtag[r.b]
        X[f"rp{tag}"] = f"{r['diff']:.3f}"
        X[f"rp{tag}Ci"] = f"{r.lo:.3f} to {r.hi:.3f}"
        X[f"rp{tag}Won"], X[f"rp{tag}Of"] = WORDS[int(r.origins_a_ahead)], WORDS[int(r.origins)]
    return X


def pairs_dosing():
    pr = pd.read_csv(RES / "dosing_pairs.csv").set_index(["a", "b"])
    out = {}
    for (a, b), tag in ((("wm_shape_exp", "wm_shape"), "VsShape"), (("wm_shape_exp", "loglinear_shape_exp"), "VsLl"),
                        (("wm_shape_exp", "lgb_shape_exp"), "VsLgb")):
        r = pr.loc[(a, b)]
        out[f"dsExp{tag}Won"] = WORDS[int(r.a_ahead)]
        out[f"dsExp{tag}P"] = "below 0.001" if r.sign_p < 0.001 else f"{r.sign_p:.3f}"
    return out


def table_dosing():
    v = pd.read_csv(RES / "dosing_versions.csv")
    L = pd.read_csv(RES / "dosing_link.csv")
    show = [("wm_d32_s2000_h26", "World model"), ("wm_shape", "\\quad + one-way rule"), ("lgb_l31_r500_m20", "LightGBM"),
            ("lgb_shape", "\\quad + one-way rule"), ("loglinear", "Log-linear"), ("loglinear_shape", "\\quad + one-way rule"),
            ("wm_d32_s2000_h26_exp", "World model, drug level"), ("wm_shape_exp", "\\quad + one-way rule"),
            ("lgb_l31_r500_m20_exp", "LightGBM, drug level"), ("lgb_shape_exp", "\\quad + one-way rule"),
            ("loglinear_exp", "Log-linear, drug level"), ("loglinear_shape_exp", "\\quad + one-way rule")]
    lines = []
    for ver, lab in show:
        x = v[v.version == ver].groupby("strength")[["err_mean", "ratio_dose_60"]].median()
        cells = [f"{x.loc[s_, 'err_mean']:.2f}" for s_ in (0.0, 0.5, 1.0, 1.5)] + \
                [f"{x.loc[s_, 'ratio_dose_60']:.2f}".replace("-", "$-$") for s_ in (0.0, 0.5, 1.0, 1.5)]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    tab = r"""\begin{table*}[!htbp]
\centering
\caption{\textbf{The clinic} (added; Appendix~\ref{app:plan}). Medians over three seeds at each dosing strength
(how closely doses follow severity). Rows marked drug level are given the level built up from recent doses in
place of the day's dose (amendment 9). Error on new doses as in the retail study (capped at 3.00, a twentyfold miss or a
wrong sign); predicted change over true change for every planned dose raised to 60\% of the maximum.}
\label{tab:dosing}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{Error on new doses} & \multicolumn{4}{c}{Change ratio, 60\% dose} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Strength & 0 & 0.5 & 1 & 1.5 & 0 & 0.5 & 1 & 1.5 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (GEN / "tab_dosing.tex").write_text(tab)
    a = L[L.versions_of == "all"]
    w = L[L.versions_of == "world model"].set_index("strength")
    conf = v[v.strength > 0]
    med = lambda ver, col: conf[conf.version == ver][col].median()
    zero = v[v.strength == 0].groupby("version")["err_mean"].median()
    return {"dsLinkLo": f"{a.spearman.min():.2f}", "dsLinkHi": f"{a.spearman.max():.2f}",
            "dsWmLinkHigh": f"{w.loc[1.5, 'spearman']:.2f}", "dsWmLinkZero": f"{w.loc[0.0, 'spearman']:.2f}", "dsWmLinkZeroCi": f"{w.loc[0.0, 'lo']:.2f} to {w.loc[0.0, 'hi']:.2f}", "dsWmLinkHighCi": f"{w.loc[1.5, 'lo']:.2f} to {w.loc[1.5, 'hi']:.2f}",
            "dsWmZero": f"{zero['wm_d32_s2000_h26']:.2f}", "dsLgbZero": f"{zero['lgb_l31_r500_m20']:.2f}",
            "dsLlZero": f"{zero['loglinear']:.2f}",
            "dsWmRatio": f"{med('wm_d32_s2000_h26', 'ratio_dose_60'):.2f}",
            "dsLgbRatio": f"{med('lgb_l31_r500_m20', 'ratio_dose_60'):.2f}",
            "dsShapeRatio": f"{med('wm_shape', 'ratio_dose_60'):.2f}",
            "dsLlShapeRatio": f"{med('loglinear_shape', 'ratio_dose_60'):.2f}",
            "dsLgbShapeRatio": f"{med('lgb_shape', 'ratio_dose_60'):.2f}",
            "dsFits": f"{len(v):,}",
            "dsExpShapeErr": f"{v[v.version == 'wm_shape_exp'].err_mean.median():.2f}",
            "dsShapeErr": f"{v[v.version == 'wm_shape'].err_mean.median():.2f}",
            "dsExpRatioLo": f"{conf[conf.version == 'wm_shape_exp'].groupby('strength').ratio_dose_60.median().min():.2f}",
            "dsExpRatioHi": f"{conf[conf.version == 'wm_shape_exp'].groupby('strength').ratio_dose_60.median().max():.2f}",
            **pairs_dosing()}


def control():
    """Amendment 11: the carts (scripts/paper3_control.py, summarised by scripts/paper3_control_analysis.py)."""
    v = pd.read_csv(RES / "control_versions.csv")
    L = pd.read_csv(RES / "control_link.csv")
    P = pd.read_csv(RES / "control_pairs.csv").set_index(["shape", "against"])
    first = v[v.seed <= 103]
    err = first.groupby(["shape", "version"]).err_mean.median()
    names = {"wm_d32_s2000_h26": "Wm", "wm_jepa": "Jepa", "wm_latent": "Latent", "wm_latent7": "LatentSeven",
             "wm_state": "State", "wm_rule": "Rule", "lgb_l31_r500_m20": "Lgb", "lgb_state": "LgbState",
             "lgb_rule": "LgbRule", "linear": "Ll", "linear_state": "LlState", "linear_rule": "LlRule"}
    X = {}
    for shape, tag in (("linear", "Lin"), ("stiction", "Sti")):
        for ver, n in names.items():
            X[f"ct{tag}{n}"] = f"{err[(shape, ver)]:.2f}"
        r = first[first["shape"] == shape].groupby("version").ratio_push_100.median()
        X[f"ctPush{tag}Wm"], X[f"ctPush{tag}Rule"] = f"{r['wm_d32_s2000_h26']:.2f}", f"{r['wm_rule']:.2f}"
        X[f"ctPush{tag}LgbRule"] = f"{r['lgb_rule']:.2f}"
        for other, o in (("linear_rule", "Ll"), ("lgb_rule", "Lgb")):
            q = P.loc[(shape, other)]
            word = lambda k: WORDS[k] if k < len(WORDS) else str(k)
            X[f"ct{tag}{o}Won"], X[f"ct{tag}{o}N"] = word(int(q.won)), word(int(q.worlds))
            X[f"ct{tag}{o}P"] = "below 0.001" if q.p < 0.001 else f"{q.p:.2f}"
    a = L[L.within == "all"]
    w = L[L.within == "world model"]
    X["ctLinkZeroLo"], X["ctLinkZeroHi"] = f"{a[a.strength == 0].rho.min():.2f}", f"{a[a.strength == 0].rho.max():.2f}"
    c = a[a.strength > 0]
    X["ctLinkConfLo"], X["ctLinkConfHi"] = f"{c.rho.min():.2f}", f"{c.rho.max():.2f}"
    wc = w[w.strength > 0]
    lo = wc.loc[wc.rho.idxmin()]
    X["ctWmLinkRev"], X["ctWmLinkRevCi"] = f"{lo.rho:.2f}", f"{lo.lo:.2f} to {lo.hi:.2f}"
    X["ctWmLinkRevStrength"] = f"{lo.strength:g}"
    X["ctWmLinkRevShape"] = "linear push" if lo["shape"] == "linear" else "static friction"
    X["ctWmLinkPosHi"] = f"{wc.rho.max():.2f}"
    X["ctWmLinkPosLo"] = f"{wc[wc.strength == 1].rho.min():.2f}"
    X["ctFits"] = f"{len(v):,}"
    rows = []
    for within, lab in (("all", "All 25 versions"), ("world model", "World model's 12")):
        for shape, sl in (("linear", "linear push"), ("stiction", "static friction")):
            x = L[(L.within == within) & (L["shape"] == shape)].set_index("strength")
            cells = [f"{x.loc[k, 'rho']:.2f} ({x.loc[k, 'lo']:.2f}, {x.loc[k, 'hi']:.2f})" for k in (0.0, 0.5, 1.0, 1.5)]
            rows.append(f"{lab}, {sl} & " + " & ".join(cells).replace("-", "$-$") + r" \\")
    (GEN / "tab_control_link.tex").write_text(r"""\begin{table*}[!htbp]
\centering
\caption{\textbf{Carts: does forecasting the past well go with better answers about new pushes?} Rank correlation
between forecast error and error on new pushes over versions, within each world, averaged over three seeds, with a
95\% bootstrap interval over versions, at each operator strength (how strongly the pushes follow the headwind; 0 is
at random). Positive means better forecasters gave better answers (added; amendment 11).}
\label{tab:control_link}
\footnotesize
\begin{tabular}{lcccc}
\toprule
Operator strength & 0 & 0.5 & 1 & 1.5 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
    return X


def pct_macros():
    """Median sales error over forecast origins on the Frat (30% threshold), as a percentage to one decimal, for the
    sentences that quote the real-data result (from real_groups.csv)."""
    g = all_deep(pd.read_csv(RES / "real_groups.csv"))
    g = g[g.data == "frat"].set_index(["group", "version"])["abs_error"]
    names = {"wm_d32_s2000_h26": "Wm", "wm_rr": "WmRr", "wm_shape": "WmShape", "lgb_l31_r500_m20": "Lgb",
             "lgb_rr": "LgbRr", "lgb_shape": "LgbShape", "loglinear": "Ll", "loglinear_shape": "LlShape"}
    X = {}
    for grp, tag in (("deep_pure", "Pure"), ("deep", "Deep")):
        for v, n in names.items():
            X[f"pcF{tag}{n}"] = f"{100 * g[(grp, v)]:.1f}\\%"
    return X


def nostate_macros():
    """Amendment 10: the world model without its recurrent cell (nostate.csv), and, added after its results, the
    version with the rules but without the cell against the log-linear model with the rules in the kinked world."""
    n = pd.read_csv(RES / "nostate.csv").set_index(["shape", "a"])
    X = {}
    word = lambda k: WORDS[k] if k < len(WORDS) else str(k)
    for (s, a), r in n.iterrows():
        tag = ("B" if s == "bent" else "K") + ("Shape" if "shape" in a else "Plain")
        X[f"ns{tag}Won"], X[f"ns{tag}N"] = word(int(r.a_ahead)), word(int(r.worlds))
        X[f"ns{tag}P"] = f"{r.sign_p:.2f}"
        X[f"ns{tag}Diff"], X[f"ns{tag}Ci"] = f"{r.median_diff:.3f}", f"{r.lo:.3f} to {r.hi:.3f}"
        X[f"ns{tag}A"], X[f"ns{tag}B"] = f"{r.a_median:.2f}", f"{r.b_median:.2f}"
    v = pd.read_csv(RES / "versions.csv")
    v = v[(v.explore == 0) & (v["shape"] == "kinked")]
    w = v.pivot_table(index=["confounding", "seed"], columns="version", values="err_mean")
    x = (w["wm_shape_nostate"] - w["loglinear_shape"]).dropna()
    X["nsKLlWon"], X["nsKLlN"] = word(int((x < 0).sum())), word(len(x))
    return X


def macros(d, L):
    plain, tl = d[d.explore == 0], d[d.explore > 0]
    t = med(plain, ["rmsse", "err_mean", "regular_loss", "stock_mean", "promo_loss"] +
            [f"ratio_{p}" for p in PLAN_LABEL])
    e = lambda s, v, c="err_mean", f="{:.2f}": f.format(t.loc[(s, v), c])
    X = {}
    for s, k in (("loglinear", "L"), ("bent", "B"), ("kinked", "K")):
        for v, tag in (("loglinear_shape", "LlShape"), ("lgb_shape", "LgbShape"),("wm_d32_s2000_h26", "Wm"), ("lgb_l31_r500_m20", "Lgb"), ("loglinear", "Ll"),
                       ("loglinear_rr", "LlRr"), ("wm_rr", "WmRr"), ("lgb_rr", "LgbRr"), ("wm_ll", "Split"),
                       ("lgb_ll", "LgbSplit"), ("wm_shape", "Shape"), ("wm_jepa", "Jepa"), ("wm_latent", "Latent"),
                       ("wm_overshoot", "Over"), ("wm_adajepa", "Adapt")):
            if (s, v) not in t.index:
                continue
            X[f"err{k}{tag}"] = e(s, v)
            X[f"fc{k}{tag}"] = e(s, v, "rmsse", "{:.3f}")
            X[f"cutsix{k}{tag}"] = e(s, v, "ratio_deeper_60", "{:.1f}")
            X[f"regdown{k}{tag}"] = e(s, v, "ratio_regular_-10", "{:.1f}")
            X[f"regup{k}{tag}"] = e(s, v, "ratio_regular_+10", "{:.2f}")
            X[f"price{k}{tag}"] = f"{100 * t.loc[(s, v), 'regular_loss']:.1f}"
        w = plain[plain["shape"] == s].pivot_table(index=["confounding", "seed"], columns="version", values="err_mean")
        X[f"shapeWins{k}"] = WORDS[int((w["wm_shape"] < w.drop(columns="wm_shape").min(axis=1)).sum())]
        X[f"shapeBeatsLl{k}"] = WORDS[int((w["wm_shape"] < w["loglinear_shape"]).sum())]
        X[f"shapeBeatsLgb{k}"] = WORDS[int((w["wm_shape"] < w["lgb_shape"]).sum())]
        X[f"worlds{k}"] = WORDS[len(w)]
        if s == "kinked":
            continue
        tt = tl[tl["shape"] == s].groupby("version")["err_mean"].median()
        X[f"tlLlShape{k}"] = f"{tt['loglinear_shape']:.2f}"
        X[f"tlShape{k}"], X[f"tlLgb{k}"], X[f"tlWm{k}"] = (f"{tt['wm_shape']:.2f}", f"{tt['lgb_l31_r500_m20']:.2f}",
                                                         f"{tt['wm_d32_s2000_h26']:.2f}")
        a = L[(L["shape"] == s) & (L.measure == "err_mean")]
        for who, tag in (("all", "All"), ("world model", "Wm"), ("LightGBM", "Lgb")):
            r = a[a.versions_of == who].set_index("confounding")
            X[f"link{k}{tag}Lo"], X[f"link{k}{tag}Hi"] = f"{r.spearman.min():.2f}", f"{r.spearman.max():.2f}"
            for c, ct in ((0.0, "Zero"), (1.0, "One"), (1.5, "OneHalf")):
                X[f"link{k}{tag}{ct}"] = f"{r.loc[c, 'spearman']:.2f}"
                X[f"link{k}{tag}{ct}Ci"] = f"{r.loc[c, 'lo']:.2f} to {r.loc[c, 'hi']:.2f}"
    a = L[(L.measure == "err_mean") & (L.versions_of == "all")]
    X["linkAllMin"], X["linkAllMax"] = f"{a.spearman.min():.2f}", f"{a.spearman.max():.2f}"
    full = pd.read_csv(RES / "versions.csv")
    real = len(list((RES / "real").rglob("*.json")))
    X["nFits"] = f"{len(full) + real + len(pd.read_csv(RES / 'dosing_versions.csv')):,}"
    jepa_like = ["wm_jepa", "wm_latent", "wm_overshoot", "wm_adajepa"]
    X["errLActLo"] = f"{t.loc[[('loglinear', v) for v in jepa_like], 'err_mean'].min():.2f}"
    X["errLActHi"] = f"{t.loc[[('loglinear', v) for v in jepa_like], 'err_mean'].max():.2f}"
    X["errBActLo"] = f"{t.loc[[('bent', v) for v in jepa_like], 'err_mean'].min():.2f}"
    X["errBActHi"] = f"{t.loc[[('bent', v) for v in jepa_like], 'err_mean'].max():.2f}"
    X.update(table_h2h())
    X.update(table_real())
    X.update(table_dosing())
    X.update(nostate_macros())
    X.update(pct_macros())
    X.update(control())
    import re
    num = re.compile(r"-(?=\d)")  # a typeset minus sign in every number
    (GEN / "p3_macros.tex").write_text("".join(
        f"\\newcommand{{\\{k}}}{{{num.sub(lambda m: chr(0x2212), str(v))}}}\n" for k, v in X.items()))
    return X


def main():
    use_style()
    d = pd.read_csv(RES / "versions.csv")
    d = d[d.seed <= 103]  # seeds 104 to 110 (amendment 4) enter only the head-to-head of tab_h2h
    d = d[~d.version.str.endswith("_nostate")]  # amendment 10 enters only through nostate.csv
    L = pd.read_csv(RES / "link.csv")
    fig_shapes()
    fig_ratio(d[d.explore == 0])
    fig_link(d[d.explore == 0], L)
    fig_remedies(d)
    tables(d, L)
    X = macros(d, L)
    print({k: X[k] for k in list(X)[:12]})


if __name__ == "__main__":
    main()
