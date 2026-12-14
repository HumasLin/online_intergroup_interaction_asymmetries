#!/usr/bin/env python3
"""Figure 1: six accommodation scores (three hypothesis pairs) and three contrasts.

Uses existing whole-thread bootstrap results; no new thread bootstrap is run.
For the six scores, reuses the pooled estimates from Figure S3 if available,
otherwise reproduces its second-stage percentile-bootstrap REML calculation.
For contrasts, uses the original Figure 1 REML estimates and normal-theory CIs.

Run from repository root: python scripts/plot_h3_figure1.py --indir results/h3
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from scipy.optimize import minimize_scalar

BASE_FONT_SIZE = 22
FONT_SIZE = BASE_FONT_SIZE * 1.5
TICK_FONT_SIZE = FONT_SIZE
STYLE_SCALE = 2
FIGSIZE = (34, 24)
plt.rcParams.update({
    "font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE,
    "axes.labelsize": FONT_SIZE, "xtick.labelsize": TICK_FONT_SIZE,
    "ytick.labelsize": TICK_FONT_SIZE, "legend.fontsize": FONT_SIZE,
})
ORDER = ["Q1_AI_to_A", "Q2_AI_to_I", "Q3_I_to_AI", "Q4_A_to_AI",
         "Q5_I_to_A", "Q6_A_to_I"]
CONTRASTS = ["H3a", "H3b", "H3c"]
TITLES = dict(zip(ORDER, ["{A, I}→A", "{A, I}→I", "I→{A, I}",
                         "A→{A, I}", "I→A", "A→I"]))

CONTRAST_TITLES = {
    "H3a": "{A, I}→A vs.\n{A, I}→I",
    "H3b": "I→{A, I} vs.\nA→{A, I}",
    "H3c": "I→A vs.\nA→I",
}

def reml(y,se):
    y,se=np.asarray(y,float),np.asarray(se,float); vi=se**2
    keep=np.isfinite(y)&np.isfinite(vi)&(vi>0); y,vi=y[keep],vi[keep]
    def nll(t):
        v=vi+t; w=1/v; mu=np.sum(w*y)/np.sum(w)
        return .5*(np.sum(np.log(v))+np.log(np.sum(w))+np.sum(w*(y-mu)**2))
    upper=max(np.var(y,ddof=1)*100,np.max(vi)*100,1e-8)
    t=max(0,float(minimize_scalar(nll,bounds=(0,upper),method="bounded").x))
    w=1/(vi+t)
    return float(np.sum(w*y)/np.sum(w)),t


def pooled(allsub,boot,nboot,seed):
    rng=np.random.default_rng(seed); rows=[]
    for q in ORDER:
        g=allsub[allsub.quantity.eq(q)].sort_values("subreddit_index").reset_index(drop=True)
        idx=g.subreddit_index.astype(int).to_numpy(); est=g.estimate.to_numpy(float); se=g.bootstrap_se.to_numpy(float)
        mu,tau=reml(est,se); k=len(g); pb=np.empty(nboot)
        for b in range(nboot):
            pos=rng.integers(0,k,k); e=np.array([boot[q][idx[j]][rng.integers(len(boot[q][idx[j]]))] for j in pos])
            pb[b],_=reml(e,se[pos])
        rows.append(dict(quantity=q,pooled_estimate=mu,ci_lower=np.percentile(pb,2.5),
                         ci_upper=np.percentile(pb,97.5),tau2_REML=tau,k=k,n_meta_boot=nboot))
    return pd.DataFrame(rows)


def panel(ax,d,m,title,xlim,subs,show_y=False):
    n=len(subs)
    ymap={s:n-i for i,s in enumerate(subs)}
    d=d.copy()
    d["y"]=d.subreddit.map(ymap)
    d=d.sort_values("y",ascending=False)

    if xlim[0] <= 0 <= xlim[1]:
        ax.axvline(0,ls="--",lw=.9,color="black",alpha=.25,zorder=0)

    e=d.estimate.to_numpy(float)
    l=d.ci_lower.to_numpy(float)
    h=d.ci_upper.to_numpy(float)
    y=d.y.to_numpy(float)

    h1=ax.errorbar(
        (l+h)/2,y,
        xerr=(h-l)/2,
        fmt="none",
        ms=2.8 * STYLE_SCALE,
        color="black",
        ecolor="black",
        elinewidth=.8 * STYLE_SCALE,
        capsize=1.8 * STYLE_SCALE, capthick=STYLE_SCALE * plt.rcParams["lines.markeredgewidth"],
        ls="none",
        zorder=3,
    )

    ax.plot(e,y,"o",ms=2.8 * STYLE_SCALE,color="black",zorder=3)

    yp=n+1
    p=float(m.pooled_estimate)
    pl=float(m.ci_lower)
    ph=float(m.ci_upper)

    h2=ax.errorbar(
        [(pl+ph)/2],[yp],
        xerr=[(ph-pl)/2],
        fmt="none",
        ms=4.5 * STYLE_SCALE,
        color="red",
        ecolor="red",
        elinewidth=1.3 * STYLE_SCALE,
        capsize=3 * STYLE_SCALE, capthick=STYLE_SCALE * plt.rcParams["lines.markeredgewidth"],
        ls="none",
        zorder=4,
    )

    ax.plot([p],[yp],"o",ms=4.5 * STYLE_SCALE,color="red",zorder=4)

    ax.set(xlim=xlim,ylim=(.5,n+2.7))
    ax.set_title(title, loc="center", multialignment="center")
    ax.set_yticks(np.r_[yp,np.arange(n,0,-1)])

    # Match final plot_h3_combined styling:
    # subtle dashed separators BETWEEN subreddit rows.
    ax.grid(False)
    for y_grid in np.arange(1.5,n+1,1):
        ax.axhline(
            y_grid,
            ls=(0,(3,8)),
            lw=.5 * STYLE_SCALE,
            color="gray",
            alpha=.75,
            zorder=0,
        )

    if show_y:
        ax.set_yticklabels([""]+subs)
    ax.tick_params(axis="y",length=0,labelleft=show_y)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.8)
        spine.set_alpha(.55)

    return (ax.errorbar([],[],xerr=[],fmt="o",ms=2.8 * STYLE_SCALE,color="black",elinewidth=.8 * STYLE_SCALE,capsize=1.8 * STYLE_SCALE, capthick=STYLE_SCALE * plt.rcParams["lines.markeredgewidth"]),
            ax.errorbar([],[],xerr=[],fmt="o",ms=4.5 * STYLE_SCALE,color="red",elinewidth=1.3 * STYLE_SCALE,capsize=3 * STYLE_SCALE, capthick=STYLE_SCALE * plt.rcParams["lines.markeredgewidth"]))

def load_boot(indir, six):
    boot = {q: {} for q in ORDER}
    for idx in sorted(six.subreddit_index.unique()):
        idx = int(idx)
        files = list((indir / "boot").glob(f"boot_{idx:03d}_*.npz"))
        if len(files) != 1:
            raise FileNotFoundError(f"Expected exactly one bootstrap file for index {idx}")
        with np.load(files[0]) as z:
            for q in ORDER:
                boot[q][idx] = np.asarray(z[f"six_{q}"], float)
    return boot


def common_xlim(sub, meta, min_pad=.003, fraction=.06):
    lo = min(sub.ci_lower.min(), meta.ci_lower.min(),
             sub.estimate.min(), meta.pooled_estimate.min())
    hi = max(sub.ci_upper.max(), meta.ci_upper.max(),
             sub.estimate.max(), meta.pooled_estimate.max())
    pad = max(min_pad, fraction * (hi - lo))
    return lo - pad, hi + pad


def compact_tick(x, pos=None):
    """Two decimal places, no leading zero; avoid negative zero."""
    label = f"{x:.2f}"
    if label == "-0.00":
        label = "0.00"
    if label.startswith("-0."):
        return "−" + label[2:]
    if label.startswith("0."):
        return label[1:]
    return label.replace("-", "−")


def center(axes):
    return (axes[0].get_position().x0 + axes[-1].get_position().x1)/2


def make_figure(six, score_meta, diffs, diff_meta):
    subs = sorted(six.subreddit.unique())
    for key in ORDER + CONTRASTS:
        frame, col = (six, "quantity") if key in ORDER else (diffs, "contrast")
        names = frame.loc[frame[col].eq(key), "subreddit"]
        if names.duplicated().any() or set(names) != set(subs):
            raise ValueError(f"Subreddit coverage mismatch or duplicate rows for {key}")
    score_lim = common_xlim(six, score_meta)
    contrast_lim = common_xlim(diffs, diff_meta, .005, .05)
    # Include zero as the null reference for every contrast.
    contrast_lim = (min(contrast_lim[0], -.005), max(contrast_lim[1], .005))

    fig = plt.figure(figsize=FIGSIZE, dpi=200)
    # Nine equally wide columns with identical gaps.
    gs = fig.add_gridspec(1, 9, left=.135, right=.995,
                          bottom=.085, top=.915, wspace=.12)
    axes = []
    for i in range(9):
        sharex = axes[0] if 0 < i < 6 else axes[6] if i > 6 else None
        axes.append(fig.add_subplot(gs[0, i], sharey=axes[0] if i else None,
                                    sharex=sharex))
    handles = None
    for i, (ax, q) in enumerate(zip(axes[:6], ORDER)):
        hs = panel(ax, six[six.quantity.eq(q)], score_meta[score_meta.quantity.eq(q)].iloc[0],
                   TITLES[q], score_lim, subs, show_y=i==0)
        if handles is None:
            handles = hs
    for ax, h in zip(axes[6:], CONTRASTS):
        panel(ax, diffs[diffs.contrast.eq(h)], diff_meta[diff_meta.contrast.eq(h)].iloc[0],
              CONTRAST_TITLES[h], contrast_lim, subs)
    for i, ax in enumerate(axes):
        ax.text(.02, .99, chr(ord("A") + i), transform=ax.transAxes,
                ha="left", va="top", fontsize=FONT_SIZE, fontweight="bold")
    # Keep labels away from panel edges so neighboring ticks do not collide.
    for ax, limits in ((axes[0], score_lim), (axes[6], contrast_lim)):
        lo, hi = limits
        ax.xaxis.set_major_formatter(FuncFormatter(compact_tick))
        ticks = MaxNLocator(nbins=3, min_n_ticks=1).tick_values(lo, hi)
        inset = .07 * (hi - lo)
        ticks = ticks[(ticks >= lo + inset) & (ticks <= hi - inset)]
        if len(ticks) >= 2:
            ax.set_xticks(ticks)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=2, min_n_ticks=1))

    # One common legend; no section or paired-hypothesis supertitles.
    # Anchor just above the tallest (now two-line) column title.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    title_top = max(ax.title.get_window_extent(renderer).y1 for ax in axes)
    legend_y = fig.transFigure.inverted().transform((0, title_top))[1]
    legend_y += 6 / (72 * fig.get_figheight())
    fig.legend(handles, ["Bootstrapped Estimates", "Pooled Estimates"], loc="lower center",
               bbox_to_anchor=(center(axes), legend_y), ncol=2, frameon=False,
               borderaxespad=0)

    # Divider centered in the ordinary gap between columns six and seven.
    x = (axes[5].get_position().x1 + axes[6].get_position().x0)/2
    fig.add_artist(plt.Line2D([x,x], [axes[0].get_position().y0, axes[0].get_position().y1], transform=fig.transFigure,
                              color="black", lw=1.8, alpha=.85))

    # Place both section x-axis labels just six points below the tick labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    y = min(ax.xaxis.get_tightbbox(renderer).y0 for ax in axes)
    y = fig.transFigure.inverted().transform((0,y))[1] - 6/(72*fig.get_figheight())
    fig.text(center(axes[:6]), y, "Linguistic Accommodation Score", ha="center", va="top")
    fig.text(center(axes[6:]), y, "Linguistic Accommodation Difference",
             ha="center", va="top")
    return fig, axes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--indir", default="results/h3")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--patterns-meta", default=None, help="Optional path to the pooled Figure S3 CSV")
    ap.add_argument("--n-meta-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--prefix", default="h3_figure1_nine_columns")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    indir = Path(args.indir)
    outdir = Path(args.outdir) if args.outdir else indir
    outdir.mkdir(parents=True, exist_ok=True)

    six = pd.read_csv(indir / "h3_subreddit_six_quantities.csv")
    six = six[six.quantity.isin(ORDER)].copy()
    if args.patterns_meta:
        cache = Path(args.patterns_meta)
    else:
        candidates = [indir / "h3_pooled_eight_quantities_percentile_bootstrap.csv",
                      outdir / "h3_pooled_eight_quantities_percentile_bootstrap.csv"]
        cache = next((p for p in candidates if p.is_file()), None)
    if cache is not None:
        print(f"Reusing pooled accommodation scores from {cache}")
        score_meta = pd.read_csv(cache)
        score_meta = score_meta[score_meta.quantity.isin(ORDER)].copy()
    else:
        print("Computing pooled scores from existing bootstrap replicates (no thread resampling).")
        score_meta = pooled(six, load_boot(indir, six), args.n_meta_boot, args.seed + 100000)
    if set(score_meta.quantity) != set(ORDER) or score_meta.quantity.duplicated().any():
        raise ValueError("Expected exactly one pooled estimate for each of the six patterns.")

    diffs = pd.read_csv(indir / "h3_subreddit_three_differences.csv").rename(columns={
        "difference_estimate": "estimate", "difference_ci_lower": "ci_lower",
        "difference_ci_upper": "ci_upper"})
    diffs = diffs[diffs.contrast.isin(CONTRASTS)].copy()
    diff_meta = pd.read_csv(indir / "h3_reml_three_differences.csv").rename(columns={
        "pooled_difference": "pooled_estimate"})
    diff_meta = diff_meta[diff_meta.contrast.isin(CONTRASTS)].copy()
    if set(diff_meta.contrast) != set(CONTRASTS) or diff_meta.contrast.duplicated().any():
        raise ValueError("Expected exactly one pooled estimate for each contrast.")
    fig, axes = make_figure(six, score_meta, diffs, diff_meta)
    # Preserve the nine-row report used by the replication runner's validation
    # and make its estimates identical to the values plotted in Figure 1.
    rows = []
    for _, r in score_meta.iterrows():
        g = six[six.quantity.eq(r.quantity)]
        rows.append(dict(kind="score", pattern=r.quantity, description=TITLES[r.quantity],
                         estimate=r.pooled_estimate, ci_lower=r.ci_lower, ci_upper=r.ci_upper,
                         ci_method="second-stage percentile bootstrap", tau2_REML=r.tau2_REML,
                         k=int(r.k), n_boot=int(g.n_boot.iloc[0]), n_meta_boot=int(r.n_meta_boot)))
    for _, r in diff_meta.iterrows():
        g = diffs[diffs.contrast.eq(r.contrast)]
        rows.append(dict(kind="contrast", pattern=r.contrast,
                         description=CONTRAST_TITLES[r.contrast].replace("\n", " "),
                         estimate=r.pooled_estimate, se=r.pooled_se,
                         ci_lower=r.ci_lower, ci_upper=r.ci_upper,
                         ci_method="REML normal theory", z=r.z, p=r.p_value,
                         tau2_REML=r.tau2_REML, I2_percent=r.I2_percent, Q=r.Q,
                         k=int(r.k), n_boot=int(g.n_boot.iloc[0]),
                         n_point_predicted_direction=int((g.estimate>0).sum()),
                         n_ci_predicted_direction=int((g.ci_lower>0).sum()),
                         n_ci_opposite_direction=int((g.ci_upper<0).sum()),
                         n_ci_cross_zero=int(((g.ci_lower<=0)&(g.ci_upper>=0)).sum())))
    report = pd.DataFrame(rows)
    if not report[["estimate", "ci_lower", "ci_upper"]].notna().all().all():
        raise ValueError("Nonfinite pooled figure estimates or intervals")

    # Write figure files with atomic replacements.  The PDF keeps the original
    # runner output name while PNG/SVG reproduce the revised plotting script.
    for ext in ("png", "svg", "pdf"):
        path = outdir / f"{args.prefix}.{ext}"
        temporary = outdir / f"{args.prefix}.{ext}.tmp"
        fig.savefig(temporary, format=ext, dpi=300, bbox_inches="tight")
        temporary.replace(path)
        print(f"Saved {path}")
    for path, frame in (
        (outdir / "H3_report.csv", report),
        (outdir / "h3_figure1_pooled_six_quantities.csv", score_meta),
    ):
        temporary = path.with_suffix(path.suffix + ".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
        print(f"Saved {path}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
