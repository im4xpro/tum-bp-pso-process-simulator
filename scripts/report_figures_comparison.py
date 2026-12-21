"""Report figures for the branching comparison and the plausibility check.

    .venv/Scripts/python.exe scripts/report_figures_comparison.py \
        --tables output/vergleich_alle/tables --out report_marcel/figures

Reads the tables written by scripts/comparison_tables.py (nothing is recomputed)
and writes vector PDFs for LaTeX:

  cmp_outcomes.pdf      end state of the applications per run
  cmp_metrics.pdf       key control-flow figures, one panel per measure
  cmp_branches.pdf      branch shares per decision point (D1-D12)
  cmp_lengths.pdf       distribution of completed events per case
  plaus_gateways.pdf    distance to real test cases per decision point
  plaus_examples.pdf    four example scenarios
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette of the dataviz skill, categorical slots 1-4 (validated, light mode).
# Contrast of slots 2-4 is below 3:1, so every figure carries value labels or a table.
COLORS = {"history": "#257de0", "frequency": "#f47230", "random": "#00b894",
          "bpic": "#f2a600", "real": "#f2a600"}
NAMES = {"history": "History model", "frequency": "Frequency model",
         "random": "Uniform (original stub)", "bpic": "Real log (BPIC 2017)",
         "real": "Real test cases"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
RUNS = ("history", "frequency", "random", "bpic")
MODELS = ("history", "frequency", "random")

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "text.color": TEXT, "pdf.fonttype": 42})


def rows(folder: Path, name: str) -> list[dict]:
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))["rows"]


def style(ax, axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def legend(fig, keys, y=1.0):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in keys]
    fig.legend(handles, [NAMES[k] for k in keys], loc="upper center", ncol=len(keys),
               frameon=False, bbox_to_anchor=(0.5, y), handlelength=1, columnspacing=1.5)


def grouped_barh(ax, labels, series, values, fmt, xmax, bar=0.18, show=True):
    """values[i][j]: group i, series j (None = no bar)."""
    n = len(series)
    for i in range(len(labels)):
        for j, s in enumerate(series):
            v = values[i][j]
            if v is None:
                continue
            y = i + (j - (n - 1) / 2) * (bar + 0.02)
            ax.barh(y, v, height=bar, color=COLORS[s], linewidth=0)
            if show:
                ax.text(v + xmax * 0.01, y, fmt(v), va="center", fontsize=6.5, color=TEXT2)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    style(ax)


def short(name: str, n: int = 34) -> str:
    name = name.replace("still -> ", "(silent) → ")
    return name if len(name) <= n else name[: n - 1] + "…"


def fig_outcomes(t: Path, out: Path):
    k = {r["metric"]: r for r in rows(t, "kennzahlen")}
    cats = [("ends_pending", "Granted (A_Pending)"), ("ends_denied", "Denied (A_Denied)"),
            ("ends_cancelled", "Cancelled (A_Cancelled)")]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    grouped_barh(ax, [c[1] for c in cats], RUNS, [[k[c][s] for s in RUNS] for c, _ in cats],
                 lambda v: f"{v:.0%}", 0.65)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    legend(fig, RUNS)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "cmp_outcomes.pdf")


def fig_metrics(t: Path, out: Path):
    k = {r["metric"]: r for r in rows(t, "kennzahlen")}
    panels = [("events_per_case", "Completed events\nper case", "{:.1f}"),
              ("offers_per_case", "Offers\nper case", "{:.2f}"),
              ("multi_offer", "Cases with\n> 1 offer", "{:.0%}"),
              ("variants_per_case", "Distinct variants\nper case", "{:.2f}"),
              ("activity_tvd", "Activity TVD\nto real log", "{:.3f}")]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.3, 2.5))
    for ax, (m, title, f) in zip(axes, panels):
        keys = [s for s in RUNS if k[m][s] is not None]
        vals = [k[m][s] for s in keys]
        ax.bar(range(len(keys)), vals, color=[COLORS[s] for s in keys], width=0.7, linewidth=0)
        for i, v in enumerate(vals):
            ax.text(i, v, f.format(v), ha="center", va="bottom", fontsize=6, color=TEXT2)
        ax.set_title(title, fontsize=7, color=TEXT, loc="left")
        ax.set_xticks([])
        ax.set_ylim(0, max(vals) * 1.2)
        style(ax, "y")
        ax.tick_params(labelsize=6)
    legend(fig, RUNS)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out / "cmp_metrics.pdf")


def fig_branches(t: Path, out: Path):
    data = rows(t, "zweige")
    gws = list(dict.fromkeys(r["gateway"] for r in data))
    fig, axes = plt.subplots(6, 2, figsize=(6.3, 9.2))
    for ax, g in zip(axes.flat, gws):
        br = [r for r in data if r["gateway"] == g]
        grouped_barh(ax, [short(r["branch"], 26) for r in br], RUNS,
                     [[r[s] for s in RUNS] for r in br], lambda v: f"{v:.0%}", 1.25, bar=0.17,
                     show=False)
        tvd = {s: sum(abs(r[s] - r["bpic"]) for r in br) / 2 for s in MODELS}
        ax.set_title(f"{g}: TVD to log  H {tvd['history']:.2f}  F {tvd['frequency']:.2f}  "
                     f"U {tvd['random']:.2f}", fontsize=6.5, loc="left", color=TEXT)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.tick_params(labelsize=5.5)
    for ax in axes.flat[len(gws):]:
        ax.axis("off")
    legend(fig, RUNS, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "cmp_branches.pdf")


def fig_lengths(t: Path, out: Path):
    data = rows(t, "laengen")
    x = [r["events"] for r in data]
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    for s in RUNS:
        ax.plot(x, [r[s] for r in data], color=COLORS[s], linewidth=1.6, label=NAMES[s])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Completed events per case")
    ax.set_ylabel("Share of cases")
    style(ax, "y")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "cmp_lengths.pdf")


def fig_plaus_gateways(t: Path, out: Path):
    data = rows(t, "plausi_gesamt")
    labels = [("All (weighted)" if r["gateway"] == "all" else r["gateway"]) for r in data]
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    grouped_barh(ax, labels, MODELS, [[r[m] for m in MODELS] for r in data],
                 lambda v: f"{v:.3f}", 0.62, bar=0.25)
    ax.set_xlabel("Weighted mean TVD to real test cases with the same history (lower is better)")
    legend(fig, MODELS)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "plaus_gateways.pdf")


def fig_plaus_examples(t: Path, out: Path, ids: list[str]):
    scen = {r["scenario"]: r for r in rows(t, "plausi_szenarien")}
    br = rows(t, "plausi_zweige")
    keys = (*MODELS, "real")
    nb = [sum(1 for r in br if r["scenario"] == sid) for sid in ids]
    fig, axes = plt.subplots(len(ids), 1, figsize=(6.3, 0.62 * sum(nb) + 0.5 * len(ids) + 0.4),
                             gridspec_kw={"height_ratios": nb})
    for ax, sid in zip(np.atleast_1d(axes), ids):
        s = scen[sid]
        b = [r for r in br if r["scenario"] == sid]
        grouped_barh(ax, [short(r["branch"], 34) for r in b], keys,
                     [[r[k] for k in keys] for r in b], lambda v: f"{v:.0%}", 1.15, bar=0.19)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        hist = s["history_text"].split(" > ")
        tail = " > ".join(hist[-2:])
        ax.set_title(f"{sid}  {s['gateway']}  ({s['real_cases']} real test cases)   "
                     f"history ends: … > {tail}", fontsize=6.5, loc="left", color=TEXT)
    legend(fig, keys)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "plaus_examples.pdf")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default="output/vergleich_alle/tables")
    p.add_argument("--out", default="report_marcel/figures")
    p.add_argument("--examples", nargs="+", default=None,
                   help="scenario ids for plaus_examples.pdf (default: first frequent "
                        "scenario at D9, D10, D11, D12)")
    args = p.parse_args()
    t, out = Path(args.tables), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_outcomes(t, out)
    fig_metrics(t, out)
    fig_branches(t, out)
    fig_lengths(t, out)
    fig_plaus_gateways(t, out)
    ids = args.examples
    if not ids:
        scen = rows(t, "plausi_szenarien")
        ids = [next(s["scenario"] for s in scen if s["gateway"] == g and s["pick"] == "frequent")
               for g in ("D9", "D10", "D11", "D12")]
    fig_plaus_examples(t, out, ids)
    print("examples:", ids, "->", out)


if __name__ == "__main__":
    main()
