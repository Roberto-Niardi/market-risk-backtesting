"""Render publishable charts from aggregate results and local evaluation series."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verify_release import main as verify_release

NAVY = "#194C68"
TEAL = "#158078"
INK = "#142B3A"
TEXT = "#394C59"
GREY = "#74848F"
GRID = "#DCE5E9"
ORANGE = "#B26039"
MODELS = ("gaussian", "historical")
LABEL = {"gaussian": "Gaussian", "historical": "Historical"}
COLOR = {"gaussian": NAVY, "historical": TEAL}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": TEXT,
                        "axes.edgecolor": GRID, "xtick.color": TEXT, "ytick.color": TEXT,
                        "text.color": INK, "axes.titleweight": "bold", "axes.spines.top": False,
                        "axes.spines.right": False, "axes.axisbelow": True, "figure.facecolor": "white"})


def save(fig, path):
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def coverage(metrics, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.25), layout="constrained")
    for ax, alpha in zip(axes, (0.95, 0.99)):
        rows = metrics[metrics.confidence == alpha].set_index("model").loc[list(MODELS)]
        rates = rows.breach_rate.to_numpy() * 100
        target = (1 - alpha) * 100
        bars = ax.bar([LABEL[m] for m in MODELS], rates, color=[COLOR[m] for m in MODELS], width=0.58)
        ax.axhline(target, color=ORANGE, linestyle="--", linewidth=1.5, label=f"Nominal {target:.0f}%")
        ax.set_ylim(0, max(rates.max(), target) * 1.42)
        ax.set_title(f"{alpha:.0%} VaR", loc="left", fontsize=12)
        ax.set_ylabel("Exceedance rate (%)")
        ax.grid(axis="y", linewidth=0.8, color=GRID)
        for bar, pct, count in zip(bars, rates, rows.breaches):
            ax.annotate(f"{pct:.2f}%\n({count})", (bar.get_x()+bar.get_width()/2, max(bar.get_height(), target)), ha="center", va="bottom", fontsize=10, xytext=(0, 4), textcoords="offset points")
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, out / "coverage_test.png")


def es_diagnostic(metrics, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.85), layout="constrained")
    for ax, alpha in zip(axes, (0.95, 0.99)):
        rows = metrics[metrics.confidence == alpha].set_index("model").loc[list(MODELS)]
        for y, model in enumerate(MODELS):
            row = rows.loc[model]
            x = row.mean_es_residual * 100
            lo, hi = row.mean_es_residual_ci_low * 100, row.mean_es_residual_ci_high * 100
            ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], color=COLOR[model], marker="o", markersize=7, capsize=4, linewidth=1.8)
            ax.annotate(f"{x:+.2f} pp", (x, y), xytext=(0, 13), textcoords="offset points", ha="center", fontsize=9)
        ax.axvline(0, linestyle="--", color=ORANGE, linewidth=1.4)
        ax.set_title(f"{alpha:.0%} confidence", loc="left", fontsize=12)
        ax.set_yticks(range(2), [LABEL[m] for m in MODELS])
        ax.set_ylim(1.65, -0.65)
        ax.set_xlabel("Mean joint VaR/ES residual (pp)")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    save(fig, out / "es_residual_test.png")


def crises(dev, test, out):
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.6), layout="constrained", sharey=True)
    for ax, frame, year, scope in ((axes[0], dev, 2008, "development"), (axes[1], test, 2020, "held-out test")):
        frame = frame[(frame.date.dt.year == year) & (frame.window == 500) & (frame.confidence == 0.99)]
        g = frame[frame.model == "gaussian"].sort_values("date")
        h = frame[frame.model == "historical"].sort_values("date")
        if not g.date.reset_index(drop=True).equals(h.date.reset_index(drop=True)):
            raise ValueError("Crisis series not aligned by date")
        ax.plot(g.date, g.loss * 100, color=GREY, linewidth=0.9, alpha=0.95, label="Realized loss")
        ax.plot(g.date, g["var"] * 100, color=NAVY, linewidth=1.6, label="Gaussian VaR")
        ax.plot(h.date, h["var"] * 100, color=TEAL, linewidth=1.6, label="Historical VaR")
        g_hits = g[g.loss > g["var"]]
        h_hits = h[h.loss > h["var"]]
        ax.scatter(g_hits.date, g_hits.loss * 100, s=40, marker="o",
                   facecolors="none", edgecolors=NAVY, linewidths=1.2, zorder=5,
                   label="Gaussian breach")
        ax.scatter(h_hits.date, h_hits.loss * 100, s=20, marker="x",
                   color=TEAL, linewidths=1.2, zorder=6, label="Historical breach")
        ax.axhline(0, color=GRID, linewidth=0.7)
        ax.set_title(f"{year} | {scope}", loc="left", fontsize=11)
        ax.set_ylabel("Loss / VaR (%)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(axis="y", color=GRID, linewidth=0.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=3, fontsize=8.5)
    save(fig, out / "crisis_forecasts.png")


def sensitivity(metrics, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1), layout="constrained")
    for ax, alpha in zip(axes, (0.95, 0.99)):
        alpha_data = metrics[metrics.confidence == alpha]
        for model in MODELS:
            group = alpha_data[alpha_data.model == model].sort_values("window")
            ax.plot(group.window, group.breach_rate * 100, color=COLOR[model], marker="o", markersize=6, linewidth=1.8, label=LABEL[model])
        ax.axhline((1-alpha)*100, color=ORANGE, linewidth=1.4, linestyle="--", label="Nominal")
        ax.set_title(f"{alpha:.0%} VaR", loc="left", fontsize=12)
        ax.set_xticks([250, 500, 1000])
        ax.set_xlabel("Estimation window (sessions)")
        ax.set_ylabel("Exceedance rate (%)")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_ylim(bottom=0)
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, out / "window_sensitivity.png")


def correlation(corr, out):
    fig, ax = plt.subplots(figsize=(6.1, 5.0), layout="constrained")
    image = ax.imshow(corr, cmap="Blues", vmin=0.4, vmax=1, aspect="equal")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(corr.index)), corr.index, fontsize=9)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            x = corr.iloc[i, j]
            ax.text(j, i, f"{x:.2f}", va="center", ha="center", fontsize=8, color="white" if x > .76 else INK)
    ax.set_title("Sector return correlations | development sample", loc="left", fontsize=11)
    fig.colorbar(image, ax=ax, shrink=.75, label="Correlation")
    save(fig, out / "correlation_development.png")


def main():
    verify_release()
    root = Path(__file__).resolve().parent
    out = root / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    test_metrics = pd.read_csv(root / "results/test/backtest_metrics_500.csv")
    all_metrics = pd.read_csv(root / "results/test/window_sensitivity_metrics.csv")
    dev = pd.read_csv(root / "results/private/development_backtest_500.csv", parse_dates=["date"])
    test = pd.read_csv(root / "results/private/final_backtest_all_windows.csv", parse_dates=["date"])
    corr = pd.read_csv(root / "results/development/correlation.csv", index_col=0)
    style()
    coverage(test_metrics, out)
    es_diagnostic(test_metrics, out)
    crises(dev, test, out)
    sensitivity(all_metrics, out)
    correlation(corr, out)
    print(f"Rendered five publishable figures at {out}")


if __name__ == "__main__":
    main()

