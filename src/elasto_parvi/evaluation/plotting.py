"""Publication-ready Matplotlib/Seaborn visualization utilities for Stage 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 150,
            "axes.grid": False,
        }
    )


def plot_reconstruction_panel(
    *,
    grid_x: FloatArray,
    grid_y: FloatArray,
    true_e: FloatArray,
    mean_e: FloatArray,
    std_e: FloatArray | None = None,
    obs_coords: FloatArray | None = None,
    blind_mask: BoolArray | None = None,
    lesion_centers: FloatArray | None = None,
    title: str = "2D Elastography Reconstruction",
    save_path: str | Path | None = None,
) -> Figure:
    """Create a 4-panel comparison: Ground Truth, Mean E, Uncertainty Halo std_E, and |Error|."""
    _apply_clean_style()
    std_arr = (
        np.asarray(std_e, dtype=np.float64)
        if std_e is not None
        else np.zeros_like(true_e, dtype=np.float64)
    )
    abs_err = np.abs(np.asarray(mean_e, dtype=np.float64) - np.asarray(true_e, dtype=np.float64))

    vmin_e = float(min(np.min(true_e), np.min(mean_e)))
    vmax_e = float(max(np.max(true_e), np.max(mean_e)))
    extent = [float(grid_x.min()), float(grid_x.max()), float(grid_y.min()), float(grid_y.max())]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.3))

    std_max = max(float(std_arr.max()), 1e-6)
    err_max = max(float(abs_err.max()), 1e-6)
    panels = [
        (true_e, r"Ground Truth $E_{\mathrm{true}}(x, y)$", "viridis", (vmin_e, vmax_e)),
        (mean_e, r"Posterior Mean $\mu_E(x, y)$", "viridis", (vmin_e, vmax_e)),
        (std_arr, r"Uncertainty Halo $\sigma_E(x, y)$", "magma", (0.0, std_max)),
        (abs_err, r"Absolute Error $|\mu_E - E_{\mathrm{true}}|$", "inferno", (0.0, err_max)),
    ]

    for idx, (ax, (field, sub_title, cmap, (lo, hi))) in enumerate(zip(axes, panels)):
        im = ax.imshow(
            field,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=lo,
            vmax=hi,
            aspect="equal",
        )
        if blind_mask is not None and np.any(blind_mask) and idx in (1, 2):
            ax.contour(
                grid_x,
                grid_y,
                blind_mask.astype(float),
                levels=[0.5],
                colors="cyan",
                linestyles="--",
                linewidths=1.4,
            )
        if obs_coords is not None and idx in (1, 2):
            ax.scatter(
                obs_coords[:, 0],
                obs_coords[:, 1],
                s=11,
                c="white",
                edgecolors="black",
                linewidths=0.45,
                alpha=0.85,
                label="Sensors",
            )
        if lesion_centers is not None and len(lesion_centers) > 0 and idx == 0:
            c_arr = np.atleast_2d(lesion_centers)
            ax.scatter(c_arr[:, 0], c_arr[:, 1], marker="+", s=70, c="red", linewidths=1.5)

        ax.set_title(sub_title, pad=8)
        ax.set_xlabel("x")
        if idx == 0:
            ax.set_ylabel("y")
        else:
            ax.set_yticks([])
            ax.set_ylabel("")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle(title, y=0.97, fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.12, top=0.80, wspace=0.28)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig


def plot_uncertainty_calibration(
    *,
    mean_e: FloatArray,
    true_e: FloatArray,
    std_e: FloatArray,
    blind_mask: BoolArray | None = None,
    title: str = "Uncertainty Calibration: |Error| vs. Posterior Std",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot spatial error vs posterior standard deviation with binned calibration trend."""
    _apply_clean_style()
    err_arr = np.asarray(mean_e, dtype=np.float64) - np.asarray(true_e, dtype=np.float64)
    abs_err = np.abs(err_arr).ravel()
    std_f = np.asarray(std_e, dtype=np.float64).ravel()

    fig, ax = plt.subplots(figsize=(6.4, 5.0))

    if blind_mask is not None and np.any(blind_mask):
        bm = np.asarray(blind_mask, dtype=bool).ravel()
        ax.scatter(std_f[~bm], abs_err[~bm], s=9, alpha=0.35, c="#2b6cb0", label="Covered region")
        ax.scatter(std_f[bm], abs_err[bm], s=11, alpha=0.45, c="#dd6b20", label="Blind zone")
    else:
        ax.scatter(std_f, abs_err, s=9, alpha=0.35, c="#2b6cb0", label="Grid points")

    # Binned mean trend across quantile bins of std_E
    if std_f.size >= 20 and np.std(std_f) > 1e-12:
        qs = np.linspace(0.0, 100.0, 11)
        edges = np.unique(np.percentile(std_f, qs))
        bx, by = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (std_f >= lo) & (std_f <= hi)
            if np.any(mask):
                bx.append(float(np.mean(std_f[mask])))
                by.append(float(np.mean(abs_err[mask])))
        if len(bx) >= 2:
            ax.plot(bx, by, "-o", c="#c53030", lw=2.0, ms=4.5, label="Binned mean |err|")

    lim = max(float(np.max(std_f)), float(np.max(abs_err)), 1e-4)
    ax.plot([0.0, lim], [0.0, 1.96 * lim], "--", c="gray", lw=1.1, label=r"$1.96\,\sigma_E$ bound")

    corr = (
        float(np.corrcoef(abs_err, std_f)[0, 1])
        if np.std(abs_err) > 1e-12 and np.std(std_f) > 1e-12
        else 0.0
    )
    ax.set_title(f"{title}\n(Pearson r = {corr:.3f})", pad=10)
    ax.set_xlabel(r"Predicted Posterior Std $\sigma_E$")
    ax.set_ylabel(r"Absolute Error $|\mu_E - E_{\mathrm{true}}|$")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=True, fontsize=9, loc="upper left")
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.13, top=0.84)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig


def plot_ablation_comparison(
    records: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> Figure:
    """Plot multi-method ablation bar comparison across key quantitative metrics."""
    _apply_clean_style()
    names = [str(r["name"]) for r in records]
    x = np.arange(len(names))

    specs = [
        ("rel_l2_E", "Relative L2 Error (%)", 100.0, "#2b6cb0"),
        ("center_deviation", "Center Deviation (%)", 100.0, "#38a169"),
        ("edge_grad_ratio", "Edge Gradient Ratio", 1.0, "#805ad5"),
        ("err_std_pearson", "Error-Std Pearson r", 1.0, "#dd6b20"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    for ax, (key, label, scale, color) in zip(axes.ravel(), specs):
        vals = [
            float(r.get(key, np.nan)) * scale
            if np.isfinite(float(r.get(key, np.nan)))
            else 0.0
            for r in records
        ]
        bars = ax.bar(
            x, vals, width=0.58, color=color, alpha=0.88, edgecolor="black", linewidth=0.6
        )
        for bar, val in zip(bars, vals):
            y_pos = bar.get_height()
            va = "bottom" if val >= 0.0 else "top"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:.2f}",
                ha="center",
                va=va,
                fontsize=8.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right")
        ax.set_title(label, pad=8)
        ax.margins(y=0.16)
        ax.grid(axis="y", alpha=0.25, linestyle=":")

    fig.suptitle(
        "Welkin-ElastoParVI Stage 4 Ablation Comparison",
        y=0.97,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.14, top=0.88, hspace=0.45, wspace=0.24)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig


def plot_training_curves(
    history: list[dict[str, float]],
    title: str = "Training Convergence Diagnostics",
    save_path: str | Path | None = None,
) -> Figure:
    """Plot loss residuals and evaluation error/correlation trajectories over training steps."""
    _apply_clean_style()
    steps = [h["step"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))

    for key, label in [("obs", "Obs MSE"), ("pde", "PDE MSE"), ("bc", "BC MSE")]:
        if key in history[0]:
            axes[0].semilogy(steps, [max(h[key], 1e-12) for h in history], label=label, lw=1.8)
    axes[0].set_title("Physics & Observation Residuals", pad=8)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("MSE (log scale)")
    axes[0].grid(alpha=0.25, linestyle=":")
    axes[0].legend(loc="upper right", fontsize=8.5)

    if "relL2_E" in history[0]:
        axes[1].plot(
            steps,
            [h["relL2_E"] * 100.0 for h in history],
            label=r"$\mathcal{E}_{L_2}(E)$ (%)",
            lw=2.0,
        )
    if "relL2_u" in history[0]:
        axes[1].plot(
            steps,
            [h["relL2_u"] * 100.0 for h in history],
            label=r"$\mathcal{E}_{L_2}(u)$ (%)",
            lw=1.8,
        )
    handles, labels = axes[1].get_legend_handles_labels()
    if "corr" in history[0]:
        ax2 = axes[1].twinx()
        ax2.plot(
            steps, [h["corr"] for h in history], "--", c="#dd6b20", label="Err-Std Corr", lw=1.8
        )
        ax2.set_ylabel("Pearson r", color="#dd6b20")
        h2, l2 = ax2.get_legend_handles_labels()
        handles.extend(h2)
        labels.extend(l2)
    axes[1].set_title("Reconstruction Accuracy & Calibration", pad=8)
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Relative L2 Error (%)")
    axes[1].grid(alpha=0.25, linestyle=":")
    if handles:
        axes[1].legend(handles, labels, loc="upper right", fontsize=8.5)

    fig.suptitle(title, y=0.97, fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.92, bottom=0.15, top=0.80, wspace=0.30)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig
