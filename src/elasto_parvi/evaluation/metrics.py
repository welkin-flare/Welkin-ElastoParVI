"""Quantitative evaluation metrics for 2D elastography and uncertainty calibration.

实现阶段四核心定量评价指标：
1. 后验均值/标准差与相对 L_2 误差（E 与 u）；
2. 病灶质心定位偏差（支持单病灶与多病灶 Voronoi 分区评估）；
3. 边缘梯度还原度（量化 RFF 克服频谱偏差后的界面锐利度提升）；
4. 不确定性校准度（误差-标准差 Pearson/Spearman 相关性、95% 置信区间覆盖率与盲区/病灶标准差比）。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def posterior_summary(particles_field: FloatArray, ddof: int = 1) -> tuple[FloatArray, FloatArray]:
    """Compute posterior mean and standard deviation across the leading particle axis."""
    arr = np.asarray(particles_field, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected particle axis + spatial dims, got shape {arr.shape}.")
    eff_ddof = ddof if arr.shape[0] > ddof else 0
    return np.mean(arr, axis=0), np.std(arr, axis=0, ddof=eff_ddof)


def relative_l2_error(pred: FloatArray, true: FloatArray) -> float:
    """Compute relative L2 error ||pred - true||_2 / ||true||_2."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    denom = float(np.linalg.norm(t))
    if denom < 1e-15:
        return 0.0
    return float(np.linalg.norm(p - t) / denom)


def _safe_pearson(a: FloatArray, b: FloatArray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if af.size < 2 or np.std(af) < 1e-12 or np.std(bf) < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _safe_spearman(a: FloatArray, b: FloatArray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if af.size < 2 or np.std(af) < 1e-12 or np.std(bf) < 1e-12:
        return 0.0
    res = spearmanr(af, bf)
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def _extract_excess_components(
    excess: NDArray[np.float64],
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    rel_threshold: float,
    min_required: int,
) -> list[tuple[float, float]]:
    """Extract delta_E-weighted centroids of significant connected excess-modulus regions."""
    max_excess = float(np.max(excess))
    if max_excess < 1e-12:
        return []

    mask = excess >= (rel_threshold * max_excess)
    labeled, n_comp = label(mask, structure=np.ones((3, 3), dtype=int))
    if n_comp == 0:
        return []

    min_pixels = max(3, int(0.001 * excess.size))
    large_comps: list[tuple[float, float]] = []
    all_comps: list[tuple[float, float]] = []
    for comp_id in range(1, n_comp + 1):
        comp_mask = labeled == comp_id
        weights = np.where(comp_mask, excess, 0.0)
        total_w = float(np.sum(weights))
        if total_w < 1e-12:
            continue
        cx = float(np.sum(gx * weights) / total_w)
        cy = float(np.sum(gy * weights) / total_w)
        all_comps.append((cx, cy))
        if int(np.sum(comp_mask)) >= min_pixels:
            large_comps.append((cx, cy))

    return large_comps if len(large_comps) >= min_required else all_comps


def lesion_center_deviation(
    pred_e: FloatArray,
    grid_x: FloatArray,
    grid_y: FloatArray,
    lesion_centers: FloatArray,
    e0: float = 10.0,
    rel_threshold: float = 0.4,
) -> tuple[float, list[float]]:
    """Compute mean and per-lesion center localization deviation on [0, 1]^2.

    Uses connected-component segmentation on excess modulus ``delta_E = max(pred_E - E0, 0)``
    above ``rel_threshold * max(delta_E)`` and matches each ground-truth center to its
    nearest distinct component (computing the ``delta_E``-weighted centroid within that
    component) so corner or boundary artifacts do not bias the estimate.
    """
    centers = np.asarray(lesion_centers, dtype=np.float64)
    if centers.size == 0:
        return 0.0, []
    if centers.ndim == 1:
        centers = centers[None, :]

    gx = np.asarray(grid_x, dtype=np.float64)
    gy = np.asarray(grid_y, dtype=np.float64)
    excess = np.maximum(np.asarray(pred_e, dtype=np.float64) - float(e0), 0.0)
    n_lesions = centers.shape[0]

    candidate_thresholds: list[float] = []
    for t in (rel_threshold, min(rel_threshold, 0.25), min(rel_threshold, 0.15)):
        if t not in candidate_thresholds:
            candidate_thresholds.append(t)

    best_mean_dev: float | None = None
    best_devs: list[float] = []
    for thresh in candidate_thresholds:
        comp_centroids = _extract_excess_components(excess, gx, gy, thresh, n_lesions)
        if not comp_centroids:
            continue
        comp_arr = np.asarray(comp_centroids, dtype=np.float64)
        cost = np.hypot(
            centers[:, 0:1] - comp_arr[None, :, 0],
            centers[:, 1:2] - comp_arr[None, :, 1],
        )
        row_ind, col_ind = linear_sum_assignment(cost)
        assigned_devs: dict[int, float] = {
            int(r): float(cost[r, c]) for r, c in zip(row_ind, col_ind, strict=True)
        }
        devs = [
            assigned_devs[idx] if idx in assigned_devs else float(np.min(cost[idx]))
            for idx in range(n_lesions)
        ]
        mean_dev = float(np.mean(devs))
        # Prefer the highest threshold unless a lower threshold substantially improves matching
        # (e.g., uncovering a weaker second lesion masked by a higher peak or corner artifact).
        if best_mean_dev is None or (best_mean_dev - mean_dev) > 0.01:
            best_mean_dev = mean_dev
            best_devs = devs

    if best_mean_dev is not None:
        return best_mean_dev, best_devs

    # Fallback when excess is identically zero everywhere
    fallback_devs = [float(np.hypot(0.5 - c[0], 0.5 - c[1])) for c in centers]
    return float(np.mean(fallback_devs)), fallback_devs


def edge_gradient_restoration(
    pred_e: FloatArray,
    true_e: FloatArray,
    grid_x: FloatArray,
    grid_y: FloatArray,
    edge_frac: float = 0.2,
) -> dict[str, float]:
    """Quantify boundary sharpness restoration inside the true lesion transition band.

    Evaluates ``|grad mu_E|`` vs ``|grad E_true|`` (mean and 95th-percentile ratios)
    restricted to ``|grad E_true| >= edge_frac * max(|grad E_true|)`` so flat background
    regions do not dilute boundary sharpness sensitivity.
    """
    hx = float(abs(grid_x[0, 1] - grid_x[0, 0]))
    hy = float(abs(grid_y[1, 0] - grid_y[0, 0]))

    gt_dy, gt_dx = np.gradient(np.asarray(true_e, dtype=np.float64), hy, hx)
    pr_dy, pr_dx = np.gradient(np.asarray(pred_e, dtype=np.float64), hy, hx)

    gt_mag = np.hypot(gt_dx, gt_dy)
    pr_mag = np.hypot(pr_dx, pr_dy)

    max_gt = float(np.max(gt_mag))
    if max_gt < 1e-12:
        return {
            "edge_grad_ratio": 1.0,
            "edge_grad_p95_ratio": 1.0,
            "edge_grad_corr": 1.0,
        }

    edge_mask = gt_mag >= (edge_frac * max_gt)
    mean_ratio = float(np.mean(pr_mag[edge_mask]) / np.maximum(np.mean(gt_mag[edge_mask]), 1e-12))
    p95_ratio = float(
        np.percentile(pr_mag[edge_mask], 95)
        / np.maximum(np.percentile(gt_mag[edge_mask], 95), 1e-12)
    )
    grad_corr = _safe_pearson(pr_mag, gt_mag)
    return {
        "edge_grad_ratio": mean_ratio,
        "edge_grad_p95_ratio": p95_ratio,
        "edge_grad_corr": grad_corr,
    }


def uncertainty_calibration_metrics(
    mean_e: FloatArray,
    true_e: FloatArray,
    std_e: FloatArray,
    blind_mask: BoolArray | None = None,
    e0: float = 10.0,
) -> dict[str, float]:
    """Compute uncertainty calibration and spatial risk separation metrics."""
    m = np.asarray(mean_e, dtype=np.float64)
    t = np.asarray(true_e, dtype=np.float64)
    s = np.asarray(std_e, dtype=np.float64)
    abs_err = np.abs(m - t)

    pearson = _safe_pearson(abs_err, s)
    spearman = _safe_spearman(abs_err, s)
    cov_95 = float(np.mean(abs_err <= 1.96 * np.maximum(s, 1e-12)))
    mean_std = float(np.mean(s))

    lesion_mask = t > 1.5 * float(e0)
    if np.any(lesion_mask) and np.any(~lesion_mask):
        lesion_std = float(np.mean(s[lesion_mask]))
        bg_std = float(np.mean(s[~lesion_mask]))
        lesion_bg_ratio = lesion_std / max(bg_std, 1e-12)
    else:
        lesion_std = mean_std
        bg_std = mean_std
        lesion_bg_ratio = 1.0

    if blind_mask is not None and np.any(blind_mask) and np.any(~blind_mask):
        bm = np.asarray(blind_mask, dtype=bool)
        blind_std = float(np.mean(s[bm]))
        visible_std = float(np.mean(s[~bm]))
        blind_visible_ratio = blind_std / max(visible_std, 1e-12)
        blind_rel_l2 = relative_l2_error(m[bm], t[bm])
        visible_rel_l2 = relative_l2_error(m[~bm], t[~bm])
    else:
        blind_std = float("nan")
        visible_std = mean_std
        blind_visible_ratio = float("nan")
        blind_rel_l2 = float("nan")
        visible_rel_l2 = relative_l2_error(m, t)

    return {
        "err_std_pearson": pearson,
        "err_std_spearman": spearman,
        "coverage_95": cov_95,
        "mean_std_E": mean_std,
        "lesion_std_E": lesion_std,
        "bg_std_E": bg_std,
        "lesion_bg_std_ratio": lesion_bg_ratio,
        "blind_std_E": blind_std,
        "visible_std_E": visible_std,
        "blind_visible_std_ratio": blind_visible_ratio,
        "blind_rel_l2_E": blind_rel_l2,
        "visible_rel_l2_E": visible_rel_l2,
    }


def evaluate_reconstruction(
    *,
    mean_e: FloatArray,
    true_e: FloatArray,
    grid_x: FloatArray,
    grid_y: FloatArray,
    std_e: FloatArray | None = None,
    mean_u: FloatArray | None = None,
    true_u: FloatArray | None = None,
    lesion_centers: FloatArray | None = None,
    blind_mask: BoolArray | None = None,
    e0: float = 10.0,
) -> dict[str, float]:
    """Compute comprehensive Stage 4 evaluation metrics for a reconstructed field."""
    rel_l2_e = relative_l2_error(mean_e, true_e)
    rel_l2_u = (
        relative_l2_error(mean_u, true_u)
        if mean_u is not None and true_u is not None
        else float("nan")
    )

    lesion_mask = np.asarray(true_e, dtype=np.float64) > 1.5 * float(e0)
    if np.any(lesion_mask) and np.any(~lesion_mask):
        lesion_rel_l2 = relative_l2_error(mean_e[lesion_mask], true_e[lesion_mask])
        bg_rel_l2 = relative_l2_error(mean_e[~lesion_mask], true_e[~lesion_mask])
        lesion_mean_pred = float(np.mean(mean_e[lesion_mask]))
        lesion_mean_true = float(np.mean(true_e[lesion_mask]))
    else:
        lesion_rel_l2 = rel_l2_e
        bg_rel_l2 = rel_l2_e
        lesion_mean_pred = float(np.mean(mean_e))
        lesion_mean_true = float(np.mean(true_e))

    if lesion_centers is not None:
        center_dev, _ = lesion_center_deviation(mean_e, grid_x, grid_y, lesion_centers, e0=e0)
    else:
        center_dev = 0.0

    grad_metrics = edge_gradient_restoration(mean_e, true_e, grid_x, grid_y)

    if std_e is not None:
        uq_metrics = uncertainty_calibration_metrics(
            mean_e, true_e, std_e, blind_mask=blind_mask, e0=e0
        )
    else:
        uq_metrics = {
            "err_std_pearson": float("nan"),
            "err_std_spearman": float("nan"),
            "coverage_95": float("nan"),
            "mean_std_E": 0.0,
            "lesion_std_E": 0.0,
            "bg_std_E": 0.0,
            "lesion_bg_std_ratio": 1.0,
            "blind_std_E": float("nan"),
            "visible_std_E": 0.0,
            "blind_visible_std_ratio": float("nan"),
            "blind_rel_l2_E": float("nan"),
            "visible_rel_l2_E": rel_l2_e,
        }

    return {
        "rel_l2_E": rel_l2_e,
        "rel_l2_u": rel_l2_u,
        "lesion_rel_l2_E": lesion_rel_l2,
        "bg_rel_l2_E": bg_rel_l2,
        "lesion_mean_pred": lesion_mean_pred,
        "lesion_mean_true": lesion_mean_true,
        "pred_max_E": float(np.max(mean_e)),
        "center_deviation": center_dev,
        **grad_metrics,
        **uq_metrics,
    }
