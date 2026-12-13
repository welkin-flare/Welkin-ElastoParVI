"""Stage 4 unit tests: evaluation metrics, plotting outputs, and weight-space B-PINN baseline."""

from __future__ import annotations

from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from elasto_parvi.baselines import WeightBPINNConfig, train_weight_bpinn
from elasto_parvi.evaluation import (
    edge_gradient_restoration,
    evaluate_reconstruction,
    lesion_center_deviation,
    plot_ablation_comparison,
    plot_reconstruction_panel,
    plot_training_curves,
    plot_uncertainty_calibration,
    posterior_summary,
    relative_l2_error,
    uncertainty_calibration_metrics,
)
from elasto_parvi.forward import (
    BlindZone,
    DatasetSpec,
    build_phantom,
    generate_observation_dataset,
    solve_plane_stress_fem,
)
from elasto_parvi.inference.trainer import _sample_collocation_batch
from elasto_parvi.models import create_particle_ensemble


def test_metrics_single_and_double_lesion_accuracy() -> None:
    """Verify relative L2, Voronoi center localization, edge sharpness, and UQ calibration."""
    ph = build_phantom("deep_double", background_modulus=10.0)
    xs = np.linspace(0.0, 1.0, 65)
    ys = np.linspace(0.0, 1.0, 65)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    true_e = ph(gx, gy)

    # Exact prediction -> zero error, zero center deviation, exact gradient ratio 1.0
    dev_exact, devs = lesion_center_deviation(true_e, gx, gy, ph.lesion_centers, e0=10.0)
    assert len(devs) == 2
    assert dev_exact < 0.015
    assert relative_l2_error(true_e, true_e) == 0.0

    grad_exact = edge_gradient_restoration(true_e, true_e, gx, gy)
    assert np.isclose(grad_exact["edge_grad_ratio"], 1.0, rtol=1e-6)

    # Smooth blurred prediction should show lower edge gradient ratio than sharp prediction
    blurred_e = 10.0 + 0.6 * (true_e - 10.0)
    grad_blur = edge_gradient_restoration(blurred_e, true_e, gx, gy)
    assert grad_blur["edge_grad_ratio"] < 0.7

    # Higher std inside blind zone and error-proportional std yields positive correlation
    blind_mask = gx > 0.65
    std_e = 0.2 + 0.5 * np.abs(blurred_e - true_e) + 1.5 * blind_mask.astype(np.float64)
    uq = uncertainty_calibration_metrics(blurred_e, true_e, std_e, blind_mask=blind_mask, e0=10.0)
    assert uq["err_std_pearson"] > 0.5
    assert uq["blind_visible_std_ratio"] > 1.2

    summary = evaluate_reconstruction(
        mean_e=blurred_e,
        true_e=true_e,
        grid_x=gx,
        grid_y=gy,
        std_e=std_e,
        lesion_centers=ph.lesion_centers,
        blind_mask=blind_mask,
        e0=10.0,
    )
    assert summary["rel_l2_E"] > 0.0
    assert summary["center_deviation"] < 0.02

    mean_p, std_p = posterior_summary(np.stack([true_e, blurred_e], axis=0))
    assert mean_p.shape == true_e.shape
    assert np.all(std_p >= 0.0)


def test_plotting_helpers_generate_png_files(tmp_path: Path) -> None:
    """Verify Stage 4 plotting functions produce valid PNG artifacts without display backend."""
    ph = build_phantom("shallow_single", background_modulus=10.0)
    xs = np.linspace(0.0, 1.0, 33)
    ys = np.linspace(0.0, 1.0, 33)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    true_e = ph(gx, gy)
    mean_e = true_e * 0.95
    std_e = 0.2 + 0.1 * (true_e - 10.0)
    blind_mask = gx > 0.6
    obs_coords = np.array([[0.2, 0.3], [0.4, 0.7], [0.5, 0.8]])

    p1 = tmp_path / "panel.png"
    f1 = plot_reconstruction_panel(
        grid_x=gx,
        grid_y=gy,
        true_e=true_e,
        mean_e=mean_e,
        std_e=std_e,
        obs_coords=obs_coords,
        blind_mask=blind_mask,
        lesion_centers=ph.lesion_centers,
        save_path=p1,
    )
    plt.close(f1)
    assert p1.is_file() and p1.stat().st_size > 1000

    p2 = tmp_path / "cal.png"
    f2 = plot_uncertainty_calibration(
        mean_e=mean_e, true_e=true_e, std_e=std_e, blind_mask=blind_mask, save_path=p2
    )
    plt.close(f2)
    assert p2.is_file() and p2.stat().st_size > 1000

    p3 = tmp_path / "cmp.png"
    f3 = plot_ablation_comparison(
        [
            {
                "name": "fparvi_rff",
                "rel_l2_E": 0.22,
                "center_deviation": 0.015,
                "edge_grad_ratio": 0.85,
                "err_std_pearson": 0.55,
            },
            {
                "name": "weight_bpinn",
                "rel_l2_E": 0.30,
                "center_deviation": 0.030,
                "edge_grad_ratio": 0.60,
                "err_std_pearson": 0.35,
            },
        ],
        save_path=p3,
    )
    plt.close(f3)
    assert p3.is_file() and p3.stat().st_size > 1000

    p4 = tmp_path / "curves.png"
    f4 = plot_training_curves(
        [
            {
                "step": 1.0,
                "obs": 0.3,
                "pde": 0.1,
                "bc": 1.0,
                "relL2_E": 0.45,
                "relL2_u": 0.8,
                "corr": 0.1,
            },
            {
                "step": 100.0,
                "obs": 0.01,
                "pde": 0.02,
                "bc": 0.05,
                "relL2_E": 0.25,
                "relL2_u": 0.03,
                "corr": 0.5,
            },
        ],
        save_path=p4,
    )
    plt.close(f4)
    assert p4.is_file() and p4.stat().st_size > 1000


def test_weight_bpinn_short_smoke_run_preserves_frozen_rff() -> None:
    """Verify weight-space B-PINN baseline runs end-to-end with finite posteriors and frozen RFF."""
    ph = build_phantom("shallow_single", background_modulus=10.0)
    fem_res = solve_plane_stress_fem(ph, nx=16, ny=16, nu=0.45, pressure=1.0)
    dataset = generate_observation_dataset(
        ph,
        fem_res,
        DatasetSpec(n_obs=25, noise_level=0.05, seed=1, blind_zone=BlindZone("none")),
    )

    ensemble = create_particle_ensemble(
        n_particles=4,
        disp_width=16,
        disp_depth=2,
        mod_width=16,
        mod_depth=2,
        use_rff=True,
        rff_features=8,
        rff_sigma=1.0,
        key=jax.random.PRNGKey(50),
    )
    assert ensemble.mod_net.rff is not None
    b_init = np.asarray(ensemble.mod_net.rff.B).copy()

    cfg = WeightBPINNConfig(
        n_particles=4,
        steps=5,
        n_col=32,
        n_bc_top=8,
        n_bc_side=8,
        log_every=5,
        seed=51,
    )
    res = train_weight_bpinn(dataset, ensemble, cfg, verbose=False)

    assert res.ensemble.mod_net.rff is not None
    np.testing.assert_array_equal(np.asarray(res.ensemble.mod_net.rff.B), b_init)
    assert np.all(np.isfinite(res.mean_grid_E))
    assert np.all(res.mean_grid_E > 0.0)
    assert np.all(np.isfinite(res.std_grid_E))
    assert np.all(res.std_grid_E >= 0.0)


def test_lesion_center_deviation_ignores_corner_artifacts_and_handles_edge_cases() -> None:
    """Verify connected-component matching ignores corner artifacts and handles flat fields."""
    xs = np.linspace(0.0, 1.0, 101)
    ys = np.linspace(0.0, 1.0, 101)
    gx, gy = np.meshgrid(xs, ys)
    e0 = 10.0

    # Single lesion at (0.50, 0.72) plus two severe bottom-corner artifacts
    real_bump = 30.0 * np.exp(-((gx - 0.50) ** 2 + (gy - 0.72) ** 2) / (2.0 * 0.08**2))
    corner_l = 35.0 * np.exp(-((gx - 0.03) ** 2 + (gy - 0.03) ** 2) / (2.0 * 0.04**2))
    corner_r = 28.0 * np.exp(-((gx - 0.97) ** 2 + (gy - 0.03) ** 2) / (2.0 * 0.04**2))
    pred_single = e0 + real_bump + corner_l + corner_r

    mean_dev, devs = lesion_center_deviation(
        pred_single, gx, gy, np.array([[0.50, 0.72]]), e0=e0
    )
    assert len(devs) == 1
    assert mean_dev < 0.02

    # Double lesion with different amplitudes plus bottom-corner artifact
    lesion_1 = 30.0 * np.exp(-((gx - 0.32) ** 2 + (gy - 0.42) ** 2) / (2.0 * 0.07**2))
    lesion_2 = 10.0 * np.exp(-((gx - 0.68) ** 2 + (gy - 0.38) ** 2) / (2.0 * 0.07**2))
    pred_double = e0 + lesion_1 + lesion_2 + corner_l
    mean_d2, devs2 = lesion_center_deviation(
        pred_double, gx, gy, np.array([[0.32, 0.42], [0.68, 0.38]]), e0=e0
    )
    assert len(devs2) == 2
    assert mean_d2 < 0.02

    # Zero excess fallback should remain finite
    mean_flat, devs_flat = lesion_center_deviation(
        np.full_like(gx, e0), gx, gy, np.array([[0.50, 0.72]]), e0=e0
    )
    assert len(devs_flat) == 1
    assert np.isfinite(mean_flat)


def test_edge_gradient_restoration_boundary_ring_invariance() -> None:
    """Verify edge gradient ratios focus on the true lesion transition band, not flat zones."""
    ph = build_phantom("shallow_single", background_modulus=10.0)
    xs = np.linspace(0.0, 1.0, 81)
    ys = np.linspace(0.0, 1.0, 81)
    gx, gy = np.meshgrid(xs, ys)
    true_e = ph(gx, gy)

    gt_dy, gt_dx = np.gradient(true_e, ys[1] - ys[0], xs[1] - xs[0])
    gt_mag = np.hypot(gt_dx, gt_dy)
    flat_mask = gt_mag < 0.05 * np.max(gt_mag)

    # Perturb only deep background corners well away from the lesion boundary ring
    pred_e = true_e.copy()
    corner_zone = flat_mask & (gy < 0.15)
    pred_e[corner_zone] += 0.5 * np.sin(20.0 * gx[corner_zone])

    res = edge_gradient_restoration(pred_e, true_e, gx, gy)
    assert abs(res["edge_grad_ratio"] - 1.0) < 1e-6
    assert abs(res["edge_grad_p95_ratio"] - 1.0) < 1e-6


def test_collocation_sampling_avoids_bottom_corners() -> None:
    """Verify interior and left/right boundary collocation samples exclude bottom corners."""
    x_col, _, x_left, x_right = _sample_collocation_batch(
        jax.random.PRNGKey(123),
        n_col=512,
        n_bc_top=64,
        n_bc_side=128,
        margin=0.02,
        side_bottom_margin=0.12,
        interior_bottom_margin=0.06,
    )
    assert x_col.shape == (512, 2)
    assert x_left.shape == (128, 2)
    assert x_right.shape == (128, 2)
    assert float(np.min(np.asarray(x_left[:, 1]))) >= -1.0 + 0.12 - 1e-6
    assert float(np.min(np.asarray(x_right[:, 1]))) >= -1.0 + 0.12 - 1e-6
    assert float(np.min(np.asarray(x_col[:, 1]))) >= -1.0 + 0.06 - 1e-6
