"""Interactive Streamlit 'Virtual Palpation' demo for Welkin-ElastoParVI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from elasto_parvi.evaluation import (
    evaluate_reconstruction,
    plot_ablation_comparison,
    plot_reconstruction_panel,
    plot_uncertainty_calibration,
)
from elasto_parvi.forward import (
    BlindZone,
    DatasetSpec,
    LesionSpec,
    Phantom,
    build_phantom,
    generate_observation_dataset,
    load_dataset_npz,
    solve_plane_stress_fem,
)
from elasto_parvi.inference import FParVITrainConfig, train_fparvi_pinn
from elasto_parvi.models import create_particle_ensemble
from elasto_parvi.utils import make_prng_key


def _discover_precomputed_runs() -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for root_name in ("outputs/fparvi", "outputs/ablations", "outputs/deterministic"):
        root = Path(root_name)
        if not root.exists():
            continue
        for npz_path in sorted(root.rglob("predictions.npz")):
            label = f"{root.name}/{npz_path.parent.name}"
            runs[label] = npz_path
    return runs


def _load_ablation_summary() -> list[dict[str, Any]]:
    summary_path = Path("outputs/ablations/ablation_summary.json")
    if not summary_path.is_file():
        return []
    with summary_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _render_metrics_row(metrics: dict[str, float]) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Relative L2 Error (E)", f"{metrics['rel_l2_E'] * 100:.2f}%")
    c2.metric("Lesion Center Dev", f"{metrics['center_deviation'] * 100:.2f}%")
    c3.metric("Edge Grad Ratio", f"{metrics['edge_grad_ratio']:.3f}")
    corr = metrics.get("err_std_pearson", float("nan"))
    c4.metric("Error-Std Corr (r)", "N/A" if not np.isfinite(corr) else f"{corr:.3f}")
    bv = metrics.get("blind_visible_std_ratio", float("nan"))
    c5.metric(
        "Blind / Covered Std",
        "N/A" if not np.isfinite(bv) else f"{bv:.2f}x",
    )


def _build_interactive_dataset(
    phantom_choice: str,
    nx: int,
    n_obs: int,
    noise_pct: float,
    blind_kind: str,
    blind_params: tuple[float, ...],
    custom_cx: float,
    custom_cy: float,
    custom_r: float,
    custom_mod: float,
    seed: int,
) -> dict[str, Any]:
    if phantom_choice == "custom":
        phantom = Phantom(
            name="custom_palpation",
            background_modulus=10.0,
            lesions=(
                LesionSpec(
                    center=(custom_cx, custom_cy),
                    radius=custom_r,
                    modulus=custom_mod,
                    transition_width=0.015,
                ),
            ),
        )
    else:
        phantom = build_phantom(phantom_choice, background_modulus=10.0)

    fem_res = solve_plane_stress_fem(phantom, nx=nx, ny=nx, nu=0.45, pressure=1.0)
    bz = BlindZone(kind=blind_kind, params=blind_params)  # type: ignore[arg-type]
    spec = DatasetSpec(
        n_obs=n_obs,
        noise_level=noise_pct / 100.0,
        seed=seed,
        blind_zone=bz,
    )
    return generate_observation_dataset(phantom, fem_res, spec)


def main() -> None:
    st.set_page_config(
        page_title="Welkin-ElastoParVI | Virtual Palpation",
        layout="wide",
    )
    st.title("Welkin-ElastoParVI: 2D Biological Tissue Virtual Palpation & UQ")
    st.caption(
        "Function-space Particle Variational Inference PINN (JAX + Equinox + Optax). "
        "Academic research & numerical simulation demo only."
    )

    with st.sidebar:
        st.header("Mode & Phantom Controls")
        precomputed = _discover_precomputed_runs()
        mode_options = ["Live Virtual Palpation (FEM + fParVI)"]
        if precomputed:
            mode_options.insert(0, "Inspect Saved Reconstruction")
        mode = st.radio("Execution Mode", mode_options)

    if mode == "Inspect Saved Reconstruction":
        with st.sidebar:
            selected_label = st.selectbox("Saved Run", list(precomputed.keys()))
        data = load_dataset_npz(precomputed[selected_label])
        grid_x = data["grid_x"]
        grid_y = data["grid_y"]
        true_e = data["true_E"]
        mean_e = data["mean_E"] if "mean_E" in data else data["pred_E"]
        std_e = data["std_E"] if "std_E" in data else np.zeros_like(mean_e)
        obs_coords = data["obs_coords"] if "obs_coords" in data else None
        blind_mask = data["grid_blind_mask"] if "grid_blind_mask" in data else None
        centers = data["lesion_centers"] if "lesion_centers" in data else None
        title = f"Saved Reconstruction: {selected_label}"
    else:
        with st.sidebar:
            phantom_choice = st.selectbox(
                "Tissue Phantom",
                ["shallow_single", "deep_double", "irregular_tumor", "custom"],
            )
            custom_cx = 0.50
            custom_cy = 0.65
            custom_r = 0.13
            custom_mod = 40.0
            if phantom_choice == "custom":
                custom_cx = st.slider("Lesion Center X", 0.25, 0.75, 0.50, 0.01)
                custom_cy = st.slider("Lesion Center Y", 0.25, 0.80, 0.65, 0.01)
                custom_r = st.slider("Lesion Radius", 0.07, 0.20, 0.13, 0.01)
                custom_mod = st.slider("Lesion Modulus E (kPa)", 15.0, 60.0, 40.0, 1.0)

            n_obs = st.slider("Sparse Sensors (N_d)", 30, 250, 100, 10)
            noise_pct = st.slider("Gaussian Noise (%)", 0.0, 10.0, 5.0, 0.5)
            blind_mode = st.selectbox("Sensor Occlusion", ["none", "right_rect", "center_circle"])
            if blind_mode == "right_rect":
                blind_kind = "rect"
                blind_params: tuple[float, ...] = (0.55, 0.95, 0.20, 0.75)
            elif blind_mode == "center_circle":
                blind_kind = "circle"
                blind_params = (0.50, 0.55, 0.18)
            else:
                blind_kind = "none"
                blind_params = ()

            st.subheader("fParVI-PINN Solver")
            n_particles = st.select_slider("Particles (M)", options=[4, 8, 16], value=8)
            steps = st.slider("Training Steps", 500, 8000, 2000, 500)
            use_rff = st.checkbox("Enable RFF Encoding", value=True)
            run_btn = st.button("Run Virtual Palpation", type="primary")
            with st.expander("Advanced Hyperparameters", expanded=False):
                rff_sigma = st.slider("RFF Sigma", 0.30, 2.00, 0.85, 0.05)
                gp_lengthscale = st.slider("GP Lengthscale", 0.05, 0.30, 0.09, 0.01)
                gp_prior_weight = st.slider("GP Prior Weight", 0.05, 0.60, 0.22, 0.02)
                sigma_pde = st.slider("Sigma PDE", 0.10, 0.60, 0.25, 0.05)
                sigma_bc = st.slider("Sigma BC", 0.02, 0.12, 0.045, 0.005, format="%.3f")
                side_bottom_margin = st.slider("Side Bottom Margin", 0.02, 0.24, 0.12, 0.02)
                interior_bottom_margin = st.slider("Interior Bottom Margin", 0.02, 0.14, 0.06, 0.01)

        if "live_result" not in st.session_state or run_btn:
            with st.spinner("Running 2D Q4 FEM forward solve & JAX fParVI reconstruction..."):
                dataset = _build_interactive_dataset(
                    phantom_choice=phantom_choice,
                    nx=40,
                    n_obs=n_obs,
                    noise_pct=noise_pct,
                    blind_kind=blind_kind,
                    blind_params=blind_params,
                    custom_cx=custom_cx,
                    custom_cy=custom_cy,
                    custom_r=custom_r,
                    custom_mod=custom_mod,
                    seed=42,
                )
                ensemble = create_particle_ensemble(
                    n_particles=n_particles,
                    disp_width=64,
                    disp_depth=4,
                    mod_width=64,
                    mod_depth=4,
                    activation="tanh",
                    disp_activation="gelu",
                    disp_use_rff=True,
                    disp_rff_features=24,
                    disp_rff_sigma=0.45,
                    use_rff=use_rff,
                    rff_features=48,
                    rff_sigma=rff_sigma,
                    key=make_prng_key(42),
                )
                cfg = FParVITrainConfig(
                    n_particles=n_particles,
                    steps=steps,
                    learning_rate=2.0e-3,
                    lr_decay_steps=steps,
                    n_col=512,
                    n_gp_col=192,
                    n_bc_top=48,
                    n_bc_side=48,
                    sigma_obs_min=0.022,
                    sigma_pde=sigma_pde,
                    sigma_bc=sigma_bc,
                    gp_alpha=1.1,
                    gp_lengthscale=gp_lengthscale,
                    gp_jitter=3.0e-3,
                    gp_prior_weight=gp_prior_weight,
                    phys_grad_scale=1.0 / max(n_particles, 1),
                    phys_warmup_steps=min(1000, steps // 2),
                    phys_scale_init_frac=0.15,
                    use_rar=True,
                    repulsion_init=0.05,
                    repulsion_final=0.65,
                    repulsion_warmup_steps=min(1000, steps // 2),
                    grad_clip_norm=200.0,
                    side_bottom_margin=side_bottom_margin,
                    interior_bottom_margin=interior_bottom_margin,
                    log_every=max(steps, 1),
                )
                res = train_fparvi_pinn(dataset, ensemble, cfg, verbose=False)
                st.session_state["live_result"] = (dataset, res)

        dataset, res = st.session_state["live_result"]
        grid_x = dataset["grid_x"]
        grid_y = dataset["grid_y"]
        true_e = dataset["grid_E"]
        mean_e = res.mean_grid_E
        std_e = res.std_grid_E
        obs_coords = dataset["obs_coords"]
        blind_mask = dataset["grid_blind_mask"]
        centers = dataset["lesion_centers"]
        title = f"Live fParVI ({phantom_choice}, M={n_particles}, steps={steps}, RFF={use_rff})"

    metrics = evaluate_reconstruction(
        mean_e=mean_e,
        true_e=true_e,
        grid_x=grid_x,
        grid_y=grid_y,
        std_e=std_e,
        lesion_centers=centers,
        blind_mask=blind_mask,
        e0=10.0,
    )
    _render_metrics_row(metrics)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Modulus & Uncertainty Halo",
            "Uncertainty Calibration",
            "Cross-Sectional Slice",
            "Ablation Benchmarks",
        ]
    )

    with tab1:
        fig_panel = plot_reconstruction_panel(
            grid_x=grid_x,
            grid_y=grid_y,
            true_e=true_e,
            mean_e=mean_e,
            std_e=std_e,
            obs_coords=obs_coords,
            blind_mask=blind_mask,
            lesion_centers=centers,
            title=title,
        )
        st.pyplot(fig_panel)
        plt.close(fig_panel)

    with tab2:
        if np.any(std_e > 0):
            fig_cal = plot_uncertainty_calibration(
                mean_e=mean_e,
                true_e=true_e,
                std_e=std_e,
                blind_mask=blind_mask,
            )
            st.pyplot(fig_cal)
            plt.close(fig_cal)
        else:
            st.info("Deterministic run has zero epistemic std_E.")

    with tab3:
        y_vals = grid_y[:, 0]
        y_target = st.slider(
            "Horizontal Slice y",
            float(y_vals.min()),
            float(y_vals.max()),
            0.70 if float(y_vals.max()) >= 0.70 else float(y_vals.mean()),
            0.02,
        )
        row_idx = int(np.argmin(np.abs(y_vals - y_target)))
        x_line = grid_x[row_idx, :]
        fig_slice, ax = plt.subplots(figsize=(8.6, 4.0))
        ax.plot(x_line, true_e[row_idx, :], "k-", lw=2.0, label="Ground Truth")
        ax.plot(x_line, mean_e[row_idx, :], "b-", lw=2.0, label="Posterior Mean")
        if np.any(std_e > 0):
            ax.fill_between(
                x_line,
                mean_e[row_idx, :] - 1.96 * std_e[row_idx, :],
                mean_e[row_idx, :] + 1.96 * std_e[row_idx, :],
                color="blue",
                alpha=0.2,
                label="95% Credible Band",
            )
        ax.set_xlabel("x")
        ax.set_ylabel("Young's Modulus E")
        ax.set_title(f"Modulus Profile at y = {y_vals[row_idx]:.3f}", pad=8)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(loc="upper right", fontsize=9)
        fig_slice.subplots_adjust(left=0.10, right=0.97, bottom=0.15, top=0.86)
        st.pyplot(fig_slice)
        plt.close(fig_slice)

    with tab4:
        records = _load_ablation_summary()
        if records:
            st.dataframe(records, use_container_width=True)
            fig_cmp = plot_ablation_comparison(records)
            st.pyplot(fig_cmp)
            plt.close(fig_cmp)
        else:
            st.info(
                "No ablation summary found yet. Run `python scripts/run_ablations.py` "
                "to populate `outputs/ablations/ablation_summary.json`."
            )


if __name__ == "__main__":
    main()
