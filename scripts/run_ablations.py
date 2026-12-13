"""CLI runner for Stage 4 ablation studies and benchmark comparison."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from elasto_parvi.baselines import WeightBPINNConfig, train_weight_bpinn
from elasto_parvi.evaluation import (
    evaluate_reconstruction,
    plot_ablation_comparison,
    plot_reconstruction_panel,
    plot_training_curves,
    plot_uncertainty_calibration,
)
from elasto_parvi.forward import load_dataset_npz
from elasto_parvi.inference import (
    DeterministicTrainConfig,
    FParVITrainConfig,
    train_deterministic_pinn,
    train_fparvi_pinn,
)
from elasto_parvi.models import ElasticityPINN, create_particle_ensemble
from elasto_parvi.utils import load_yaml_config, make_prng_key


def _build_fparvi_cfg(
    t_cfg: dict[str, Any],
    n_particles: int,
    steps: int,
) -> FParVITrainConfig:
    return FParVITrainConfig(
        n_particles=n_particles,
        steps=steps,
        learning_rate=float(t_cfg["learning_rate"]),
        lr_decay_steps=steps,
        lr_alpha=float(t_cfg.get("lr_alpha", 0.05)),
        n_col=int(t_cfg["n_col"]),
        n_gp_col=int(t_cfg["n_gp_col"]),
        n_bc_top=int(t_cfg["n_bc_top"]),
        n_bc_side=int(t_cfg["n_bc_side"]),
        sigma_obs=float(t_cfg["sigma_obs"]) if t_cfg.get("sigma_obs") is not None else None,
        sigma_obs_min=float(t_cfg.get("sigma_obs_min", 0.022)),
        sigma_pde=float(t_cfg["sigma_pde"]),
        sigma_bc=float(t_cfg["sigma_bc"]),
        gp_alpha=float(t_cfg["gp_alpha"]),
        gp_lengthscale=float(t_cfg["gp_lengthscale"]),
        gp_jitter=float(t_cfg["gp_jitter"]),
        gp_prior_weight=float(t_cfg.get("gp_prior_weight", 1.0)),
        phys_grad_scale=float(t_cfg.get("phys_grad_scale", 1.0)),
        phys_warmup_steps=int(t_cfg.get("phys_warmup_steps", 0)),
        phys_scale_init_frac=float(t_cfg.get("phys_scale_init_frac", 1.0)),
        use_rar=bool(t_cfg.get("use_rar", False)),
        rar_pool_size=int(t_cfg.get("rar_pool_size", 2048)),
        repulsion_init=float(t_cfg.get("repulsion_init", 0.1)),
        repulsion_final=float(t_cfg.get("repulsion_final", 1.0)),
        repulsion_warmup_steps=int(t_cfg.get("repulsion_warmup_steps", 1500)),
        eps_h=float(t_cfg.get("eps_h", 1e-6)),
        grad_clip_norm=float(t_cfg.get("grad_clip_norm", 20.0)),
        corner_margin=float(t_cfg.get("corner_margin", 0.02)),
        side_bottom_margin=float(t_cfg.get("side_bottom_margin", 0.12)),
        interior_bottom_margin=float(t_cfg.get("interior_bottom_margin", 0.06)),
        log_every=max(min(int(t_cfg.get("log_every", 1000)), steps), 1),
        seed=int(t_cfg.get("seed", 42)),
    )


def _run_single_experiment(
    exp: dict[str, Any],
    base_cfg: dict[str, Any],
    out_dir: Path,
    steps_override: int | None,
    particles_override: int | None,
) -> dict[str, Any]:
    name = str(exp["name"])
    kind = str(exp.get("kind", "fparvi"))
    ds_path = Path(exp["dataset_path"])
    dataset = load_dataset_npz(ds_path)

    m_cfg = base_cfg["model"]
    t_cfg = base_cfg["training"]
    use_rff = bool(exp.get("use_rff", m_cfg.get("use_rff", True)))
    n_particles = (
        int(particles_override)
        if particles_override is not None
        else int(exp.get("n_particles", t_cfg["n_particles"]))
    )
    steps = (
        int(steps_override)
        if steps_override is not None
        else int(exp.get("steps", t_cfg["steps"]))
    )
    seed = int(exp.get("seed", t_cfg.get("seed", 42)))

    t0 = time.perf_counter()
    if kind == "deterministic":
        model = ElasticityPINN(
            disp_width=int(m_cfg["disp_width"]),
            disp_depth=int(m_cfg["disp_depth"]),
            mod_width=int(m_cfg["mod_width"]),
            mod_depth=int(m_cfg["mod_depth"]),
            activation=str(m_cfg.get("activation", "tanh")),
            disp_activation=m_cfg.get("disp_activation"),
            disp_use_rff=bool(m_cfg.get("disp_use_rff", False)),
            disp_rff_features=int(m_cfg.get("disp_rff_features", 24)),
            disp_rff_sigma=float(m_cfg.get("disp_rff_sigma", 0.45)),
            use_rff=use_rff,
            rff_features=int(m_cfg.get("rff_features", 48)),
            rff_sigma=float(m_cfg.get("rff_sigma", 1.4)),
            z_clip=float(m_cfg["z_clip"]) if m_cfg.get("z_clip") is not None else None,
            key=make_prng_key(seed),
        )
        det_cfg = DeterministicTrainConfig(
            steps=steps,
            learning_rate=float(t_cfg["learning_rate"]),
            lr_decay_steps=steps,
            n_col=int(t_cfg["n_col"]),
            n_bc_top=int(t_cfg["n_bc_top"]),
            n_bc_side=int(t_cfg["n_bc_side"]),
            log_every=max(min(int(t_cfg.get("log_every", 1000)), steps), 1),
            seed=seed,
        )
        res = train_deterministic_pinn(dataset, model, det_cfg, verbose=True)
        mean_e = res.pred_grid_E
        std_e = np.zeros_like(mean_e)
        mean_u = res.pred_grid_u
        history = res.history
    else:
        ensemble = create_particle_ensemble(
            n_particles=n_particles,
            disp_width=int(m_cfg["disp_width"]),
            disp_depth=int(m_cfg["disp_depth"]),
            mod_width=int(m_cfg["mod_width"]),
            mod_depth=int(m_cfg["mod_depth"]),
            activation=str(m_cfg.get("activation", "tanh")),
            disp_activation=m_cfg.get("disp_activation"),
            disp_use_rff=bool(m_cfg.get("disp_use_rff", False)),
            disp_rff_features=int(m_cfg.get("disp_rff_features", 24)),
            disp_rff_sigma=float(m_cfg.get("disp_rff_sigma", 0.45)),
            use_rff=use_rff,
            rff_features=int(m_cfg.get("rff_features", 48)),
            rff_sigma=float(m_cfg.get("rff_sigma", 1.4)),
            z_clip=float(m_cfg["z_clip"]) if m_cfg.get("z_clip") is not None else None,
            key=make_prng_key(seed),
        )
        if kind == "weight_bpinn":
            bpinn_cfg = WeightBPINNConfig(
                n_particles=n_particles,
                steps=steps,
                learning_rate=float(t_cfg["learning_rate"]),
                lr_decay_steps=steps,
                lr_alpha=float(t_cfg.get("lr_alpha", 0.05)),
                n_col=int(t_cfg["n_col"]),
                n_bc_top=int(t_cfg["n_bc_top"]),
                n_bc_side=int(t_cfg["n_bc_side"]),
                sigma_obs=(
                    float(t_cfg["sigma_obs"]) if t_cfg.get("sigma_obs") is not None else None
                ),
                sigma_obs_min=float(t_cfg.get("sigma_obs_min", 0.022)),
                sigma_pde=float(t_cfg["sigma_pde"]),
                sigma_bc=float(t_cfg["sigma_bc"]),
                weight_prior_std=float(exp.get("weight_prior_std", 1.0)),
                weight_prior_scale=float(exp.get("weight_prior_scale", 0.25)),
                phys_grad_scale=float(t_cfg.get("phys_grad_scale", 1.0)),
                phys_warmup_steps=int(t_cfg.get("phys_warmup_steps", 0)),
                phys_scale_init_frac=float(t_cfg.get("phys_scale_init_frac", 1.0)),
                repulsion_init=float(t_cfg.get("repulsion_init", 0.1)),
                repulsion_final=float(t_cfg.get("repulsion_final", 1.0)),
                repulsion_warmup_steps=int(t_cfg.get("repulsion_warmup_steps", 1500)),
                eps_h=float(t_cfg.get("eps_h", 1e-6)),
                grad_clip_norm=float(t_cfg.get("grad_clip_norm", 20.0)),
                corner_margin=float(t_cfg.get("corner_margin", 0.02)),
                side_bottom_margin=float(t_cfg.get("side_bottom_margin", 0.12)),
                interior_bottom_margin=float(t_cfg.get("interior_bottom_margin", 0.06)),
                log_every=max(min(int(t_cfg.get("log_every", 1000)), steps), 1),
                seed=seed,
            )
            res = train_weight_bpinn(dataset, ensemble, bpinn_cfg, verbose=True)
        else:
            f_cfg = _build_fparvi_cfg(t_cfg, n_particles, steps)
            res = train_fparvi_pinn(dataset, ensemble, f_cfg, verbose=True)

        mean_e = res.mean_grid_E
        std_e = res.std_grid_E
        mean_u = res.mean_grid_u
        history = res.history

    elapsed_s = time.perf_counter() - t0
    true_u = np.stack([dataset["grid_ux"], dataset["grid_uy"]], axis=-1)
    metrics = evaluate_reconstruction(
        mean_e=mean_e,
        true_e=dataset["grid_E"],
        grid_x=dataset["grid_x"],
        grid_y=dataset["grid_y"],
        std_e=std_e,
        mean_u=mean_u,
        true_u=true_u,
        lesion_centers=dataset["lesion_centers"],
        blind_mask=dataset["grid_blind_mask"],
        e0=float(dataset["E0"].item()),
    )

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        exp_dir / "predictions.npz",
        grid_x=dataset["grid_x"],
        grid_y=dataset["grid_y"],
        true_E=dataset["grid_E"],
        mean_E=mean_e,
        std_E=std_e,
        mean_ux=mean_u[..., 0],
        mean_uy=mean_u[..., 1],
        obs_coords=dataset["obs_coords"],
        grid_blind_mask=dataset["grid_blind_mask"],
        lesion_centers=dataset["lesion_centers"],
    )

    fig_panel = plot_reconstruction_panel(
        grid_x=dataset["grid_x"],
        grid_y=dataset["grid_y"],
        true_e=dataset["grid_E"],
        mean_e=mean_e,
        std_e=std_e,
        obs_coords=dataset["obs_coords"],
        blind_mask=dataset["grid_blind_mask"],
        lesion_centers=dataset["lesion_centers"],
        title=f"{name} ({ds_path.name})",
        save_path=exp_dir / "reconstruction_panel.png",
    )
    plt.close(fig_panel)

    if np.any(std_e > 0):
        fig_cal = plot_uncertainty_calibration(
            mean_e=mean_e,
            true_e=dataset["grid_E"],
            std_e=std_e,
            blind_mask=dataset["grid_blind_mask"],
            title=f"{name} Calibration",
            save_path=exp_dir / "uncertainty_calibration.png",
        )
        plt.close(fig_cal)

    if history:
        fig_hist = plot_training_curves(
            history,
            title=f"{name} Training Curves",
            save_path=exp_dir / "training_curves.png",
        )
        plt.close(fig_hist)

    record = {
        "name": name,
        "kind": kind,
        "dataset": ds_path.name,
        "use_rff": use_rff,
        "n_particles": 1 if kind == "deterministic" else n_particles,
        "steps": steps,
        "elapsed_s": round(elapsed_s, 2),
        **metrics,
    }
    with (exp_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 4 ablation experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ablation/default.yaml"),
        help="Path to ablation YAML config.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional global step override across all experiments.",
    )
    parser.add_argument(
        "--particles",
        type=int,
        default=None,
        help="Optional global particle count override.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional subset of experiment names to execute.",
    )
    args = parser.parse_args()

    abl_cfg = load_yaml_config(args.config)
    base_cfg = load_yaml_config(Path(abl_cfg["base_config"]))
    out_dir = Path(abl_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = list(abl_cfg["experiments"])
    if args.only:
        allowed = set(args.only)
        experiments = [e for e in experiments if e["name"] in allowed]

    records: list[dict[str, Any]] = []
    for exp in experiments:
        print(f"\n[Ablation] Running {exp['name']} ({exp['kind']})...", flush=True)
        rec = _run_single_experiment(
            exp=exp,
            base_cfg=base_cfg,
            out_dir=out_dir,
            steps_override=args.steps,
            particles_override=args.particles,
        )
        records.append(rec)
        print(
            f"[Summary] {rec['name']}: relL2_E={rec['rel_l2_E']*100:.2f}% | "
            f"center_dev={rec['center_deviation']*100:.2f}% | "
            f"edge_grad={rec['edge_grad_ratio']:.3f} | "
            f"corr={rec['err_std_pearson']:.3f} | t={rec['elapsed_s']:.1f}s",
            flush=True,
        )

    if records:
        with (out_dir / "ablation_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(records, fh, indent=2)

        fieldnames = list(records[0].keys())
        with (out_dir / "ablation_summary.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        fig_cmp = plot_ablation_comparison(
            records, save_path=out_dir / "ablation_comparison.png"
        )
        plt.close(fig_cmp)
        print(f"\n[Ablation Done] Saved summary & comparison plots to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
