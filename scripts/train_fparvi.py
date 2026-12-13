"""CLI entrypoint for Stage 3 multi-particle fParVI-PINN training."""

from __future__ import annotations

import argparse
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from elasto_parvi.forward import load_dataset_npz
from elasto_parvi.inference import FParVITrainConfig, train_fparvi_pinn
from elasto_parvi.models import create_particle_ensemble
from elasto_parvi.utils import load_yaml_config, make_prng_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 3 16-particle fParVI-PINN.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train/fparvi.yaml"),
        help="Path to fParVI training YAML config.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional override for dataset .npz path.",
    )
    parser.add_argument(
        "--particles",
        type=int,
        default=None,
        help="Optional override for number of SVGD particles M.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional override for number of training steps.",
    )
    parser.add_argument(
        "--no-rff",
        action="store_true",
        help="Disable RFF encoding in ModulusNet for ablation.",
    )
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    dataset_path = args.dataset or Path(cfg["dataset_path"])
    dataset = load_dataset_npz(dataset_path)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    use_rff = False if args.no_rff else bool(m_cfg.get("use_rff", True))
    n_particles = int(args.particles) if args.particles is not None else int(t_cfg["n_particles"])
    steps = int(args.steps) if args.steps is not None else int(t_cfg["steps"])
    seed = int(t_cfg.get("seed", 42))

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
        rff_features=int(m_cfg.get("rff_features", 32)),
        rff_sigma=float(m_cfg.get("rff_sigma", 0.85)),
        z_clip=float(m_cfg["z_clip"]) if m_cfg.get("z_clip") is not None else None,
        key=make_prng_key(seed),
    )

    train_cfg = FParVITrainConfig(
        n_particles=n_particles,
        steps=steps,
        learning_rate=float(t_cfg["learning_rate"]),
        lr_decay_steps=int(t_cfg.get("lr_decay_steps", steps)),
        lr_alpha=float(t_cfg.get("lr_alpha", 0.05)),
        n_col=int(t_cfg["n_col"]),
        n_gp_col=int(t_cfg["n_gp_col"]),
        n_bc_top=int(t_cfg["n_bc_top"]),
        n_bc_side=int(t_cfg["n_bc_side"]),
        sigma_obs=float(t_cfg["sigma_obs"]) if t_cfg.get("sigma_obs") is not None else None,
        sigma_obs_min=float(t_cfg.get("sigma_obs_min", 0.015)),
        sigma_pde=float(t_cfg["sigma_pde"]),
        sigma_bc=float(t_cfg["sigma_bc"]),
        gp_alpha=float(t_cfg["gp_alpha"]),
        gp_lengthscale=float(t_cfg["gp_lengthscale"]),
        gp_jitter=float(t_cfg["gp_jitter"]),
        gp_prior_weight=float(t_cfg.get("gp_prior_weight", 1.0)),
        phys_grad_scale=(
            1.0 / max(n_particles, 1)
            if args.particles is not None
            else float(t_cfg.get("phys_grad_scale", 1.0 / max(n_particles, 1)))
        ),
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
        log_every=int(t_cfg.get("log_every", 500)),
        seed=seed,
    )

    tag = "rff" if use_rff else "mlp"
    devices = ", ".join(str(d) for d in jax.devices())
    print(
        f"[fParVI] backend={jax.default_backend()} ({devices}) | "
        f"dataset={dataset_path.name} | M={n_particles} | branch_E={tag} | steps={steps}"
    )
    result = train_fparvi_pinn(dataset, ensemble, train_cfg, verbose=True)

    out_dir = Path(cfg["output_dir"]) / f"{dataset_path.stem}_M{n_particles}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(out_dir / "ensemble.eqx", result.ensemble)
    np.savez_compressed(
        out_dir / "predictions.npz",
        grid_x=dataset["grid_x"],
        grid_y=dataset["grid_y"],
        true_E=dataset["grid_E"],
        mean_E=result.mean_grid_E,
        std_E=result.std_grid_E,
        particles_E=result.particles_grid_E,
        true_ux=dataset["grid_ux"],
        true_uy=dataset["grid_uy"],
        mean_ux=result.mean_grid_u[..., 0],
        mean_uy=result.mean_grid_u[..., 1],
        std_ux=result.std_grid_u[..., 0],
        std_uy=result.std_grid_u[..., 1],
        obs_coords=dataset["obs_coords"],
        grid_blind_mask=dataset["grid_blind_mask"],
        lesion_centers=dataset["lesion_centers"],
        lesion_radii=dataset["lesion_radii"],
        rel_l2_E=np.asarray(result.rel_l2_E, dtype=np.float64),
        rel_l2_u=np.asarray(result.rel_l2_u, dtype=np.float64),
        err_std_corr=np.asarray(result.err_std_corr, dtype=np.float64),
        sigma_obs_used=np.asarray(result.sigma_obs_used, dtype=np.float64),
    )

    true_e = np.asarray(dataset["grid_E"], dtype=np.float64)
    e0 = float(dataset["E0"].item())
    lesion_mask = true_e > 1.5 * e0
    if np.any(lesion_mask):
        lesion_str = (
            f"lesion(true={true_e[lesion_mask].mean():.2f}, "
            f"pred={result.mean_grid_E[lesion_mask].mean():.2f}, "
            f"max={result.mean_grid_E.max():.2f}, "
            f"std={result.std_grid_E[lesion_mask].mean():.2f}) | "
            f"bg(pred={result.mean_grid_E[~lesion_mask].mean():.2f}, "
            f"std={result.std_grid_E[~lesion_mask].mean():.2f})"
        )
    else:
        lesion_str = f"uniform(pred={result.mean_grid_E.mean():.2f})"

    print(
        f"[Done] rel_L2_E={result.rel_l2_E * 100:.2f}% | "
        f"rel_L2_u={result.rel_l2_u * 100:.2f}% | "
        f"err_std_corr={result.err_std_corr:.3f} | "
        f"{lesion_str} | saved to {out_dir}"
    )


if __name__ == "__main__":
    main()