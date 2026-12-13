"""CLI entrypoint for Stage 2 deterministic dual-branch PINN baseline and RFF ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from elasto_parvi.forward import load_dataset_npz
from elasto_parvi.inference import DeterministicTrainConfig, train_deterministic_pinn
from elasto_parvi.models import ElasticityPINN
from elasto_parvi.utils import load_yaml_config, make_prng_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 deterministic dual-branch PINN.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train/deterministic.yaml"),
        help="Path to deterministic training YAML config.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional override for dataset .npz path.",
    )
    parser.add_argument(
        "--no-rff",
        action="store_true",
        help="Disable RFF encoding in ModulusNet for spectral-bias ablation.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Optional override for number of Adam training steps.",
    )
    parser.add_argument(
        "--lbfgs-steps",
        type=int,
        default=None,
        help="Optional override for number of L-BFGS refinement steps.",
    )
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    dataset_path = args.dataset or Path(cfg["dataset_path"])
    dataset = load_dataset_npz(dataset_path)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    use_rff = False if args.no_rff else bool(m_cfg.get("use_rff", True))
    seed = int(t_cfg.get("seed", 42))

    model = ElasticityPINN(
        disp_width=int(m_cfg["disp_width"]),
        disp_depth=int(m_cfg["disp_depth"]),
        mod_width=int(m_cfg["mod_width"]),
        mod_depth=int(m_cfg["mod_depth"]),
        activation=str(m_cfg.get("activation", "tanh")),
        use_rff=use_rff,
        rff_features=int(m_cfg.get("rff_features", 32)),
        rff_sigma=float(m_cfg.get("rff_sigma", 0.6)),
        z_clip=float(m_cfg["z_clip"]) if m_cfg.get("z_clip") is not None else None,
        key=make_prng_key(seed),
    )

    train_cfg = DeterministicTrainConfig(
        steps=int(args.steps) if args.steps is not None else int(t_cfg["steps"]),
        learning_rate=float(t_cfg["learning_rate"]),
        lr_decay_steps=int(t_cfg.get("lr_decay_steps", t_cfg["steps"])),
        lr_alpha=float(t_cfg.get("lr_alpha", 0.05)),
        n_col=int(t_cfg["n_col"]),
        n_bc_top=int(t_cfg["n_bc_top"]),
        n_bc_side=int(t_cfg["n_bc_side"]),
        w_obs=float(t_cfg["w_obs"]),
        w_pde=float(t_cfg["w_pde"]),
        w_bc=float(t_cfg["w_bc"]),
        grad_clip_norm=float(t_cfg.get("grad_clip_norm", 5.0)),
        lbfgs_steps=(
            int(args.lbfgs_steps)
            if args.lbfgs_steps is not None
            else int(t_cfg.get("lbfgs_steps", 1500))
        ),
        lbfgs_memory_size=int(t_cfg.get("lbfgs_memory_size", 20)),
        lbfgs_grid_n=int(t_cfg.get("lbfgs_grid_n", 48)),
        lbfgs_bc_n=int(t_cfg.get("lbfgs_bc_n", 128)),
        lbfgs_log_every=int(t_cfg.get("lbfgs_log_every", 250)),
        corner_margin=float(t_cfg.get("corner_margin", 0.02)),
        side_bottom_margin=float(t_cfg.get("side_bottom_margin", 0.12)),
        interior_bottom_margin=float(t_cfg.get("interior_bottom_margin", 0.06)),
        log_every=int(t_cfg.get("log_every", 500)),
        seed=seed,
    )

    tag = "rff" if use_rff else "mlp"
    devices = ", ".join(str(d) for d in jax.devices())
    print(
        f"[Train] backend={jax.default_backend()} ({devices}) | "
        f"dataset={dataset_path.name} | branch_E={tag} | "
        f"adam={train_cfg.steps} + lbfgs={train_cfg.lbfgs_steps}"
    )
    result = train_deterministic_pinn(dataset, model, train_cfg, verbose=True)

    out_dir = Path(cfg["output_dir"]) / f"{dataset_path.stem}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(out_dir / "model.eqx", result.model)
    np.savez_compressed(
        out_dir / "predictions.npz",
        grid_x=dataset["grid_x"],
        grid_y=dataset["grid_y"],
        true_E=dataset["grid_E"],
        pred_E=result.pred_grid_E,
        true_ux=dataset["grid_ux"],
        true_uy=dataset["grid_uy"],
        pred_ux=result.pred_grid_u[..., 0],
        pred_uy=result.pred_grid_u[..., 1],
        rel_l2_E=np.asarray(result.rel_l2_E, dtype=np.float64),
        rel_l2_u=np.asarray(result.rel_l2_u, dtype=np.float64),
    )

    true_e = np.asarray(dataset["grid_E"], dtype=np.float64)
    e0 = float(dataset["E0"].item())
    lesion_mask = true_e > 1.5 * e0
    if np.any(lesion_mask):
        lesion_str = (
            f"lesion(true={true_e[lesion_mask].mean():.2f}, "
            f"pred={result.pred_grid_E[lesion_mask].mean():.2f}, "
            f"max={result.pred_grid_E.max():.2f}) | "
            f"bg(pred={result.pred_grid_E[~lesion_mask].mean():.2f})"
        )
    else:
        lesion_str = f"uniform(pred={result.pred_grid_E.mean():.2f})"

    print(
        f"[Done] rel_L2_E={result.rel_l2_E * 100:.2f}% | "
        f"rel_L2_u={result.rel_l2_u * 100:.2f}% | {lesion_str} | saved to {out_dir}"
    )


if __name__ == "__main__":
    main()