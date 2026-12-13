"""CLI entrypoint for Stage 1 forward simulation and dataset generation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from elasto_parvi.forward import (
    BlindZone,
    DatasetSpec,
    build_phantom,
    generate_observation_dataset,
    save_dataset_npz,
    solve_plane_stress_fem,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 2D linear elasticity datasets (.npz).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/forward/default.yaml"),
        help="Path to forward generation YAML config.",
    )
    args = parser.parse_args()
    cfg = _load_yaml(args.config)

    out_dir = Path(cfg["output_dir"])
    mesh_cfg = cfg["mesh"]
    samp_cfg = cfg["sampling"]

    bg_modulus = float(cfg.get("background_modulus", 10.0))
    trans_width = float(cfg.get("transition_width", 0.015))
    blind_zones = cfg.get("blind_zones", [{"name": "full_coverage", "kind": "none", "params": []}])

    for phantom_name in cfg["phantoms"]:
        phantom = build_phantom(
            phantom_name,
            background_modulus=bg_modulus,
            transition_width=trans_width,
        )
        fem_res = solve_plane_stress_fem(
            modulus_fn=phantom,
            nx=int(mesh_cfg["nx"]),
            ny=int(mesh_cfg["ny"]),
            nu=float(mesh_cfg["nu"]),
            pressure=float(mesh_cfg["pressure"]),
            residual_tol=float(mesh_cfg.get("residual_tol", 1e-6)),
        )
        print(
            f"[FEM] phantom={phantom_name:<16s} "
            f"res_rel={fem_res.force_residual_rel:.2e} "
            f"Ry={fem_res.reaction_force_y:.6f} "
            f"max|u|={max(abs(fem_res.ux).max(), abs(fem_res.uy).max()):.4e}"
        )

        for bz_cfg in blind_zones:
            bz = BlindZone(
                kind=bz_cfg["kind"],
                params=tuple(float(v) for v in bz_cfg.get("params", [])),
            )
            for noise_level in samp_cfg["noise_levels"]:
                spec = DatasetSpec(
                    n_obs=int(samp_cfg["n_obs"]),
                    noise_level=float(noise_level),
                    seed=int(samp_cfg["seed"]),
                    y_min_margin=float(samp_cfg.get("y_min_margin", 0.02)),
                    x_margin=float(samp_cfg.get("x_margin", 0.02)),
                    blind_zone=bz,
                )
                dataset = generate_observation_dataset(phantom, fem_res, spec)
                noise_tag = int(round(float(noise_level) * 100))
                filename = f"{phantom_name}_n{spec.n_obs}_noise{noise_tag:02d}_{bz_cfg['name']}.npz"
                saved_path = save_dataset_npz(dataset, out_dir / filename)
                print(f"  -> saved {saved_path}")


if __name__ == "__main__":
    main()