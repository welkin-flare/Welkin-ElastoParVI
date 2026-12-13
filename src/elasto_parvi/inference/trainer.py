"""JIT-compiled training loops for deterministic PINN (Stage 2) and fParVI-PINN (Stage 3)."""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from elasto_parvi.inference.gp_prior import gp_prior_grad_z
from elasto_parvi.inference.likelihood import (
    ensemble_phys_log_likelihood_grad,
    obs_log_likelihood_grad_f,
)
from elasto_parvi.inference.svgd import (
    compute_svgd_function_direction,
    svgd_annealing_scale,
)
from elasto_parvi.models import (
    ElasticityPINN,
    ensemble_function_outputs,
    ensemble_predict_fields,
    pack_function_vector,
    partition_trainable,
    static_vmap_axes,
    unpack_function_vector,
)
from elasto_parvi.physics import (
    ScalingParams,
    bc_residuals_normalized,
    denormalize_coords,
    normalize_coords,
    normalize_displacement,
    pde_residual_normalized,
)
from elasto_parvi.utils import StepLogger, make_prng_key, tree_l2_norm


@dataclass(frozen=True)
class DeterministicTrainConfig:
    """Hyperparameters for deterministic dual-branch PINN training (Adam + L-BFGS)."""

    steps: int = 8000
    learning_rate: float = 2e-3
    lr_decay_steps: int = 8000
    lr_alpha: float = 0.05
    n_col: int = 1024
    n_bc_top: int = 128
    n_bc_side: int = 128
    w_obs: float = 500.0
    w_pde: float = 1.0
    w_bc: float = 20.0
    grad_clip_norm: float = 5.0
    lbfgs_steps: int = 0
    lbfgs_memory_size: int = 20
    lbfgs_grid_n: int = 48
    lbfgs_bc_n: int = 128
    lbfgs_log_every: int = 250
    corner_margin: float = 0.02
    side_bottom_margin: float = 0.12
    interior_bottom_margin: float = 0.06
    log_every: int = 500
    seed: int = 42


@dataclass
class DeterministicTrainResult:
    """Artifacts returned by deterministic PINN training."""

    model: ElasticityPINN
    scaling: ScalingParams
    history: list[dict[str, float]]
    pred_grid_E: np.ndarray
    pred_grid_u: np.ndarray
    rel_l2_E: float
    rel_l2_u: float


@dataclass(frozen=True)
class FParVITrainConfig:
    """Hyperparameters for 16-particle function-space ParVI / SVGD PINN training."""

    n_particles: int = 16
    steps: int = 6000
    learning_rate: float = 1.5e-3
    lr_decay_steps: int = 6000
    lr_alpha: float = 0.05
    n_col: int = 512
    n_gp_col: int = 256
    n_bc_top: int = 64
    n_bc_side: int = 64
    sigma_obs: float | None = None  # None -> auto from dataset noise_std / u0
    sigma_obs_min: float = 0.015
    sigma_pde: float = 0.7
    sigma_bc: float = 0.12
    gp_alpha: float = 0.8
    gp_lengthscale: float = 0.15
    gp_jitter: float = 1e-3
    gp_prior_weight: float = 1.0
    phys_grad_scale: float = 1.0
    phys_warmup_steps: int = 0
    phys_scale_init_frac: float = 1.0
    use_rar: bool = False
    rar_pool_size: int = 2048
    repulsion_init: float = 0.1
    repulsion_final: float = 1.0
    repulsion_warmup_steps: int = 1500
    eps_h: float = 1e-6
    grad_clip_norm: float = 20.0
    corner_margin: float = 0.02
    side_bottom_margin: float = 0.12
    interior_bottom_margin: float = 0.06
    log_every: int = 500
    seed: int = 42


@dataclass
class FParVITrainResult:
    """Artifacts returned by multi-particle fParVI-PINN training."""

    ensemble: ElasticityPINN
    scaling: ScalingParams
    sigma_obs_used: float
    history: list[dict[str, float]]
    particles_grid_E: np.ndarray  # (M, ny+1, nx+1)
    mean_grid_E: np.ndarray  # (ny+1, nx+1)
    std_grid_E: np.ndarray  # (ny+1, nx+1)
    mean_grid_u: np.ndarray  # (ny+1, nx+1, 2)
    std_grid_u: np.ndarray  # (ny+1, nx+1, 2)
    rel_l2_E: float
    rel_l2_u: float
    err_std_corr: float


def _sample_collocation_batch(
    key: jax.Array,
    n_col: int,
    n_bc_top: int,
    n_bc_side: int,
    margin: float = 0.02,
    side_bottom_margin: float = 0.12,
    interior_bottom_margin: float = 0.06,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sample static-shape interior and Neumann boundary points in normalized [-1, 1]^2.

    Excludes bottom-corner stress singularity neighborhoods near (-1, -1) and (1, -1).
    """
    k_col, k_top, k_left, k_right = jax.random.split(key, 4)
    lo = -1.0 + margin
    hi = 1.0 - margin
    y_lo_int = -1.0 + max(margin, interior_bottom_margin)
    y_lo_side = -1.0 + max(margin, side_bottom_margin)

    x_col = jax.random.uniform(
        k_col,
        shape=(n_col, 2),
        minval=jnp.array([lo, y_lo_int], dtype=jnp.float32),
        maxval=jnp.array([hi, hi], dtype=jnp.float32),
    )

    top_x = jax.random.uniform(k_top, shape=(n_bc_top, 1), minval=lo, maxval=hi)
    x_top = jnp.concatenate([top_x, jnp.ones_like(top_x)], axis=1)

    left_y = jax.random.uniform(k_left, shape=(n_bc_side, 1), minval=y_lo_side, maxval=hi)
    x_left = jnp.concatenate([-jnp.ones_like(left_y), left_y], axis=1)

    right_y = jax.random.uniform(k_right, shape=(n_bc_side, 1), minval=y_lo_side, maxval=hi)
    x_right = jnp.concatenate([jnp.ones_like(right_y), right_y], axis=1)

    return x_col, x_top, x_left, x_right


def _build_fixed_collocation_grid(
    grid_n: int,
    bc_n: int,
    margin: float = 0.02,
    side_bottom_margin: float = 0.12,
    interior_bottom_margin: float = 0.06,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build deterministic interior and Neumann boundary grids for L-BFGS refinement."""
    lo = -1.0 + margin
    hi = 1.0 - margin
    y_lo_int = -1.0 + max(margin, interior_bottom_margin)
    y_lo_side = -1.0 + max(margin, side_bottom_margin)

    lin_x = jnp.linspace(lo, hi, grid_n, dtype=jnp.float32)
    lin_y = jnp.linspace(y_lo_int, hi, grid_n, dtype=jnp.float32)
    gx, gy = jnp.meshgrid(lin_x, lin_y, indexing="xy")
    x_col = jnp.stack([gx.ravel(), gy.ravel()], axis=1)

    lin_top = jnp.linspace(lo, hi, bc_n, dtype=jnp.float32)[:, None]
    lin_side = jnp.linspace(y_lo_side, hi, bc_n, dtype=jnp.float32)[:, None]
    x_top = jnp.concatenate([lin_top, jnp.ones_like(lin_top)], axis=1)
    x_left = jnp.concatenate([-jnp.ones_like(lin_side), lin_side], axis=1)
    x_right = jnp.concatenate([jnp.ones_like(lin_side), lin_side], axis=1)
    return x_col, x_top, x_left, x_right


def _loss_components(
    params: ElasticityPINN,
    static: ElasticityPINN,
    obs_x_tilde: jax.Array,
    obs_u_tilde: jax.Array,
    x_col: jax.Array,
    x_top: jax.Array,
    x_left: jax.Array,
    x_right: jax.Array,
    nu: float,
    p_tilde: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute unweighted MSE terms (loss_obs, loss_pde, loss_bc)."""
    model = eqx.combine(params, static)

    pred_obs_u = model.predict_u_tilde_batch(obs_x_tilde)
    loss_obs = jnp.mean(jnp.sum(jnp.square(pred_obs_u - obs_u_tilde), axis=-1))

    pde_res = pde_residual_normalized(
        model.predict_u_tilde, model.predict_z, x_col, nu, scale_invariant=True
    )
    loss_pde = jnp.mean(jnp.sum(jnp.square(pde_res), axis=-1))

    top_res, left_res, right_res = bc_residuals_normalized(
        model.predict_u_tilde,
        model.predict_z,
        x_top,
        x_left,
        x_right,
        nu,
        p_tilde,
        scale_invariant_homogeneous=True,
    )
    loss_bc = (
        jnp.mean(jnp.sum(jnp.square(top_res), axis=-1))
        + jnp.mean(jnp.sum(jnp.square(left_res), axis=-1))
        + jnp.mean(jnp.sum(jnp.square(right_res), axis=-1))
    )
    return loss_obs, loss_pde, loss_bc


def train_deterministic_pinn(
    dataset: dict[str, np.ndarray],
    model: ElasticityPINN,
    cfg: DeterministicTrainConfig,
    verbose: bool = True,
) -> DeterministicTrainResult:
    """Train a deterministic dual-branch PINN with Adam followed by optional L-BFGS refinement."""
    scaling = ScalingParams(
        E0=float(dataset["E0"].item()),
        u0=float(dataset["u0"].item()),
        pressure=float(dataset["pressure"].item()),
        nu=float(dataset["nu"].item()),
    )
    p_tilde = scaling.dimensionless_pressure

    obs_x_tilde = normalize_coords(jnp.asarray(dataset["obs_coords"], dtype=jnp.float32))
    obs_u_tilde = normalize_displacement(
        jnp.asarray(dataset["obs_u_noisy"], dtype=jnp.float32),
        scaling.u0,
    )

    grid_x = np.asarray(dataset["grid_x"], dtype=np.float32)
    grid_y = np.asarray(dataset["grid_y"], dtype=np.float32)
    grid_pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    grid_x_tilde = normalize_coords(jnp.asarray(grid_pts, dtype=jnp.float32))
    true_e_grid = np.asarray(dataset["grid_E"], dtype=np.float64)
    true_u_grid = np.stack(
        [
            np.asarray(dataset["grid_ux"], dtype=np.float64),
            np.asarray(dataset["grid_uy"], dtype=np.float64),
        ],
        axis=-1,
    )

    params, static = partition_trainable(model)
    schedule = optax.cosine_decay_schedule(
        init_value=cfg.learning_rate,
        decay_steps=max(cfg.lr_decay_steps, 1),
        alpha=cfg.lr_alpha,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adam(schedule),
    )
    opt_state = optimizer.init(params)

    def total_loss_fn(
        p: ElasticityPINN,
        x_col: jax.Array,
        x_top: jax.Array,
        x_left: jax.Array,
        x_right: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        l_obs, l_pde, l_bc = _loss_components(
            p,
            static,
            obs_x_tilde,
            obs_u_tilde,
            x_col,
            x_top,
            x_left,
            x_right,
            scaling.nu,
            p_tilde,
        )
        total = cfg.w_obs * l_obs + cfg.w_pde * l_pde + cfg.w_bc * l_bc
        return total, (l_obs, l_pde, l_bc)

    @jax.jit
    def adam_step(
        p: ElasticityPINN,
        state: optax.OptState,
        step_key: jax.Array,
    ) -> tuple[ElasticityPINN, optax.OptState, jax.Array, jax.Array, jax.Array, jax.Array]:
        x_col, x_top, x_left, x_right = _sample_collocation_batch(
            step_key,
            cfg.n_col,
            cfg.n_bc_top,
            cfg.n_bc_side,
            margin=cfg.corner_margin,
            side_bottom_margin=cfg.side_bottom_margin,
            interior_bottom_margin=cfg.interior_bottom_margin,
        )
        (total, (l_obs, l_pde, l_bc)), grads = jax.value_and_grad(total_loss_fn, has_aux=True)(
            p, x_col, x_top, x_left, x_right
        )
        updates, next_state = optimizer.update(grads, state, p)
        next_p = optax.apply_updates(p, updates)
        return next_p, next_state, total, l_obs, l_pde, l_bc

    @jax.jit
    def grad_norm_diagnostics(
        p: ElasticityPINN,
        diag_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        x_col, x_top, x_left, x_right = _sample_collocation_batch(
            diag_key,
            cfg.n_col,
            cfg.n_bc_top,
            cfg.n_bc_side,
            margin=cfg.corner_margin,
            side_bottom_margin=cfg.side_bottom_margin,
            interior_bottom_margin=cfg.interior_bottom_margin,
        )
        g_obs = jax.grad(
            lambda pp: cfg.w_obs
            * _loss_components(
                pp,
                static,
                obs_x_tilde,
                obs_u_tilde,
                x_col,
                x_top,
                x_left,
                x_right,
                scaling.nu,
                p_tilde,
            )[0]
        )(p)
        g_pde = jax.grad(
            lambda pp: cfg.w_pde
            * _loss_components(
                pp,
                static,
                obs_x_tilde,
                obs_u_tilde,
                x_col,
                x_top,
                x_left,
                x_right,
                scaling.nu,
                p_tilde,
            )[1]
        )(p)
        g_bc = jax.grad(
            lambda pp: cfg.w_bc
            * _loss_components(
                pp,
                static,
                obs_x_tilde,
                obs_u_tilde,
                x_col,
                x_top,
                x_left,
                x_right,
                scaling.nu,
                p_tilde,
            )[2]
        )(p)
        return tree_l2_norm(g_obs), tree_l2_norm(g_pde), tree_l2_norm(g_bc)

    @jax.jit
    def eval_on_grid(p: ElasticityPINN) -> tuple[jax.Array, jax.Array]:
        cur_model = eqx.combine(p, static)
        e_pred = cur_model.predict_modulus_batch(grid_x_tilde, scaling.E0)
        u_pred = cur_model.predict_u_tilde_batch(grid_x_tilde) * scaling.u0
        return e_pred, u_pred

    def _compute_grid_errors(p: ElasticityPINN) -> tuple[float, float]:
        e_pred_flat, u_pred_flat = eval_on_grid(p)
        e_pred_grid = np.asarray(e_pred_flat, dtype=np.float64).reshape(true_e_grid.shape)
        u_pred_grid = np.asarray(u_pred_flat, dtype=np.float64).reshape(true_u_grid.shape)
        rel_l2_e = float(np.linalg.norm(e_pred_grid - true_e_grid) / np.linalg.norm(true_e_grid))
        rel_l2_u = float(np.linalg.norm(u_pred_grid - true_u_grid) / np.linalg.norm(true_u_grid))
        return rel_l2_e, rel_l2_u

    logger = StepLogger()
    key = make_prng_key(cfg.seed)

    for step in range(1, cfg.steps + 1):
        key, step_key = jax.random.split(key)
        params, opt_state, total, l_obs, l_pde, l_bc = adam_step(params, opt_state, step_key)

        if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
            key, diag_key = jax.random.split(key)
            gn_obs, gn_pde, gn_bc = grad_norm_diagnostics(params, diag_key)
            rel_l2_e, rel_l2_u = _compute_grid_errors(params)
            logger.record(
                step,
                {
                    "loss": float(total),
                    "obs": float(l_obs),
                    "pde": float(l_pde),
                    "bc": float(l_bc),
                    "g_obs": float(gn_obs),
                    "g_pde": float(gn_pde),
                    "g_bc": float(gn_bc),
                    "relL2_E": rel_l2_e,
                    "relL2_u": rel_l2_u,
                },
                verbose=verbose,
            )

    if cfg.lbfgs_steps > 0:
        if verbose:
            print(
                f"[L-BFGS] Refining for {cfg.lbfgs_steps} steps "
                f"(grid={cfg.lbfgs_grid_n}x{cfg.lbfgs_grid_n}, mem={cfg.lbfgs_memory_size})",
                flush=True,
            )
        fx_col, fx_top, fx_left, fx_right = _build_fixed_collocation_grid(
            cfg.lbfgs_grid_n,
            cfg.lbfgs_bc_n,
            margin=cfg.corner_margin,
            side_bottom_margin=cfg.side_bottom_margin,
            interior_bottom_margin=cfg.interior_bottom_margin,
        )

        def fixed_loss_only(p: ElasticityPINN) -> jax.Array:
            total, _ = total_loss_fn(p, fx_col, fx_top, fx_left, fx_right)
            return total

        lbfgs = optax.lbfgs(memory_size=cfg.lbfgs_memory_size)
        lbfgs_state = lbfgs.init(params)
        lbfgs_vg = optax.value_and_grad_from_state(fixed_loss_only)

        @jax.jit
        def lbfgs_step(
            p: ElasticityPINN,
            state: optax.OptState,
        ) -> tuple[ElasticityPINN, optax.OptState, jax.Array]:
            val, grads = lbfgs_vg(p, state=state)
            updates, next_state = lbfgs.update(
                grads, state, p, value=val, grad=grads, value_fn=fixed_loss_only
            )
            next_p = optax.apply_updates(p, updates)
            return next_p, next_state, val

        @jax.jit
        def eval_fixed_terms(p: ElasticityPINN) -> tuple[jax.Array, jax.Array, jax.Array]:
            return _loss_components(
                p,
                static,
                obs_x_tilde,
                obs_u_tilde,
                fx_col,
                fx_top,
                fx_left,
                fx_right,
                scaling.nu,
                p_tilde,
            )

        for l_step in range(1, cfg.lbfgs_steps + 1):
            params, lbfgs_state, total = lbfgs_step(params, lbfgs_state)
            if l_step == 1 or l_step % cfg.lbfgs_log_every == 0 or l_step == cfg.lbfgs_steps:
                l_obs, l_pde, l_bc = eval_fixed_terms(params)
                rel_l2_e, rel_l2_u = _compute_grid_errors(params)
                logger.record(
                    cfg.steps + l_step,
                    {
                        "loss": float(total),
                        "obs": float(l_obs),
                        "pde": float(l_pde),
                        "bc": float(l_bc),
                        "relL2_E": rel_l2_e,
                        "relL2_u": rel_l2_u,
                    },
                    verbose=verbose,
                )

    final_model = eqx.combine(params, static)
    e_pred_flat, u_pred_flat = eval_on_grid(params)
    pred_grid_e = np.asarray(e_pred_flat, dtype=np.float64).reshape(true_e_grid.shape)
    pred_grid_u = np.asarray(u_pred_flat, dtype=np.float64).reshape(true_u_grid.shape)
    final_rel_l2_e = float(np.linalg.norm(pred_grid_e - true_e_grid) / np.linalg.norm(true_e_grid))
    final_rel_l2_u = float(np.linalg.norm(pred_grid_u - true_u_grid) / np.linalg.norm(true_u_grid))

    return DeterministicTrainResult(
        model=final_model,
        scaling=scaling,
        history=logger.history,
        pred_grid_E=pred_grid_e,
        pred_grid_u=pred_grid_u,
        rel_l2_E=final_rel_l2_e,
        rel_l2_u=final_rel_l2_u,
    )


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Safe Pearson correlation coefficient between two flattened arrays."""
    a_f = a.ravel()
    b_f = b.ravel()
    if np.std(a_f) < 1e-12 or np.std(b_f) < 1e-12:
        return 0.0
    return float(np.corrcoef(a_f, b_f)[0, 1])


def train_fparvi_pinn(
    dataset: dict[str, np.ndarray],
    ensemble: ElasticityPINN,
    cfg: FParVITrainConfig,
    verbose: bool = True,
) -> FParVITrainResult:
    """Train M-particle fParVI-PINN via function-space SVGD + decoupled physics gradients."""
    scaling = ScalingParams(
        E0=float(dataset["E0"].item()),
        u0=float(dataset["u0"].item()),
        pressure=float(dataset["pressure"].item()),
        nu=float(dataset["nu"].item()),
    )
    p_tilde = scaling.dimensionless_pressure

    if cfg.sigma_obs is not None:
        sigma_obs_used = float(cfg.sigma_obs)
    else:
        raw_noise_std = float(dataset["noise_std"].item())
        sigma_obs_used = max(raw_noise_std / scaling.u0, cfg.sigma_obs_min)

    obs_x_tilde = normalize_coords(jnp.asarray(dataset["obs_coords"], dtype=jnp.float32))
    obs_u_tilde = normalize_displacement(
        jnp.asarray(dataset["obs_u_noisy"], dtype=jnp.float32),
        scaling.u0,
    )
    n_obs = obs_x_tilde.shape[0]
    n_gp_col = min(cfg.n_gp_col, cfg.n_col)
    n_eval = n_obs + n_gp_col

    grid_x = np.asarray(dataset["grid_x"], dtype=np.float32)
    grid_y = np.asarray(dataset["grid_y"], dtype=np.float32)
    grid_pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    grid_x_tilde = normalize_coords(jnp.asarray(grid_pts, dtype=jnp.float32))
    true_e_grid = np.asarray(dataset["grid_E"], dtype=np.float64)
    true_u_grid = np.stack(
        [
            np.asarray(dataset["grid_ux"], dtype=np.float64),
            np.asarray(dataset["grid_uy"], dtype=np.float64),
        ],
        axis=-1,
    )

    params, static = partition_trainable(ensemble)
    schedule = optax.cosine_decay_schedule(
        init_value=cfg.learning_rate,
        decay_steps=max(cfg.lr_decay_steps, 1),
        alpha=cfg.lr_alpha,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adam(schedule),
    )
    # Vmap optimizer state across particles so gradient clipping and moments stay independent
    opt_state = jax.vmap(optimizer.init)(params)

    def _sample_rar_interior(
        p: ElasticityPINN,
        key: jax.Array,
    ) -> jax.Array:
        """Importance-sample half of collocation points toward high PDE/|grad z| regions."""
        lo = -1.0 + cfg.corner_margin
        hi = 1.0 - cfg.corner_margin
        y_lo_int = -1.0 + max(cfg.corner_margin, cfg.interior_bottom_margin)
        min_xy = jnp.array([lo, y_lo_int], dtype=jnp.float32)
        max_xy = jnp.array([hi, hi], dtype=jnp.float32)
        n_uni = cfg.n_col // 2
        n_rar = cfg.n_col - n_uni
        k_uni, k_pool, k_pick = jax.random.split(key, 3)
        x_uni = jax.random.uniform(k_uni, shape=(n_uni, 2), minval=min_xy, maxval=max_xy)
        pool_n = max(cfg.rar_pool_size, n_rar * 2)
        x_pool = jax.random.uniform(k_pool, shape=(pool_n, 2), minval=min_xy, maxval=max_xy)

        n_probe = min(cfg.n_particles, 4)
        p_probe = jax.tree_util.tree_map(lambda x: x[:n_probe], p)
        s_probe = jax.tree_util.tree_map(lambda x: x[:n_probe] if eqx.is_array(x) else x, static)
        s_axes = static_vmap_axes(s_probe)

        def _score_one(pi: ElasticityPINN, si: ElasticityPINN) -> jax.Array:
            mi = eqx.combine(pi, si)
            gz = jax.vmap(jax.grad(mi.predict_z))(x_pool)
            pr = pde_residual_normalized(
                mi.predict_u_tilde, mi.predict_z, x_pool, scaling.nu, scale_invariant=True
            )
            return jnp.sum(jnp.square(pr), axis=-1) + 0.5 * jnp.sum(jnp.square(gz), axis=-1)

        scores = jnp.mean(jax.vmap(_score_one, in_axes=(0, s_axes))(p_probe, s_probe), axis=0)
        probs = scores + 0.05 * jnp.mean(scores)
        probs = probs / jnp.sum(probs)
        idx = jax.random.choice(k_pick, pool_n, shape=(n_rar,), replace=False, p=probs)
        return jnp.concatenate([x_uni, x_pool[idx]], axis=0)

    @jax.jit
    def fparvi_step(
        p: ElasticityPINN,
        state: optax.OptState,
        step_key: jax.Array,
        repulsion_scale: jax.Array,
        phys_scale: jax.Array,
    ) -> tuple[ElasticityPINN, optax.OptState, dict[str, jax.Array]]:
        k_batch, k_rar = jax.random.split(step_key)
        x_col, x_top, x_left, x_right = _sample_collocation_batch(
            k_batch,
            cfg.n_col,
            cfg.n_bc_top,
            cfg.n_bc_side,
            margin=cfg.corner_margin,
            side_bottom_margin=cfg.side_bottom_margin,
            interior_bottom_margin=cfg.interior_bottom_margin,
        )
        if cfg.use_rar:
            x_col = jax.lax.stop_gradient(_sample_rar_interior(p, k_rar))
        x_eval_tilde = jnp.concatenate([obs_x_tilde, x_col[:n_gp_col]], axis=0)
        x_eval_phys = denormalize_coords(x_eval_tilde)

        # Single forward pass + block-diagonal VJP closure for all M particles
        def _fwd_eval(pp: ElasticityPINN) -> jax.Array:
            return ensemble_function_outputs(pp, static, x_eval_tilde)

        f_all, vjp_fn = jax.vjp(_fwd_eval, p)

        # 1. Function-space observation log-likelihood gradient
        grad_f_obs, obs_mse = obs_log_likelihood_grad_f(
            f_all, obs_u_tilde, n_eval=n_eval, sigma_obs=sigma_obs_used
        )

        # 2. Function-space Matern-3/2 GP prior gradient on z(X_eval)
        u_eval, z_eval = unpack_function_vector(f_all, n_eval)
        grad_z_prior = cfg.gp_prior_weight * gp_prior_grad_z(
            z_eval,
            x_eval_phys,
            alpha=cfg.gp_alpha,
            lengthscale=cfg.gp_lengthscale,
            jitter=cfg.gp_jitter,
        )
        grad_f_prior = jax.vmap(pack_function_vector)(jnp.zeros_like(u_eval), grad_z_prior)

        score_fn = grad_f_obs + grad_f_prior
        phi_fn, h_t = compute_svgd_function_direction(
            f_all,
            score_fn,
            repulsion_scale=repulsion_scale,
            eps_h=cfg.eps_h,
        )

        # Project function-space SVGD direction back to particle parameters via VJP
        (grads_fn,) = vjp_fn(jax.lax.stop_gradient(phi_fn))

        # 3. Decoupled parameter-space physical residual log-likelihood gradient
        grads_phys, pde_mse, bc_mse = ensemble_phys_log_likelihood_grad(
            p,
            static,
            x_col,
            x_top,
            x_left,
            x_right,
            scaling.nu,
            p_tilde,
            cfg.sigma_pde,
            cfg.sigma_bc,
        )

        # Combine ascent directions g_i = g_fn_i + phys_scale * g_phys_i, pass -g_i to Optax
        neg_grads = jax.tree_util.tree_map(
            lambda gf, gp: -(gf + phys_scale * gp),
            grads_fn,
            grads_phys,
        )
        updates, next_state = jax.vmap(optimizer.update)(neg_grads, state, p)
        next_p = jax.vmap(optax.apply_updates)(p, updates)

        gn_fn = jnp.mean(jax.vmap(tree_l2_norm)(grads_fn))
        gn_phys = jnp.mean(jax.vmap(tree_l2_norm)(grads_phys)) * phys_scale

        metrics = {
            "obs": obs_mse,
            "pde": pde_mse,
            "bc": bc_mse,
            "h_t": h_t,
            "g_fn": gn_fn,
            "g_phys": gn_phys,
            "g_ratio": gn_fn / (gn_phys + 1e-12),
        }
        return next_p, next_state, metrics

    @jax.jit
    def eval_ensemble_grid(p: ElasticityPINN) -> tuple[jax.Array, jax.Array]:
        return ensemble_predict_fields(p, static, grid_x_tilde, scaling.E0, scaling.u0)

    def _summarize_posterior(
        p: ElasticityPINN,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        e_part_flat, u_part_flat = eval_ensemble_grid(p)
        e_part = np.asarray(e_part_flat, dtype=np.float64).reshape(
            (-1, *true_e_grid.shape)
        )
        u_part = np.asarray(u_part_flat, dtype=np.float64).reshape(
            (-1, *true_u_grid.shape)
        )
        ddof = 1 if e_part.shape[0] > 1 else 0
        mean_e = np.mean(e_part, axis=0)
        std_e = np.std(e_part, axis=0, ddof=ddof)
        mean_u = np.mean(u_part, axis=0)
        std_u = np.std(u_part, axis=0, ddof=ddof)

        rel_l2_e = float(np.linalg.norm(mean_e - true_e_grid) / np.linalg.norm(true_e_grid))
        rel_l2_u = float(np.linalg.norm(mean_u - true_u_grid) / np.linalg.norm(true_u_grid))
        corr = _pearson_corr(np.abs(mean_e - true_e_grid), std_e)
        return e_part, mean_e, std_e, mean_u, std_u, rel_l2_e, rel_l2_u, corr

    logger = StepLogger()
    key = make_prng_key(cfg.seed)

    for step in range(1, cfg.steps + 1):
        key, step_key = jax.random.split(key)
        rep_scale = jnp.asarray(
            svgd_annealing_scale(
                step,
                cfg.repulsion_warmup_steps,
                cfg.repulsion_init,
                cfg.repulsion_final,
            ),
            dtype=jnp.float32,
        )
        if cfg.phys_warmup_steps > 0:
            p_frac = min(1.0, step / float(cfg.phys_warmup_steps))
            p_cur = cfg.phys_grad_scale * (
                cfg.phys_scale_init_frac + (1.0 - cfg.phys_scale_init_frac) * p_frac
            )
        else:
            p_cur = cfg.phys_grad_scale
        phys_scale = jnp.asarray(p_cur, dtype=jnp.float32)
        params, opt_state, m_step = fparvi_step(
            params, opt_state, step_key, rep_scale, phys_scale
        )

        if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
            _, _, std_e, _, _, rel_l2_e, rel_l2_u, corr = _summarize_posterior(params)
            logger.record(
                step,
                {
                    "obs": float(m_step["obs"]),
                    "pde": float(m_step["pde"]),
                    "bc": float(m_step["bc"]),
                    "h_t": float(m_step["h_t"]),
                    "g_fn": float(m_step["g_fn"]),
                    "g_phys": float(m_step["g_phys"]),
                    "g_ratio": float(m_step["g_ratio"]),
                    "relL2_E": rel_l2_e,
                    "relL2_u": rel_l2_u,
                    "std_E": float(np.mean(std_e)),
                    "corr": corr,
                },
                verbose=verbose,
            )

    final_ensemble = eqx.combine(params, static)
    e_part, mean_e, std_e, mean_u, std_u, rel_l2_e, rel_l2_u, corr = _summarize_posterior(params)

    return FParVITrainResult(
        ensemble=final_ensemble,
        scaling=scaling,
        sigma_obs_used=sigma_obs_used,
        history=logger.history,
        particles_grid_E=e_part,
        mean_grid_E=mean_e,
        std_grid_E=std_e,
        mean_grid_u=mean_u,
        std_grid_u=std_u,
        rel_l2_E=rel_l2_e,
        rel_l2_u=rel_l2_u,
        err_std_corr=corr,
    )