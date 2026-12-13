"""Weight-space Bayesian PINN baseline (Weight-Space SVGD) for Stage 4 comparison.

实现传统权重空间贝叶斯 PINN（Weight-Space B-PINN）：
与函数空间 fParVI-PINN 共享相同的双分支网络、无量纲化算子与物理信息似然，
但先验（各向同性高斯权重先验 p(theta) = N(0, sigma_w^2 I)）与 SVGD 核排斥力
均直接定义在展平后的神经网络参数空间 theta_i in R^P 上，用于 Stage 4 定量对比。
"""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from elasto_parvi.inference.likelihood import ensemble_phys_log_likelihood_grad
from elasto_parvi.inference.svgd import compute_svgd_function_direction, svgd_annealing_scale
from elasto_parvi.models import (
    ElasticityPINN,
    ensemble_predict_fields,
    partition_trainable,
    static_vmap_axes,
)
from elasto_parvi.physics import ScalingParams, normalize_coords, normalize_displacement
from elasto_parvi.utils import StepLogger, make_prng_key, tree_l2_norm


@dataclass(frozen=True)
class WeightBPINNConfig:
    """Hyperparameters for weight-space Bayesian PINN (Weight-Space SVGD)."""

    n_particles: int = 16
    steps: int = 8000
    learning_rate: float = 2.0e-3
    lr_decay_steps: int = 8000
    lr_alpha: float = 0.05
    n_col: int = 768
    n_bc_top: int = 64
    n_bc_side: int = 64
    sigma_obs: float | None = None
    sigma_obs_min: float = 0.022
    sigma_pde: float = 0.25
    sigma_bc: float = 0.045
    weight_prior_std: float = 1.0
    weight_prior_scale: float = 1.0
    phys_grad_scale: float = 0.0625
    phys_warmup_steps: int = 2500
    phys_scale_init_frac: float = 0.15
    repulsion_init: float = 0.05
    repulsion_final: float = 0.65
    repulsion_warmup_steps: int = 2000
    eps_h: float = 1.0e-6
    grad_clip_norm: float = 200.0
    corner_margin: float = 0.02
    side_bottom_margin: float = 0.12
    interior_bottom_margin: float = 0.06
    log_every: int = 1000
    seed: int = 42


@dataclass
class WeightBPINNResult:
    """Artifacts returned by weight-space B-PINN training."""

    ensemble: ElasticityPINN
    scaling: ScalingParams
    sigma_obs_used: float
    history: list[dict[str, float]]
    particles_grid_E: np.ndarray
    mean_grid_E: np.ndarray
    std_grid_E: np.ndarray
    mean_grid_u: np.ndarray
    std_grid_u: np.ndarray
    rel_l2_E: float
    rel_l2_u: float
    err_std_corr: float


def _sample_batch(
    key: jax.Array,
    n_col: int,
    n_bc_top: int,
    n_bc_side: int,
    margin: float,
    side_bottom_margin: float = 0.12,
    interior_bottom_margin: float = 0.06,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    k_col, k_top, k_left, k_right = jax.random.split(key, 4)
    lo, hi = -1.0 + margin, 1.0 - margin
    col_y_lo = max(lo, -1.0 + interior_bottom_margin)
    side_y_lo = max(lo, -1.0 + side_bottom_margin)
    x_col = jax.random.uniform(
        k_col,
        shape=(n_col, 2),
        minval=jnp.array([lo, col_y_lo], dtype=jnp.float32),
        maxval=jnp.array([hi, hi], dtype=jnp.float32),
    )
    tx = jax.random.uniform(k_top, shape=(n_bc_top, 1), minval=lo, maxval=hi)
    x_top = jnp.concatenate([tx, jnp.ones_like(tx)], axis=1)
    ly = jax.random.uniform(k_left, shape=(n_bc_side, 1), minval=side_y_lo, maxval=hi)
    x_left = jnp.concatenate([-jnp.ones_like(ly), ly], axis=1)
    ry = jax.random.uniform(k_right, shape=(n_bc_side, 1), minval=side_y_lo, maxval=hi)
    x_right = jnp.concatenate([jnp.ones_like(ry), ry], axis=1)
    return x_col, x_top, x_left, x_right


def train_weight_bpinn(
    dataset: dict[str, np.ndarray],
    ensemble: ElasticityPINN,
    cfg: WeightBPINNConfig,
    verbose: bool = True,
) -> WeightBPINNResult:
    """Train M-particle weight-space B-PINN via parameter-space SVGD."""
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
    # Build unravel closure from particle 0's parameter PyTree structure
    p0 = jax.tree_util.tree_map(lambda x: x[0], params)
    _, unravel_fn = ravel_pytree(p0)

    schedule = optax.cosine_decay_schedule(
        init_value=cfg.learning_rate,
        decay_steps=max(cfg.lr_decay_steps, 1),
        alpha=cfg.lr_alpha,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adam(schedule),
    )
    opt_state = jax.vmap(optimizer.init)(params)
    s_axes = static_vmap_axes(static)
    inv_prior_var = cfg.weight_prior_scale / (cfg.weight_prior_std * cfg.weight_prior_std)
    inv_obs_var = 1.0 / (sigma_obs_used * sigma_obs_used)

    @jax.jit
    def step_fn(
        p: ElasticityPINN,
        state: optax.OptState,
        step_key: jax.Array,
        repulsion_scale: jax.Array,
        phys_scale: jax.Array,
    ) -> tuple[ElasticityPINN, optax.OptState, dict[str, jax.Array]]:
        x_col, x_top, x_left, x_right = _sample_batch(
            step_key,
            cfg.n_col,
            cfg.n_bc_top,
            cfg.n_bc_side,
            cfg.corner_margin,
            cfg.side_bottom_margin,
            cfg.interior_bottom_margin,
        )

        # 1. Observation log-likelihood gradient in parameter space
        def _obs_logp_one(pi: ElasticityPINN, si: ElasticityPINN) -> tuple[jax.Array, jax.Array]:
            mi = eqx.combine(pi, si)
            pred_u = mi.predict_u_tilde_batch(obs_x_tilde)
            sq_err = jnp.sum(jnp.square(pred_u - obs_u_tilde), axis=-1)
            return -0.5 * inv_obs_var * jnp.sum(sq_err), jnp.mean(sq_err)

        def _obs_grad_one(
            pi: ElasticityPINN, si: ElasticityPINN
        ) -> tuple[ElasticityPINN, jax.Array]:
            (_, obs_mse_i), g_i = jax.value_and_grad(_obs_logp_one, has_aux=True)(pi, si)
            return g_i, obs_mse_i

        grads_obs, obs_mses = jax.vmap(_obs_grad_one, in_axes=(0, s_axes))(p, static)

        # 2. Physics residual log-likelihood gradient in parameter space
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

        # 3. Flatten particle parameters & scores into R^{M x P} for weight-space SVGD
        theta_flat = jax.vmap(lambda pi: ravel_pytree(pi)[0])(p)
        score_tree = jax.tree_util.tree_map(
            lambda go, gp, pi: go + phys_scale * gp - inv_prior_var * pi,
            grads_obs,
            grads_phys,
            p,
        )
        score_flat = jax.vmap(lambda gi: ravel_pytree(gi)[0])(score_tree)

        phi_theta, h_t = compute_svgd_function_direction(
            theta_flat,
            score_flat,
            repulsion_scale=repulsion_scale,
            eps_h=cfg.eps_h,
        )
        grads_svgd = jax.vmap(unravel_fn)(phi_theta)
        neg_grads = jax.tree_util.tree_map(lambda g: -g, grads_svgd)

        updates, next_state = jax.vmap(optimizer.update)(neg_grads, state, p)
        next_p = jax.vmap(optax.apply_updates)(p, updates)

        gn_tot = jnp.mean(jax.vmap(tree_l2_norm)(grads_svgd))
        metrics = {
            "obs": jnp.mean(obs_mses),
            "pde": pde_mse,
            "bc": bc_mse,
            "h_t": h_t,
            "g_norm": gn_tot,
        }
        return next_p, next_state, metrics

    @jax.jit
    def eval_ensemble_grid(p: ElasticityPINN) -> tuple[jax.Array, jax.Array]:
        return ensemble_predict_fields(p, static, grid_x_tilde, scaling.E0, scaling.u0)

    def _summarize(
        p: ElasticityPINN,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        ep_f, up_f = eval_ensemble_grid(p)
        ep = np.asarray(ep_f, dtype=np.float64).reshape((-1, *true_e_grid.shape))
        up = np.asarray(up_f, dtype=np.float64).reshape((-1, *true_u_grid.shape))
        ddof = 1 if ep.shape[0] > 1 else 0
        me, se = np.mean(ep, axis=0), np.std(ep, axis=0, ddof=ddof)
        mu, su = np.mean(up, axis=0), np.std(up, axis=0, ddof=ddof)
        rel_e = float(np.linalg.norm(me - true_e_grid) / np.linalg.norm(true_e_grid))
        rel_u = float(np.linalg.norm(mu - true_u_grid) / np.linalg.norm(true_u_grid))
        abs_err = np.abs(me - true_e_grid).ravel()
        sf = se.ravel()
        corr = (
            float(np.corrcoef(abs_err, sf)[0, 1])
            if np.std(abs_err) > 1e-12 and np.std(sf) > 1e-12
            else 0.0
        )
        return ep, me, se, mu, su, rel_e, rel_u, corr

    logger = StepLogger()
    key = make_prng_key(cfg.seed)

    for step in range(1, cfg.steps + 1):
        key, step_key = jax.random.split(key)
        rep_scale = jnp.asarray(
            svgd_annealing_scale(
                step, cfg.repulsion_warmup_steps, cfg.repulsion_init, cfg.repulsion_final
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

        params, opt_state, m_step = step_fn(params, opt_state, step_key, rep_scale, phys_scale)

        if step == 1 or step % cfg.log_every == 0 or step == cfg.steps:
            _, _, se, _, _, rel_e, rel_u, corr = _summarize(params)
            logger.record(
                step,
                {
                    "obs": float(m_step["obs"]),
                    "pde": float(m_step["pde"]),
                    "bc": float(m_step["bc"]),
                    "h_t": float(m_step["h_t"]),
                    "g_norm": float(m_step["g_norm"]),
                    "relL2_E": rel_e,
                    "relL2_u": rel_u,
                    "std_E": float(np.mean(se)),
                    "corr": corr,
                },
                verbose=verbose,
            )

    final_ensemble = eqx.combine(params, static)
    ep, me, se, mu, su, rel_e, rel_u, corr = _summarize(params)
    return WeightBPINNResult(
        ensemble=final_ensemble,
        scaling=scaling,
        sigma_obs_used=sigma_obs_used,
        history=logger.history,
        particles_grid_E=ep,
        mean_grid_E=me,
        std_grid_E=se,
        mean_grid_u=mu,
        std_grid_u=su,
        rel_l2_E=rel_e,
        rel_l2_u=rel_u,
        err_std_corr=corr,
    )
