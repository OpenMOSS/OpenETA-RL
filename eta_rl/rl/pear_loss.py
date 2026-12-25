"""PEAR/TIS configuration, advantages, log-probabilities and losses."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping

import torch
import torch.distributed as dist
import torch.nn.functional as F

DEFAULT_TOPK = 32  # canonical PEAR sparse top-K width

try:
    from verl.trainer.ppo.signed_rebalance import solve_signed_factors as _upstream_solve_signed_factors  # type: ignore[import-not-found]
except ImportError:
    _upstream_solve_signed_factors = None


def validate_signed_mask_kappa(kappa: float) -> float:
    """Validate ``signed_mask_kappa``: ``0.0`` (shadow kill-switch) or ``>= 1.0`` (active)."""
    val = float(kappa)
    if not math.isfinite(val) or val < 0.0 or (0.0 < val < 1.0):
        raise ValueError(
            f"signed_mask_kappa (ETA_SIGNED_MASK_KAPPA) must be 0.0 or >= 1.0, got {kappa!r}"
        )
    return val


def _fallback_solve_signed_factors(
    removed: float,
    pos_base: float,
    added: float,
    neg_base: float,
    *,
    min_scale: float,
    max_scale: float,
) -> tuple[float, bool, float, bool]:
    assert 0 < min_scale <= 1.0, f"min_scale must be in (0, 1], got {min_scale}"
    assert max_scale >= 1.0, f"max_scale must be >= 1, got {max_scale}"
    alpha, alpha_clamped = 1.0, False
    if removed != 0.0:
        if pos_base > 0.0:
            alpha = 1.0 + removed / pos_base
            if alpha > max_scale:
                alpha, alpha_clamped = max_scale, True
            elif alpha < 0.0:
                alpha, alpha_clamped = 1.0, True
        else:
            alpha_clamped = True
    beta, beta_clamped = 1.0, False
    if added > 0.0:
        if neg_base > 0.0:
            beta = 1.0 - added / neg_base
            if beta < min_scale:
                beta, beta_clamped = min_scale, True
        else:
            beta_clamped = True
    return alpha, alpha_clamped, beta, beta_clamped


solve_signed_factors = _upstream_solve_signed_factors or _fallback_solve_signed_factors


@dataclass(frozen=True)
class VerlTrainStepConfig:
    """Typed hyperparameters for FSDP2 + Ulysses SP + PEAR microbatched GRPO/PPO updates."""

    track: str = "control_v1"
    ulysses_sp: int = 8
    ppo_mini_batch_size: int = 64
    micro_batch_size: int = 1
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.28
    tis_clip_high: float = 2.0
    loss_mode: str = "pear_reinforce_tis"
    score_centering: bool = True
    kl_coef: float = 0.0
    max_grad_norm: float = 1.0
    topk_k: int = DEFAULT_TOPK
    offload_bucket_params: int = 64
    offload_bucket_bytes: int = 256 * 1024 * 1024
    pad_token_id: int = 0
    adv_eps: float = 1e-6
    logit_chunk_size: int = 512
    use_fused_kernels: bool = False
    fused_kernels_backend: str = "torch"
    entropy_from_logits_chunk_size: int = 2048
    use_dynamic_bsz: bool = True
    max_token_len_per_gpu: int | None = None
    require_verl_engine: bool = False
    loss_agg_mode: str = "episode_token_mean"
    max_episode_loss_tokens: int = 0
    norm_adv_by_std_in_grpo: bool = False
    chunked_lm_head: bool = False
    signed_mask_kappa: float = 1.5
    signed_min_scale: float = 0.5
    signed_max_scale: float = 2.0

    def __post_init__(self) -> None:
        validate_signed_mask_kappa(self.signed_mask_kappa)
        if not math.isfinite(float(self.signed_min_scale)) or not (0.0 < float(self.signed_min_scale) <= 1.0):
            raise ValueError(f"signed_min_scale must be in (0, 1], got {self.signed_min_scale!r}")
        if not math.isfinite(float(self.signed_max_scale)) or float(self.signed_max_scale) < 1.0:
            raise ValueError(f"signed_max_scale must be >= 1.0, got {self.signed_max_scale!r}")


def apply_signed_rebalance(
    advantages_1d: torch.Tensor,
    response_mask: torch.Tensor,
    repetition_mask: torch.Tensor | None,
    *,
    kappa: float = 1.0,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
    row_weights: torch.Tensor | None = None,
    local_empty_shard: bool = False,
    dp_group: Any = None,
    reduce_device: torch.device | None = None,
    all_reduce_fn: Callable[[torch.Tensor], None] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sign-aware mass-conserving segment masking (MiMo-V2.6 §4.3.3 Eq.(5)) with DP-group reduction.

    Expands 1D sequence advantages ``[B]`` to 2D ``[B, T]`` aligned with ``response_mask``,
    reduces the 6 mass/count scalars across ``dp_group``, solves ``(alpha, beta)`` via
    upstream ``solve_signed_factors``, and applies per-token scaling without mutating ``response_mask``.
    """
    eff_kappa = validate_signed_mask_kappa(kappa)
    if not math.isfinite(float(min_scale)) or not (0.0 < float(min_scale) <= 1.0):
        raise ValueError(f"min_scale must be in (0, 1], got {min_scale!r}")
    if not math.isfinite(float(max_scale)) or float(max_scale) < 1.0:
        raise ValueError(f"max_scale must be >= 1.0, got {max_scale!r}")

    valid = response_mask > 0.0

    if local_empty_shard:
        removed = pos_base = added = neg_base = pos_hit_tokens = neg_hit_tokens = 0.0
    else:
        is_hit = (
            (repetition_mask > 0.0) & valid
            if repetition_mask is not None
            else torch.zeros_like(valid)
        )
        sign_rows = torch.sign(advantages_1d.to(dtype=torch.float64))
        pos_rows = (sign_rows > 0).unsqueeze(-1) & valid
        neg_rows = (sign_rows < 0).unsqueeze(-1) & valid
        pos_hit = pos_rows & is_hit
        pos_clean = pos_rows & (~is_hit)
        neg_hit = neg_rows & is_hit
        neg_clean = neg_rows & (~is_hit)
        pos_hit_tokens = float(pos_hit.sum().item())
        neg_hit_tokens = float(neg_hit.sum().item())
        if eff_kappa == 0.0:
            removed = pos_base = added = neg_base = 0.0
        else:
            adv_f64 = advantages_1d.to(dtype=torch.float64).unsqueeze(-1).expand_as(response_mask)
            w_f64 = (
                row_weights.to(dtype=torch.float64).unsqueeze(-1).expand_as(response_mask)
                if row_weights is not None
                else torch.ones_like(adv_f64)
            )
            mass = w_f64 * adv_f64
            removed = float(mass[pos_hit].sum().item())
            pos_base = float(mass[pos_clean].sum().item())
            added = float(-((eff_kappa - 1.0) * mass[neg_hit]).sum().item())
            neg_base = float(-mass[neg_clean].sum().item())

    vec_dev = reduce_device if reduce_device is not None else response_mask.device
    vec = torch.tensor(
        [removed, pos_base, added, neg_base, pos_hit_tokens, neg_hit_tokens],
        dtype=torch.float64,
        device=vec_dev,
    )
    if all_reduce_fn is not None:
        all_reduce_fn(vec)
    elif dp_group is not None and dist.is_available() and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM, group=dp_group)
    g_removed, g_pos_base, g_added, g_neg_base, g_pos_hit_tokens, g_neg_hit_tokens = vec.tolist()

    if eff_kappa == 0.0:
        adv_zero = advantages_1d.to(dtype=torch.float32).unsqueeze(-1) * valid.to(dtype=torch.float32)
        return adv_zero, {
            "penalty/signed/pos_hit_tokens": float(g_pos_hit_tokens),
            "penalty/signed/pos_mass_removed": 0.0,
            "penalty/signed/pos_scale": 1.0,
            "penalty/signed/pos_scale_clamped": 0.0,
            "penalty/signed/neg_hit_tokens": float(g_neg_hit_tokens),
            "penalty/signed/neg_scale": 1.0,
        }

    alpha, alpha_clamped, beta, _beta_clamped = solve_signed_factors(
        g_removed,
        g_pos_base,
        g_added,
        g_neg_base,
        min_scale=float(min_scale),
        max_scale=float(max_scale),
    )

    if local_empty_shard:
        adv_2d = advantages_1d.to(dtype=torch.float32).unsqueeze(-1) * valid.to(dtype=torch.float32)
    else:
        adv_out = torch.where(valid, adv_f64, 0.0)
        adv_out[pos_hit] = 0.0
        adv_out[pos_clean] *= alpha
        adv_out[neg_hit] *= eff_kappa
        adv_out[neg_clean] *= beta
        adv_2d = adv_out.to(dtype=torch.float32)

    return adv_2d, {
        "penalty/signed/pos_hit_tokens": float(g_pos_hit_tokens),
        "penalty/signed/pos_mass_removed": float(g_removed),
        "penalty/signed/pos_scale": float(alpha),
        "penalty/signed/pos_scale_clamped": float(int(alpha_clamped)),
        "penalty/signed/neg_hit_tokens": float(g_neg_hit_tokens),
        "penalty/signed/neg_scale": float(beta),
    }


def compute_pear_grpo_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    episode_ids: torch.Tensor | None = None,
    score_centering: bool = True,
    norm_adv_by_std_in_grpo: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact episode-level per-group GRPO/PEAR advantages, strictly excluding invalid samples.

    When multiple compaction chains share ``(group_id, episode_id)``, reduces
    ``(reward, valid)`` to one entry per unique ``(group_id, episode_id)`` BEFORE
    computing group mean/std (and optional score-centering), then broadcasts
    ``A_{g, e}`` to all valid sibling chains of that episode. Any episode with at
    least one invalid chain is excluded all-or-nothing.
    """
    if rewards.ndim != 1 or group_ids.ndim != 1 or valid_mask.ndim != 1:
        raise ValueError("rewards, group_ids, and valid_mask must be 1D tensors")
    if not (rewards.shape == group_ids.shape == valid_mask.shape):
        raise ValueError("rewards, group_ids, and valid_mask must have identical shapes")
    if episode_ids is not None:
        if episode_ids.ndim != 1 or episode_ids.shape != rewards.shape:
            raise ValueError("episode_ids must be a 1D tensor matching rewards shape")
        eff_ep_ids = episode_ids.to(dtype=torch.long, device=rewards.device)
    else:
        eff_ep_ids = torch.arange(rewards.numel(), dtype=torch.long, device=rewards.device)

    rewards_f = rewards.to(dtype=torch.float32)
    valid_b = valid_mask.to(dtype=torch.bool)
    advantages = torch.zeros_like(rewards_f)

    unique_groups = torch.unique(group_ids, sorted=True)
    for g in unique_groups:
        in_group = group_ids == g
        in_group_invalid = in_group & (~valid_b)
        if bool(in_group_invalid.any().item()):
            bad_eps = torch.unique(eff_ep_ids[in_group_invalid])
            ep_ok = ~torch.isin(eff_ep_ids, bad_eps)
        else:
            ep_ok = torch.ones_like(valid_b)
        in_group_valid = in_group & valid_b & ep_ok
        valid_idx = torch.nonzero(in_group_valid, as_tuple=False).squeeze(-1)
        if int(valid_idx.numel()) == 0:
            continue

        ep_vals = eff_ep_ids.index_select(0, valid_idx)
        unique_eps, inverse_idx = torch.unique(ep_vals, sorted=True, return_inverse=True)
        n_eps = int(unique_eps.numel())

        ep_rewards = torch.zeros((n_eps,), dtype=torch.float32, device=rewards_f.device)
        for e_i in range(n_eps):
            ep_r = rewards_f[valid_idx[inverse_idx == e_i]]
            if ep_r.numel() > 1 and not torch.allclose(ep_r, ep_r[0].expand_as(ep_r), atol=1e-6, rtol=1e-6):
                raise ValueError(
                    f"Inconsistent rewards across chains of group={int(g.item())} "
                    f"episode_id={int(unique_eps[e_i].item())}: {ep_r.tolist()}"
                )
            ep_rewards[e_i] = ep_r[0]

        if n_eps <= 1 or bool(torch.all(ep_rewards == ep_rewards[0])):
            continue
        mean = ep_rewards.mean()
        centered = ep_rewards - mean
        if not norm_adv_by_std_in_grpo:
            advantages[valid_idx] = centered.index_select(0, inverse_idx)
            continue
        std = ep_rewards.std(correction=1)
        if float(std.item()) <= float(eps):
            continue
        normed = centered / (std + float(eps))
        if score_centering:
            normed = normed - normed.mean()
        advantages[valid_idx] = normed.index_select(0, inverse_idx)

    return advantages


def _summarize_valid_episodes(
    rewards: torch.Tensor,
    episode_ids: torch.Tensor | None,
    valid_mask: torch.Tensor,
) -> tuple[int, int, float, float]:
    """Return ``(valid_episodes, multi_chain_episodes, episode_mean_reward, sum_episode_reward)``."""
    valid_b = valid_mask.to(dtype=torch.bool)
    valid_idx = torch.nonzero(valid_b, as_tuple=False).squeeze(-1)
    if int(valid_idx.numel()) == 0:
        return 0, 0, 0.0, 0.0
    if episode_ids is None:
        ep_r = rewards.index_select(0, valid_idx).to(dtype=torch.float32)
        sum_r = float(ep_r.sum().item())
        return int(valid_idx.numel()), 0, sum_r / float(valid_idx.numel()), sum_r
    valid_eps = episode_ids.index_select(0, valid_idx)
    unique_eps, inverse_idx, counts = torch.unique(
        valid_eps, sorted=True, return_inverse=True, return_counts=True
    )
    n_eps = int(unique_eps.numel())
    multi_chain = int((counts > 1).sum().item())
    ep_rewards = torch.zeros((n_eps,), dtype=torch.float32, device=rewards.device)
    rewards_f = rewards.to(dtype=torch.float32)
    for e_i in range(n_eps):
        ep_rewards[e_i] = rewards_f[valid_idx[inverse_idx == e_i]][0]
    sum_r = float(ep_rewards.sum().item())
    return n_eps, multi_chain, float(ep_rewards.mean().item()), sum_r


def _compute_sample_loss_weights(
    batch: Mapping[str, Any],
    cfg: VerlTrainStepConfig,
) -> tuple[torch.Tensor, float]:
    """Compute optional per-row loss weights and local denominator contribution."""
    B = int(batch["input_ids"].shape[0])
    valid_mask = batch["valid_mask"].to(dtype=torch.bool)
    response_mask = batch["response_mask"]
    row_tokens = response_mask.sum(dim=-1).to(dtype=torch.float32)
    loss_agg_mode = str(getattr(cfg, "loss_agg_mode", "token_mean")).strip().lower()
    if loss_agg_mode not in ("token_mean", "episode_token_mean"):
        raise ValueError(
            f"Unsupported loss_agg_mode {cfg.loss_agg_mode!r}; expected 'token_mean' or 'episode_token_mean'"
        )
    max_ep_tokens = int(getattr(cfg, "max_episode_loss_tokens", 0) or 0)

    if loss_agg_mode == "token_mean" and max_ep_tokens <= 0:
        local_denom = float((row_tokens * valid_mask.to(dtype=torch.float32)).sum().item())
        return torch.ones((B,), dtype=torch.float32), local_denom

    episode_ids = batch.get("episode_ids")
    if episode_ids is None:
        episode_ids = torch.arange(B, dtype=torch.long)
    weights = torch.ones((B,), dtype=torch.float32)
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if int(valid_idx.numel()) == 0:
        return weights, 0.0

    valid_eps = episode_ids.index_select(0, valid_idx)
    unique_eps, inverse_idx = torch.unique(valid_eps, sorted=True, return_inverse=True)
    active_eps = 0
    for e_i in range(int(unique_eps.numel())):
        rows_e = valid_idx[inverse_idx == e_i]
        t_ep = float(row_tokens.index_select(0, rows_e).sum().item())
        if t_ep <= 0.0:
            weights[rows_e] = 0.0
            continue
        active_eps += 1
        if loss_agg_mode == "episode_token_mean":
            w_ep = 1.0 / t_ep
        else:
            w_ep = min(1.0, float(max_ep_tokens) / t_ep)
        weights[rows_e] = w_ep

    if loss_agg_mode == "episode_token_mean":
        return weights, float(active_eps)
    weighted_toks = float((row_tokens * weights * valid_mask.to(dtype=torch.float32)).sum().item())
    return weights, weighted_toks


def chunked_logprobs_and_topk_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    response_mask: torch.Tensor | None = None,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute shifted token + top-K log-probs using chunked logsumexp (never full ``[B, T, V]`` FP32)."""
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits [B, T, V], got shape {tuple(logits.shape)}")
    B, T, V = logits.shape
    K = topk_ids.shape[-1]
    eff_chunk = max(1, int(chunk_size))

    full_token_lp = torch.zeros((B, T), dtype=torch.float32, device=logits.device)
    full_topk_lp = torch.zeros((B, T, K), dtype=torch.float32, device=logits.device)
    if T <= 1:
        return full_token_lp, full_topk_lp

    flat_logits = logits[:, :-1, :].reshape(-1, V)
    flat_targets = input_ids[:, 1:].reshape(-1).to(dtype=torch.long).clamp(min=0, max=V - 1)
    flat_topk = topk_ids[:, 1:, :].reshape(-1, K).to(dtype=torch.long).clamp(min=0, max=V - 1)

    if response_mask is not None:
        active_idx = torch.nonzero(response_mask[:, 1:].reshape(-1) > 0.0, as_tuple=False).squeeze(-1)
    else:
        active_idx = torch.arange(flat_logits.shape[0], device=logits.device, dtype=torch.long)

    n_active = int(active_idx.numel())
    if n_active == 0:
        return full_token_lp, full_topk_lp

    flat_tok_out = torch.zeros((flat_logits.shape[0],), dtype=torch.float32, device=logits.device)
    flat_topk_out = torch.zeros((flat_logits.shape[0], K), dtype=torch.float32, device=logits.device)

    for start in range(0, n_active, eff_chunk):
        idx_chunk = active_idx[start : start + eff_chunk]
        logits_c = flat_logits.index_select(0, idx_chunk).float()
        lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)
        tok_c = logits_c.gather(-1, flat_targets.index_select(0, idx_chunk).unsqueeze(-1)).squeeze(-1) - lse_c.squeeze(-1)
        tk_c = logits_c.gather(-1, flat_topk.index_select(0, idx_chunk)) - lse_c
        flat_tok_out = flat_tok_out.index_copy(0, idx_chunk, tok_c)
        flat_topk_out = flat_topk_out.index_copy(0, idx_chunk, tk_c)

    full_token_lp[:, 1:] = flat_tok_out.view(B, T - 1)
    full_topk_lp[:, 1:, :] = flat_topk_out.view(B, T - 1, K)
    return full_token_lp, full_topk_lp


_VALID_LOSS_MODES = ("pear_reinforce_tis", "pear_reinforce", "ppo_clip")


def _resolve_loss_mode(cfg: VerlTrainStepConfig) -> tuple[str, bool]:
    mode = str(cfg.loss_mode).strip().lower()
    if mode not in _VALID_LOSS_MODES:
        raise ValueError(f"Unsupported loss_mode {cfg.loss_mode!r}; expected one of {_VALID_LOSS_MODES}")
    use_tis = mode == "pear_reinforce_tis"
    if use_tis and float(cfg.tis_clip_high) <= 0.0:
        raise ValueError(f"tis_clip_high must be > 0, got {cfg.tis_clip_high}")
    return mode, use_tis


def _pear_weight_fn(
    ratio: torch.Tensor,
    *,
    use_tis: bool,
    tis_clip_high: float,
    clip_low: float,
    clip_high: float,
    use_is: bool = True,
) -> torch.Tensor:
    if not use_is:
        return torch.ones_like(ratio)
    if use_tis:
        return torch.clamp(ratio, max=float(tis_clip_high))
    return torch.clamp(ratio, 1.0 - float(clip_low), 1.0 + float(clip_high))


def _compute_pear_sc_stats(
    actor_tk_lp: torch.Tensor,
    old_tk_lp: torch.Tensor,
    *,
    use_tis: bool,
    tis_clip_high: float,
    clip_low: float,
    clip_high: float,
    use_is: bool = True,
    valid_prefix_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact upstream PEAR top-K residual ``q * w(p/q) - alpha * p``, diagnostic, and head masses."""
    old_f = old_tk_lp.float()
    act_f = actor_tk_lp.float().detach()
    tk_valid = torch.isfinite(old_f) & (old_f < 0.0)
    if old_f.shape[-1] > 0:
        rank0_zero_ok = torch.isfinite(old_f[..., 0]) & (old_f[..., 0] == 0.0)
        if old_f.shape[-1] > 1:
            rank0_zero_ok = rank0_zero_ok & (old_f[..., 1] < 0.0)
        tk_valid[..., 0] = tk_valid[..., 0] | rank0_zero_ok
    if valid_prefix_mask is not None:
        tk_valid = tk_valid & valid_prefix_mask

    p_old_k = torch.where(tk_valid, torch.exp(old_f), torch.zeros_like(old_f))
    p_actor_k = torch.where(tk_valid, torch.exp(act_f), torch.zeros_like(act_f))
    safe_act_f = torch.where(tk_valid, act_f, torch.zeros_like(act_f))
    safe_old_f = torch.where(tk_valid, old_f, torch.zeros_like(old_f))
    ratio_k = torch.where(tk_valid, torch.exp(safe_act_f - safe_old_f), torch.zeros_like(old_f))
    w_head = _pear_weight_fn(
        ratio_k,
        use_tis=use_tis,
        tis_clip_high=tis_clip_high,
        clip_low=clip_low,
        clip_high=clip_high,
        use_is=use_is,
    )

    q_mass = p_old_k.sum(dim=-1)
    p_mass = p_actor_k.sum(dim=-1)
    rho = (1.0 - q_mass).clamp_min(1e-6) / (1.0 - p_mass).clamp_min(1e-6)
    alpha = rho * _pear_weight_fn(
        1.0 / rho,
        use_tis=use_tis,
        tis_clip_high=tis_clip_high,
        clip_low=clip_low,
        clip_high=clip_high,
        use_is=use_is,
    )
    residual_k = torch.where(
        tk_valid,
        p_old_k * w_head - alpha.unsqueeze(-1) * p_actor_k,
        torch.zeros_like(p_old_k),
    )
    act_safe = torch.where(tk_valid, act_f.clamp(min=-1e4), torch.zeros_like(act_f))
    sc_diag = torch.where(residual_k != 0, residual_k * act_safe, torch.zeros_like(residual_k)).sum(dim=-1)
    return residual_k.detach(), sc_diag.detach(), q_mass.detach(), p_mass.detach()


def _pear_chunk_forward(
    work: torch.Tensor,
    tk_ids_c: torch.Tensor,
    tk_lp_c: torch.Tensor,
    sampled_ids_c: torch.Tensor | None,
    *,
    use_tis: bool,
    tis_clip_high: float,
    clip_low: float,
    clip_high: float,
    use_is: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute per-chunk LSE, sampled log-prob, and PEAR score-centering stats in-place on FP32 ``work``."""
    vocab_sz = int(work.shape[-1])
    tk_ids_clamped = tk_ids_c.to(dtype=torch.long).clamp(min=0, max=vocab_sz - 1)
    max_c = work.max(dim=-1, keepdim=True).values
    targets_c = work.gather(-1, tk_ids_clamped) - max_c
    s_target_c = None
    if sampled_ids_c is not None:
        s_ids_clamped = sampled_ids_c.to(dtype=torch.long).clamp(min=0, max=vocab_sz - 1).unsqueeze(-1)
        s_target_c = work.gather(-1, s_ids_clamped) - max_c
    work.sub_(max_c).exp_()
    sum_c = work.sum(dim=-1, keepdim=True)
    log_sum_c = torch.log(sum_c)
    sampled_lp_c = (s_target_c - log_sum_c).squeeze(-1) if s_target_c is not None else None
    actor_tk_lp = targets_c - log_sum_c
    res_c, diag_c, qm_c, pm_c = _compute_pear_sc_stats(
        actor_tk_lp,
        tk_lp_c.float(),
        use_tis=bool(use_tis),
        tis_clip_high=float(tis_clip_high),
        clip_low=float(clip_low),
        clip_high=float(clip_high),
        use_is=bool(use_is),
    )
    # Match upstream clamp(min=-1e4) backward derivative without altering forward diag_c.
    res_c = torch.where(actor_tk_lp >= -1e4, res_c, torch.zeros_like(res_c))
    return max_c, sum_c, res_c, diag_c, qm_c, pm_c, sampled_lp_c


def _pear_chunk_grad_logits_(
    work: torch.Tensor,
    row_max_c: torch.Tensor,
    row_sum_c: torch.Tensor,
    tk_ids_c: torch.Tensor,
    res_c: torch.Tensor,
    grad_sc_c: torch.Tensor | None,
    sampled_ids_c: torch.Tensor | None,
    grad_sampled_c: torch.Tensor | None,
) -> torch.Tensor:
    """Compute exact analytic ``d_logits`` in-place on FP32 ``work`` for PEAR score-centering + sampled log-prob."""
    vocab_sz = int(work.shape[-1])
    work.sub_(row_max_c).exp_().div_(row_sum_c)
    neg_scale = torch.zeros((int(work.shape[0]), 1), dtype=torch.float32, device=work.device)
    g_c = None
    if grad_sc_c is not None:
        g_c = grad_sc_c.float().unsqueeze(-1)
        neg_scale.add_(g_c * res_c.float().sum(dim=-1, keepdim=True))
    g_s = None
    if sampled_ids_c is not None and grad_sampled_c is not None:
        g_s = grad_sampled_c.float().unsqueeze(-1)
        neg_scale.add_(g_s)
    work.mul_(-neg_scale)
    if g_c is not None:
        tk_ids_clamped = tk_ids_c.to(dtype=torch.long).clamp(min=0, max=vocab_sz - 1)
        work.scatter_add_(-1, tk_ids_clamped, g_c * res_c.float())
    if g_s is not None and sampled_ids_c is not None:
        s_ids_clamped = sampled_ids_c.to(dtype=torch.long).clamp(min=0, max=vocab_sz - 1).unsqueeze(-1)
        work.scatter_add_(-1, s_ids_clamped, g_s)
    return work


class _ChunkedPearScoreCenteringFn(torch.autograd.Function):
    """Exact analytical PEAR top-K score-centering + optional fused sampled log-probs with zero retained ``[chunk, V]`` tensors."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits_2d: torch.Tensor,
        active_idx: torch.Tensor,
        tk_ids_act: torch.Tensor,
        tk_lp_act: torch.Tensor,
        sampled_ids_act: torch.Tensor | None,
        clip_low: float,
        clip_high: float,
        chunk_size: int,
        use_tis: bool = True,
        tis_clip_high: float = 2.0,
        use_is: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_act = int(active_idx.numel())
        eff_chunk = max(1, int(chunk_size))
        has_sampled = sampled_ids_act is not None
        residual_act = torch.zeros(
            (n_act, int(tk_ids_act.shape[-1])), dtype=torch.float32, device=logits_2d.device
        )
        sc_diag_act = torch.zeros((n_act,), dtype=torch.float32, device=logits_2d.device)
        q_mass_act = torch.zeros((n_act,), dtype=torch.float32, device=logits_2d.device)
        p_mass_act = torch.zeros((n_act,), dtype=torch.float32, device=logits_2d.device)
        sampled_lp_act = torch.zeros((n_act,), dtype=torch.float32, device=logits_2d.device)
        row_max_act = torch.zeros((n_act, 1), dtype=torch.float32, device=logits_2d.device)
        row_sum_act = torch.zeros((n_act, 1), dtype=torch.float32, device=logits_2d.device)

        with torch.no_grad():
            for start in range(0, n_act, eff_chunk):
                end = min(n_act, start + eff_chunk)
                idx_c = active_idx[start:end]
                work = logits_2d.index_select(0, idx_c).to(dtype=torch.float32, copy=True)
                max_c, sum_c, res_c, diag_c, qm_c, pm_c, s_lp_c = _pear_chunk_forward(
                    work,
                    tk_ids_act[start:end],
                    tk_lp_act[start:end],
                    sampled_ids_act[start:end] if has_sampled and sampled_ids_act is not None else None,
                    use_tis=bool(use_tis),
                    tis_clip_high=float(tis_clip_high),
                    clip_low=float(clip_low),
                    clip_high=float(clip_high),
                    use_is=bool(use_is),
                )
                del work
                row_max_act[start:end] = max_c
                row_sum_act[start:end] = sum_c
                if s_lp_c is not None:
                    sampled_lp_act[start:end] = s_lp_c
                residual_act[start:end] = res_c
                sc_diag_act[start:end] = diag_c
                q_mass_act[start:end] = qm_c
                p_mass_act[start:end] = pm_c

        saved = (
            logits_2d,
            active_idx,
            tk_ids_act,
            residual_act,
            row_max_act,
            row_sum_act,
            sampled_ids_act if has_sampled else active_idx.new_empty((0,)),
        )
        ctx.save_for_backward(*saved)
        ctx.has_sampled = has_sampled
        ctx.chunk_size = eff_chunk
        non_diff = (
            (sc_diag_act, q_mass_act, p_mass_act)
            if has_sampled
            else (sc_diag_act, q_mass_act, p_mass_act, sampled_lp_act)
        )
        ctx.mark_non_differentiable(*non_diff)
        return sc_diag_act.clone(), sc_diag_act, q_mass_act, p_mass_act, sampled_lp_act

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_sc_act: torch.Tensor | None,
        _grad_diag: torch.Tensor | None,
        _grad_qm: torch.Tensor | None = None,
        _grad_pm: torch.Tensor | None = None,
        grad_sampled_act: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, ...]:
        del _grad_diag, _grad_qm, _grad_pm
        logits_2d, active_idx, tk_ids_act, residual_act, row_max_act, row_sum_act, sampled_ids_act = ctx.saved_tensors
        use_sc = grad_sc_act is not None
        use_sampled = bool(ctx.has_sampled) and grad_sampled_act is not None
        if (not use_sc and not use_sampled) or not ctx.needs_input_grad[0]:
            return (None,) * 11

        n_act = int(active_idx.numel())
        eff_chunk = max(1, int(ctx.chunk_size))
        grad_logits = torch.zeros_like(logits_2d)

        for start in range(0, n_act, eff_chunk):
            end = min(n_act, start + eff_chunk)
            idx_c = active_idx[start:end]
            work = logits_2d.index_select(0, idx_c).to(dtype=torch.float32, copy=True)
            _pear_chunk_grad_logits_(
                work,
                row_max_act[start:end],
                row_sum_act[start:end],
                tk_ids_act[start:end],
                residual_act[start:end],
                grad_sc_act[start:end] if use_sc and grad_sc_act is not None else None,
                sampled_ids_act[start:end] if use_sampled else None,
                grad_sampled_act[start:end] if use_sampled and grad_sampled_act is not None else None,
            )
            grad_logits.index_add_(0, idx_c, work.to(dtype=logits_2d.dtype))
            del work

        return (grad_logits,) + (None,) * 10


class _ChunkedLinearPearFn(torch.autograd.Function):
    """Loss-only chunked LM-head + fused PEAR score-centering & sampled log-probs without ``[T, V]`` logits."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        active_idx: torch.Tensor,
        tk_ids_act: torch.Tensor,
        tk_lp_act: torch.Tensor,
        sampled_ids_act: torch.Tensor,
        clip_low: float,
        clip_high: float,
        chunk_size: int,
        use_tis: bool = True,
        tis_clip_high: float = 2.0,
        use_is: bool = True,
    ) -> torch.Tensor:
        local_len = int(hidden_2d.shape[0])
        n_act = int(active_idx.numel())
        eff_chunk = max(1, int(chunk_size))
        device = hidden_2d.device
        dev_type = device.type
        mm_dtype = torch.get_autocast_dtype(dev_type) if torch.is_autocast_enabled(dev_type) else weight.dtype
        # Column-major [5, local_len].T gives shape [local_len, 5] with stride-1 contiguous columns on unbind(-1),
        # required by PyTorch NCCL dist.all_gather_into_tensor under Ulysses SP > 1.
        packed = torch.zeros((5, local_len), dtype=torch.float32, device=device).T
        residual_act = torch.zeros((n_act, int(tk_ids_act.shape[-1])), dtype=torch.float32, device=device)
        row_max_act = torch.zeros((n_act, 1), dtype=torch.float32, device=device)
        row_sum_act = torch.zeros((n_act, 1), dtype=torch.float32, device=device)

        if n_act > 0:
            sc_diag_act = torch.zeros((n_act,), dtype=torch.float32, device=device)
            q_mass_act = torch.zeros((n_act,), dtype=torch.float32, device=device)
            p_mass_act = torch.zeros((n_act,), dtype=torch.float32, device=device)
            sampled_lp_act = torch.zeros((n_act,), dtype=torch.float32, device=device)
            with torch.no_grad(), torch.autocast(device_type=dev_type, enabled=False):
                w_mm = weight if weight.dtype == mm_dtype else weight.to(dtype=mm_dtype)
                b_mm = None if bias is None else (bias if bias.dtype == mm_dtype else bias.to(dtype=mm_dtype))
                for start in range(0, n_act, eff_chunk):
                    end = min(n_act, start + eff_chunk)
                    idx_c = active_idx[start:end]
                    h_c = hidden_2d.index_select(0, idx_c).to(dtype=mm_dtype)
                    work = F.linear(h_c, w_mm, b_mm).to(dtype=torch.float32)
                    max_c, sum_c, res_c, diag_c, qm_c, pm_c, s_lp_c = _pear_chunk_forward(
                        work,
                        tk_ids_act[start:end],
                        tk_lp_act[start:end],
                        sampled_ids_act[start:end],
                        use_tis=bool(use_tis),
                        tis_clip_high=float(tis_clip_high),
                        clip_low=float(clip_low),
                        clip_high=float(clip_high),
                        use_is=bool(use_is),
                    )
                    del work, h_c
                    row_max_act[start:end] = max_c
                    row_sum_act[start:end] = sum_c
                    residual_act[start:end] = res_c
                    sc_diag_act[start:end] = diag_c
                    q_mass_act[start:end] = qm_c
                    p_mass_act[start:end] = pm_c
                    assert s_lp_c is not None
                    sampled_lp_act[start:end] = s_lp_c

            packed[:, 0].index_copy_(0, active_idx, sc_diag_act)
            packed[:, 1].index_copy_(0, active_idx, sc_diag_act)
            packed[:, 2].index_copy_(0, active_idx, q_mass_act)
            packed[:, 3].index_copy_(0, active_idx, p_mass_act)
            packed[:, 4].index_copy_(0, active_idx, sampled_lp_act)

        ctx.save_for_backward(
            hidden_2d,
            weight,
            bias,
            active_idx,
            tk_ids_act,
            residual_act,
            row_max_act,
            row_sum_act,
            sampled_ids_act,
        )
        ctx.chunk_size = eff_chunk
        ctx.mm_dtype = mm_dtype
        return packed

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_packed: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            hidden_2d,
            weight,
            bias,
            active_idx,
            tk_ids_act,
            residual_act,
            row_max_act,
            row_sum_act,
            sampled_ids_act,
        ) = ctx.saved_tensors
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bias is not None and bool(ctx.needs_input_grad[2])
        if grad_packed is None or (not need_h and not need_w and not need_b):
            return (None,) * 13

        n_act = int(active_idx.numel())
        if n_act == 0:
            # Avoid allocating the 4.74 GiB FP32 weight accumulator on prompt-only SP shards / dummy microbatches.
            return (
                torch.zeros_like(hidden_2d) if need_h else None,
                torch.zeros_like(weight) if need_w else None,
                torch.zeros_like(bias) if (need_b and bias is not None) else None,
            ) + (None,) * 10

        dev_type = hidden_2d.device.type
        mm_dtype: torch.dtype = ctx.mm_dtype
        eff_chunk = max(1, int(ctx.chunk_size))
        grad_hidden = torch.zeros_like(hidden_2d) if need_h else None
        grad_weight_fp32 = torch.zeros_like(weight, dtype=torch.float32) if need_w else None
        grad_bias_fp32 = torch.zeros_like(bias, dtype=torch.float32) if (need_b and bias is not None) else None

        grad_act = grad_packed.index_select(0, active_idx)
        grad_sc_act = grad_act[:, 0]
        grad_sampled_act = grad_act[:, 4]
        with torch.autocast(device_type=dev_type, enabled=False):
            w_mm = weight if weight.dtype == mm_dtype else weight.to(dtype=mm_dtype)
            b_mm = None if bias is None else (bias if bias.dtype == mm_dtype else bias.to(dtype=mm_dtype))
            for start in range(0, n_act, eff_chunk):
                end = min(n_act, start + eff_chunk)
                idx_c = active_idx[start:end]
                h_c = hidden_2d.index_select(0, idx_c).to(dtype=mm_dtype)
                work = F.linear(h_c, w_mm, b_mm).to(dtype=torch.float32)
                _pear_chunk_grad_logits_(
                    work,
                    row_max_act[start:end],
                    row_sum_act[start:end],
                    tk_ids_act[start:end],
                    residual_act[start:end],
                    grad_sc_act[start:end],
                    sampled_ids_act[start:end],
                    grad_sampled_act[start:end],
                )
                d_logits_c = work.to(dtype=mm_dtype)
                del work
                if grad_bias_fp32 is not None:
                    grad_bias_fp32.add_(d_logits_c.sum(dim=0, dtype=torch.float32))
                if grad_hidden is not None:
                    grad_hidden.index_add_(0, idx_c, torch.matmul(d_logits_c, w_mm).to(dtype=hidden_2d.dtype))
                if grad_weight_fp32 is not None:
                    if mm_dtype == torch.float32:
                        grad_weight_fp32.addmm_(d_logits_c.t(), h_c)
                    elif grad_weight_fp32.is_cuda:
                        torch.addmm(
                            grad_weight_fp32, d_logits_c.t(), h_c, out_dtype=torch.float32, out=grad_weight_fp32
                        )
                    else:
                        grad_weight_fp32.addmm_(d_logits_c.t().float(), h_c.float())
                del d_logits_c, h_c

        grad_weight = grad_weight_fp32.to(dtype=weight.dtype) if grad_weight_fp32 is not None else None
        grad_bias = (
            grad_bias_fp32.to(dtype=bias.dtype)
            if (grad_bias_fp32 is not None and bias is not None)
            else None
        )
        return (grad_hidden, grad_weight, grad_bias) + (None,) * 10


def chunked_linear_pear_from_hidden(
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    active_idx: torch.Tensor,
    tk_ids_loc: torch.Tensor,
    tk_lp_loc: torch.Tensor,
    sampled_ids_loc: torch.Tensor,
    *,
    clip_ratio_low: float,
    clip_ratio_high: float,
    chunk_size: int = 2048,
    use_tis: bool = True,
    tis_clip_high: float = 2.0,
    use_is: bool = True,
) -> torch.Tensor:
    """Project only active response hidden states through ``lm_head`` in chunks, returning packed ``[T, 5]`` PEAR outputs."""
    tk_ids_act = tk_ids_loc.index_select(0, active_idx)
    tk_lp_act = tk_lp_loc.index_select(0, active_idx)
    sampled_ids_act = sampled_ids_loc.index_select(0, active_idx)
    return _ChunkedLinearPearFn.apply(
        hidden_2d,
        weight,
        bias,
        active_idx,
        tk_ids_act,
        tk_lp_act,
        sampled_ids_act,
        float(clip_ratio_low),
        float(clip_ratio_high),
        max(1, int(chunk_size)),
        bool(use_tis),
        float(tis_clip_high),
        bool(use_is),
    )


def chunked_pear_score_centering_from_logits(
    logits_2d: torch.Tensor,
    active_idx: torch.Tensor,
    tk_ids_loc: torch.Tensor,
    tk_lp_loc: torch.Tensor,
    *,
    clip_ratio_low: float,
    clip_ratio_high: float,
    chunk_size: int = 512,
    use_tis: bool = True,
    tis_clip_high: float = 2.0,
    use_is: bool = True,
    return_head_masses: bool = False,
    sampled_ids_loc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Compute memory-bounded PEAR top-K score-centering term + optional fused sampled log-probs."""
    n_act = int(active_idx.numel())
    if n_act == 0:
        z = torch.zeros((0,), dtype=torch.float32, device=logits_2d.device)
        if sampled_ids_loc is not None:
            if return_head_masses:
                return z, z.detach(), z.detach(), z.detach(), z
            return z, z.detach(), z
        if return_head_masses:
            return z, z.detach(), z.detach(), z.detach()
        return z, z.detach()
    tk_ids_act = tk_ids_loc.index_select(0, active_idx)
    tk_lp_act = tk_lp_loc.index_select(0, active_idx)
    sampled_ids_act = sampled_ids_loc.index_select(0, active_idx) if sampled_ids_loc is not None else None
    sc_term_act, sc_diag_act, q_mass_act, p_mass_act, sampled_lp_act = _ChunkedPearScoreCenteringFn.apply(
        logits_2d,
        active_idx,
        tk_ids_act,
        tk_lp_act,
        sampled_ids_act,
        float(clip_ratio_low),
        float(clip_ratio_high),
        max(1, int(chunk_size)),
        bool(use_tis),
        float(tis_clip_high),
        bool(use_is),
    )
    if sampled_ids_loc is not None:
        if return_head_masses:
            return sc_term_act, sc_diag_act, q_mass_act, p_mass_act, sampled_lp_act
        return sc_term_act, sc_diag_act, sampled_lp_act
    if return_head_masses:
        return sc_term_act, sc_diag_act, q_mass_act, p_mass_act
    return sc_term_act, sc_diag_act


def _compute_pear_loss_and_metrics(
    *,
    actor_lp: torch.Tensor,
    old_lp: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cfg: VerlTrainStepConfig,
    loss_denom: float,
    dp_size: int = 1,
    sc_term: torch.Tensor | None = None,
    sc_diag: torch.Tensor | None = None,
    sc_q_mass: torch.Tensor | None = None,
    sc_p_mass: torch.Tensor | None = None,
    actor_topk_lp: torch.Tensor | None = None,
    old_topk_lp: torch.Tensor | None = None,
    loss_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Shared pure PEAR/REINFORCE/PPO-clip loss + diagnostic accumulators for both engine and CPU paths."""
    loss_mode, use_pear_tis = _resolve_loss_mode(cfg)
    use_pear_is = loss_mode != "pear_reinforce"

    mask_bool = response_mask > 0.0
    safe_actor_lp = torch.where(mask_bool, actor_lp, torch.zeros_like(actor_lp))
    safe_old_lp = torch.where(mask_bool, old_lp, torch.zeros_like(old_lp))
    log_ratio = (safe_actor_lp - safe_old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    if loss_mode == "pear_reinforce_tis":
        tis_weight = torch.clamp(ratio, max=float(cfg.tis_clip_high)).detach()
        pg_tok = -advantages * safe_actor_lp * tis_weight
        tis_clip_tok = (ratio.detach() > float(cfg.tis_clip_high)).to(dtype=torch.float32)
    elif loss_mode == "pear_reinforce":
        pg_tok = -advantages * safe_actor_lp
        tis_weight = torch.ones_like(ratio)
        tis_clip_tok = torch.zeros_like(ratio)
    else:
        clipped_ratio = torch.clamp(
            ratio,
            1.0 - float(cfg.clip_ratio_low),
            1.0 + float(cfg.clip_ratio_high),
        )
        pg_tok = torch.maximum(-advantages * ratio, -advantages * clipped_ratio)
        tis_weight = clipped_ratio.detach()
        tis_clip_tok = (
            (ratio.detach() > (1.0 + float(cfg.clip_ratio_high)))
            | (ratio.detach() < (1.0 - float(cfg.clip_ratio_low)))
        ).to(dtype=torch.float32)

    if cfg.score_centering and sc_term is not None:
        sc_loss_tok = advantages * sc_term
        sc_diag_tok = sc_diag if sc_diag is not None else torch.zeros_like(pg_tok)
        sc_qm_tok = sc_q_mass if sc_q_mass is not None else torch.zeros_like(pg_tok)
        sc_pm_tok = sc_p_mass if sc_p_mass is not None else torch.zeros_like(pg_tok)
    elif cfg.score_centering and actor_topk_lp is not None and old_topk_lp is not None:
        residual_k, sc_diag_tok, sc_qm_tok, sc_pm_tok = _compute_pear_sc_stats(
            actor_topk_lp,
            old_topk_lp.float(),
            use_tis=use_pear_tis,
            tis_clip_high=float(cfg.tis_clip_high),
            clip_low=float(cfg.clip_ratio_low),
            clip_high=float(cfg.clip_ratio_high),
            use_is=use_pear_is,
            valid_prefix_mask=mask_bool.unsqueeze(-1),
        )
        # Unbiased top-K score-centering control variate: exact gradient
        # +A * sum_k sg(residual_k) * log pi(v_k), matching the pinned forward correction.
        safe_lp = actor_topk_lp.float().clamp(min=-1e4)
        sc_loss_tok = advantages * torch.where(
            residual_k != 0,
            residual_k * safe_lp,
            torch.zeros_like(residual_k),
        ).sum(dim=-1)
    else:
        sc_loss_tok = torch.zeros_like(pg_tok)
        sc_diag_tok = torch.zeros_like(pg_tok)
        sc_qm_tok = torch.zeros_like(pg_tok)
        sc_pm_tok = torch.zeros_like(pg_tok)

    approx_kl_tok = (safe_old_lp - safe_actor_lp).detach()
    kl_penalty_tok = (
        float(cfg.kl_coef) * (torch.exp(-log_ratio) + log_ratio - 1.0)
        if cfg.kl_coef > 0.0
        else torch.zeros_like(pg_tok)
    )

    denom = max(1.0, float(loss_denom))
    eff_mask = response_mask * loss_weights if loss_weights is not None else response_mask
    loss = ((pg_tok + sc_loss_tok + kl_penalty_tok) * eff_mask).sum() / denom * float(max(1, int(dp_size)))
    stats = {
        "tokens": float(response_mask.sum().item()),
        "pg_loss": float((pg_tok.detach() * response_mask).sum().item()),
        "kl": float((approx_kl_tok * response_mask).sum().item()),
        "sc_diag": float((sc_diag_tok.detach() * response_mask).sum().item()),
        "sc_q_mass": float((sc_qm_tok.detach() * response_mask).sum().item()),
        "sc_p_mass": float((sc_pm_tok.detach() * response_mask).sum().item()),
        "tis_clip_tokens": float((tis_clip_tok * response_mask).sum().item()),
        "tis_w_sum": float((tis_weight * response_mask).sum().item()),
        "tis_w_sq_sum": float((tis_weight.square() * response_mask).sum().item()),
    }
    return loss, stats


def _finalize_tis_metrics(
    clip_tokens: float,
    w_sum: float,
    w_sq_sum: float,
    denom: float,
) -> tuple[float, float]:
    d = max(1.0, float(denom))
    clip_frac = float(clip_tokens) / d
    mean_w = float(w_sum) / d
    mean_w_sq = float(w_sq_sum) / d
    ess = (mean_w * mean_w) / mean_w_sq if mean_w_sq > 0.0 else 1.0
    return clip_frac, ess
