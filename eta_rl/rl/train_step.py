"""NoRayTrainer train-step facade for verl FSDP2/Ulysses and standalone models."""

from __future__ import annotations

import contextlib
import contextvars
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import math
import time
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.distributed as dist

from eta_rl.rl.offload import step_wise_adamw_update
from eta_rl.rl.config import TrainMemoryConfig as RungProfile
from eta_rl.rl.config import TrainMemoryConfig as ReservationV1
from eta_rl.rl.batching import (
    _build_shifted_verl_batch,
    _decode_rows_mm_cpu,
    _make_dummy_micro_batch,
    _make_empty_dp_batch,
    _pack_jagged_position_ids as _pack_jagged_position_ids,
    _prepare_validated_vlm_batch,
    _slice_verl_batch,
    _stage_microbatch_mm_to_device,
    _unwrap_nt_scalar,
    collate_multi_modal_inputs,
    decode_multi_modal_images as decode_multi_modal_images,
    decode_multi_modal_inputs as decode_multi_modal_inputs,
    encode_multi_modal_inputs as encode_multi_modal_inputs,
    logger as logger,
    partition_linear_token_micro_batches,
    reconstruct_sparse_ppo_batch,
)
from eta_rl.rl.pear_loss import (
    VerlTrainStepConfig,
    _compute_pear_loss_and_metrics,
    _compute_pear_sc_stats as _compute_pear_sc_stats,
    _compute_sample_loss_weights,
    _finalize_tis_metrics,
    _resolve_loss_mode,
    _summarize_valid_episodes,
    apply_signed_rebalance,
    chunked_linear_pear_from_hidden,
    chunked_logprobs_and_topk_from_logits,
    chunked_pear_score_centering_from_logits,
    compute_pear_grpo_advantages,
    solve_signed_factors as solve_signed_factors,
    validate_signed_mask_kappa as validate_signed_mask_kappa,
)
DEFAULT_TOPK = 32  # canonical PEAR sparse top-K width as DEFAULT_TOPK


def _model_vocab_size(model: torch.nn.Module | None) -> int:
    model_cfg = getattr(model, "config", None)
    text_cfg = getattr(model_cfg, "text_config", None)
    return int(getattr(model_cfg, "vocab_size", 0) or getattr(text_cfg, "vocab_size", 0) or 0)


def _default_forward_logprobs(
    model: torch.nn.Module,
    micro_batch: Mapping[str, Any],
    *,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run causal/VLM forward and gather shifted token + top-K log-probs in memory-bounded chunks."""
    input_ids = micro_batch["input_ids"]
    attention_mask = micro_batch["attention_mask"]
    topk_ids = micro_batch["topk_ids"]
    response_mask = micro_batch.get("response_mask")

    vocab_size = _model_vocab_size(model)
    if input_ids.is_cuda and (input_ids.shape[1] > 4096 or vocab_size >= 32768):
        raise RuntimeError(
            "Refusing naive non-SP full-logits forward on CUDA for large model/context "
            f"(seq_len={input_ids.shape[1]}, vocab_size={vocab_size}); "
            "use build_verl_engine_train_step_fn / verl FSDPEngineWithLMHead with Ulysses SP=8"
        )

    mm_kwargs = collate_multi_modal_inputs(
        micro_batch.get("multi_modal_inputs") or [],
        device=input_ids.device,
    )
    if mm_kwargs:
        out = model(input_ids=input_ids, attention_mask=attention_mask, **mm_kwargs)
    else:
        try:
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        except TypeError:
            out = model(input_ids)
    logits = out.logits if hasattr(out, "logits") else out
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits [B, T, V], got shape {tuple(logits.shape)}")

    return chunked_logprobs_and_topk_from_logits(
        logits,
        input_ids,
        topk_ids,
        response_mask=response_mask,
        chunk_size=chunk_size,
    )


def _compute_grad_norm(model: torch.nn.Module, max_grad_norm: float) -> float:
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    if max_grad_norm > 0.0:
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=float(max_grad_norm))
        return float(norm.item() if isinstance(norm, torch.Tensor) else norm)
    total_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params)
    return math.sqrt(total_sq)


def _slice_sp_shifted_tensor(
    full_vals: torch.Tensor,
    *,
    local_sp_len: int,
    sp_size: int,
    sp_rank: int,
) -> torch.Tensor:
    del sp_size
    total_len = int(full_vals.shape[0])
    lo = min(total_len, sp_rank * local_sp_len)
    hi = min(total_len, (sp_rank + 1) * local_sp_len)
    local_vals = full_vals[lo:hi]
    shortfall = local_sp_len - int(local_vals.shape[0])
    if shortfall > 0:
        pad_tensor = torch.zeros(
            (shortfall, *full_vals.shape[1:]), dtype=full_vals.dtype, device=full_vals.device
        )
        local_vals = torch.cat([local_vals, pad_tensor], dim=0)
    return local_vals


def _extract_local_shifted_pear_tensors(
    mb_data: Mapping[str, Any],
    *,
    local_len: int,
    device: torch.device,
    sp_size: int,
    sp_rank: int,
    include_sampled: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    raw_tensors = [mb_data[f"{key}_shifted"].values() for key in ("response_mask", "topk_ids", "topk_log_probs")]
    if include_sampled:
        raw_ids = mb_data["input_ids"]
        flat_ids = raw_ids.values() if getattr(raw_ids, "is_nested", False) else raw_ids.reshape(-1)
        raw_tensors.append(torch.roll(flat_ids, shifts=-1, dims=0))
    if sp_size > 1:
        raw_tensors = [
            _slice_sp_shifted_tensor(t, local_sp_len=local_len, sp_size=sp_size, sp_rank=sp_rank)
            for t in raw_tensors
        ]
    shifted = [t.to(device=device, non_blocking=True) for t in raw_tensors]
    return shifted[0], shifted[1], shifted[2], (shifted[3] if include_sampled else None)


def _is_dtensor(tensor: torch.Tensor | None) -> bool:
    if tensor is None:
        return False
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(tensor, DTensor)


@dataclass
class _ChunkedLmHeadContext:
    mb_data: Mapping[str, Any]
    sp_size: int
    sp_rank: int
    clip_ratio_low: float
    clip_ratio_high: float
    chunk_size: int
    use_tis: bool
    tis_clip_high: float
    use_is: bool
    consumed: bool = False
    expected_local_len: int = 0


_ACTIVE_CHUNKED_LM_HEAD_CTX: contextvars.ContextVar[_ChunkedLmHeadContext | None] = contextvars.ContextVar(
    "_eta_active_chunked_lm_head_ctx", default=None
)


def install_chunked_lm_head(module: torch.nn.Module) -> bool:
    """Wrap ``module.lm_head.forward`` in-place for loss-only chunked LM-head + fused PEAR.

    Preserves ``lm_head`` module identity, FSDP2 ``_pre_forward``/``_post_forward`` hooks,
    and exact DCP/HF state-dict FQNs. Falls back verbatim to the original ``lm_head.forward``
    whenever no microbatch context is active or any precondition fails.
    """
    lm_head = getattr(module, "lm_head", None)
    if not isinstance(lm_head, torch.nn.Linear):
        return False
    if getattr(lm_head, "_eta_chunked_lm_head_installed", False):
        return True
    orig_forward = lm_head.forward

    def _chunked_lm_head_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        lm_ctx = _ACTIVE_CHUNKED_LM_HEAD_CTX.get()
        if lm_ctx is None or lm_ctx.consumed:
            return orig_forward(hidden_states)
        weight = lm_head.weight
        bias = lm_head.bias
        if (
            hidden_states.ndim != 3
            or int(hidden_states.shape[0]) != 1
            or _is_dtensor(weight)
            or _is_dtensor(bias)
        ):
            return orig_forward(hidden_states)
        local_len = int(hidden_states.shape[1])
        rmask_loc, tk_ids_loc, tk_lp_loc, sampled_ids_loc = _extract_local_shifted_pear_tensors(
            lm_ctx.mb_data,
            local_len=local_len,
            device=hidden_states.device,
            sp_size=lm_ctx.sp_size,
            sp_rank=lm_ctx.sp_rank,
            include_sampled=True,
        )
        assert sampled_ids_loc is not None
        active_idx = torch.nonzero(rmask_loc > 0.0, as_tuple=False).squeeze(-1)
        packed = chunked_linear_pear_from_hidden(
            hidden_states.squeeze(0),
            weight,
            bias,
            active_idx,
            tk_ids_loc,
            tk_lp_loc,
            sampled_ids_loc,
            clip_ratio_low=lm_ctx.clip_ratio_low,
            clip_ratio_high=lm_ctx.clip_ratio_high,
            chunk_size=lm_ctx.chunk_size,
            use_tis=lm_ctx.use_tis,
            tis_clip_high=lm_ctx.tis_clip_high,
            use_is=lm_ctx.use_is,
        )
        lm_ctx.consumed = True
        lm_ctx.expected_local_len = local_len
        return packed.unsqueeze(0)

    lm_head.forward = _chunked_lm_head_forward  # type: ignore[method-assign]
    lm_head._eta_chunked_lm_head_installed = True  # type: ignore[attr-defined]
    return True


def _prepare_train_batch(
    group_batches: Sequence[Any], cfg: VerlTrainStepConfig, rung_profile: RungProfile,
    model: torch.nn.Module | None, processor: Any, *, engine_path: bool = False,
) -> tuple[dict[str, Any], int, int, float]:
    batch = reconstruct_sparse_ppo_batch(
        group_batches, pad_token_id=cfg.pad_token_id, topk_k=cfg.topk_k,
        ulysses_sp=rung_profile.ulysses_sp, max_seq_len_cap=max(1, int(rung_profile.context_tokens)),
        vocab_size=_model_vocab_size(model), ragged_topk=engine_path, lazy_pixels=engine_path,
    )
    batch = _prepare_validated_vlm_batch(batch, cfg, rung_profile, processor=processor, lazy_pixels=engine_path)
    mask = batch["valid_mask"]
    return batch, int(mask.numel()), int(mask.sum().item()), float(batch["response_mask"].sum().item())


def _check_trainable_batch(batch: Mapping[str, Any], total: int, valid: int, tokens: float) -> None:
    message = f"Refusing optimizer step on empty/all-infra batch (total={total}, valid={valid})"
    if total == 0 or bool(torch.all(batch["is_infra"] >= 0.5).item()):
        raise ValueError(message)
    if tokens <= 0.0:
        raise ValueError("Refusing optimizer step on batch with 0 trainable response tokens")
    if valid == 0:
        raise ValueError(message)


def _uses_custom_weights(cfg: VerlTrainStepConfig) -> bool:
    return (
        str(getattr(cfg, "loss_agg_mode", "token_mean")).strip().lower() != "token_mean"
        or int(getattr(cfg, "max_episode_loss_tokens", 0) or 0) > 0
    )


def _training_weights(
    batch: Mapping[str, Any], cfg: VerlTrainStepConfig,
) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    advantages = compute_pear_grpo_advantages(
        batch["rewards"], batch["group_ids"], batch["valid_mask"], episode_ids=batch.get("episode_ids"),
        score_centering=cfg.score_centering,
        norm_adv_by_std_in_grpo=cfg.norm_adv_by_std_in_grpo,
        eps=cfg.adv_eps,
    )
    weights, denom = _compute_sample_loss_weights(batch, cfg)
    return advantages, weights if _uses_custom_weights(cfg) else None, denom


def _has_dp_forward_step(engine: Any) -> bool:
    return all(hasattr(engine, name) for name in ("forward_step", "_gradient_sync_context", "get_data_parallel_group"))


def _can_reduce(group: Any) -> bool:
    return group is not None and dist.is_available() and dist.is_initialized()


def _reduce_custom_denom(local_denom: float, device: torch.device, group: Any) -> float:
    value = torch.tensor([local_denom], device=device, dtype=torch.float32)
    if _can_reduce(group):
        dist.all_reduce(value, op=dist.ReduceOp.SUM, group=group)
    return float(value.item())


def _assign_scalar_metadata(td: Any, nt_cls: Any, metadata: Mapping[str, float | int]) -> None:
    if type(td).__name__ == "TensorDict":
        try:
            from verl.utils.tensordict_utils import assign_non_tensor  # type: ignore[import-not-found]

            assign_non_tensor(td, **metadata)
            return
        except ImportError:
            pass
    for key, value in metadata.items():
        td[key] = nt_cls(value)


def _flat_float(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor.values() if getattr(tensor, "is_nested", False) else tensor.reshape(-1)).float()


def _expand_row_weights(
    weights: torch.Tensor, actor_lp: torch.Tensor, seq_lens: torch.Tensor | None, device: torch.device,
) -> torch.Tensor:
    weights = weights.to(device=device, dtype=torch.float32)
    if seq_lens is not None:
        return torch.repeat_interleave(weights, seq_lens)
    return weights.unsqueeze(-1).expand_as(actor_lp).reshape(-1)


_TIS_FIELDS = ("tis_clip_tokens", "tis_w_sum", "tis_w_sq_sum")
_SCORE_FIELDS = {
    "sc_diag": "actor/sc_correction",
    "sc_q_mass": "actor/sc_sampler_head_mass", "sc_p_mass": "actor/sc_train_head_mass",
}
_BATCH_FIELDS = (
    "batch/valid_episodes", "batch/valid_trajectories", "batch/multi_chain_episodes",
    "batch/infra_filtered_trajectories", "batch/vlm_dropped_trajectories", "batch/trainable_tokens",
)
_LOSS_FIELDS = ("pg_loss", "kl", *_SCORE_FIELDS)
_ENGINE_FIELDS = ("sum_episode_reward", *_BATCH_FIELDS, "tokens", *_LOSS_FIELDS)


def _accumulate_stats(accum: dict[str, float], stats: Mapping[str, float]) -> None:
    for key in accum:
        accum[key] += stats[key]


def _actor_metrics(
    stats: Mapping[str, float], denom: float, tis_tokens: float, grad_norm: float | None = None,
) -> dict[str, float]:
    tis_clip_frac, tis_ess = _finalize_tis_metrics(*(stats[key] for key in _TIS_FIELDS), tis_tokens)
    return {
        "actor/pg_loss": stats["pg_loss"] / denom,
        "actor/ppo_kl": stats["kl"] / denom,
        "actor/tis_clip_frac": tis_clip_frac,
        "actor/tis_ess": tis_ess,
        **({"actor/grad_norm": float(grad_norm)} if grad_norm is not None else {}),
        **{metric: stats[key] / denom for key, metric in _SCORE_FIELDS.items()},
    }


def _batch_metrics(
    batch: Mapping[str, Any], total_samples: int, valid_samples: int, total_tokens: float,
) -> tuple[dict[str, float], float, float]:
    episodes, multi_chain, mean_reward, sum_reward = _summarize_valid_episodes(
        batch["rewards"], batch.get("episode_ids"), batch["valid_mask"]
    )
    values = (episodes, valid_samples, multi_chain, total_samples - valid_samples,
              int(batch.get("vlm_dropped_trajectories", 0)), total_tokens)
    return dict(zip(_BATCH_FIELDS, map(float, values), strict=True)), mean_reward, sum_reward


def build_verl_engine_train_step_fn(
    engine: Any,
    cfg: VerlTrainStepConfig,
    *,
    processor: Any = None,
    tensordict_cls: Any = None,
    non_tensor_data_cls: Any = None,
    non_tensor_stack_cls: Any = None,
) -> Callable[[ReservationV1, Sequence[Any], RungProfile], dict[str, float]]:
    """Build a ``NoRayTrainer`` ``train_step_fn`` backed by ``verl`` ``FSDPEngineWithLMHead``."""
    if engine is None:
        raise ValueError("build_verl_engine_train_step_fn requires a non-None verl FSDPEngine")
    if cfg.micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {cfg.micro_batch_size}")
    loss_mode, use_pear_tis = _resolve_loss_mode(cfg)
    use_pear_is = loss_mode != "pear_reinforce"
    nt_classes = dict(non_tensor_data_cls=non_tensor_data_cls, non_tensor_stack_cls=non_tensor_stack_cls)
    td_classes = dict(tensordict_cls=tensordict_cls, **nt_classes)

    eff_processor = processor
    if eff_processor is None:
        mcfg = getattr(engine, "model_config", None)
        eff_processor = getattr(mcfg, "processor", None)

    def _engine_device() -> torch.device:
        mod = getattr(engine, "module", None)
        if mod is not None:
            for p in mod.parameters():
                return p.device
        return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def _sp_info() -> tuple[int, int]:
        sp_size = max(1, int(getattr(engine, "ulysses_sequence_parallel_size", 1) or 1))
        if sp_size <= 1:
            return 1, 0
        sp_mesh = getattr(engine, "ulysses_device_mesh", None)
        if sp_mesh is not None:
            return sp_size, int(sp_mesh["sp"].get_local_rank())
        sp_grp = getattr(engine, "ulysses_parallel_group", None)
        if sp_grp is not None and dist.is_available() and dist.is_initialized():
            return sp_size, int(dist.get_rank(sp_grp))
        return sp_size, 0

    def _force_per_microbatch_sync_if_needed(rung_profile: RungProfile) -> None:
        if not rung_profile.per_microbatch_reduce_scatter:
            return
        ecfg = getattr(engine, "engine_config", None)
        if hasattr(engine, "per_microbatch_grad_sync"):
            engine.per_microbatch_grad_sync = True
        if ecfg is not None and hasattr(ecfg, "defer_fsdp2_grad_sync"):
            ecfg.defer_fsdp2_grad_sync = False

    base_cfg = cfg

    def train_step_fn(
        reservation: ReservationV1,
        group_batches: Sequence[Any],
        rung_profile: RungProfile,
    ) -> dict[str, float]:
        t_prep0 = time.monotonic()
        settings = getattr(reservation, "train_step_config", None)
        cfg = replace(base_cfg, **settings) if settings else base_cfg
        batch, total_samples, valid_samples, total_tokens = _prepare_train_batch(
            group_batches, cfg, rung_profile, getattr(engine, "module", None), eff_processor, engine_path=True
        )
        has_dp_forward_step = _has_dp_forward_step(engine)
        dp_size_hint = (
            max(1, int(engine.get_data_parallel_size()))
            if hasattr(engine, "get_data_parallel_size")
            else max(1, int(rung_profile.dp_size))
        )
        local_empty_shard = total_samples == 0 or valid_samples == 0 or total_tokens <= 0.0
        if local_empty_shard and (not has_dp_forward_step or dp_size_hint <= 1):
            _check_trainable_batch(batch, total_samples, valid_samples, total_tokens)
        if local_empty_shard:
            batch_for_td = _make_empty_dp_batch(batch, cfg)
            advantages_1d = torch.zeros((1,), dtype=torch.float32)
            sample_weights_td = torch.zeros((1,), dtype=torch.float32) if _uses_custom_weights(cfg) else None
            local_loss_denom = 0.0
        else:
            batch_for_td = batch
            advantages_1d, sample_weights_td, local_loss_denom = _training_weights(batch, cfg)

        device = _engine_device()
        dp_group_sig = engine.get_data_parallel_group() if hasattr(engine, "get_data_parallel_group") else None
        advantages_td, signed_metrics = apply_signed_rebalance(
            advantages_1d,
            batch_for_td["response_mask"],
            batch_for_td.get("repetition_mask"),
            kappa=cfg.signed_mask_kappa,
            min_scale=cfg.signed_min_scale,
            max_scale=cfg.signed_max_scale,
            row_weights=sample_weights_td,
            local_empty_shard=local_empty_shard,
            dp_group=dp_group_sig,
            reduce_device=device,
            all_reduce_fn=(
                (lambda t: dist.all_reduce(t, op=dist.ReduceOp.SUM, group=dp_group_sig))
                if _can_reduce(dp_group_sig)
                else None
            ),
        )
        td = _build_shifted_verl_batch(
            batch_for_td,
            advantages_td,
            cfg,
            rung_profile,
            processor=eff_processor,
            device=None,
            sample_weights=sample_weights_td,
            **td_classes,
        )
        summary, _, sum_reward = _batch_metrics(batch, total_samples, valid_samples, total_tokens)
        eff_topk = td["topk_ids_shifted"].shape[-1]
        local_adv_max = (
            float(advantages_td.abs().max().item())
            if (not local_empty_shard and advantages_td.numel() > 0)
            else 0.0
        )
        del batch, batch_for_td, advantages_1d, advantages_td, sample_weights_td

        _force_per_microbatch_sync_if_needed(rung_profile)
        eff_chunk = max(1, int(cfg.logit_chunk_size))
        accum = dict.fromkeys((*_LOSS_FIELDS, *_TIS_FIELDS, "tokens"), 0.0)
        lm_head_mod = getattr(getattr(engine, "module", None), "lm_head", None)
        lm_head_ready = bool(getattr(lm_head_mod, "_eta_chunked_lm_head_installed", False))

        @contextlib.contextmanager
        def _chunked_lm_head_scope(mb_data: Mapping[str, Any]):
            if not (
                cfg.chunked_lm_head
                and cfg.score_centering
                and lm_head_ready
                and bool(_unwrap_nt_scalar(mb_data, "use_remove_padding", True))
                and bool(_unwrap_nt_scalar(mb_data, "distillation_only", False))
                and not bool(_unwrap_nt_scalar(mb_data, "calculate_entropy", False))
                and not bool(_unwrap_nt_scalar(mb_data, "calculate_sum_pi_squared", False))
                and not bool(_unwrap_nt_scalar(mb_data, "use_fused_kernels", False))
            ):
                yield
                return
            temp = mb_data["temperature"] if "temperature" in mb_data.keys() else None
            if temp is not None and not bool(torch.all(temp == 1.0).item()):
                yield
                return
            sp_size, sp_rank = _sp_info()
            lm_ctx = _ChunkedLmHeadContext(
                mb_data=mb_data,
                sp_size=sp_size,
                sp_rank=sp_rank,
                clip_ratio_low=float(cfg.clip_ratio_low),
                clip_ratio_high=float(cfg.clip_ratio_high),
                chunk_size=eff_chunk,
                use_tis=use_pear_tis,
                tis_clip_high=float(cfg.tis_clip_high),
                use_is=use_pear_is,
            )
            tok = _ACTIVE_CHUNKED_LM_HEAD_CTX.set(lm_ctx)
            try:
                yield
            finally:
                _ACTIVE_CHUNKED_LM_HEAD_CTX.reset(tok)

        def pear_loss_or_logits_fn(**kwargs: Any) -> Any:
            # Mode 1: logits processor callback inside FSDPEngineWithLMHead.prepare_model_outputs
            if "student_logits" in kwargs:
                student_logits = kwargs["student_logits"]
                mb_data = kwargs["data"]
                logits_2d = student_logits.squeeze(0) if student_logits.ndim == 3 else student_logits
                local_len, _ = logits_2d.shape
                lm_ctx = _ACTIVE_CHUNKED_LM_HEAD_CTX.get()
                if lm_ctx is not None and lm_ctx.consumed:
                    if logits_2d.shape != (lm_ctx.expected_local_len, 5):
                        raise RuntimeError(
                            f"Chunked LM-head expected packed [local_len={lm_ctx.expected_local_len}, 5] tensor, "
                            f"got shape {tuple(logits_2d.shape)}"
                        )
                    sc_term, sc_diag, sc_q_mass, sc_p_mass, sampled_lp = (
                        col.contiguous() for col in logits_2d.unbind(dim=-1)
                    )
                    return {
                        "sc_term": sc_term.unsqueeze(0),
                        "sc_diag": sc_diag.detach().unsqueeze(0),
                        "sc_q_mass": sc_q_mass.detach().unsqueeze(0),
                        "sc_p_mass": sc_p_mass.detach().unsqueeze(0),
                        "log_probs": sampled_lp.unsqueeze(0),
                    }
                fused_sampled = bool(_unwrap_nt_scalar(mb_data, "distillation_only", False))
                sp_size, sp_rank = _sp_info()
                rmask_loc, tk_ids_loc, tk_lp_loc, sampled_ids_loc = _extract_local_shifted_pear_tensors(
                    mb_data,
                    local_len=local_len,
                    device=logits_2d.device,
                    sp_size=sp_size,
                    sp_rank=sp_rank,
                    include_sampled=fused_sampled,
                )

                sc_term = torch.zeros((local_len,), dtype=torch.float32, device=logits_2d.device)
                sc_diag = torch.zeros((local_len,), dtype=torch.float32, device=logits_2d.device)
                sc_q_mass = torch.zeros((local_len,), dtype=torch.float32, device=logits_2d.device)
                sc_p_mass = torch.zeros((local_len,), dtype=torch.float32, device=logits_2d.device)
                sampled_lp = (
                    torch.zeros((local_len,), dtype=torch.float32, device=logits_2d.device)
                    if fused_sampled
                    else None
                )
                active_idx = torch.nonzero(rmask_loc > 0.0, as_tuple=False).squeeze(-1)
                if int(active_idx.numel()) > 0:
                    pear_out = chunked_pear_score_centering_from_logits(
                        logits_2d,
                        active_idx,
                        tk_ids_loc,
                        tk_lp_loc,
                        clip_ratio_low=float(cfg.clip_ratio_low),
                        clip_ratio_high=float(cfg.clip_ratio_high),
                        chunk_size=eff_chunk,
                        use_tis=use_pear_tis,
                        tis_clip_high=float(cfg.tis_clip_high),
                        use_is=use_pear_is,
                        return_head_masses=True,
                        sampled_ids_loc=sampled_ids_loc,
                    )
                    sc_t_act, sc_d_act, sc_qm_act, sc_pm_act = pear_out[:4]
                    sc_term = sc_term.index_copy(0, active_idx, sc_t_act)
                    sc_diag = sc_diag.index_copy(0, active_idx, sc_d_act)
                    sc_q_mass = sc_q_mass.index_copy(0, active_idx, sc_qm_act)
                    sc_p_mass = sc_p_mass.index_copy(0, active_idx, sc_pm_act)
                    if fused_sampled:
                        sampled_lp = sampled_lp.index_copy(0, active_idx, pear_out[4])
                elif fused_sampled and logits_2d.requires_grad and logits_2d.numel() > 0:
                    # Keep prompt-only SP shards & dummy microbatches attached to logits_2d with exact 0.0 grad
                    # so FSDP2/SP backward collectives never deadlock when active_idx is empty.
                    zero_anchor = (logits_2d[:1, :1].sum() * 0.0).to(dtype=torch.float32)
                    sampled_lp = zero_anchor.expand(local_len).clone()

                out_dict: dict[str, torch.Tensor] = {
                    "sc_term": sc_term.unsqueeze(0),
                    "sc_diag": sc_diag.unsqueeze(0),
                    "sc_q_mass": sc_q_mass.unsqueeze(0),
                    "sc_p_mass": sc_p_mass.unsqueeze(0),
                }
                if fused_sampled and sampled_lp is not None:
                    out_dict["log_probs"] = sampled_lp.unsqueeze(0)
                return out_dict

            # Mode 2: loss_function(model_output=..., data=..., dp_group=...) inside forward_step
            model_output = kwargs["model_output"]
            mb_data = kwargs["data"]
            actor_lp_nt = model_output["log_probs"]
            actor_lp = _flat_float(actor_lp_nt)
            rmask = _flat_float(mb_data["response_mask_shifted"])
            old_lp = _flat_float(mb_data["old_log_probs_shifted"])

            input_ids_nt = mb_data["input_ids"]
            seq_lens = (
                input_ids_nt.offsets().diff().to(device=actor_lp.device)
                if getattr(input_ids_nt, "is_nested", False)
                else None
            )
            adv = _flat_float(mb_data["advantages_shifted"]).to(device=actor_lp.device)
            sw = (
                _expand_row_weights(mb_data["sample_weights"], actor_lp_nt, seq_lens, actor_lp.device)
                if "sample_weights" in mb_data.keys() else None
            )

            def _flat_opt(key: str) -> torch.Tensor | None:
                val = model_output.get(key)
                return _flat_float(val) if val is not None else None

            if "sample_weights" in mb_data.keys():
                global_tokens = float(
                    _unwrap_nt_scalar(mb_data, "custom_loss_denom", local_loss_denom or total_tokens)
                    or local_loss_denom
                    or total_tokens
                )
            else:
                global_tokens = float(_unwrap_nt_scalar(mb_data, "batch_num_tokens", total_tokens) or total_tokens)
            dp_size = max(1, int(_unwrap_nt_scalar(mb_data, "dp_size", 1) or 1))
            loss, mb_stats = _compute_pear_loss_and_metrics(
                actor_lp=actor_lp,
                old_lp=old_lp,
                advantages=adv,
                response_mask=rmask,
                cfg=cfg,
                loss_denom=global_tokens,
                dp_size=dp_size,
                sc_term=_flat_opt("sc_term") if cfg.score_centering else None,
                sc_diag=_flat_opt("sc_diag") if cfg.score_centering else None,
                sc_q_mass=_flat_opt("sc_q_mass") if cfg.score_centering else None,
                sc_p_mass=_flat_opt("sc_p_mass") if cfg.score_centering else None,
                loss_weights=sw,
            )

            _accumulate_stats(accum, mb_stats)
            mb_tok = mb_stats["tokens"]
            return loss, _actor_metrics(mb_stats, max(1.0, mb_tok), mb_tok)

        t_adv_max = torch.tensor([local_adv_max], dtype=torch.float32, device=device)
        if _can_reduce(dp_group_sig):
            dist.all_reduce(t_adv_max, op=dist.ReduceOp.MAX, group=dp_group_sig)
        has_nonzero_signal = float(t_adv_max.item()) > 0.0 or float(cfg.kl_coef) > 0.0

        prep_batch_s = time.monotonic() - t_prep0
        dp_bins_local = 0
        dp_bins_max = 0
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_fwdbwd0 = time.monotonic()
        train_ctx = (
            engine.train_mode(disable_auto_offload=True)
            if hasattr(engine, "train_mode")
            else contextlib.nullcontext()
        )
        with train_ctx:
            engine.optimizer_zero_grad()
            if _has_dp_forward_step(engine):
                nt_cls = non_tensor_data_cls
                if nt_cls is None:
                    from tensordict.tensorclass import NonTensorData as nt_cls  # type: ignore[import-not-found]
                sp_size = max(1, int(getattr(engine, "ulysses_sequence_parallel_size", 1) or 1))
                dp_group = engine.get_data_parallel_group()
                dp_size = max(1, int(engine.get_data_parallel_size())) if hasattr(engine, "get_data_parallel_size") else 1
                lmask_t = td["loss_mask"]
                local_toks = (
                    torch.tensor(0.0, device=device, dtype=torch.float32)
                    if local_empty_shard
                    else (lmask_t.values() if getattr(lmask_t, "is_nested", False) else lmask_t)
                    .sum()
                    .to(device=device, dtype=torch.float32)
                )
                if _can_reduce(dp_group):
                    dist.all_reduce(local_toks, op=dist.ReduceOp.SUM, group=dp_group)
                global_toks = float(local_toks.item())
                if global_toks <= 0.0:
                    raise ValueError(
                        "Refusing optimizer step: 0 trainable tokens remaining across DP after VLM/context validation"
                    )
                metadata = dict(sp_size=sp_size, batch_num_tokens=global_toks, dp_size=dp_size)
                if "sample_weights" in td.keys():
                    metadata["custom_loss_denom"] = _reduce_custom_denom(local_loss_denom, device, dp_group)
                _assign_scalar_metadata(td, nt_cls, metadata)

                if local_empty_shard:
                    bins: list[list[int]] = []
                    target_bins = 0
                else:
                    seq_lens = [int(t.numel()) for t in td["input_ids"].unbind()]
                    max_tok_per_gpu = int(_unwrap_nt_scalar(td, "max_token_len_per_gpu", 20480) or 20480)
                    target_mb_tokens = max(1, max_tok_per_gpu * sp_size)
                    bins = partition_linear_token_micro_batches(seq_lens, target_mb_tokens)
                    target_bins = len(bins)
                dp_bins_local = len(bins)
                if _can_reduce(dp_group):
                    t_bins = torch.tensor([target_bins], dtype=torch.long, device=device)
                    dist.all_reduce(t_bins, op=dist.ReduceOp.MAX, group=dp_group)
                    target_bins = int(t_bins.item())
                dp_bins_max = target_bins
                if not local_empty_shard and target_bins > len(bins):
                    bins = partition_linear_token_micro_batches(
                        seq_lens, target_mb_tokens, min_bins=target_bins
                    )

                def _extract_lazy_rows(bin_indices: Sequence[int]) -> list[tuple[torch.Tensor, bytes]]:
                    if "multi_modal_inputs" not in td.keys():
                        return []
                    mm_all = td["multi_modal_inputs"]
                    ids_all = list(td["input_ids"].unbind())
                    rows: list[tuple[torch.Tensor, bytes]] = []
                    for row_idx in bin_indices:
                        item = mm_all[int(row_idx)]
                        d = item.data if hasattr(item, "data") else item
                        raw = d.get("_lazy_mm_bytes") if isinstance(d, Mapping) else None
                        rows.append((ids_all[int(row_idx)].cpu(), raw if isinstance(raw, (bytes, bytearray)) else b""))
                    return rows

                # 1-slot CPU pixel prefetch overlaps PNG decode/vision preprocess of bin+1 with GPU fwd+bwd of bin,
                # without slicing TensorDict early (strictly 1 live micro_batch TensorDict at a time).
                use_prefetch = target_bins > 1 and eff_processor is not None and "multi_modal_inputs" in td.keys()
                mm_pool_ctx: Any = ThreadPoolExecutor(max_workers=1) if use_prefetch else contextlib.nullcontext()
                with mm_pool_ctx as mm_pool:
                    next_pix_fut = (
                        mm_pool.submit(_decode_rows_mm_cpu, _extract_lazy_rows(bins[0]), processor=eff_processor)
                        if (use_prefetch and mm_pool is not None and len(bins) > 0)
                        else None
                    )
                    for mb_idx in range(target_bins):
                        prefetched = next_pix_fut.result() if next_pix_fut is not None else None
                        next_pix_fut = (
                            mm_pool.submit(
                                _decode_rows_mm_cpu, _extract_lazy_rows(bins[mb_idx + 1]), processor=eff_processor
                            )
                            if (use_prefetch and mm_pool is not None and mb_idx + 1 < len(bins))
                            else None
                        )
                        if mb_idx < len(bins):
                            micro_batch = _slice_verl_batch(td, bins[mb_idx], **nt_classes)
                        else:
                            micro_batch = _make_dummy_micro_batch(
                                td, pad_token_id=cfg.pad_token_id, topk_k=eff_topk, **td_classes,
                            )
                        _stage_microbatch_mm_to_device(
                            micro_batch, device, processor=eff_processor, prefetched_pixels=prefetched, **nt_classes
                        )
                        del prefetched
                        sync_ctx = engine._gradient_sync_context(
                            is_last_micro_batch=(mb_idx == target_bins - 1)
                        )
                        with sync_ctx:
                            with _chunked_lm_head_scope(micro_batch):
                                loss, meta_info = engine.forward_step(
                                    micro_batch, loss_function=pear_loss_or_logits_fn, forward_only=False
                                )
                            loss.backward()
                        del loss, meta_info, micro_batch
                del td, lmask_t
            else:
                if "sample_weights" in td.keys():
                    nt_cls_fb = non_tensor_data_cls
                    if nt_cls_fb is None:
                        from tensordict.tensorclass import NonTensorData as nt_cls_fb  # type: ignore[import-not-found]
                    td["custom_loss_denom"] = nt_cls_fb(_reduce_custom_denom(local_loss_denom, device, dp_group_sig))
                _stage_microbatch_mm_to_device(td, device, processor=eff_processor, **nt_classes)
                engine.forward_backward_batch(td, loss_function=pear_loss_or_logits_fn, forward_only=False)
                del td
            fwd_bwd_s = time.monotonic() - t_fwdbwd0
            t_opt0 = time.monotonic()
            if not has_nonzero_signal:
                engine.optimizer_zero_grad()
                grad_norm = 0.0
                opt_stepped = False
            elif rung_profile.step_wise_optimizer_offload:
                mod = engine.module
                grad_norm = _clip_engine_grad_norm(mod, cfg.max_grad_norm)
                if math.isfinite(grad_norm):
                    step_wise_adamw_update(
                        mod,
                        engine.optimizer,
                        bucket_params=cfg.offload_bucket_params,
                        max_bucket_bytes=cfg.offload_bucket_bytes,
                    )
                else:
                    engine.optimizer_zero_grad()
                opt_stepped = math.isfinite(grad_norm)
            else:
                if hasattr(engine, "optimizer_step"):
                    grad_norm = float(engine.optimizer_step())
                else:
                    grad_norm = _clip_engine_grad_norm(engine.module, cfg.max_grad_norm)
                    if math.isfinite(grad_norm):
                        engine.optimizer.step()
                    else:
                        engine.optimizer_zero_grad()
                opt_stepped = math.isfinite(grad_norm)
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Nonfinite gradient norm: {grad_norm}")
            if opt_stepped and getattr(engine, "lr_scheduler", None) is not None:
                if hasattr(engine, "lr_scheduler_step"):
                    engine.lr_scheduler_step()
                else:
                    engine.lr_scheduler.step()
            opt_step_s = time.monotonic() - t_opt0

        local = {**summary, **accum, "sum_episode_reward": sum_reward}
        metrics_vec = torch.tensor([local[key] for key in _ENGINE_FIELDS], dtype=torch.float64, device=device)
        tis_vec = torch.tensor([local[key] for key in _TIS_FIELDS], dtype=torch.float64, device=device)
        if _can_reduce(dp_group_sig):
            dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM, group=dp_group_sig)
            dist.all_reduce(tis_vec, op=dist.ReduceOp.SUM, group=dp_group_sig)
        stats = dict(zip(_ENGINE_FIELDS, metrics_vec.tolist(), strict=True))
        stats.update(zip(_TIS_FIELDS, tis_vec.tolist(), strict=True))
        max_alloc_gib = 0.0
        max_resv_gib = 0.0
        if torch.cuda.is_available() and device.type == "cuda":
            mem_vec = torch.tensor(
                [
                    float(torch.cuda.max_memory_allocated(device)) / float(1024**3),
                    float(torch.cuda.max_memory_reserved(device)) / float(1024**3),
                ],
                dtype=torch.float64,
                device=device,
            )
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
            max_alloc_gib, max_resv_gib = mem_vec.tolist()
            torch.cuda.reset_peak_memory_stats(device)
        tokens = stats["tokens"]
        denom = max(1.0, tokens if tokens > 0.0 else max(1.0, stats["batch/trainable_tokens"]))
        episodes = stats["batch/valid_episodes"]
        out_metrics = {
            **_actor_metrics(stats, denom, denom, grad_norm),
            **signed_metrics,
            "critic/rewards/mean": stats["sum_episode_reward"] / max(1.0, episodes) if episodes > 0.0 else 0.0,
            **{key: stats[key] for key in _BATCH_FIELDS},
            "optimizer_stepped": 1.0 if opt_stepped else 0.0,
            "timing_s/prep_batch": round(prep_batch_s, 3),
            "timing_s/fwd_bwd": round(fwd_bwd_s, 3),
            "timing_s/opt_step": round(opt_step_s, 3),
            "timing_s/dp_bins_local": float(dp_bins_local),
            "timing_s/dp_bins_max": float(dp_bins_max),
        }
        if max_alloc_gib > 0.0 or max_resv_gib > 0.0:
            out_metrics["perf/max_memory_allocated_gib"] = round(max_alloc_gib, 3)
            out_metrics["perf/max_memory_reserved_gib"] = round(max_resv_gib, 3)
        return out_metrics

    return train_step_fn


def _clip_engine_grad_norm(module: torch.nn.Module, max_grad_norm: float) -> float:
    if max_grad_norm <= 0.0:
        return _compute_grad_norm(module, 0.0)
    try:
        from torch.distributed.fsdp import FSDPModule  # type: ignore[attr-defined]

        if isinstance(module, FSDPModule):
            from verl.utils.fsdp_utils import fsdp2_clip_grad_norm_  # type: ignore[import-not-found]

            gn = fsdp2_clip_grad_norm_(module.parameters(), max_norm=float(max_grad_norm))
            if hasattr(gn, "full_tensor"):
                gn = gn.full_tensor()
            return float(gn.item() if isinstance(gn, torch.Tensor) else gn)
    except ImportError:
        pass
    return _compute_grad_norm(module, max_grad_norm)


def build_verl_train_step_fn(
    cfg: VerlTrainStepConfig,
    *,
    model: torch.nn.Module | None,
    optimizer: torch.optim.Optimizer | None,
    lr_scheduler: Any | None = None,
    forward_logprobs_fn: Callable[
        [torch.nn.Module, Mapping[str, Any]],
        torch.Tensor | tuple[torch.Tensor, torch.Tensor | None],
    ]
    | None = None,
    verl_engine: Any | None = None,
    processor: Any | None = None,
) -> Callable[[ReservationV1, Sequence[Any], RungProfile], dict[str, float]]:
    """Build a fail-closed FSDP2 + PEAR microbatched ``train_step_fn`` for ``NoRayTrainer``.

    When ``verl_engine`` (``verl.workers.engine.fsdp.FSDPEngineWithLMHead``) is supplied,
    delegates to ``build_verl_engine_train_step_fn`` with Ulysses SP + jagged removal of padding
    + multimodal inputs. When ``verl_engine`` is None (CPU unit tests or custom ``forward_logprobs_fn``),
    enforces ``require_verl_engine=False`` and uses chunked logsumexp rather than full-vocab FP32 softmax.
    """
    if verl_engine is not None:
        return build_verl_engine_train_step_fn(verl_engine, cfg, processor=processor)
    if cfg.require_verl_engine:
        raise ValueError("require_verl_engine=True requires a non-None verl_engine (FSDPEngineWithLMHead)")
    if model is None:
        raise ValueError("build_verl_train_step_fn requires a non-None model")
    if optimizer is None:
        raise ValueError("build_verl_train_step_fn requires a non-None optimizer")
    if cfg.micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {cfg.micro_batch_size}")
    _resolve_loss_mode(cfg)

    logprob_fn = (
        forward_logprobs_fn
        if forward_logprobs_fn is not None
        else (lambda m, mb: _default_forward_logprobs(m, mb, chunk_size=cfg.logit_chunk_size))
    )

    def _model_device() -> torch.device:
        for p in model.parameters():
            return p.device
        return torch.device("cpu")

    base_cfg = cfg

    def train_step_fn(
        reservation: ReservationV1,
        group_batches: Sequence[Any],
        rung_profile: RungProfile,
    ) -> dict[str, float]:
        settings = getattr(reservation, "train_step_config", None)
        cfg = replace(base_cfg, **settings) if settings else base_cfg
        batch, total_samples, valid_samples, total_tokens = _prepare_train_batch(
            group_batches, cfg, rung_profile, model, processor
        )
        _check_trainable_batch(batch, total_samples, valid_samples, total_tokens)
        advantages_1d, sample_weights, local_loss_denom = _training_weights(batch, cfg)
        advantages, signed_metrics = apply_signed_rebalance(
            advantages_1d,
            batch["response_mask"],
            batch.get("repetition_mask"),
            kappa=cfg.signed_mask_kappa,
            min_scale=cfg.signed_min_scale,
            max_scale=cfg.signed_max_scale,
            row_weights=sample_weights,
        )
        eff_loss_denom = local_loss_denom if sample_weights is not None else total_tokens

        device = _model_device()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        mb_size = max(1, int(cfg.micro_batch_size))
        num_mbs = (total_samples + mb_size - 1) // mb_size

        accum = dict.fromkeys((*_LOSS_FIELDS, *_TIS_FIELDS), 0.0)

        for mb_idx in range(num_mbs):
            lo = mb_idx * mb_size
            hi = min(total_samples, lo + mb_size)
            mb = {
                key: batch[key][lo:hi].to(device=device)
                for key in ("input_ids", "attention_mask", "response_mask", "old_log_probs", "topk_ids", "topk_log_probs")
            }
            mb["advantages"] = advantages[lo:hi].to(device=device)
            mb.update((key, batch[key][lo:hi]) for key in ("multi_modal_inputs", "multi_modal_bytes"))
            mb_mask = mb["response_mask"]
            mb_tok_count = float(mb_mask.sum().item())
            if mb_tok_count <= 0.0:
                continue

            sync_ctx = (
                model.no_sync()
                if (
                    not rung_profile.per_microbatch_reduce_scatter
                    and float(batch["response_mask"][hi:].sum().item()) > 0.0
                    and hasattr(model, "no_sync")
                )
                else contextlib.nullcontext()
            )
            with sync_ctx:
                lp_out = logprob_fn(model, mb)
                if isinstance(lp_out, tuple):
                    actor_lp, actor_topk_lp = lp_out
                else:
                    actor_lp, actor_topk_lp = lp_out, None

                loss_mb, mb_stats = _compute_pear_loss_and_metrics(
                    actor_lp=actor_lp,
                    old_lp=mb["old_log_probs"],
                    advantages=mb["advantages"] if mb["advantages"].ndim == 2 else mb["advantages"].unsqueeze(-1),
                    response_mask=mb_mask,
                    cfg=cfg,
                    loss_denom=eff_loss_denom,
                    dp_size=1,
                    actor_topk_lp=actor_topk_lp,
                    old_topk_lp=mb["topk_log_probs"],
                    loss_weights=(
                        sample_weights[lo:hi].to(device=device).unsqueeze(-1)
                        if sample_weights is not None
                        else None
                    ),
                )
                loss_mb.backward()

            _accumulate_stats(accum, mb_stats)

        has_nonzero_signal = (advantages.numel() > 0 and float(advantages.abs().max().item()) > 0.0) or float(cfg.kl_coef) > 0.0
        if not has_nonzero_signal:
            optimizer.zero_grad(set_to_none=True)
            grad_norm = 0.0
            opt_stepped = False
        else:
            grad_norm = _compute_grad_norm(model, cfg.max_grad_norm)
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Nonfinite gradient norm: {grad_norm}")
            opt_stepped = True

            if rung_profile.step_wise_optimizer_offload:
                step_wise_adamw_update(
                    model,
                    optimizer,
                    bucket_params=cfg.offload_bucket_params,
                    max_bucket_bytes=cfg.offload_bucket_bytes,
                )
            else:
                optimizer.step()

            if lr_scheduler is not None:
                lr_scheduler.step()

        summary, mean_reward, _ = _batch_metrics(batch, total_samples, valid_samples, total_tokens)
        return {
            **_actor_metrics(accum, total_tokens, total_tokens, grad_norm),
            **signed_metrics,
            "critic/rewards/mean": mean_reward,
            **summary,
            "optimizer_stepped": 1.0 if opt_stepped else 0.0,
        }

    return train_step_fn
