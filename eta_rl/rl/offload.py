"""Byte-bounded streaming AdamW update for memory-efficient FSDP2 training."""

from __future__ import annotations

import torch
from torch.distributed.tensor import DTensor

_MOMENTS: tuple[str, ...] = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")


def _move_moments(optimizer: torch.optim.Optimizer, device: str | torch.device) -> None:
    for state in optimizer.state.values():
        for key in _MOMENTS:
            if key in state:
                state[key] = state[key].to(device=device)


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _update_bucket(
    optimizer: torch.optim.AdamW,
    group: dict,
    params: list[torch.nn.Parameter],
) -> None:
    optimizer.param_groups = [dict(group, params=params)]
    try:
        for param in params:
            state = optimizer.state[param]
            keys = (*_MOMENTS, "step") if group.get("fused") or group.get("capturable") else _MOMENTS
            for key in keys:
                if key in state:
                    state[key] = state[key].to(device=param.device)
        optimizer.step()
    finally:
        for param in params:
            state = optimizer.state[param]
            for key in (*_MOMENTS, "step"):
                if key in state:
                    state[key] = state[key].cpu()


def _update_large_shard(
    optimizer: torch.optim.AdamW,
    group: dict,
    param: torch.nn.Parameter,
    elements: int,
) -> None:
    # AdamW is elementwise apart from its step counter. Stream contiguous
    # local views with the same incoming counter for every slice.
    weight, grad = _local(param), _local(param.grad)
    if not weight.is_contiguous() or not grad.is_contiguous():
        raise ValueError("Byte-bounded AdamW requires contiguous oversized shards")
    state = optimizer.state[param]
    moments = _MOMENTS if group.get("amsgrad") else _MOMENTS[:2]
    incoming_step = state.get("step")
    if incoming_step is None:
        state.update((key, torch.zeros_like(param, device="cpu")) for key in moments)
    next_step: torch.Tensor | None = None
    for offset in range(0, max(1, weight.numel()), elements):
        window = slice(offset, offset + elements)
        piece = torch.nn.Parameter(weight.view(-1)[window])
        piece.grad = grad.view(-1)[window]
        views = {key: _local(state[key]).view(-1)[window] for key in moments}
        optimizer.state[piece] = dict(views)
        if incoming_step is not None:
            optimizer.state[piece]["step"] = incoming_step.clone()
        else:
            dtype = (
                torch.float64
                if torch.get_default_dtype() == torch.float64 and not group.get("fused")
                else torch.float32
            )
            optimizer.state[piece]["step"] = torch.zeros((), dtype=dtype)
        try:
            _update_bucket(optimizer, group, [piece])
            updated = optimizer.state[piece]
            for key, view in views.items():
                view.copy_(updated[key])
            next_step = updated["step"]
        finally:
            del optimizer.state[piece]
    if next_step is not None:
        optimizer.state[param] = (
            {**state, "step": next_step}
            if incoming_step is not None
            else {"step": next_step, **state}
        )


@torch.no_grad()
def step_wise_adamw_update(
    model: torch.nn.Module | None,
    optimizer: torch.optim.Optimizer,
    bucket_params: int = 64,
    *,
    max_bucket_params: int | None = None,
    max_bucket_bytes: int = 256 * 1024 * 1024,
) -> None:
    """Stream native AdamW moments with bounded device residency."""
    if type(optimizer) is not torch.optim.AdamW:
        raise TypeError("Step-wise optimizer offload requires torch.optim.AdamW")
    limit = bucket_params if max_bucket_params is None else max_bucket_params
    if limit < 1 or max_bucket_bytes < 1:
        raise ValueError("AdamW bucket limits must be positive")
    groups = optimizer.param_groups
    if model is not None:
        model_params = set(model.parameters())
        if any(param not in model_params for group in groups for param in group["params"]):
            raise ValueError("Optimizer contains parameters outside the model")
    if any(group.get("differentiable") for group in groups):
        raise ValueError("Step-wise offload does not support differentiable AdamW")
    if optimizer._optimizer_step_pre_hooks or optimizer._optimizer_step_post_hooks:
        raise ValueError("Step-wise offload does not support optimizer step hooks")

    _move_moments(optimizer, "cpu")
    try:
        for group in groups:
            bucket: list[torch.nn.Parameter] = []
            bucket_bytes = 0
            moment_count = 3 if group.get("amsgrad") else 2
            for param in group["params"]:
                if param.grad is None:
                    continue
                bytes_per_element = param.element_size() * moment_count
                # Use the maximum shard size so ranks group the same parameters.
                elements = param.numel()
                if isinstance(param, DTensor) and param.placements[0].is_shard(0):
                    rows = (param.shape[0] + param.device_mesh.size() - 1) // param.device_mesh.size()
                    elements = rows * (elements // max(1, param.shape[0]))
                size = elements * bytes_per_element
                if bucket and (len(bucket) >= limit or bucket_bytes + size > max_bucket_bytes):
                    _update_bucket(optimizer, group, bucket)
                    bucket, bucket_bytes = [], 0
                if size > max_bucket_bytes:
                    slice_elements = max_bucket_bytes // bytes_per_element
                    if not slice_elements:
                        raise ValueError("AdamW bucket cannot hold one element's moments")
                    _update_large_shard(optimizer, group, param, slice_elements)
                else:
                    bucket.append(param)
                    bucket_bytes += size
            if bucket:
                _update_bucket(optimizer, group, bucket)
    finally:
        optimizer.param_groups = groups
