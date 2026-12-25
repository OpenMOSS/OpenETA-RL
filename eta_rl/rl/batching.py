"""Sparse PPO reconstruction and CPU-side verl micro-batch preparation."""

from __future__ import annotations

import inspect
import io
import json
import logging
import struct
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load as safetensors_load_bytes
from safetensors.torch import save as safetensors_save_bytes

from eta_rl.contracts.stats import is_infra_episode
from eta_rl.rl.config import TrainMemoryConfig as RungProfile
from eta_rl.rl.pear_loss import VerlTrainStepConfig
from eta_rl.rl.trajectory_records import (
    DEFAULT_TOPK,
    SparseTrajectoryInput,
    UnpackedTrajectory,
    load_sparse_group_safetensors,
    pack_sparse_group_tensors,
    unpack_sparse_group_tensors,
)

logger = logging.getLogger("eta_rl.noray.verl_train_step")


def _tensor_items(inputs: Mapping[str, Any]) -> Iterator[tuple[str, torch.Tensor]]:
    return ((str(k), v) for k, v in inputs.items() if isinstance(v, torch.Tensor))


def encode_multi_modal_inputs(mm_inputs: Mapping[str, Any] | None) -> bytes:
    """Serialize multimodal tensor inputs (e.g. ``pixel_values``, ``image_grid_thw``) to safetensors bytes."""
    tensors = {k: v.detach().cpu().contiguous() for k, v in _tensor_items(mm_inputs or {})}
    return safetensors_save_bytes(tensors) if tensors else b""


def _looks_like_safetensors(raw: bytes) -> bool:
    if len(raw) < 10:
        return False
    header_len = struct.unpack("<Q", raw[:8])[0]
    return 0 < header_len <= len(raw) - 8 and raw[8 : 9] == b"{"


_ETA_MM_MAGIC = b"ETAMM01\x00"
_PIXEL_KEYS = ("pixel_values", "pixel_values_videos")


def decode_multi_modal_images(raw: bytes) -> dict[str, list[Any]] | None:
    """Decode ``ETAMM01`` PNG-packed ``multi_modal_bytes`` back into ``{'images': [PIL.Image, ...]}``."""
    if not raw.startswith(_ETA_MM_MAGIC) or len(raw) < len(_ETA_MM_MAGIC) + 4:
        return None
    offset = len(_ETA_MM_MAGIC)
    (count,) = struct.unpack_from("<I", raw, offset)
    offset += 4
    if count == 0:
        return None
    from PIL import Image  # type: ignore[import-not-found]

    images: list[Any] = []
    for _ in range(count):
        if offset + 4 > len(raw):
            return None
        (blob_len,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        if offset + blob_len > len(raw):
            return None
        blob = raw[offset : offset + blob_len]
        offset += blob_len
        with Image.open(io.BytesIO(blob)) as pil_img:
            rgb = pil_img.convert("RGB")
            rgb.load()
            images.append(rgb)
    return {"images": images} if images else None


def _compute_sample_multi_modal_inputs(
    input_ids_1d: torch.Tensor,
    mm_images: Mapping[str, Any] | None,
    *,
    processor: Any = None,
) -> dict[str, torch.Tensor]:
    """Build processor multimodal tensors (``pixel_values``, ``image_grid_thw``) from decoded images."""
    if not mm_images:
        return {}
    if processor is None:
        raise ValueError("Cannot compute multimodal inputs from decoded images when processor is None")
    try:
        compute_multi_modal_inputs = None  # optional VLM processor hook  # type: ignore[import-not-found]

        return compute_multi_modal_inputs(processor, input_ids_1d.unsqueeze(0), dict(mm_images))
    except ImportError:
        pass
    images = mm_images.get("images")
    if not images:
        return {}
    tok = getattr(processor, "tokenizer", None)
    current_text = tok.decode(input_ids_1d, skip_special_tokens=True) if tok is not None else ""
    proc_out = processor(text=[current_text], images=images, return_tensors="pt", do_sample_frames=False)
    if hasattr(proc_out, "convert_to_tensors"):
        proc_out = proc_out.convert_to_tensors("pt")
    mm_inputs = dict(proc_out)
    mm_inputs.pop("input_ids", None)
    mm_inputs.pop("attention_mask", None)
    image_grid_thw = mm_inputs.get("image_grid_thw")
    if image_grid_thw is not None and isinstance(image_grid_thw, torch.Tensor):
        mm_inputs["images_seqlens"] = torch.repeat_interleave(
            image_grid_thw[:, 1] * image_grid_thw[:, 2], image_grid_thw[:, 0]
        )
    return dict(_tensor_items(mm_inputs))


def decode_multi_modal_inputs(raw: bytes) -> dict[str, torch.Tensor] | None:
    """Decode ``multi_modal_bytes`` back into tensor inputs when serialized as safetensors or torch archive."""
    if not raw or raw.startswith(_ETA_MM_MAGIC):
        return None
    if _looks_like_safetensors(raw):
        return dict(_tensor_items(safetensors_load_bytes(raw))) or None
    if raw[:2] == b"PK":
        loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if isinstance(loaded, Mapping):
            return dict(_tensor_items(loaded)) or None
    return None


def collate_multi_modal_inputs(
    batch_items: Sequence[Mapping[str, torch.Tensor] | None],
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Concatenate per-sample ``multi_modal_inputs`` dicts along dim 0 for model forward."""
    collected: dict[str, list[torch.Tensor]] = {}
    for item in batch_items:
        for key, value in _tensor_items(item or {}):
            collected.setdefault(key, []).append(value)
    out: dict[str, torch.Tensor] = {}
    for key, values in collected.items():
        tensor = torch.cat(values, dim=0)
        out[key] = tensor.to(device=device) if device is not None else tensor
    return out


def _flatten_group_entries(
    group_batches: Sequence[Any],
    *,
    ulysses_sp: int = 8,
) -> list[dict[str, Any]]:
    """Resolve ``NoRayTrainer`` DP partitions or a flat list of group dicts."""
    if not group_batches:
        return []
    first = group_batches[0]
    if isinstance(first, (list, tuple)):
        if dist.is_available() and dist.is_initialized() and len(group_batches) > 1:
            dp_rank = (dist.get_rank() // max(1, int(ulysses_sp))) % len(group_batches)
            return [dict(entry) for entry in group_batches[dp_rank]]
        flat: list[dict[str, Any]] = []
        for partition in group_batches:
            flat.extend(dict(entry) for entry in partition)
        return flat
    return [dict(entry) for entry in group_batches]


def _load_entry_trajectories_and_meta(
    entry: Mapping[str, Any],
    *,
    topk_k: int,
) -> tuple[list[UnpackedTrajectory], list[float], list[float]]:
    """Decode one group entry from disk safetensors or in-memory trajectory objects."""
    meta: dict[str, Any] = dict(entry)
    idx_path_raw = entry.get("idx_path")
    if idx_path_raw and ("rewards" not in meta or "is_infra" not in meta):
        idx_path = Path(str(idx_path_raw))
        if idx_path.is_file():
            disk_meta = json.loads(idx_path.read_text(encoding="utf-8"))
            for key in ("rewards", "is_infra"):
                if key not in meta and key in disk_meta:
                    meta[key] = disk_meta[key]

    trajectories_raw = entry.get("trajectories")
    if trajectories_raw is not None:
        trajs: list[UnpackedTrajectory] = []
        sparse_inputs: list[SparseTrajectoryInput] = []
        for item in trajectories_raw:
            if isinstance(item, UnpackedTrajectory):
                trajs.append(item)
            elif isinstance(item, SparseTrajectoryInput):
                sparse_inputs.append(item)
            else:
                raise TypeError(f"Unsupported trajectory object: {type(item).__name__}")
        if sparse_inputs:
            if trajs:
                raise ValueError("Cannot mix UnpackedTrajectory and SparseTrajectoryInput in one group")
            trajs = unpack_sparse_group_tensors(
                pack_sparse_group_tensors(sparse_inputs, topk=topk_k)
            )
            if "rewards" not in meta:
                meta["rewards"] = [float(t.reward) for t in sparse_inputs]
            if "is_infra" not in meta:
                meta["is_infra"] = [float(t.is_infra) for t in sparse_inputs]
    else:
        payload_path = entry.get("payload_path")
        if not payload_path:
            raise ValueError(f"Group entry {entry.get('group_uid')!r} missing payload_path")
        trajs = load_sparse_group_safetensors(Path(str(payload_path)))

    n_traj = len(trajs)
    rewards_raw = meta.get("rewards")
    if rewards_raw is None:
        raise ValueError(f"Group entry {entry.get('group_uid')!r} missing rewards metadata")
    rewards = [float(r) for r in rewards_raw]
    if len(rewards) != n_traj:
        raise ValueError(f"rewards count {len(rewards)} != trajectory count {n_traj}")

    infra_raw = meta.get("is_infra")
    is_infra = [0.0] * n_traj if infra_raw is None else [float(x) for x in infra_raw]
    if len(is_infra) != n_traj:
        raise ValueError(f"is_infra count {len(is_infra)} != trajectory count {n_traj}")

    return trajs, rewards, is_infra


def _allocate_padded_batch(
    size: int, length: int, topk: int, pad_id: int, *, dummy: bool = False, ragged_topk: bool = False,
) -> dict[str, Any]:
    shape = (size, length)
    initialize_dummy_fields = torch.ones if dummy else torch.zeros
    topk_fields = (
        dict(resolved_topk=topk, ragged_topk_ids=[None] * size, ragged_topk_log_probs=[None] * size)
        if ragged_topk else {
            "topk_ids": torch.zeros((*shape, topk), dtype=torch.int32),
            "topk_log_probs": torch.zeros((*shape, topk), dtype=torch.bfloat16),
        }
    )
    return {
        "input_ids": torch.full(shape, int(pad_id), dtype=torch.long) if size else torch.zeros(shape, dtype=torch.long),
        "attention_mask": initialize_dummy_fields(shape, dtype=torch.long),
        "response_mask": torch.zeros(shape, dtype=torch.float32),
        "repetition_mask": torch.zeros(shape, dtype=torch.float32),
        "old_log_probs": torch.zeros(shape, dtype=torch.float32),
        "rewards": torch.zeros(size, dtype=torch.float32),
        "is_infra": initialize_dummy_fields(size, dtype=torch.float32),
        "valid_mask": torch.zeros(size, dtype=torch.bool),
        **{key: torch.zeros(size, dtype=torch.long) for key in (
            "group_ids", "episode_ids", "chain_ids",
        )},
        "prompt_lens": initialize_dummy_fields(size, dtype=torch.long),
        "response_lens": torch.zeros(size, dtype=torch.long),
        **topk_fields,
        "multi_modal_bytes": [b""] if dummy else [],
        "multi_modal_inputs": [{}] if dummy else [],
    }


def _make_empty_dp_batch(batch: Mapping[str, Any], cfg: VerlTrainStepConfig) -> dict[str, Any]:
    ragged = "resolved_topk" in batch
    topk = batch["resolved_topk"] if ragged else batch["topk_ids"].shape[-1]
    return _allocate_padded_batch(1, 1, topk, cfg.pad_token_id, dummy=True, ragged_topk=ragged)


def reconstruct_sparse_ppo_batch(
    group_batches: Sequence[Any],
    *,
    pad_token_id: int = 0,
    topk_k: int = DEFAULT_TOPK,
    ulysses_sp: int = 8,
    max_seq_len_cap: int | None = None,
    strict_seq_len_cap: bool = False,
    vocab_size: int = 0,
    ragged_topk: bool = False,
    lazy_pixels: bool = False,
) -> dict[str, Any]:
    """Reconstruct padded [B, T] tensors and dense or response-only top-K values from sparse groups.

    Response token r sits at prompt_len + r. Invalid rows contribute zero response
    mask, and over-cap rows become one-token dummies before allocation.
    """
    entries = _flatten_group_entries(group_batches, ulysses_sp=ulysses_sp)
    records: list[tuple[int, int, int, UnpackedTrajectory | None, float, float, bool]] = []
    nonfinite_ep_ids: set[int] = set()
    max_seq_len = 0
    resolved_topk = 0

    for group_idx, entry in enumerate(entries):
        trajs, rewards, infra_flags = _load_entry_trajectories_and_meta(entry, topk_k=topk_k)
        for traj, rew, inf in zip(trajs, rewards, infra_flags, strict=True):
            p_len = int(traj.prompt_ids.numel())
            r_len = int(traj.response_ids.numel())
            if p_len < 1:
                raise ValueError("Trajectory prompt_ids must be non-empty")
            if int(traj.response_mask.numel()) != r_len:
                raise ValueError(
                    f"Trajectory response_mask length {int(traj.response_mask.numel())} != r_len {r_len}"
                )
            if int(traj.rollout_log_probs.numel()) != r_len:
                raise ValueError(
                    f"Trajectory rollout_log_probs length {int(traj.rollout_log_probs.numel())} != r_len {r_len}"
                )
            if int(traj.topk_ids.shape[0]) != r_len or int(traj.topk_log_probs.shape[0]) != r_len:
                raise ValueError("Trajectory topk rows mismatch response_ids length")
            ep_idx = int(getattr(traj, "episode_idx", 0))
            ch_idx = int(getattr(traj, "chain_idx", 0))
            if ep_idx < 0 or ep_idx >= 65536:
                raise ValueError(f"Trajectory episode_idx={ep_idx} out of [0, 65536) range")
            if ch_idx < 0:
                raise ValueError(f"Trajectory chain_idx={ch_idx} must be >= 0")
            if traj.topk_ids.ndim == 2 and traj.topk_ids.shape[1] > 0:
                resolved_topk = max(resolved_topk, int(traj.topk_ids.shape[1]))

            seq_len = p_len + r_len
            ep_id = group_idx * 65536 + ep_idx
            if max_seq_len_cap is not None and seq_len > int(max_seq_len_cap):
                if strict_seq_len_cap:
                    raise ValueError(
                        f"Trajectory sequence length {seq_len} exceeds max_seq_len_cap={max_seq_len_cap}"
                    )
                # Replace over-context row with 1-token dummy pre-allocation so dense [M, L, K] cannot OOM.
                records.append((group_idx, ep_id, ch_idx, None, rew, 1.0, False))
                max_seq_len = max(max_seq_len, 1)
                continue

            active_mask = traj.response_mask > 0
            has_trainable = (r_len > 0) and bool(active_mask.any().item())
            active_tk_lp = traj.topk_log_probs[active_mask] if has_trainable else None
            if vocab_size and active_tk_lp is not None:
                tk_ids = traj.topk_ids[active_mask].numpy()[np.isfinite(active_tk_lp.float().numpy())]
                if (tk_ids < 0).any() or (tk_ids >= vocab_size).any():
                    raise ValueError(f"Active top-K token ID outside vocabulary [0, {vocab_size})")
            has_nonfinite_lp = has_trainable and (
                not bool(torch.isfinite(traj.rollout_log_probs[active_mask]).all().item())
                # -inf is legal top-K padding; NaN/+inf poison exp() in PEAR score-centering.
                or bool((torch.isnan(active_tk_lp) | torch.isposinf(active_tk_lp)).any().item())
            )
            if has_nonfinite_lp:
                logger.warning(
                    "Quarantining episode ep_id=%d (group=%s, ch=%d): non-finite active logprobs",
                    ep_id,
                    entry.get("group_uid"),
                    ch_idx,
                )
                nonfinite_ep_ids.add(ep_id)
                records.append((group_idx, ep_id, ch_idx, None, rew, 1.0, False))
                max_seq_len = max(max_seq_len, 1)
                continue

            bad = is_infra_episode(rew, inf > 0.0)
            is_valid = (not bad) and has_trainable
            records.append((group_idx, ep_id, ch_idx, traj, rew, 1.0 if bad else 0.0, is_valid))
            max_seq_len = max(max_seq_len, seq_len)

    if nonfinite_ep_ids:
        records = [
            (g_idx, ep_id, ch_idx, None, rew, 1.0, False)
            if ep_id in nonfinite_ep_ids
            else (g_idx, ep_id, ch_idx, tr, rew, inf_f, is_val)
            for g_idx, ep_id, ch_idx, tr, rew, inf_f, is_val in records
        ]
        max_seq_len = max(
            (
                1 if tr is None else int(tr.prompt_ids.numel()) + int(tr.response_ids.numel())
                for _, _, _, tr, _, _, _ in records
            ),
            default=0,
        )
    if resolved_topk <= 0:
        resolved_topk = int(topk_k)

    batch = _allocate_padded_batch(len(records), max_seq_len, resolved_topk, pad_token_id, ragged_topk=ragged_topk)

    for b, (g_idx, ep_id, ch_idx, traj, rew, inf_flag, is_valid) in enumerate(records):
        batch["rewards"][b] = float(rew)
        batch["is_infra"][b] = float(inf_flag)
        batch["valid_mask"][b] = bool(is_valid)
        batch["group_ids"][b] = int(g_idx)
        batch["episode_ids"][b] = int(ep_id)
        batch["chain_ids"][b] = int(ch_idx)

        if traj is None:
            batch["attention_mask"][b, 0] = 1
            batch["prompt_lens"][b] = 1
            batch["multi_modal_bytes"].append(b"")
            batch["multi_modal_inputs"].append({})
            continue

        p_len = int(traj.prompt_ids.numel())
        r_len = int(traj.response_ids.numel())
        seq_len = p_len + r_len

        batch["input_ids"][b, :p_len] = traj.prompt_ids.to(dtype=torch.long)
        if r_len > 0:
            batch["input_ids"][b, p_len:seq_len] = traj.response_ids.to(dtype=torch.long)
        batch["attention_mask"][b, :seq_len] = 1
        batch["prompt_lens"][b] = p_len
        batch["response_lens"][b] = r_len

        mm_raw = bytes(getattr(traj, "multi_modal_bytes", b"") or b"")
        batch["multi_modal_bytes"].append(mm_raw)
        batch["multi_modal_inputs"].append(None if lazy_pixels else decode_multi_modal_inputs(mm_raw))

        if is_valid and r_len > 0:
            rmask = (traj.response_mask > 0).to(dtype=torch.float32)
            batch["response_mask"][b, p_len:seq_len] = rmask
            rep_raw = getattr(traj, "repetition_mask", None)
            if rep_raw is not None:
                if int(rep_raw.numel()) != r_len:
                    raise ValueError(
                        f"Trajectory repetition_mask length {int(rep_raw.numel())} != r_len {r_len}"
                    )
                batch["repetition_mask"][b, p_len:seq_len] = (rep_raw > 0).to(dtype=torch.float32) * rmask
            batch["old_log_probs"][b, p_len:seq_len] = traj.rollout_log_probs.to(dtype=torch.float32) * rmask
            k_cols = min(resolved_topk, int(traj.topk_ids.shape[1]))
            active_bool = rmask.bool().unsqueeze(-1)
            if ragged_topk:
                ids = batch["ragged_topk_ids"][b] = torch.zeros((r_len, resolved_topk), dtype=torch.int32)
                lp = batch["ragged_topk_log_probs"][b] = torch.zeros((r_len, resolved_topk), dtype=torch.bfloat16)
            else:
                ids = batch["topk_ids"][b, p_len:seq_len]
                lp = batch["topk_log_probs"][b, p_len:seq_len]
            ids[:, :k_cols] = torch.where(
                active_bool,
                traj.topk_ids[:, :k_cols].to(dtype=torch.int32),
                torch.zeros((r_len, k_cols), dtype=torch.int32),
            )
            lp[:, :k_cols] = torch.where(
                active_bool,
                traj.topk_log_probs[:, :k_cols].to(dtype=torch.bfloat16),
                torch.zeros((r_len, k_cols), dtype=torch.bfloat16),
            )
            if k_cols < resolved_topk:
                lp[:, k_cols:] = torch.where(active_bool, float("-inf"), 0.0)

    return batch


def _compute_sample_position_ids(
    input_ids_1d: torch.Tensor,
    mm_inputs: Mapping[str, torch.Tensor] | None,
    *,
    processor: Any = None,
) -> torch.Tensor:
    seq_len = int(input_ids_1d.numel())
    if processor is not None and hasattr(processor, "get_rope_index"):
        attn = torch.ones((1, seq_len), dtype=torch.long, device=input_ids_1d.device)
        mm_dict = dict(mm_inputs) if mm_inputs else {}
        if "mm_token_type_ids" in mm_dict:
            sig_params = inspect.signature(processor.get_rope_index).parameters
            if "mm_token_type_ids" not in sig_params and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            ):
                mm_dict.pop("mm_token_type_ids", None)
        try:
            compute_position_ids = None  # optional VLM position-id hook  # type: ignore[import-not-found]

            pos = compute_position_ids(processor, input_ids_1d.unsqueeze(0), attn, mm_dict)
            return pos.squeeze(0)
        except ImportError:
            if not mm_dict:
                pos_1d = torch.arange(seq_len, dtype=torch.long, device=input_ids_1d.device)
                return pos_1d.unsqueeze(0).expand(4, seq_len).contiguous()
            mm_kwargs: dict[str, Any] = {
                "image_grid_thw": mm_dict.get("image_grid_thw"),
                "video_grid_thw": mm_dict.get("video_grid_thw"),
            }
            if mm_dict.pop("mm_token_type_ids", None) is not None:
                mm_tt = torch.zeros((1, seq_len), dtype=torch.long, device=input_ids_1d.device)
                img_id = getattr(processor, "image_token_id", None)
                vid_id = getattr(processor, "video_token_id", None)
                if img_id is not None:
                    mm_tt[0][input_ids_1d == int(img_id)] = 1
                if vid_id is not None:
                    mm_tt[0][input_ids_1d == int(vid_id)] = 2
                mm_kwargs["mm_token_type_ids"] = mm_tt
            vision_pos, _ = processor.get_rope_index(
                input_ids=input_ids_1d.unsqueeze(0),
                attention_mask=attn,
                **mm_kwargs,
            )
            vision_pos = vision_pos.transpose(0, 1)
            text_pos = torch.arange(seq_len, dtype=torch.long, device=input_ids_1d.device).view(1, 1, seq_len)
            return torch.cat((text_pos, vision_pos), dim=1).squeeze(0)
    return torch.arange(seq_len, dtype=torch.long, device=input_ids_1d.device)


def _pack_jagged_position_ids(pos_list: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pack 1D ``(L_i,)`` or 2D mRoPE ``(4, L_i)`` position tensors into a jagged NestedTensor."""
    if not pos_list:
        return torch.nested.as_nested_tensor([], layout=torch.jagged)
    if pos_list[0].dim() == 2:
        packed = torch.cat(list(pos_list), dim=1)
        lengths = torch.tensor([int(p.shape[1]) for p in pos_list], dtype=torch.long, device=packed.device)
        offsets = torch.zeros((len(pos_list) + 1,), dtype=torch.long, device=packed.device)
        torch.cumsum(lengths, dim=0, out=offsets[1:])
        nt = torch.nested.nested_tensor_from_jagged(packed, offsets=offsets, jagged_dim=2)
        nt._ragged_idx = 2
        return nt
    return torch.nested.as_nested_tensor(list(pos_list), layout=torch.jagged)


_KNOWN_VISION_PLACEHOLDER_TOKEN_IDS: tuple[int, ...] = (151655, 248056)


def _resolve_processor_image_token_id(processor: Any) -> int | None:
    if processor is None:
        return None
    tok_id = getattr(processor, "image_token_id", None)
    if tok_id is None:
        tok_id = getattr(getattr(processor, "tokenizer", None), "image_token_id", None)
    return int(tok_id) if tok_id is not None else None


def _validate_vlm_sample_eligibility(
    ids_i: torch.Tensor,
    mm_i: Mapping[str, Any] | None,
    *,
    processor: Any,
    max_ctx: int,
) -> bool:
    """Return False if trajectory exceeds context or fails ``qwen3_5`` image token/feature parity."""
    if int(ids_i.numel()) > int(max_ctx):
        return False
    has_pixels = bool(mm_i and ("pixel_values" in mm_i or mm_i.get("_lazy_mm_bytes")))
    image_token_id = _resolve_processor_image_token_id(processor)
    if image_token_id is None:
        if not has_pixels and int(ids_i.numel()) > 0:
            for vis_tok_id in _KNOWN_VISION_PLACEHOLDER_TOKEN_IDS:
                if bool((ids_i == vis_tok_id).any().item()):
                    return False
        return True
    n_img_tok = int((ids_i == int(image_token_id)).sum().item())
    n_feat = 0
    if mm_i and "image_grid_thw" in mm_i and isinstance(mm_i["image_grid_thw"], torch.Tensor):
        thw = mm_i["image_grid_thw"]
        if thw.numel() > 0:
            thw_2d = thw.reshape(-1, 3)
            merge = int(getattr(getattr(processor, "image_processor", None), "merge_size", 2) or 2)
            n_feat = int((thw_2d[:, 0] * thw_2d[:, 1] * thw_2d[:, 2]).sum().item()) // max(1, merge * merge)
    elif has_pixels:
        n_feat = n_img_tok
    if n_img_tok > 0 or n_feat > 0:
        if not has_pixels or n_img_tok != n_feat:
            return False
    return True


_PNG_SIG_IHDR = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"


def _resolve_smart_resize():
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        return smart_resize
    except Exception:
        return None


def _decode_row_images_header_only(
    ids: torch.Tensor, raw: bytes, processor: Any
) -> dict[str, Any] | None:
    """Fast header-only VLM metadata validation for PNG-packed ``ETAMM01`` blobs (avoids double decode)."""
    if not raw or not raw.startswith(_ETA_MM_MAGIC) or len(raw) < len(_ETA_MM_MAGIC) + 4:
        return None
    ip = getattr(processor, "image_processor", None)
    if getattr(ip, "do_resize", True) is False:
        return None
    patch_size = getattr(ip, "patch_size", None)
    merge_size = getattr(ip, "merge_size", None)
    raw_size = getattr(ip, "size", None)
    size_cfg = raw_size if isinstance(raw_size, Mapping) else {}
    min_pix = size_cfg.get("shortest_edge") or getattr(ip, "min_pixels", None)
    max_pix = size_cfg.get("longest_edge") or getattr(ip, "max_pixels", None)
    image_token_id = _resolve_processor_image_token_id(processor)
    if not (patch_size and merge_size and min_pix and max_pix and image_token_id is not None):
        return None
    smart_resize = _resolve_smart_resize()
    if smart_resize is None:
        return None
    offset = len(_ETA_MM_MAGIC)
    (count,) = struct.unpack_from("<I", raw, offset)
    offset += 4
    if count == 0:
        return None
    factor = int(patch_size) * int(merge_size)
    thw_rows: list[list[int]] = []
    for _ in range(count):
        if offset + 4 > len(raw):
            return None
        (blob_len,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        if offset + blob_len > len(raw):
            return None
        blob = raw[offset : offset + blob_len]
        offset += blob_len
        if (
            len(blob) < 45
            or not blob.startswith(_PNG_SIG_IHDR)
            or not blob.endswith(_PNG_IEND)
            or b"eXIf" in blob
        ):
            return None
        w, h = struct.unpack_from(">II", blob, 16)
        if w <= 0 or h <= 0:
            return None
        try:
            rh, rw = smart_resize(h, w, factor=factor, min_pixels=int(min_pix), max_pixels=int(max_pix))
        except ValueError:
            return None
        thw_rows.append([1, rh // int(patch_size), rw // int(patch_size)])
    thw = torch.tensor(thw_rows, dtype=torch.long)
    seqlens = torch.repeat_interleave(thw[:, 1] * thw[:, 2], thw[:, 0])
    mm_tti = (ids == int(image_token_id)).to(dtype=torch.long).unsqueeze(0)
    return {
        "image_grid_thw": thw,
        "images_seqlens": seqlens,
        "mm_token_type_ids": mm_tti,
        "_lazy_mm_bytes": raw,
    }


def _decode_row_images(ids: torch.Tensor, raw: bytes, processor: Any) -> dict[str, torch.Tensor] | None:
    images = decode_multi_modal_images(raw)
    return (_compute_sample_multi_modal_inputs(ids, images, processor=processor)
            if images is not None else decode_multi_modal_inputs(raw))


def _multimodal_rows(batch: Mapping[str, Any], size: int) -> tuple[list[bytes], list[Any]]:
    return list(batch.get("multi_modal_bytes") or [b""] * size), list(batch.get("multi_modal_inputs") or [None] * size)


def _prepare_validated_vlm_batch(
    batch: dict[str, Any],
    cfg: VerlTrainStepConfig,
    rung_profile: RungProfile,
    *,
    processor: Any = None,
    lazy_pixels: bool = False,
) -> dict[str, Any]:
    """Decode multimodal bytes on CPU and enforce all-or-nothing episode VLM eligibility."""
    B = int(batch["input_ids"].shape[0])
    max_ctx = max(1, int(rung_profile.context_tokens))
    prompt_lens = batch["prompt_lens"].clone()
    response_lens = batch["response_lens"].clone()
    input_ids = batch["input_ids"].clone()
    attention_mask = batch["attention_mask"].clone()
    episode_ids = batch.get("episode_ids")
    mm_bytes_raw, mm_inputs_raw = _multimodal_rows(batch, B)
    valid_mask = batch["valid_mask"].clone()
    response_mask = batch["response_mask"].clone()
    repetition_mask = (
        batch["repetition_mask"].clone()
        if "repetition_mask" in batch
        else torch.zeros_like(response_mask)
    )

    bad_episode_ids: set[int] = set()
    for i in range(B):
        seq_len = int(prompt_lens[i].item()) + int(response_lens[i].item())
        ids_i = input_ids[i, :seq_len]
        mm_i = mm_inputs_raw[i]
        raw = mm_bytes_raw[i] if i < len(mm_bytes_raw) else b""
        if lazy_pixels and mm_i is None and raw:
            mm_inputs_raw[i] = mm_i = decode_multi_modal_inputs(raw)
        decode_failed = False
        if mm_i is None and raw:
            if processor is None:
                logger.warning("Dropping visual row %d: non-empty multi_modal_bytes with processor=None", i)
                decode_failed = True
            else:
                try:
                    fast_mm = _decode_row_images_header_only(ids_i, raw, processor) if lazy_pixels else None
                    mm_inputs_raw[i] = mm_i = fast_mm if fast_mm is not None else _decode_row_images(ids_i, raw, processor)
                except Exception as exc:
                    logger.warning("Failed to decode/process VLM multimodal bytes for row %d: %s", i, exc)
                    decode_failed = True
        if (
            decode_failed
            or not bool(valid_mask[i].item())
            or not _validate_vlm_sample_eligibility(ids_i, mm_i, processor=processor, max_ctx=max_ctx)
        ):
            ep_id = int(episode_ids[i].item()) if episode_ids is not None else i
            bad_episode_ids.add(ep_id)
            if lazy_pixels:
                mm_inputs_raw[i] = {}
        elif lazy_pixels and raw and mm_i and any(key in mm_i for key in _PIXEL_KEYS):
            mm_inputs_raw[i] = {k: v for k, v in mm_i.items() if k not in _PIXEL_KEYS}
            mm_inputs_raw[i]["_lazy_mm_bytes"] = raw
            mm_bytes_raw[i] = b""
        elif lazy_pixels and raw and mm_i and mm_i.get("_lazy_mm_bytes"):
            mm_bytes_raw[i] = b""

    vlm_dropped = 0
    if bad_episode_ids:
        for i in range(B):
            ep_id = int(episode_ids[i].item()) if episode_ids is not None else i
            if ep_id in bad_episode_ids:
                vlm_dropped += int(bool(valid_mask[i].item()))
                valid_mask[i] = False
                response_mask[i] = 0.0
                repetition_mask[i] = 0.0
                mm_inputs_raw[i] = {}
                if lazy_pixels and i < len(mm_bytes_raw):
                    mm_bytes_raw[i] = b""
                if "ragged_topk_ids" in batch:
                    batch["ragged_topk_ids"][i] = batch["ragged_topk_log_probs"][i] = None
                if input_ids.shape[1] > 0:
                    input_ids[i].fill_(int(cfg.pad_token_id))
                if attention_mask.shape[1] > 0:
                    attention_mask[i].zero_()
                    attention_mask[i, 0] = 1
                prompt_lens[i] = 1
                response_lens[i] = 0

    return dict(
        batch, input_ids=input_ids, attention_mask=attention_mask, prompt_lens=prompt_lens,
        response_lens=response_lens, valid_mask=valid_mask, response_mask=response_mask,
        repetition_mask=repetition_mask,
        multi_modal_inputs=mm_inputs_raw, vlm_dropped_trajectories=vlm_dropped,
        **({"multi_modal_bytes": mm_bytes_raw} if lazy_pixels else {}),
    )


def _resolve_non_tensor_classes(data_cls: Any, stack_cls: Any, *, required: bool = False) -> tuple[Any, Any]:
    if data_cls is None or stack_cls is None:
        try:
            from tensordict.tensorclass import NonTensorData, NonTensorStack  # type: ignore[import-not-found]

            return data_cls or NonTensorData, stack_cls or NonTensorStack
        except ImportError:
            if required:
                raise
    return data_cls, stack_cls


_SHIFTED_FIELDS = {
    "response_mask": (torch.float32, False),
    "old_log_probs": (torch.float32, False),
    "topk_ids": (torch.int32, True),
    "topk_log_probs": (torch.bfloat16, True),
}


def _build_shifted_verl_batch(
    batch: Mapping[str, Any],
    advantages: torch.Tensor,
    cfg: VerlTrainStepConfig,
    rung_profile: RungProfile,
    *,
    processor: Any = None,
    device: torch.device | str | None = None,
    tensordict_cls: Any = None,
    non_tensor_data_cls: Any = None,
    non_tensor_stack_cls: Any = None,
    sample_weights: torch.Tensor | None = None,
) -> Any:
    """Convert reconstructed sparse batch into ``verl`` ``DatasetPadMode.NO_PADDING`` ``TensorDict``."""
    if tensordict_cls is None or non_tensor_data_cls is None or non_tensor_stack_cls is None:
        from tensordict import TensorDict  # type: ignore[import-not-found]

        tensordict_cls = TensorDict
        non_tensor_data_cls, non_tensor_stack_cls = _resolve_non_tensor_classes(None, None, required=True)
    try:
        from verl.utils.dataset.dataset_utils import DatasetPadMode  # type: ignore[import-not-found]

        pad_mode_val: Any = DatasetPadMode.NO_PADDING
    except ImportError:
        pad_mode_val = "no_padding"

    B = int(batch["input_ids"].shape[0])
    prompt_lens = batch["prompt_lens"]
    response_lens = batch["response_lens"]
    valid_mask = batch["valid_mask"]
    mm_bytes_raw, mm_inputs_raw = _multimodal_rows(batch, B)
    ragged = "ragged_topk_ids" in batch
    K = batch["resolved_topk"] if ragged else batch["topk_ids"].shape[-1]
    max_ctx = max(1, int(rung_profile.context_tokens))
    del device  # Keep all CPU tensors & pixel_values on CPU until each micro-batch executes.

    adv_f32 = advantages.to(dtype=torch.float32).cpu()
    if adv_f32.ndim not in (1, 2) or int(adv_f32.shape[0]) != B:
        raise ValueError(
            f"Expected 1D [B] or 2D [B, T] advantages for B={B}, got shape {tuple(adv_f32.shape)}"
        )

    input_ids_list: list[torch.Tensor] = []
    position_ids_list: list[torch.Tensor] = []
    shifted: dict[str, list[torch.Tensor]] = {key: [] for key in _SHIFTED_FIELDS}
    adv_shifted_list: list[torch.Tensor] = []
    mm_clean_list: list[dict[str, Any]] = []

    for i in range(B):
        p_len = int(prompt_lens[i].item())
        r_len = int(response_lens[i].item())
        seq_len = p_len + r_len
        ids_i = batch["input_ids"][i, :seq_len].cpu()
        mm_i = mm_inputs_raw[i]
        if mm_i is None and i < len(mm_bytes_raw) and mm_bytes_raw[i]:
            mm_i = _decode_row_images(ids_i, mm_bytes_raw[i], processor)

        valid = bool(valid_mask[i].item()) and _validate_vlm_sample_eligibility(
            ids_i, mm_i, processor=processor, max_ctx=max_ctx
        )
        if not valid:
            ids_i = torch.tensor([int(cfg.pad_token_id)], dtype=torch.long)
        mm_clean = {
            k: (v.cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in (mm_i or {}).items()
        } if valid else {}
        pos_i = _compute_sample_position_ids(ids_i, mm_clean, processor=processor)
        mm_clean.pop("mm_token_type_ids", None)
        mm_clean_list.append(mm_clean)
        input_ids_list.append(ids_i)
        position_ids_list.append(pos_i)
        length = seq_len if valid else 1
        start = max(1, p_len)  # Token zero has no preceding causal logit.
        for key, (dtype, is_topk) in _SHIFTED_FIELDS.items():
            row = torch.zeros((length, K) if is_topk else (length,), dtype=dtype)
            if is_topk and ragged:
                rows = batch[f"ragged_{key}"]
                if valid and start < seq_len:
                    row[start - 1 : seq_len - 1] = rows[i][start - p_len :]
                rows[i] = None
            elif valid and start < seq_len:
                row[start - 1 : seq_len - 1] = batch[key][i, start:seq_len]
            shifted[key].append(row)
        adv_row = torch.zeros((length,), dtype=torch.float32)
        if valid and start < seq_len:
            if adv_f32.ndim == 2:
                adv_row[start - 1 : seq_len - 1] = adv_f32[i, start:seq_len]
            else:
                adv_row[start - 1 : seq_len - 1] = (
                    adv_f32[i] * batch["response_mask"][i, start:seq_len].to(dtype=torch.float32)
                )
        adv_shifted_list.append(adv_row)

    if any(p.dim() == 2 for p in position_ids_list):
        position_ids_list = [
            p if p.dim() == 2 else p.unsqueeze(0).expand(4, int(p.numel())).clone()
            for p in position_ids_list
        ]

    pos_nested = _pack_jagged_position_ids(position_ids_list)
    max_tok_per_gpu = cfg.max_token_len_per_gpu
    shifted_nested = {f"{key}_shifted": torch.nested.as_nested_tensor(shifted.pop(key), layout=torch.jagged) for key in tuple(shifted)}
    if adv_f32.ndim == 1:
        adv_1d = adv_f32
    else:
        rm_cpu = batch["response_mask"].to(dtype=torch.float32).cpu()
        adv_1d = (adv_f32 * rm_cpu).sum(dim=-1) / rm_cpu.sum(dim=-1).clamp_min(1.0)
    data = {
        "input_ids": torch.nested.as_nested_tensor(input_ids_list, layout=torch.jagged),
        "position_ids": pos_nested,
        "loss_mask": shifted_nested["response_mask_shifted"],
        **shifted_nested,
        "advantages_shifted": torch.nested.as_nested_tensor(adv_shifted_list, layout=torch.jagged),
        "advantages": adv_1d,
        "temperature": torch.ones((B,), dtype=torch.float32),
        "multi_modal_inputs": non_tensor_stack_cls.from_list([non_tensor_data_cls(m) for m in mm_clean_list]),
    }
    if sample_weights is not None:
        data["sample_weights"] = sample_weights.to(dtype=torch.float32)
    td = tensordict_cls(data, batch_size=[B])
    td["pad_mode"] = non_tensor_data_cls(pad_mode_val)
    td["use_remove_padding"] = non_tensor_data_cls(True)
    td["use_dynamic_bsz"] = non_tensor_data_cls(bool(cfg.use_dynamic_bsz))
    td["max_token_len_per_gpu"] = non_tensor_data_cls(20480 if max_tok_per_gpu is None else int(max_tok_per_gpu))
    td["micro_batch_size_per_gpu"] = non_tensor_data_cls(max(1, int(cfg.micro_batch_size)))
    td["use_fused_kernels"] = non_tensor_data_cls(bool(cfg.use_fused_kernels and not cfg.score_centering))
    td["distillation_use_topk"] = non_tensor_data_cls(bool(cfg.score_centering))
    td["distillation_only"] = non_tensor_data_cls(bool(cfg.score_centering))
    td["score_centering"] = non_tensor_data_cls(bool(cfg.score_centering))
    td["calculate_entropy"] = non_tensor_data_cls(False)
    td["pad_token_id"] = non_tensor_data_cls(int(cfg.pad_token_id))
    return td


def _unwrap_nt_scalar(data: Any, key: str, default: Any = None) -> Any:
    if key not in data.keys():
        return default
    val = data[key]
    return val.data if hasattr(val, "data") else val


def partition_linear_token_micro_batches(
    seq_lens: Sequence[int],
    target_mb_tokens: int,
    *,
    min_bins: int | None = None,
) -> list[list[int]]:
    """First-fit decreasing by token count, with oversized sequences in singleton bins.

    Split multi-item bins to reach ``min_bins`` for DP alignment where possible.
    """
    if len(seq_lens) == 0:
        return []
    cap = max(1, int(target_mb_tokens))
    lens = [max(1, int(x)) for x in seq_lens]
    order = sorted(range(len(lens)), key=lens.__getitem__, reverse=True)

    bins: list[list[int]] = []
    bin_sums: list[int] = []
    for idx in order:
        seq_l = lens[idx]
        for b_idx, cur_sum in enumerate(bin_sums):
            if cur_sum + seq_l <= cap:
                bins[b_idx].append(idx)
                bin_sums[b_idx] = cur_sum + seq_l
                break
        else:
            bins.append([idx])
            bin_sums.append(seq_l)

    if min_bins is not None and len(bins) < int(min_bins):
        target = int(min_bins)
        while len(bins) < target:
            splittable = [
                (sum(lens[i] for i in b), len(b), b_idx)
                for b_idx, b in enumerate(bins)
                if len(b) > 1
            ]
            if not splittable:
                break
            _, _, best_idx = max(splittable)
            moved = bins[best_idx].pop()
            bins.append([moved])

    return bins


def _slice_verl_batch(
    td: Any,
    indices: Sequence[int],
    *,
    non_tensor_data_cls: Any = None,
    non_tensor_stack_cls: Any = None,
) -> Any:
    """Slice a ``TensorDict`` (or ``_MiniTensorDict``) by sample indices."""
    idx_list = [int(i) for i in indices]
    if type(td).__name__ == "TensorDict":
        try:
            from verl.utils.tensordict_utils import index_select_tensor_dict  # type: ignore[import-not-found]

            return index_select_tensor_dict(td, idx_list)
        except ImportError:
            pass

    non_tensor_data_cls, non_tensor_stack_cls = _resolve_non_tensor_classes(
        non_tensor_data_cls, non_tensor_stack_cls
    )

    idx_t = torch.tensor(idx_list, dtype=torch.long)
    tensor_and_stack: dict[str, Any] = {}
    scalar_fields: dict[str, Any] = {}
    for key in td.keys():
        val = td[key]
        if isinstance(val, torch.Tensor) and not getattr(val, "is_nested", False):
            tensor_and_stack[key] = val[idx_t]
        elif isinstance(val, torch.Tensor) and getattr(val, "is_nested", False):
            unbound = val.unbind()
            sel = [unbound[i] for i in idx_list]
            if getattr(val, "_ragged_idx", 1) == 2 or (sel and sel[0].dim() == 2 and key == "position_ids"):
                nt = _pack_jagged_position_ids(sel)
            else:
                nt = torch.nested.as_nested_tensor(sel, layout=torch.jagged)
            tensor_and_stack[key] = nt
        elif non_tensor_stack_cls is not None and non_tensor_data_cls is not None and (
            key == "multi_modal_inputs"
            or (hasattr(val, "__len__") and not isinstance(val, (str, bytes)) and not hasattr(val, "data"))
        ):
            items = [val[i].data if hasattr(val[i], "data") else val[i] for i in idx_list]
            tensor_and_stack[key] = non_tensor_stack_cls.from_list([non_tensor_data_cls(it) for it in items])
        else:
            scalar_fields[key] = _unwrap_nt_scalar(td, key)

    out = td.__class__(tensor_and_stack, batch_size=[len(idx_list)])
    for key, raw_val in scalar_fields.items():
        out[key] = non_tensor_data_cls(raw_val) if non_tensor_data_cls is not None else raw_val
    return out


def _make_dummy_micro_batch(
    td: Any,
    *,
    pad_token_id: int,
    topk_k: int,
    tensordict_cls: Any = None,
    non_tensor_data_cls: Any = None,
    non_tensor_stack_cls: Any = None,
) -> Any:
    """Create a 1-sample, 1-token zero-``loss_mask`` micro-batch for DP bin alignment."""
    td_cls = tensordict_cls or td.__class__
    non_tensor_data_cls, non_tensor_stack_cls = _resolve_non_tensor_classes(
        non_tensor_data_cls, non_tensor_stack_cls
    )

    pos_template = td["position_ids"].unbind()[0]
    pos_1 = torch.zeros((pos_template.shape[0], 1) if pos_template.dim() == 2 else (1,), dtype=torch.long)
    data: dict[str, Any] = {
        "input_ids": torch.nested.as_nested_tensor([torch.tensor([int(pad_token_id)], dtype=torch.long)], layout=torch.jagged),
        "position_ids": _pack_jagged_position_ids([pos_1]),
        "loss_mask": torch.nested.as_nested_tensor([torch.zeros(1, dtype=torch.float32)], layout=torch.jagged),
        **{f"{key}_shifted": torch.nested.as_nested_tensor(
            [torch.zeros((1, int(topk_k)) if is_topk else (1,), dtype=dtype)], layout=torch.jagged,
        ) for key, (dtype, is_topk) in _SHIFTED_FIELDS.items()},
        "advantages_shifted": torch.nested.as_nested_tensor([torch.zeros((1,), dtype=torch.float32)], layout=torch.jagged),
        "advantages": torch.zeros((1,), dtype=torch.float32),
        "temperature": torch.ones((1,), dtype=torch.float32),
        "multi_modal_inputs": non_tensor_stack_cls.from_list([non_tensor_data_cls({})])
        if (non_tensor_stack_cls is not None and non_tensor_data_cls is not None)
        else td["multi_modal_inputs"][:1],
        **({"sample_weights": torch.zeros((1,), dtype=torch.float32)} if "sample_weights" in td.keys() else {}),
    }
    out = td_cls(data, batch_size=[1])
    for key in td.keys():
        if key not in data:
            raw_val = _unwrap_nt_scalar(td, key)
            out[key] = non_tensor_data_cls(raw_val) if non_tensor_data_cls is not None else raw_val
    return out


def _decode_rows_mm_cpu(
    rows: Sequence[tuple[torch.Tensor, bytes]],
    *,
    processor: Any = None,
) -> list[dict[str, torch.Tensor] | None]:
    """Decode immutable lazy PNG blobs on CPU (safe to run on a prefetch worker thread without touching TensorDict)."""
    out: list[dict[str, torch.Tensor] | None] = []
    for ids, raw in rows:
        if raw:
            decoded = _decode_row_images(ids, raw, processor)
            out.append({k: v for k, v in decoded.items() if k in _PIXEL_KEYS})
        else:
            out.append(None)
    return out


def _stage_microbatch_mm_to_device(
    micro_batch: Any,
    device: torch.device | str | None,
    *,
    processor: Any = None,
    non_tensor_data_cls: Any = None,
    non_tensor_stack_cls: Any = None,
    prefetched_pixels: Sequence[dict[str, torch.Tensor] | None] | None = None,
) -> Any:
    """Decode any remaining lazy multimodal blobs (or inject prefetched CPU pixels) and move to device."""
    if "multi_modal_inputs" not in micro_batch.keys():
        return micro_batch
    non_tensor_data_cls, non_tensor_stack_cls = _resolve_non_tensor_classes(
        non_tensor_data_cls, non_tensor_stack_cls
    )
    mm_stack = micro_batch["multi_modal_inputs"]
    staged_items: list[Any] = []
    changed = False
    unbound_ids: list[torch.Tensor] | None = None
    for j, item in enumerate(mm_stack):
        d = item.data if hasattr(item, "data") else item
        if isinstance(d, Mapping) and d:
            if d.get("_lazy_mm_bytes"):
                d = dict(d)
                raw = d.pop("_lazy_mm_bytes")
                pre = prefetched_pixels[j] if (prefetched_pixels is not None and j < len(prefetched_pixels)) else None
                if pre is not None:
                    d.update(pre)
                else:
                    if unbound_ids is None:
                        unbound_ids = list(micro_batch["input_ids"].unbind())
                    decoded = _decode_row_images(unbound_ids[j].cpu(), raw, processor)
                    d.update((k, v) for k, v in decoded.items() if k in _PIXEL_KEYS)
                    del decoded
                d.pop("mm_token_type_ids", None)
            new_d = {
                k: (v.to(device=device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in d.items()
            }
            changed = True
        else:
            new_d = dict(d) if isinstance(d, Mapping) else {}
        staged_items.append(non_tensor_data_cls(new_d) if non_tensor_data_cls is not None else new_d)
    if changed and non_tensor_stack_cls is not None:
        micro_batch["multi_modal_inputs"] = non_tensor_stack_cls.from_list(staged_items)
    return micro_batch
