"""Lightweight fingerprint for standalone Hugging Face evaluation checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_REQUIRED_CKPT_FILES = ("config.json", "tokenizer.json")

_WEIGHT_SAMPLE_BYTES = 65536


def _hash_file_fast(path: Path, digest: Any, *, full: bool = False) -> None:
    """Fast O(1) fingerprint for multi-GB weight shards (head+tail 64 KiB), or full hash for JSON."""
    size = path.stat().st_size
    if full or size <= 2 * _WEIGHT_SAMPLE_BYTES:
        digest.update(path.read_bytes())
        return
    with path.open("rb") as fh:
        digest.update(fh.read(_WEIGHT_SAMPLE_BYTES))
        fh.seek(max(0, size - _WEIGHT_SAMPLE_BYTES))
        digest.update(fh.read(_WEIGHT_SAMPLE_BYTES))


def inspect_checkpoint(checkpoint_dir: Path) -> dict[str, Any]:
    """Validate standalone HF checkpoint files, shard completeness, and fast O(1) fingerprint."""
    ckpt = checkpoint_dir.resolve()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")
    missing = [name for name in _REQUIRED_CKPT_FILES if not (ckpt / name).is_file()]
    weights = sorted({p.name for p in ckpt.glob("*.safetensors")} | {p.name for p in ckpt.glob("*.bin")})
    if not weights:
        missing.append("*.safetensors")

    index_files = [
        name
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
        if (ckpt / name).is_file()
    ]
    indexed_shards: set[str] = set()
    for idx_name in index_files:
        idx_doc = json.loads((ckpt / idx_name).read_text(encoding="utf-8"))
        weight_map = idx_doc.get("weight_map") if isinstance(idx_doc, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Malformed checkpoint index {ckpt / idx_name}: missing non-empty 'weight_map'")
        expected_shards = sorted({str(v).strip() for v in weight_map.values() if isinstance(v, str) and v.strip()})
        if not expected_shards:
            raise ValueError(f"Malformed checkpoint index {ckpt / idx_name}: 'weight_map' contains no shard paths")
        for shard in expected_shards:
            indexed_shards.add(shard)
            if not (ckpt / shard).is_file():
                missing.append(shard)
    if missing:
        raise ValueError(f"Incomplete checkpoint at {ckpt}; missing: {', '.join(sorted(set(missing)))}")

    h = hashlib.sha256()
    small_json = set(_REQUIRED_CKPT_FILES) | set(index_files)
    hashed_files = sorted(small_json | set(weights) | indexed_shards)
    for name in hashed_files:
        p = ckpt / name
        if p.is_file():
            h.update(f"{name}:{p.stat().st_size}:".encode())
            _hash_file_fast(p, h, full=(name in small_json))
    return {
        "checkpoint_dir": str(ckpt),
        "n_weight_files": len(set(weights) | indexed_shards),
        "checkpoint_digest": f"sha256:{h.hexdigest()}",
    }
