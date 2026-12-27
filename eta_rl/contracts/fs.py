"""Canonical POSIX durability and SHA-256 helpers shared across elastic modules."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator


def fsync_dir(directory: str | Path) -> None:
    """Fsync a directory descriptor so atomic renames are durable on POSIX and shared filesystems."""
    fd = os.open(os.fspath(directory), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_file(path: str | Path, write_fn: Callable[[Path], None]) -> Path:
    """Atomically materialize *path* via a sibling temporary path, fsync, and replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        write_fn(tmp)
        with open(tmp, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, target)
        fsync_dir(target.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def atomic_write_bytes(
    path: str | Path, data: bytes, *, sync_dir: bool = True, create_only: bool = False,
) -> Path:
    """Durably write bytes, optionally requiring the destination to be absent."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(tmp, "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if create_only:
            os.link(tmp, target)
        else:
            os.replace(tmp, target)
        if sync_dir:
            fsync_dir(target.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def atomic_write_text(path: str | Path, text: str, *, sync_dir: bool = True) -> Path:
    """Atomically write UTF-8 *text* to *path*."""
    return atomic_write_bytes(path, text.encode("utf-8"), sync_dir=sync_dir)


def canonical_json_bytes(obj: Any) -> bytes:
    """Encode compact sorted-key JSON as UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def atomic_write_json(
    path: str | Path, payload: Any, *, indent: int | None = None, sync_dir: bool = True,
) -> Path:
    """Atomically write deterministic sorted-key JSON *payload* to *path*."""
    if indent is None:
        return atomic_write_bytes(path, canonical_json_bytes(payload), sync_dir=sync_dir)
    text = json.dumps(payload, sort_keys=True, indent=indent, ensure_ascii=False)
    return atomic_write_text(path, text, sync_dir=sync_dir)


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Atomically serialize *obj* with ``torch.save`` and fsync file + directory."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(tmp, "xb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
        fsync_dir(target.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def _format_digest(hex_digest: str, *, prefixed: bool) -> str:
    return f"sha256:{hex_digest}" if prefixed else hex_digest


def compute_sha256_bytes(data: bytes, *, prefixed: bool = True) -> str:
    """Return SHA-256 digest of raw *data* (``sha256:<hex>`` by default)."""
    return _format_digest(hashlib.sha256(data).hexdigest(), prefixed=prefixed)


def compute_sha256_obj(obj: Any, *, prefixed: bool = True) -> str:
    """Return SHA-256 digest of *obj*'s canonical sorted JSON representation."""
    payload = obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj
    return compute_sha256_bytes(canonical_json_bytes(payload), prefixed=prefixed)


def compute_sha256_file(
    path: str | Path,
    *,
    chunk_size: int = 8 << 20,
    prefixed: bool = True,
) -> str:
    """Return streaming SHA-256 digest of file *path*."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return _format_digest(digest.hexdigest(), prefixed=prefixed)


@contextmanager
def file_lock(lock_path: str | Path) -> Iterator[None]:
    """Acquire an exclusive advisory ``fcntl.flock`` on *lock_path*."""
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def atomic_symlink(target: str | Path, link_path: str | Path) -> Path:
    """Atomically create or replace symlink *link_path* -> *target* and fsync parent dir."""
    lp = Path(link_path)
    if lp.exists() and not lp.is_symlink() and lp.is_dir():
        raise ValueError(f"{lp} exists as a real directory, refusing to replace with symlink")
    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp = lp.parent / f".{lp.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        os.symlink(os.fspath(target), tmp)
        os.replace(tmp, lp)
        fsync_dir(lp.parent)
    finally:
        if tmp.is_symlink() or tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return lp


def _is_ignored_policy_file(name: str) -> bool:
    return (
        name.startswith(".")
        or ".tmp." in name
        or name.endswith(".incomplete")
        or name in ("relay_manifest.json", "manifest.json")
    )


def _is_ignored_policy_key(rel_name: str) -> bool:
    base = rel_name.rsplit("/", 1)[-1]
    return not base or _is_ignored_policy_file(base)


def _policy_manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Derive the policy digest from the manifest's sealed file identities."""
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return ""
    digest = hashlib.sha256()
    try:
        for name, meta in sorted(files.items()):
            digest.update(name.encode("utf-8"))
            digest.update(meta["sha256"].encode("utf-8"))
    except (AttributeError, KeyError, TypeError):
        return ""
    return f"sha256:{digest.hexdigest()}"


def verify_directory_sizes_against_manifest(target_dir: Path, manifest: Mapping[str, Any]) -> bool:
    """Check that each listed shard is a regular file with the expected byte count."""
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return False
    try:
        for name, meta in files.items():
            relative = Path(name)
            if relative.is_absolute() or not relative.parts or ".." in relative.parts or not isinstance(meta, dict):
                return False
            st = (target_dir / relative).stat()
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
                return False
            size = meta.get("size")
            if size is not None and st.st_size != int(size):
                return False
    except (OSError, OverflowError, TypeError, ValueError):
        return False
    return True


def fast_policy_digest(pdir: Path, *, require_non_empty: bool = False) -> str:
    """Read the identity of a sealed policy, falling back to hashing legacy files."""
    try:
        manifest = json.loads((pdir / "relay_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None
    if isinstance(manifest, dict) and verify_directory_sizes_against_manifest(pdir, manifest):
        digest = manifest.get("policy_digest") or _policy_manifest_digest(manifest)
        if digest:
            return str(digest)
    return compute_policy_digest(pdir, require_non_empty=require_non_empty)


def compute_policy_digest(
    policy_dir: str | Path,
    *,
    require_non_empty: bool = False,
) -> str:
    """Compute canonical SHA-256 digest over flat top-level policy files (dereferencing symlinks)."""
    pdir = Path(policy_dir)
    shards = sorted(
        (p for p in pdir.iterdir() if p.is_file() and not _is_ignored_policy_file(p.name)),
        key=lambda p: p.name,
    )
    if require_non_empty and not shards:
        raise FileNotFoundError(f"No policy shard files found in {pdir}")
    digest = hashlib.sha256()
    for shard in shards:
        digest.update(shard.name.encode("utf-8"))
        digest.update(compute_sha256_file(Path(os.path.realpath(shard))).encode("utf-8"))
    return f"sha256:{digest.hexdigest()}"
