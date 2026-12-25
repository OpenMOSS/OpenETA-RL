"""Child-process environment isolation and secret-leak guards."""

from __future__ import annotations

from .child_env import (
    BASE_ENV_ALLOWLIST,
    FORBIDDEN_SECRET_PREFIXES,
    FORBIDDEN_SECRET_SUBSTRINGS,
    SAFE_HARNESS_ENV_ALLOWLIST,
    SAFE_LOOPBACK_NONSECRET_KEYS,
    SAFE_PLACEHOLDER_SECRET_VALUES,
    SAFE_POSIX_ENV_ALLOWLIST,
    SecretLeakError,
    assert_no_secret_leak,
    build_child_env,
    is_forbidden_secret_key,
    is_loopback_url,
    is_trusted_gateway_url,
    resolve_child_mujoco_gl,
    strip_repo_pythonpath,
)

__all__ = [
    "BASE_ENV_ALLOWLIST",
    "FORBIDDEN_SECRET_PREFIXES",
    "FORBIDDEN_SECRET_SUBSTRINGS",
    "SAFE_HARNESS_ENV_ALLOWLIST",
    "SAFE_LOOPBACK_NONSECRET_KEYS",
    "SAFE_PLACEHOLDER_SECRET_VALUES",
    "SAFE_POSIX_ENV_ALLOWLIST",
    "SecretLeakError",
    "assert_no_secret_leak",
    "build_child_env",
    "is_forbidden_secret_key",
    "is_loopback_url",
    "is_trusted_gateway_url",
    "resolve_child_mujoco_gl",
    "strip_repo_pythonpath",
]
