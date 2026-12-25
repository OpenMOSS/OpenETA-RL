"""Strict allowlist child-environment builder and canary-secret leak scanner (G3)."""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]

SAFE_POSIX_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LC_NUMERIC",
        "LC_TIME",
        "LC_COLLATE",
        "LC_MESSAGES",
        "TERM",
        "COLORTERM",
        "TZ",
        "TZDIR",
        "LD_LIBRARY_PATH",
        "PKG_CONFIG_PATH",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "XDG_RUNTIME_DIR",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "DBUS_SESSION_BUS_ADDRESS",
        "CONDA_PREFIX",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUNBUFFERED",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "PYTHONNOUSERSITE",
        "EGL_PLATFORM",
        "EGL_VENDOR_LIBRARY_DIRS",
        "VK_ICD_FILENAMES",
        "LIBGL_ALWAYS_SOFTWARE",
        "MESA_GL_VERSION_OVERRIDE",
        "MESA_GLSL_VERSION_OVERRIDE",
        "GALLIUM_DRIVER",
        "PYTHONPATH",
    }
)

SAFE_HARNESS_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Pi
        "PI_CODING_AGENT_DIR",
        "PI_OFFLINE",
        "PI_TELEMETRY",
        "ETA_PI_MCP_TOOL_PREFIX",
        "ETA_PI_MCP_MIN_TOOLS",
        "ETA_PI_MCP_STARTUP_TIMEOUT_MS",
        "ETA_PI_ASSUME_SERVER_PREFIX_CACHE",
        # Codex
        "CODEX_HOME",
        # Kimi Code
        "KIMI_CODE_HOME",
        "KIMI_CODE_LLM_HEADERS_TIMEOUT_MS",
        "KIMI_DISABLE_TELEMETRY",
        "KIMI_DISABLE_CRON",
        "KIMI_CODE_BUILTIN_PRODUCT_SKILLS",
        "KIMI_CODE_SEARCH_WORKER",
        "KIMI_CODE_GLOBAL_SEARCH",
        "KIMI_MODEL_THINKING_EFFORT",
        # OpenCode
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "OPENCODE_CONFIG",
        "OPENCODE_PURE",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS",
        "OPENCODE_DISABLE_PROJECT_CONFIG",
        "OPENCODE_DISABLE_CLAUDE_CODE",
        "OPENCODE_DISABLE_EXTERNAL_SKILLS",
        "OPENCODE_DISABLE_LSP_DOWNLOAD",
        "OPENCODE_DISABLE_MODELS_FETCH",
        "OPENCODE_DISABLE_AUTOUPDATE",
        "OPENCODE_DISABLE_TERMINAL_TITLE",
        "OPENCODE_EXPERIMENTAL_DISABLE_FILEWATCHER",
        "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX",
        # DeepSeek Harness
        "DSH_HOME",
        "DSH_SYSTEM_PROMPT",
        "DSH_CONTEXT_WINDOW",
        "DSH_TELEMETRY_DISABLED",
        # Claude Code
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
        "CLAUDE_STREAM_IDLE_TIMEOUT_MS",
        "API_TIMEOUT_MS",
    }
)

BASE_ENV_ALLOWLIST: frozenset[str] = SAFE_POSIX_ENV_ALLOWLIST | SAFE_HARNESS_ENV_ALLOWLIST

FORBIDDEN_SECRET_PREFIXES: tuple[str, ...] = (
    "OSS_",
    "AWS_",
    "S3_",
    "TOS_",
    "RCLONE_",
    "HF_",
    "WANDB_",
    "VOLC_",
    "ETA_OSS_",
)

FORBIDDEN_SECRET_SUBSTRINGS: tuple[str, ...] = (
    "_SECRET",
    "SECRET_",
    "_KEY",
    "_TOKEN",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "PRIVATE_KEY",
)

# Dedicated non-secret / loopback-proxy exceptions.
# Note: OPENAI_API_KEY is allowed ONLY when OPENAI_BASE_URL is a loopback URL (or value is a placeholder
# with loopback context). VERL_GATEWAY_API_KEY, DEEPSEEK_API_KEY, and ETA_MCP_BEARER_TOKEN are ONLY
# permitted when explicitly injected via extra_env by the harness runner (never inherited from base_env).
SAFE_LOOPBACK_NONSECRET_KEYS: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "VERL_GATEWAY_API_KEY",
        "DEEPSEEK_API_KEY",
        "ETA_MCP_BEARER_TOKEN",
        "ETA_CUROBO_EPISODE_SOCK",
    }
)

SAFE_PLACEHOLDER_SECRET_VALUES: frozenset[str] = frozenset({"", "EMPTY", "unused", "dummy"})

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


class SecretLeakError(AssertionError):
    """Raised when a forbidden credential key or canary secret value leaks into child_env."""


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def is_loopback_url(url: str | None) -> bool:
    """Return True iff *url* is an HTTP(S) URL whose hostname is strictly localhost loopback."""
    if not url or not str(url).strip():
        return False
    raw = str(url).strip()
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


def is_trusted_gateway_url(url: str | None) -> bool:
    """Return True iff *url* is an HTTP(S) URL on localhost loopback or a private/link-local IP literal."""
    if is_loopback_url(url):
        return True
    if not url or not str(url).strip():
        return False
    try:
        parsed = urlparse(str(url).strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip()
    if not host:
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def is_forbidden_secret_key(
    key: str,
    *,
    value: str | None = None,
    env_context: Mapping[str, str] | None = None,
    from_extra_env: bool = False,
) -> bool:
    """Return True if *key* matches a credential/secret prefix or pattern and is not safely whitelisted."""
    upper = key.upper()

    if upper in {"ETA_CUROBO_RPC_URL", "ETA_CUROBO_RPC_TOKEN"}:
        return True

    if upper in SAFE_HARNESS_ENV_ALLOWLIST:
        return False

    if upper in SAFE_LOOPBACK_NONSECRET_KEYS:
        base_url = (env_context or {}).get("OPENAI_BASE_URL", "")
        trusted_gw = is_trusted_gateway_url(base_url)
        is_placeholder = (value or "") in SAFE_PLACEHOLDER_SECRET_VALUES
        if upper == "OPENAI_API_KEY":
            if from_extra_env:
                if base_url and not trusted_gw:
                    return True
                return not (trusted_gw or is_placeholder)
            return not (trusted_gw and is_placeholder)
        if from_extra_env:
            if upper in {"ETA_MCP_BEARER_TOKEN", "ETA_CUROBO_EPISODE_SOCK"}:
                return False
            if base_url and not trusted_gw:
                return True
            if upper == "VERL_GATEWAY_API_KEY":
                return False
            if upper == "DEEPSEEK_API_KEY":
                return not (trusted_gw or is_placeholder)
            return True
        return True

    if upper.startswith(FORBIDDEN_SECRET_PREFIXES):
        return True
    if any(pat in upper for pat in FORBIDDEN_SECRET_SUBSTRINGS):
        return True
    return False


def strip_repo_pythonpath(
    env: dict[str, str],
    *,
    base_env: Mapping[str, str] | None = None,
) -> None:
    """Remove repo/framework code roots from child ``PYTHONPATH`` so unprivileged agents stay isolated."""
    blocked_raw: list[str | Path] = [REPO_ROOT]
    for src in (os.environ, base_env or {}):
        for var in ("CODE", "VERL", "UNI_AGENT"):
            val = src.get(var)
            if val:
                blocked_raw.append(val)

    blocked: set[str] = set()
    for p in blocked_raw:
        try:
            blocked.add(str(Path(p).resolve()))
        except OSError:
            blocked.add(str(p))

    raw = env.get("PYTHONPATH", "")
    if not raw:
        return
    kept: list[str] = []
    episode_sock = env.get("ETA_CUROBO_EPISODE_SOCK")
    staged = (Path(episode_sock).parent / "pylib").resolve() if episode_sock else None
    curobo_roots = {"curobo", "curobo-deps", "curobo_deps", ".venv-curobo"}
    for entry in raw.split(os.pathsep):
        if not entry:
            continue
        try:
            res_path = Path(entry).resolve()
            res = str(res_path)
        except OSError:
            continue
        if res in blocked or any(res.startswith(b + os.sep) for b in blocked):
            continue
        if curobo_roots.intersection((*Path(entry).parts, *res_path.parts)):
            continue
        packages = ("eta_runtime", "eta_rl", "verl", "uni_agent")
        if res_path != staged:
            packages += ("curobo",)
        if any(
            _safe_is_dir(res_path / pkg) or _safe_is_file(res_path / f"{pkg}.py")
            for pkg in packages
        ):
            continue
        kept.append(entry)
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)


def resolve_child_mujoco_gl(env_map: Mapping[str, str] | None = None) -> str:
    """Resolve child MuJoCo GL backend from the control runtime override, defaulting to ``osmesa``."""
    src = os.environ if env_map is None else env_map
    return src.get("ETA_CONTROL_CHILD_MUJOCO_GL") or "osmesa"


def assert_no_secret_leak(
    child_env: Mapping[str, str],
    secret_values: Sequence[str] = (),
    *,
    allow_extra_keys: frozenset[str] = frozenset(),
) -> None:
    """Verify *child_env* contains neither forbidden secret keys nor any canary *secret_values*."""
    non_empty_canaries = [str(s) for s in secret_values if str(s)]
    for k, v in child_env.items():
        ks = str(k)
        vs = str(v)
        if ks not in allow_extra_keys and is_forbidden_secret_key(
            ks,
            value=vs,
            env_context=child_env,
            from_extra_env=ks in SAFE_LOOPBACK_NONSECRET_KEYS,
        ):
            raise SecretLeakError(f"Forbidden secret key leaked into child_env: {ks!r}")
        for canary in non_empty_canaries:
            if canary in vs:
                raise SecretLeakError(
                    f"Canary secret value leaked into child_env under key {ks!r}"
                )


def build_child_env(
    *,
    base_env: Mapping[str, str],
    py_bin: str,
    home_dir: Path,
    tmp_dir: Path,
    extra_env: Mapping[str, str] | None = None,
    extra_path_dirs: tuple[Path, ...] = (),
    mujoco_gl_override: str | None = None,
) -> dict[str, str]:
    """Build hardened child process environment using a strict allowlist (never fail-open)."""
    mujoco_gl = mujoco_gl_override or resolve_child_mujoco_gl(base_env)
    combined_ctx: dict[str, str] = {str(k): str(v) for k, v in base_env.items()}
    if extra_env:
        combined_ctx.update({str(k): str(v) for k, v in extra_env.items()})

    env: dict[str, str] = {}
    for k in BASE_ENV_ALLOWLIST:
        if k in base_env and str(base_env[k]) != "":
            env[k] = str(base_env[k])

    # Trusted internal/loopback gateway proxy env inheritance from base_env
    if "OPENAI_BASE_URL" in base_env and is_trusted_gateway_url(base_env.get("OPENAI_BASE_URL")):
        env["OPENAI_BASE_URL"] = str(base_env["OPENAI_BASE_URL"])
        if "OPENAI_API_KEY" in base_env and not is_forbidden_secret_key(
            "OPENAI_API_KEY",
            value=str(base_env["OPENAI_API_KEY"]),
            env_context=combined_ctx,
            from_extra_env=False,
        ):
            env["OPENAI_API_KEY"] = str(base_env["OPENAI_API_KEY"])

    py_dir = str(Path(py_bin).parent)
    venv_root = Path(py_bin).parent.parent
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    env["HOME"] = str(home_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MUJOCO_GL"] = mujoco_gl
    env["PYOPENGL_PLATFORM"] = mujoco_gl
    env["LP_NUM_THREADS"] = "1"
    env["GALLIUM_HUD"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_COMPILE_DISABLE"] = "1"
    env.setdefault("MALLOC_ARENA_MAX", "2")

    path_parts = [py_dir, *[str(d) for d in extra_path_dirs if _safe_is_dir(d)]]
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = os.pathsep.join(path_parts)

    if _safe_is_file(venv_root / "pyvenv.cfg"):
        env["VIRTUAL_ENV"] = str(venv_root)

    if extra_env:
        for k, v in extra_env.items():
            ks = str(k)
            vs = str(v)
            if is_forbidden_secret_key(
                ks,
                value=vs,
                env_context=combined_ctx,
                from_extra_env=True,
            ):
                raise SecretLeakError(
                    f"Refusing to inject secret env key {ks!r} into child_env via extra_env"
                )
            env[ks] = vs

    strip_repo_pythonpath(env, base_env=base_env)

    assert_no_secret_leak(
        env,
        allow_extra_keys=frozenset(
            k for k in (extra_env or {}) if str(k) in SAFE_LOOPBACK_NONSECRET_KEYS
        ),
    )
    return env
