"""Render and stage isolated configuration for the stock open harnesses."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from eta_rl.isolation.child_env import _safe_is_dir, _safe_is_file

MCP_TIMEOUT_S = 600.0
DEFAULT_OPEN_MODEL_NAME = "Qwen3.8-27B"
DEFAULT_CONTEXT_WINDOW = 262144
DEFAULT_COMPACTION_RESERVE_TOKENS = 16384
DEFAULT_COMPACTION_KEEP_RECENT_TOKENS = 10240
DEFAULT_MAX_OUTPUT_TOKENS = 32768
DEFAULT_MAX_TURNS = 0
DEFAULT_HTTP_IDLE_TIMEOUT_MS = 1_800_000


@dataclass
class HarnessConfig:
    client_cfg_dir: Path
    workspace_dir: Path
    tmp_dir: Path
    provider: str
    base_url: str
    model_name: str
    api_key: str
    thinking: str
    context_window: int
    max_turns: int
    http_timeout_ms: int
    mcp_server_key: str
    mcp_url: str
    mcp_token: str
    sys_prompt: str
    user_prompt: str
    secret_files: list[Path] = field(default_factory=list)

    def _write_secret_file(self, path: Path, text: str) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        self.secret_files.append(path)


@dataclass
class HarnessLaunch:
    argv: list[str]
    env: dict[str, str]
    stdin: bytes | None = None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _mcp_endpoint(url: str, token: str) -> dict[str, Any]:
    return {"url": url, "headers": {"Authorization": f"Bearer {token}"}}


def _positive_steps(value: int | None) -> int | None:
    if value is not None and not isinstance(value, bool):
        steps = int(value)
        return steps if steps > 0 else None
    return None


def _quote(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _parse_mcp_http_payload(raw: bytes, content_type: str) -> dict[str, Any]:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    if "text/event-stream" in content_type.lower() or text.startswith(("event:", "data:")):
        last_msg: dict[str, Any] = {}
        for line in text.splitlines():
            s = line.strip()
            if not s.startswith("data:"):
                continue
            data_str = s[5:].strip()
            if not data_str:
                continue
            parsed = json.loads(data_str)
            if isinstance(parsed, dict):
                last_msg = parsed
                if "result" in parsed or "error" in parsed:
                    return parsed
        return last_msg
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else {}


def _probe_mcp_http_tools_sync(mcp_url: str, mcp_token: str, timeout_s: float) -> list[str]:
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base_headers: dict[str, str] = {
        "Authorization": f"Bearer {mcp_token}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    def _post(payload: dict[str, Any], extra_headers: Mapping[str, str] | None = None) -> tuple[dict[str, Any], Any]:
        hdrs = dict(base_headers)
        if extra_headers:
            hdrs.update(extra_headers)
        req = urllib.request.Request(
            mcp_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with opener.open(req, timeout=timeout_s) as resp:
            ctype = str(resp.headers.get("Content-Type") or "")
            body = resp.read()
            return _parse_mcp_http_payload(body, ctype), resp.headers

    session_headers: dict[str, str] = {}
    session_id = ""
    try:
        init_msg, init_hdrs = _post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "eta-mcp-probe", "version": "1.0.0"},
                },
            }
        )
        if "error" in init_msg:
            raise RuntimeError(f"MCP initialize error: {init_msg['error']}")
        session_id = str(init_hdrs.get("mcp-session-id") or init_hdrs.get("Mcp-Session-Id") or "").strip()
        if session_id:
            session_headers["Mcp-Session-Id"] = session_id
        proto_ver = str((init_msg.get("result") or {}).get("protocolVersion") or "").strip()
        if proto_ver:
            session_headers["MCP-Protocol-Version"] = proto_ver

        _post({"jsonrpc": "2.0", "method": "notifications/initialized"}, session_headers)
        list_msg, _ = _post({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, session_headers)
        if "error" in list_msg:
            raise RuntimeError(f"MCP tools/list error: {list_msg['error']}")
        tools = (list_msg.get("result") or {}).get("tools") or []
        return [str(t["name"]) for t in tools if isinstance(t, Mapping) and t.get("name")]
    finally:
        if session_id:
            with contextlib.suppress(Exception):
                del_req = urllib.request.Request(
                    mcp_url,
                    headers={"Authorization": f"Bearer {mcp_token}", **session_headers},
                    method="DELETE",
                )
                with opener.open(del_req, timeout=min(2.0, timeout_s)):
                    pass


async def probe_mcp_http_tools(
    mcp_url: str,
    mcp_token: str,
    *,
    timeout_s: float = 15.0,
    require_non_empty: bool = False,
) -> list[str]:
    """Verify loopback Streamable-HTTP MCP readiness and return advertised tool names."""
    try:
        names = await asyncio.wait_for(
            asyncio.to_thread(_probe_mcp_http_tools_sync, mcp_url, mcp_token, float(timeout_s)),
            timeout=timeout_s,
        )
    except Exception as exc:
        if require_non_empty:
            raise RuntimeError(f"MCP HTTP server at {mcp_url!r} failed readiness check: {exc}") from exc
        return []
    if require_non_empty and not names:
        raise RuntimeError(f"MCP HTTP server at {mcp_url!r} advertised 0 tools during readiness check")
    return names


PI_VL_SANITIZER_CANDIDATES: tuple[Path, ...] = (
    Path("/opt/eta-pi-extensions/qwen-vl-token-sanitizer.ts"),
    Path.home() / ".pi" / "agent" / "extensions" / "qwen-vl-token-sanitizer.ts",
)

PI_CACHED_COMPACTION_CANDIDATES: tuple[Path, ...] = (
    Path(__file__).resolve().parent / "pi_extensions" / "pi-cached-compaction",
    Path("/opt/eta-pi-extensions/pi-cached-compaction"),
    Path.home() / ".pi" / "agent" / "extensions" / "pi-cached-compaction",
)


def build_pi_mcp_config(
    url: str,
    token: str,
    *,
    server_key: str = "eta_control",
    timeout_s: float = MCP_TIMEOUT_S,
) -> dict[str, Any]:
    """Build Pi ``mcp.json`` config for the loopback HTTP MCP server."""
    server = {**_mcp_endpoint(url, token), "exposure": "direct", "timeout": timeout_s}
    return {"mcpServers": {server_key: server}}


def _pi_mcp_tool_prefix(server_key: str) -> str:
    ns = re.sub(r"[^A-Za-z0-9_]", "_", str(server_key).strip())
    return f"mcp__{ns}__"


def build_pi_mcp_ready_extension_js() -> str:
    """Build Pi ``eta-mcp-ready.js`` extension eliminating Pi's 10s MCP startup race.

    ``@earendil-works/pi-coding-agent``'s built-in MCP extension caps ``waitForDirectServers``
    in ``before_agent_start`` at ``DEFAULT_STARTUP_WAIT_MS = 10_000`` ms. Under concurrent
    cold-start load, MCP runtime/transport initialization can exceed 10s, causing Turn 1 to
    fire with only built-in tools and ``toolsAdded`` to arrive mid-episode on Turn 2. This
    lightweight hook holds ``before_agent_start`` until all expected ``mcp__<server>__*`` tools
    are registered and active in ``pi.getActiveTools()``, failing fast before Turn 1 on timeout.
    """
    return """// Auto-generated by eta_rl.harnesses.open_harnesses: deterministic MCP startup readiness gate.
export default function etaMcpReadyGate(pi) {
    const prefix = process.env.ETA_PI_MCP_TOOL_PREFIX || "";
    const minTools = Math.max(1, Number(process.env.ETA_PI_MCP_MIN_TOOLS || "1"));
    const timeoutMs = Math.max(1000, Number(process.env.ETA_PI_MCP_STARTUP_TIMEOUT_MS || "120000"));
    let verified = false;
    pi.on("before_agent_start", async (_event, ctx) => {
        if (verified || !prefix) return;
        const deadline = Date.now() + timeoutMs;
        while (Date.now() < deadline) {
            if (ctx.signal?.aborted) return;
            const matched = pi
                .getAllTools()
                .map((t) => t.name)
                .filter((name) => name.startsWith(prefix));
            if (matched.length >= minTools) {
                const active = pi.getActiveTools();
                const missing = matched.filter((name) => !active.includes(name));
                if (missing.length > 0) {
                    pi.setActiveTools([...active, ...missing]);
                }
                verified = true;
                return;
            }
            await new Promise((resolve) => setTimeout(resolve, 50));
        }
        const matched = pi
            .getAllTools()
            .map((t) => t.name)
            .filter((name) => name.startsWith(prefix));
        throw new Error(
            `Pi MCP startup readiness gate timed out after ${timeoutMs}ms waiting for >=${minTools} ${prefix}* tools (registered=${matched.length})`
        );
    });
}
"""


def build_pi_gateway_models_json(
    *,
    provider: str,
    base_url: str,
    model_name: str,
    api_key: str,
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> dict[str, Any]:
    """Generate isolated Pi ``models.json`` targeting Uni-Agent's OpenAI-compatible Gateway."""
    return {
        "providers": {
            provider: {
                "baseUrl": base_url.rstrip("/"),
                "api": "openai-completions",
                "apiKey": api_key or "EMPTY",
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": False,
                    "maxTokensField": "max_tokens",
                    "thinkingFormat": "chat-template",
                    "chatTemplateKwargs": {
                        "enable_thinking": {"$var": "thinking.enabled"},
                        "reasoning_effort": {
                            "$var": "thinking.effort",
                            "omitWhenOff": True,
                        },
                    },
                    "supportsStrictMode": False,
                },
                "models": [
                    {
                        "id": model_name,
                        "name": model_name,
                        "reasoning": True,
                        "input": ["text", "image"],
                        "contextWindow": context_window,
                        "maxTokens": max_tokens,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    }
                ],
            }
        }
    }


def build_pi_settings_json(
    *,
    reserve_tokens: int = DEFAULT_COMPACTION_RESERVE_TOKENS,
    keep_recent_tokens: int = DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
    http_idle_timeout_ms: int = DEFAULT_HTTP_IDLE_TIMEOUT_MS,
) -> dict[str, Any]:
    """Generate Pi ``settings.json`` with compaction headroom and raised HTTP/provider timeouts.

    Uni-Agent waits for full vLLM generation before sending headers, so long turns
    can exceed Pi's default 300s timeout in both the HTTP dispatcher and provider SDK.
    """
    timeout_ms = int(http_idle_timeout_ms)
    return {
        "httpIdleTimeoutMs": timeout_ms,
        "cacheWarming": "off",
        "enableInstallTelemetry": False,
        "enableAnalytics": False,
        "enableSkillCommands": False,
        "quietStartup": True,
        "defaultProjectTrust": "never",
        "branchSummary": {"skipPrompt": True},
        "retry": {"provider": {"timeoutMs": timeout_ms}},
        "compaction": {
            "enabled": True,
            "reserveTokens": int(reserve_tokens),
            "keepRecentTokens": int(keep_recent_tokens),
        },
    }


def prepare_pi(
    cfg: HarnessConfig,
    bin_path: str,
    *,
    min_mcp_tools: int,
    timeout_s: float,
    shutil: ModuleType,
    sanitizer_candidates: tuple[Path, ...],
    compaction_candidates: tuple[Path, ...],
) -> HarnessLaunch:
    rig_dir = cfg.client_cfg_dir / "rig_pi"
    rig_dir.mkdir(parents=True, exist_ok=True)
    _write_json(rig_dir / "models.json", build_pi_gateway_models_json(
        provider=cfg.provider, base_url=cfg.base_url, model_name=cfg.model_name,
        api_key=cfg.api_key, context_window=cfg.context_window,
    ))
    reserve_tokens = max(DEFAULT_COMPACTION_RESERVE_TOKENS, cfg.context_window // 6)
    keep_recent_tokens = min(DEFAULT_COMPACTION_KEEP_RECENT_TOKENS, max(4096, cfg.context_window // 10))
    _write_json(rig_dir / "settings.json", build_pi_settings_json(
        reserve_tokens=reserve_tokens, keep_recent_tokens=keep_recent_tokens,
        http_idle_timeout_ms=cfg.http_timeout_ms,
    ))
    ext_dir = rig_dir / "extensions"
    ext_dir.mkdir(exist_ok=True)
    (ext_dir / "eta-mcp-ready.js").write_text(build_pi_mcp_ready_extension_js(), encoding="utf-8")
    for cand in sanitizer_candidates:
        if _safe_is_file(cand):
            shutil.copy2(cand, ext_dir / cand.name)
            break
    for cand in compaction_candidates:
        if _safe_is_dir(cand) and _safe_is_file(cand / "index.ts"):
            shutil.copytree(cand, ext_dir / "pi-cached-compaction", dirs_exist_ok=True)
            break
    cfg._write_secret_file(rig_dir / "mcp.json", json.dumps(
        build_pi_mcp_config(cfg.mcp_url, cfg.mcp_token, server_key=cfg.mcp_server_key), indent=2,
    ))
    startup_timeout_ms = max(120_000, int(min(timeout_s, MCP_TIMEOUT_S) * 1000))
    env = {
        "PI_CODING_AGENT_DIR": str(rig_dir),
        "PI_OFFLINE": "1",
        "PI_TELEMETRY": "0",
        "ETA_PI_MCP_TOOL_PREFIX": _pi_mcp_tool_prefix(cfg.mcp_server_key),
        "ETA_PI_MCP_MIN_TOOLS": str(min_mcp_tools),
        "ETA_PI_MCP_STARTUP_TIMEOUT_MS": str(startup_timeout_ms),
        "ETA_PI_ASSUME_SERVER_PREFIX_CACHE": "1",
    }
    argv = [
        bin_path, "-p", "--mode", "json", "--no-session", "--no-context-files",
        "--no-skills", "--no-prompt-templates", "--no-themes", "--offline",
        "--model", f"{cfg.provider}/{cfg.model_name}", "--thinking", cfg.thinking,
        "--tools", f"read,bash,edit,write,mcp__{cfg.mcp_server_key}__*",
        "--system-prompt", cfg.sys_prompt, cfg.user_prompt,
    ]
    return HarnessLaunch(argv, env)


def _codex_compact_limit(context_window: int, auto_compact_limit: int | None) -> int:
    if auto_compact_limit is not None:
        return int(auto_compact_limit)
    return max(16384, int(context_window) - 32768)


def build_codex_model_catalog_json(
    *,
    model_name: str,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    auto_compact_limit: int | None = None,
    default_reasoning_level: str = "medium",
) -> dict[str, Any]:
    """Build ``CODEX_HOME/model_catalog.json`` declaring multimodal vision + context/reasoning metadata."""
    ctx = int(context_window)
    eff_compact_limit = _codex_compact_limit(ctx, auto_compact_limit)
    eff_reasoning = (
        str(default_reasoning_level)
        if str(default_reasoning_level) in ("low", "medium", "high", "xhigh")
        else "medium"
    )
    return {
        "models": [
            {
                "slug": model_name,
                "display_name": model_name,
                "description": f"ETA Gateway Model ({model_name})",
                "input_modalities": ["text", "image"],
                "supports_image_detail_original": False,
                "context_window": ctx,
                "max_context_window": ctx,
                "auto_compact_token_limit": eff_compact_limit,
                "default_reasoning_level": eff_reasoning,
                "supported_reasoning_levels": [
                    {"effort": "low", "description": "Fast responses with lighter reasoning"},
                    {"effort": "medium", "description": "Balances speed and reasoning depth"},
                    {"effort": "high", "description": "Greater reasoning depth"},
                    {"effort": "xhigh", "description": "Maximum reasoning depth"},
                ],
                "default_reasoning_summary": "none",
                "supports_reasoning_summaries": True,
                "supports_reasoning_summary_parameter": True,
                "supports_reasoning_effort_updates": True,
                "supports_parallel_tool_calls": True,
                "support_verbosity": False,
                "apply_patch_tool_type": None,
                "shell_type": "shell_command",
                "truncation_policy": {"mode": "tokens", "limit": 10000},
                "include_skills_usage_instructions": False,
                "include_apps_usage_instructions": False,
                "include_plugin_usage_instructions": False,
                "visibility": "list",
                "supported_in_api": True,
                "priority": 1,
                "experimental_supported_tools": [],
                "base_instructions": "",
                "model_messages": None,
            }
        ]
    }


_CODEX_DISABLED_FEATURES = """[analytics]
enabled = false

[feedback]
enabled = false

[skills]
include_instructions = false

[skills.bundled]
enabled = false

[tools.experimental_request_user_input]
enabled = false

[tools.update_plan]
enabled = false

"""

_CODEX_DISABLED_FLAGS = """
memories apps plugins remote_plugin skill_search skill_mcp_dependency_install goals
browser_use daemon_auto_start multi_agent multi_agent_v2 computer_use browser_annotation_api
browser_use_external browser_use_full_cdp_access plugin_sharing in_app_browser in_app_chat
in_app_dictation in_app_local_automation in_app_updates in_app_voice guardian_approval
sleep_tool tool_suggest shell_snapshot hooks tool_call_mcp_elicitation workspace_dependencies
api_key_model_discovery api_key_cyber_access_programs
""".split()


def build_codex_config_toml(
    *,
    provider: str,
    base_url: str,
    model_name: str,
    instructions_file: str | Path,
    mcp_server_key: str,
    mcp_url: str,
    env_key: str = "VERL_GATEWAY_API_KEY",
    mcp_token_env_var: str = "ETA_MCP_BEARER_TOKEN",
    startup_timeout_s: float = 30.0,
    tool_timeout_s: float = MCP_TIMEOUT_S,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    auto_compact_limit: int | None = None,
    model_catalog_json: str | Path | None = None,
) -> str:
    """Build isolated ``CODEX_HOME/config.toml`` using ``wire_api = 'responses'`` + Bearer MCP."""
    eff_compact_limit = _codex_compact_limit(context_window, auto_compact_limit)
    shell_env_exclude: list[str] = []
    for _env_name in (mcp_token_env_var, env_key):
        _clean = str(_env_name or "").strip()
        if _clean and _clean not in shell_env_exclude:
            shell_env_exclude.append(_clean)
    shell_env_exclude_toml = ", ".join(_quote(v) for v in shell_env_exclude)
    catalog_lines = (
        [f"model_catalog_json = {_quote(str(model_catalog_json))}"]
        if model_catalog_json is not None and str(model_catalog_json).strip()
        else []
    )
    return "\n".join(
        [
            f"model = {_quote(model_name)}",
            f"model_provider = {_quote(provider)}",
            f"model_instructions_file = {_quote(str(instructions_file))}",
            *catalog_lines,
            f"model_context_window = {int(context_window)}",
            f"model_auto_compact_token_limit = {eff_compact_limit}",
            'approval_policy = "never"',
            'sandbox_mode = "danger-full-access"',
            "allow_login_shell = false",
            "check_for_update_on_startup = false",
            "suppress_unstable_features_warning = true",
            'web_search = "disabled"',
            "",
            "[shell_environment_policy]",
            'inherit = "all"',
            f"exclude = [{shell_env_exclude_toml}]",
            "",
            _CODEX_DISABLED_FEATURES + "[features]",
            *(f"{name} = false" for name in _CODEX_DISABLED_FLAGS),
            "skip_host_skill_discovery = true",
            "",
            f"[model_providers.{provider}]",
            f"name = {_quote(provider)}",
            f"base_url = {_quote(base_url.rstrip('/'))}",
            f"env_key = {_quote(env_key)}",
            'wire_api = "responses"',
            "requires_openai_auth = false",
            "supports_websockets = false",
            "",
            f"[mcp_servers.{mcp_server_key}]",
            f"url = {_quote(mcp_url)}",
            f"bearer_token_env_var = {_quote(mcp_token_env_var)}",
            f"startup_timeout_sec = {float(startup_timeout_s):.1f}",
            f"tool_timeout_sec = {float(tool_timeout_s):.1f}",
            "enabled = true",
            "required = true",
            "",
        ]
    )


def prepare_codex(cfg: HarnessConfig, bin_path: str) -> HarnessLaunch:
    codex_home = cfg.client_cfg_dir / "codex_home"
    codex_home.mkdir(parents=True, exist_ok=True)
    instr_path = codex_home / "instructions.md"
    instr_path.write_text(cfg.sys_prompt, encoding="utf-8")
    catalog_path = codex_home / "model_catalog.json"
    _write_json(catalog_path, build_codex_model_catalog_json(
        model_name=cfg.model_name, context_window=cfg.context_window, default_reasoning_level=cfg.thinking,
    ))
    cfg._write_secret_file(codex_home / "config.toml", build_codex_config_toml(
        provider=cfg.provider, base_url=cfg.base_url, model_name=cfg.model_name,
        instructions_file=instr_path, mcp_server_key=cfg.mcp_server_key, mcp_url=cfg.mcp_url,
        context_window=cfg.context_window, model_catalog_json=catalog_path,
    ))
    env = {
        "CODEX_HOME": str(codex_home),
        "VERL_GATEWAY_API_KEY": cfg.api_key or "EMPTY",
        "ETA_MCP_BEARER_TOKEN": cfg.mcp_token,
    }
    argv = [
        bin_path, "exec", "--json", "--ephemeral", "--skip-git-repo-check",
        "--dangerously-bypass-approvals-and-sandbox", "--disable", "multi_agent",
        "-C", str(cfg.workspace_dir), "-m", cfg.model_name, cfg.user_prompt,
    ]
    return HarnessLaunch(argv, env)


def _effective_harness_max_output(
    context_window: int,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> int:
    """Return per-turn output token limit for opencode/kimi_code (65536 on >=200K windows, 32768 otherwise)."""
    cap = 65536 if int(context_window) >= 200_000 else 32768
    return min(int(max_output_tokens), cap)


_KIMI_DISALLOWED_TOOLS = """
Agent AgentSwarm AskUserQuestion CreateGoal CronCreate CronDelete CronList ExitPlanMode
FetchURL GetGoal NotifyUser SearchWeb SetGoalBudget Skill TaskList TaskOutput TaskStop
TaskWait TodoList UpdateGoal WaitFor WebSearch select_tools
""".split()


def build_kimi_config_toml(
    *,
    provider: str,
    base_url: str,
    model_name: str,
    api_key: str = "EMPTY",
    max_steps_per_turn: int | None = DEFAULT_MAX_TURNS,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    max_output_size: int | None = None,
    reserved_context_size: int = DEFAULT_COMPACTION_RESERVE_TOKENS,
    compaction_trigger_ratio: float = 0.75,
) -> str:
    """Build isolated ``KIMI_CODE_HOME/config.toml`` targeting ``/v1/chat/completions``."""
    model_key = f"{provider}/{model_name}"
    eff_max_output = _effective_harness_max_output(
        context_window,
        DEFAULT_MAX_OUTPUT_TOKENS if max_output_size is None else int(max_output_size),
    )
    eff_max_steps_per_turn = _positive_steps(max_steps_per_turn) or 10000
    # Stock kimi-code Zod schema enforces 0.50 <= compactionTriggerRatio <= 0.99; values < 0.50
    # silently drop the entire [loop_control] section (disabling early compaction!).
    eff_compaction_trigger_ratio = max(0.50, min(0.99, float(compaction_trigger_ratio)))
    return f"""default_model = {_quote(model_key)}
telemetry = false
auto_session_title = false
disable_feedback_survey = true
merge_all_available_skills = false
builtin_product_skills = false
hooks = []

[loop_control]
max_steps_per_turn = {eff_max_steps_per_turn}
max_attempts_per_step = 8
reserved_context_size = {min(int(reserved_context_size), context_window // 2)}
compaction_trigger_ratio = {eff_compaction_trigger_ratio:.2f}

[watch]
enabled = false

[model_catalog]
refresh_on_start = false

[cron]
disabled = true

[database]
search = false

[providers.{provider}]
type = "openai"
base_url = {_quote(base_url.rstrip('/'))}
api_key = {_quote(api_key or 'EMPTY')}

[models.{_quote(model_key)}]
provider = {_quote(provider)}
model = {_quote(model_name)}
max_context_size = {int(context_window)}
max_output_size = {min(eff_max_output, context_window // 4)}
reasoning_key = "reasoning_content"
capabilities = ["image_in", "thinking"]
"""


def build_kimi_mcp_json(
    *,
    mcp_server_key: str,
    mcp_url: str,
    mcp_token: str,
    tool_timeout_s: float = MCP_TIMEOUT_S,
    startup_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Build isolated ``KIMI_CODE_HOME/mcp.json`` with Bearer HTTP transport."""
    server = {
        **_mcp_endpoint(mcp_url, mcp_token),
        "startupTimeoutMs": int(float(startup_timeout_s) * 1000),
        "toolTimeoutMs": int(float(tool_timeout_s) * 1000),
    }
    return {"mcpServers": {mcp_server_key: server}}


def build_kimi_agent_md(sys_prompt: str) -> str:
    """Build ``kimi --agent-file`` definition overriding system prompt and dropping web/swarm tools."""
    disallowed = "\n".join(f"  - {name}" for name in _KIMI_DISALLOWED_TOOLS)
    kimi_media_note = (
        "For Kimi ReadMediaFile, read media/f_mcp_<id>.png as kimi-file://f_mcp_<id> (omit .png) — there is NO ./media/ directory in your shell workspace. "
        "Do not inspect parent directories and never run find /; "
        "never run ls or find on /root, /opt/eta-rl or the Python interpreter's parent directories; "
        "your shell starts in workspace/. Stay there except for read-only recovery using the exact path to this session's wire.jsonl."
    )
    return (
        "---\n"
        "name: eta\n"
        "description: ETA RL Agent\n"
        "override: true\n"
        "disallowedTools:\n"
        f"{disallowed}\n"
        "---\n"
        f"{sys_prompt}\n\n"
        f"{kimi_media_note}\n"
    )


def prepare_kimi(cfg: HarnessConfig, bin_path: str) -> HarnessLaunch:
    kimi_home = cfg.client_cfg_dir / "kimi_home"
    kimi_home.mkdir(parents=True, exist_ok=True)
    # Avoid Kimi's offline installer without changing sandbox permissions.
    cached_rg = kimi_home / "bin" / "rg"
    if not os.path.lexists(cached_rg) and (rg := shutil.which("rg")):
        cached_rg.parent.mkdir(exist_ok=True)
        cached_rg.symlink_to(Path(rg).resolve())
    skills_dir = kimi_home / "empty_skills"
    skills_dir.mkdir(exist_ok=True)
    agent_md = kimi_home / "agent.md"
    agent_md.write_text(build_kimi_agent_md(cfg.sys_prompt), encoding="utf-8")
    cfg._write_secret_file(kimi_home / "config.toml", build_kimi_config_toml(
        provider=cfg.provider, base_url=cfg.base_url, model_name=cfg.model_name, api_key=cfg.api_key,
        max_steps_per_turn=cfg.max_turns, context_window=cfg.context_window,
        reserved_context_size=DEFAULT_MAX_OUTPUT_TOKENS + DEFAULT_COMPACTION_RESERVE_TOKENS,
        compaction_trigger_ratio=0.80,
    ))
    cfg._write_secret_file(kimi_home / "mcp.json", json.dumps(build_kimi_mcp_json(
        mcp_server_key=cfg.mcp_server_key, mcp_url=cfg.mcp_url, mcp_token=cfg.mcp_token,
    ), indent=2))
    env = {
        "KIMI_CODE_HOME": str(kimi_home),
        "KIMI_CODE_LLM_HEADERS_TIMEOUT_MS": str(min(2**31 - 1, cfg.http_timeout_ms)),
        "KIMI_DISABLE_TELEMETRY": "1",
        "KIMI_DISABLE_CRON": "1",
        "KIMI_CODE_BUILTIN_PRODUCT_SKILLS": "0",
        "KIMI_CODE_SEARCH_WORKER": "0",
        "KIMI_CODE_GLOBAL_SEARCH": "0",
    }
    if cfg.thinking and cfg.thinking.lower() not in ("off", "none", "false", "0"):
        env["KIMI_MODEL_THINKING_EFFORT"] = cfg.thinking
    argv = [
        bin_path, "-p", cfg.user_prompt, "--output-format", "stream-json",
        "--agent-file", str(agent_md), "--skills-dir", str(skills_dir),
    ]
    return HarnessLaunch(argv, env)


def inspect_kimi_wire_mcp_tools(
    kimi_home: Path | str,
    mcp_server_key: str = "",
    *,
    desk: Path | None = None,
) -> dict[str, Any]:
    """Inspect main-session ``wire.jsonl`` files for Turn-1 MCP tools and server failures."""
    root = Path(kimi_home)
    expected_prefix = _pi_mcp_tool_prefix(mcp_server_key)
    snapshot_count = 0
    first_snapshot_tools: list[str] = []
    first_snapshot_mcp_tools: list[str] = []
    any_snapshot_mcp_tools: list[str] = []
    mcp_server_failed_errors: list[str] = []
    wire_files_checked = 0
    remaining = 32 * 1024 * 1024

    def _session_wire_lines() -> Iterator[bytes]:
        nonlocal remaining, wire_files_checked
        try:
            desk_root = (desk or root.parent).resolve()
            resolved_home = root.resolve()
            if not resolved_home.is_relative_to(desk_root):
                return
            sessions = (resolved_home / "sessions").resolve()
            if not sessions.is_relative_to(resolved_home):
                return
            paths = sorted(sessions.rglob("wire.jsonl"))
        except (OSError, RuntimeError):
            return
        for path in paths:
            if not remaining:
                break
            try:
                wire = path.resolve()
                if not wire.is_relative_to(sessions) or not wire.is_file():
                    continue
                if "subagents" in wire.relative_to(sessions).parts:
                    continue
                with wire.open("rb") as fh:
                    wire_files_checked += 1
                    while remaining and (raw := fh.readline(remaining)):
                        remaining -= len(raw)
                        if remaining or raw.endswith(b"\n"):
                            yield raw
            except (OSError, RuntimeError):
                continue

    for raw in _session_wire_lines():
        line = raw.strip()
        if not line.startswith(b"{"):
            continue
        try:
            ev = json.loads(line.decode("utf-8", errors="replace"))
        except (json.JSONDecodeError, RecursionError):
            continue
        if not mcp_server_failed_errors and isinstance(ev, Mapping) and ev.get("type") == "mcp.server_failed":
            if not mcp_server_key or ev.get("serverName") == mcp_server_key:
                if error := str(ev.get("error") or "").strip():
                    mcp_server_failed_errors.append(error[:240])
        if not isinstance(ev, Mapping) or ev.get("type") != "llm.tools_snapshot":
            continue
        raw_tools = ev.get("tools")
        if not isinstance(raw_tools, list):
            continue
        names = [
            str(t.get("name") or "")
            for t in raw_tools
            if isinstance(t, Mapping) and str(t.get("name") or "").strip()
        ]
        mcp_names = [n for n in names if n.startswith(expected_prefix) or n.startswith("mcp__")]
        if snapshot_count == 0:
            first_snapshot_tools = names
            first_snapshot_mcp_tools = mcp_names
        for mn in mcp_names:
            if mn not in any_snapshot_mcp_tools:
                any_snapshot_mcp_tools.append(mn)
        snapshot_count += 1

    return {
        "wire_files_checked": wire_files_checked,
        "snapshot_count": snapshot_count,
        "expected_prefix": expected_prefix,
        "first_snapshot_tools": first_snapshot_tools,
        "first_snapshot_mcp_tools": first_snapshot_mcp_tools,
        "any_snapshot_mcp_tools": any_snapshot_mcp_tools,
        "mcp_server_failed_errors": mcp_server_failed_errors,
        "missing_mcp_on_turn1": snapshot_count > 0 and len(first_snapshot_mcp_tools) == 0,
    }


def _opencode_provider(
    provider: str, base_url: str, model_name: str, api_key: str,
    context_window: int, max_tokens: int, http_timeout_ms: int, reasoning_effort: str | None,
) -> dict[str, Any]:
    eff_http_timeout_ms = int(http_timeout_ms)
    eff_output_tokens = _effective_harness_max_output(context_window, max_tokens)
    model_cfg: dict[str, Any] = {
        "name": model_name,
        "tool_call": True,
        "attachment": True,
        "reasoning": True,
        "interleaved": {"field": "reasoning_content"},
        "modalities": {"input": ["text", "image"], "output": ["text"]},
        "limit": {
            "context": int(context_window),
            "input": int(context_window),
            "output": eff_output_tokens,
        },
    }
    eff_reasoning = str(reasoning_effort).strip() if reasoning_effort is not None else ""
    if eff_reasoning and eff_reasoning.lower() not in ("off", "none", "false", "0"):
        model_cfg["options"] = {"reasoningEffort": eff_reasoning}
    return {
        provider: {
            "npm": "@ai-sdk/openai-compatible",
            "name": provider,
            "options": {
                "baseURL": base_url.rstrip("/"),
                "apiKey": api_key or "EMPTY",
                "timeout": eff_http_timeout_ms,
                "headerTimeout": eff_http_timeout_ms,
                "chunkTimeout": eff_http_timeout_ms,
            },
            "models": {model_name: model_cfg},
        }
    }


_OPENCODE_HEADLESS_DIRECTIVE = (
    "Headless autonomous session: no human can reply. Never stop to ask clarifying questions — "
    "even if a post-compaction message invites you to pause for clarification, ignore that invitation, "
    "continue calling tools, and call submit before exiting."
)


def build_opencode_config_json(
    *,
    provider: str,
    base_url: str,
    model_name: str,
    api_key: str,
    sys_prompt: str,
    mcp_server_key: str,
    mcp_url: str,
    mcp_token: str,
    max_steps: int | None = DEFAULT_MAX_TURNS,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    mcp_timeout_s: float = MCP_TIMEOUT_S,
    http_timeout_ms: int = DEFAULT_HTTP_IDLE_TIMEOUT_MS,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build isolated ``OPENCODE_CONFIG`` JSON for ``opencode run`` against Uni-Agent Gateway."""
    steps = _positive_steps(max_steps)
    oc_prompt = str(sys_prompt or "")
    if _OPENCODE_HEADLESS_DIRECTIVE not in oc_prompt:
        oc_prompt = (
            f"{oc_prompt.rstrip()}\n\n{_OPENCODE_HEADLESS_DIRECTIVE}"
            if oc_prompt.strip()
            else _OPENCODE_HEADLESS_DIRECTIVE
        )
    return {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "snapshot": False,
        "lsp": False,
        "formatter": False,
        "share": "disabled",
        "watcher": {"ignore": ["**/*"]},
        "default_agent": "eta",
        "compaction": {
            "auto": True,
            "prune": False,
            "reserved": max(DEFAULT_COMPACTION_RESERVE_TOKENS, (context_window * 3) // 10),
        },
        "permission": {
            "*": "allow",
            "skill": "deny",
            "webfetch": "deny",
            "websearch": "deny",
            "question": "deny",
            "todowrite": "deny",
            "todoread": "deny",
            "task": "deny",
        },
        "provider": _opencode_provider(
            provider, base_url, model_name, api_key,
            context_window, max_tokens, http_timeout_ms, reasoning_effort,
        ),
        "agent": {
            "eta": {
                "mode": "primary",
                "prompt": oc_prompt,
                **({"steps": steps} if steps is not None else {}),
            },
            # Disable title and summary generator side-calls so every rollout LLM request belongs to the episode.
            "title": {"disable": True},
            "summary": {"disable": True},
        },
        "mcp": {
            mcp_server_key: {
                "type": "remote",
                "url": mcp_url,
                "enabled": True,
                "oauth": False,
                "timeout": int(float(mcp_timeout_s) * 1000),
                "headers": {"Authorization": f"Bearer {mcp_token}"},
            }
        },
    }


def prepare_opencode(cfg: HarnessConfig, bin_path: str) -> HarnessLaunch:
    oc_dir = cfg.client_cfg_dir / "opencode_xdg"
    for sub in ("cfg", "data", "state", "cache"):
        (oc_dir / sub).mkdir(parents=True, exist_ok=True)
    oc_cfg_path = oc_dir / "opencode.json"
    cfg._write_secret_file(oc_cfg_path, json.dumps(build_opencode_config_json(
        provider=cfg.provider, base_url=cfg.base_url, model_name=cfg.model_name, api_key=cfg.api_key,
        sys_prompt=cfg.sys_prompt, mcp_server_key=cfg.mcp_server_key,
        mcp_url=cfg.mcp_url, mcp_token=cfg.mcp_token, max_steps=cfg.max_turns, context_window=cfg.context_window,
        max_tokens=DEFAULT_MAX_OUTPUT_TOKENS, http_timeout_ms=cfg.http_timeout_ms, reasoning_effort=cfg.thinking,
    ), indent=2))
    env = {
        "XDG_CONFIG_HOME": str(oc_dir / "cfg"),
        "XDG_DATA_HOME": str(oc_dir / "data"),
        "XDG_STATE_HOME": str(oc_dir / "state"),
        "XDG_CACHE_HOME": str(oc_dir / "cache"),
        "OPENCODE_CONFIG": str(oc_cfg_path),
        "OPENCODE_PURE": "1",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
        "OPENCODE_DISABLE_CLAUDE_CODE": "1",
        "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_TERMINAL_TITLE": "1",
        "OPENCODE_EXPERIMENTAL_DISABLE_FILEWATCHER": "1",
        "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX": str(_effective_harness_max_output(cfg.context_window)),
    }
    argv = [
        bin_path, "run", "--format", "json", "--auto", "--pure", "--dir", str(cfg.workspace_dir),
        "--model", f"{cfg.provider}/{cfg.model_name}", "--agent", "eta",
    ]
    # OpenCode quotes positional messages.
    return HarnessLaunch(argv, env, (cfg.user_prompt + "\n").encode("utf-8"))


def _deepseek_effective_max_tokens(
    context_window: int,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> int:
    """Return dsh maxTokens (65536 on >=200K windows; <=32768 quarter-window on smaller models)."""
    ctx = int(context_window)
    if ctx >= 200_000:
        return min(int(max_output_tokens), 65536)
    return min(int(max_output_tokens), 32768, ctx // 4)


def build_deepseek_harness_patch_yaml(
    *,
    provider: str,
    base_url: str,
    model_name: str,
    mcp_server_key: str,
    mcp_url: str,
    mcp_token: str,
    api_key_env: str = "VERL_GATEWAY_API_KEY",
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    max_tokens: int | None = None,
    mcp_timeout_s: float = MCP_TIMEOUT_S,
    http_timeout_ms: int = DEFAULT_HTTP_IDLE_TIMEOUT_MS,
) -> str:
    """Build Cordis ``--patch`` YAML layering OpenAI-compatible Gateway & MCP onto ``dsh --profile sdk-minimal``."""
    eff_max_tokens = _deepseek_effective_max_tokens(
        context_window, DEFAULT_MAX_OUTPUT_TOKENS if max_tokens is None else max_tokens,
    )
    eff_http_timeout_ms = int(http_timeout_ms)
    eff_headroom_tokens = min(32768, int(context_window) // 8)
    # sdk-minimal's persistent PTY needs to enumerate /proc, which the episode
    # Landlock rules intentionally deny. Compose stock one-shot Bash instead.
    return f"""- insert:
    - id: bash-local
      name: '@deepseek-ai/dsh-bash-local'
      config:
        cwd: !!js process.cwd()
        timeoutMs: 300000
        maxTimeoutMs: 300000
    - id: shell-env
      name: '@deepseek-ai/dsh-shell-env'
      config:
        dshHome: !!js process.env.DSH_HOME
    - id: tool-bash
      name: '@deepseek-ai/dsh-tool-bash'
      config:
        enableRunInBackground: false
        promoteOnTimeout: false
    - id: llm-verl-gateway
      name: '@deepseek-ai/dsh-llm-pi-ai'
      config:
        providers:
          {provider}:
            displayName: {_quote(provider)}
            apiKeyEnv: {_quote(api_key_env)}
            api: openai-completions
            baseURL: {_quote(base_url.rstrip('/'))}
            defaultContextWindow: {int(context_window)}
            defaultMaxTokens: {eff_max_tokens}
            streamIdleTimeoutMs: {eff_http_timeout_ms}
            timeoutMs: {eff_http_timeout_ms}
            maxRequestImages: 200
            maxRequestImageBytes: 134217728
            defaultInput: [text, image]
            compat:
              supportsDeveloperRole: false
              supportsReasoningEffort: false
              maxTokensField: max_tokens
              thinkingFormat: chat-template
              chatTemplateKwargs:
                enable_thinking:
                  $var: thinking.enabled
                reasoning_effort:
                  $var: thinking.effort
                  omitWhenOff: true
              supportsStrictMode: false
            models:
              - id: {_quote(model_name)}
                name: {_quote(model_name)}
                contextWindow: {int(context_window)}
                maxTokens: {eff_max_tokens}
                input: [text, image]
                reasoning: true
                reasoningEfforts:
                  off: null
                  minimal: minimal
                  low: low
                  medium: medium
                  high: high
    - id: mcp-eta
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: {_quote(mcp_server_key)}
        transport: streamable-http
        url: {_quote(mcp_url)}
        headers:
          Authorization: {_quote(f'Bearer {mcp_token}')}
        toolCallTimeoutMs: {int(float(mcp_timeout_s) * 1000)}
        failOnStartupError: true
        reconnect:
          enabled: false
- id: persistent-bash
  disabled: true
- id: terminal-bash
  disabled: true
- id: compaction-basic
  config:
    thresholdRatio: 0.80
    headroomTokens: {eff_headroom_tokens}
    retainTokens: {min(DEFAULT_COMPACTION_KEEP_RECENT_TOKENS, eff_headroom_tokens)}
    maxTokens: {min(16384, eff_headroom_tokens)}
- id: session-title
  disabled: true
- id: session-log-deepseek
  disabled: true
- id: plugin-package-inventory-deepseek
  disabled: true
- id: deepseek-auth
  disabled: true
- id: llm-deepseek
  disabled: true
- id: deepseek-llm-api-extensions
  disabled: true
"""


def prepare_deepseek(cfg: HarnessConfig, bin_path: str, max_tokens: int) -> HarnessLaunch:
    cfg.tmp_dir.mkdir(parents=True, exist_ok=True)
    cfg.tmp_dir.chmod(0o700)
    dsh_home = cfg.tmp_dir / "dsh_home"
    dsh_home.mkdir(parents=True, exist_ok=True)
    patch_path = cfg.client_cfg_dir / "dsh_patch.yml"
    cfg._write_secret_file(patch_path, build_deepseek_harness_patch_yaml(
        provider=cfg.provider, base_url=cfg.base_url, model_name=cfg.model_name,
        mcp_server_key=cfg.mcp_server_key, mcp_url=cfg.mcp_url, mcp_token=cfg.mcp_token,
        context_window=cfg.context_window, max_tokens=max_tokens, http_timeout_ms=cfg.http_timeout_ms,
    ))
    env = {
        "DSH_HOME": str(dsh_home),
        "DSH_SYSTEM_PROMPT": cfg.sys_prompt,
        "DSH_CONTEXT_WINDOW": str(cfg.context_window),
        "DSH_TELEMETRY_DISABLED": "1",
        "VERL_GATEWAY_API_KEY": cfg.api_key or "EMPTY",
        "DEEPSEEK_API_KEY": "unused",
    }
    return HarnessLaunch([bin_path, "--profile", "sdk-minimal", "--patch", str(patch_path)], env)
