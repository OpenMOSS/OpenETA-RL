"""PC2 Real-Robot Control live episode runner for ``pi`` coding agent.

Connects:
  - NUC 1 kHz Real-Robot Control server (default ``172.16.0.2:4243``)
  - Calibrated 3-camera ZED provider (NEURAL depth + optional background MP4 recording)
  - Local authenticated Streamable HTTP MCP gateway (``/mcp``) + OpenAI-compatible LLM proxy (``/v1``)
  - ``bwrap``-isolated ``pi`` coding agent (``@earendil-works/pi-coding-agent``) with staged read-only ``robot_sdk``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from mcp.server.lowlevel import Server as LowLevelMCPServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from eta_runtime.landlock import stage_robot_sdk
from eta_runtime.real.pc2.backend import RealRobotBackend
from eta_runtime.real.pc2.cameras import DEFAULT_PC2_CONFIG, LabZedCameraProvider
from eta_runtime.real.pc2.client import NucControlClient
from eta_runtime.real.pc2.contracts import build_real_robot_system_prompt
from eta_runtime.real.pc2.mcp_server import build_real_control_v1_server

DEFAULT_BASE_URL = (
    os.environ.get("ETA_LLM_BASE_URL")
    or os.environ.get("OPENAI_BASE_URL")
    or "http://127.0.0.1:8000/v1"
)
DEFAULT_MODEL = os.environ.get("ETA_LLM_MODEL", "auto")
DEFAULT_MAX_OUTPUT_TOKENS = 16384
DEFAULT_CONTEXT_WINDOW = 262144
DEFAULT_MCP_TIMEOUT_S = 600.0


def _sampling(body: dict[str, Any], route: str, upstream_model: str) -> dict[str, Any]:
    out = dict(body)
    out["model"] = upstream_model
    if route == "chat/completions":
        out["max_completion_tokens"] = min(
            int(out.get("max_completion_tokens") or out.get("max_tokens") or DEFAULT_MAX_OUTPUT_TOKENS),
            DEFAULT_MAX_OUTPUT_TOKENS,
        )
        out.pop("max_tokens", None)
        out["stream_options"] = {"include_usage": True} if out.get("stream") else None
        if out["stream_options"] is None:
            out.pop("stream_options", None)
    return out


def _image_count(body: dict[str, Any]) -> int:
    total = 0
    for m in body.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list):
            total += sum(1 for item in c if isinstance(item, dict) and item.get("type") in ("image_url", "image"))
    return total


def _build_lowlevel_mcp(facade: Any) -> LowLevelMCPServer:
    """Wrap RealRobotMCP onto mcp 2.x lowlevel.Server for Streamable HTTP."""

    async def on_list_tools(_ctx: Any, _params: Any = None) -> Any:
        from mcp.types import ListToolsResult

        return ListToolsResult(tools=await facade.list_tools())

    async def on_call_tool(_ctx: Any, params: Any) -> Any:
        return await facade.call_tool(params.name, dict(params.arguments or {}))

    return LowLevelMCPServer(
        name="eta-real-v1",
        version="1.0.0",
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


class RealRobotGateway:
    """Authenticated local gateway serving ``/mcp`` and forwarding ``/v1``."""

    def __init__(
        self,
        *,
        facade: Any,
        api_key: str,
        base_url: str,
        upstream_model: str,
        events_path: Path,
        max_calls: int | None = None,
    ) -> None:
        self.facade = facade
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.upstream_model = upstream_model
        self.events_path = events_path
        self.max_calls = max_calls
        self.mcp_token = secrets.token_urlsafe(24)
        self.model_token = secrets.token_urlsafe(24)
        self.count = 0
        self.total_output_tokens = 0
        self.client: httpx.AsyncClient | None = None

        lowlevel = _build_lowlevel_mcp(facade)
        self.mcp = StreamableHTTPSessionManager(
            app=lowlevel,
            json_response=True,
            stateless=True,
            security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        )

    def _record(self, event: str, **fields: Any) -> None:
        rec = {"t": round(time.time(), 3), "event": event, **fields}
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        req = Request(scope, receive)
        path = scope["path"]
        token = self.mcp_token if path == "/mcp" else self.model_token
        if not secrets.compare_digest(
            req.headers.get("authorization", "").encode(),
            ("Bearer " + token).encode(),
        ):
            await Response(status_code=401)(scope, receive, send)
            return
        if path == "/mcp":
            await self.mcp.handle_request(scope, receive, send)
            return
        if path in ("/v1/chat/completions", "/v1/responses") and req.method == "POST":
            resp = await self._proxy_llm(req, path[4:])
            await resp(scope, receive, send)
            return
        await Response(status_code=404)(scope, receive, send)

    async def _proxy_llm(self, req: Request, route: str) -> Response:
        if self.max_calls is not None and self.count >= self.max_calls:
            return JSONResponse({"error": {"message": "max_calls reached"}}, status_code=400)
        self.count += 1
        turn = self.count
        body = _sampling(await req.json(), route, self.upstream_model)
        images = _image_count(body)
        self._record("request", turn=turn, route=route, images=images, stream=bool(body.get("stream")))
        assert self.client is not None
        t0 = time.monotonic()
        upstream = self.client.build_request(
            "POST",
            self.base_url + "/" + route,
            json=body,
            headers={"Authorization": "Bearer " + self.api_key},
        )
        try:
            resp = await self.client.send(upstream, stream=True)
        except httpx.HTTPError as exc:
            self._record("upstream_failure", turn=turn, error=str(exc))
            return Response(status_code=502)
        if resp.status_code != 200:
            raw = await resp.aread()
            await resp.aclose()
            hint = raw.decode("utf-8", errors="replace")[:300].replace(self.api_key, "***")
            self._record("http_error", turn=turn, status=resp.status_code, message=hint)
            return JSONResponse({"error": {"message": hint}}, status_code=resp.status_code)

        if not body.get("stream"):
            data = json.loads(await resp.aread())
            await resp.aclose()
            usage = data.get("usage") or {}
            out_tok = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            self.total_output_tokens += int(out_tok)
            for c in data.get("choices", []):
                msg = c.get("message") or {}
                if "reasoning" in msg:
                    msg["reasoning_content"] = msg.pop("reasoning")
            self._record("response", turn=turn, elapsed_ms=round((time.monotonic() - t0) * 1000), usage=usage)
            return JSONResponse(data)

        async def _stream():
            last_usage = None
            try:
                async for line in resp.aiter_lines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        evt = json.loads(line[5:])
                        if evt.get("usage"):
                            last_usage = evt["usage"]
                        for c in evt.get("choices", []):
                            delta = c.get("delta") or {}
                            if "reasoning" in delta:
                                delta["reasoning_content"] = delta.pop("reasoning")
                        if route == "chat/completions":
                            line = "data: " + json.dumps(evt, ensure_ascii=False, separators=(",", ":"))
                    yield (line + "\n").encode()
            finally:
                await resp.aclose()
                if isinstance(last_usage, dict):
                    out_tok = last_usage.get("completion_tokens") or last_usage.get("output_tokens") or 0
                    self.total_output_tokens += int(out_tok)
                self._record("response", turn=turn, elapsed_ms=round((time.monotonic() - t0) * 1000), usage=last_usage)

        return StreamingResponse(_stream(), media_type="text/event-stream")


@asynccontextmanager
async def serve_gateway(gw: RealRobotGateway, uds_path: Path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(uds_path))
    sock.listen(64)
    os.chmod(uds_path, 0o600)

    tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp_sock.bind(("127.0.0.1", 0))
    port = int(tcp_sock.getsockname()[1])
    tcp_sock.close()

    cfg_tcp = uvicorn.Config(gw, host="127.0.0.1", port=port, log_level="warning")
    cfg_uds = uvicorn.Config(gw, uds=str(uds_path), log_level="warning")
    srv_tcp = uvicorn.Server(cfg_tcp)
    srv_uds = uvicorn.Server(cfg_uds)

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0), trust_env=False) as http_client:
        gw.client = http_client
        async with gw.mcp.run():
            t1 = asyncio.create_task(srv_tcp.serve())
            t2 = asyncio.create_task(srv_uds.serve(sockets=[sock]))
            while not (srv_tcp.started and srv_uds.started):
                await asyncio.sleep(0.05)
            try:
                yield port
            finally:
                srv_tcp.should_exit = True
                srv_uds.should_exit = True
                await asyncio.gather(t1, t2, return_exceptions=True)
                sock.close()


def _pi_mcp_ready_extension_js() -> str:
    """Deterministic Pi MCP readiness gate avoiding cold-start tool registration races."""
    return """export default function etaMcpReadyGate(pi) {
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
        const matched = pi.getAllTools().map((t) => t.name).filter((name) => name.startsWith(prefix));
        throw new Error(
            `Pi MCP readiness gate timed out after ${timeoutMs}ms waiting for >=${minTools} ${prefix}* tools (got ${matched.length})`
        );
    });
}
"""


def _prepare_pi_config(
    *,
    client_cfg_dir: Path,
    base_url: str,
    model_name: str,
    model_token: str,
    mcp_url: str,
    mcp_token: str,
    mcp_server_key: str,
    expected_mcp_tool_count: int,
    timeout_s: float,
) -> dict[str, str]:
    rig_dir = client_cfg_dir / "rig_pi"
    rig_dir.mkdir(parents=True, exist_ok=True)
    provider = "eta_pi"

    models_json = {
        "providers": {
            provider: {
                "baseUrl": base_url.rstrip("/"),
                "api": "openai-completions",
                "apiKey": model_token or "EMPTY",
                "compat": {
                    "supportsDeveloperRole": False,
                    "supportsReasoningEffort": False,
                    "maxTokensField": "max_tokens",
                    "thinkingFormat": "chat-template",
                    "chatTemplateKwargs": {
                        "enable_thinking": {"$var": "thinking.enabled"},
                        "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": True},
                    },
                    "supportsStrictMode": False,
                },
                "models": [
                    {
                        "id": model_name,
                        "name": model_name,
                        "reasoning": True,
                        "input": ["text", "image"],
                        "contextWindow": DEFAULT_CONTEXT_WINDOW,
                        "maxTokens": DEFAULT_MAX_OUTPUT_TOKENS,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                    }
                ],
            }
        }
    }
    (rig_dir / "models.json").write_text(json.dumps(models_json, indent=2), encoding="utf-8")

    http_timeout_ms = int(max(300.0, min(timeout_s, 1800.0)) * 1000)
    settings_json = {
        "httpIdleTimeoutMs": http_timeout_ms,
        "cacheWarming": "off",
        "enableInstallTelemetry": False,
        "enableAnalytics": False,
        "enableSkillCommands": False,
        "quietStartup": True,
        "defaultProjectTrust": "never",
        "branchSummary": {"skipPrompt": True},
        "retry": {"provider": {"timeoutMs": http_timeout_ms}},
        "compaction": {"enabled": True, "reserveTokens": 43690, "keepRecentTokens": 26214},
    }
    (rig_dir / "settings.json").write_text(json.dumps(settings_json, indent=2), encoding="utf-8")

    ext_dir = rig_dir / "extensions"
    ext_dir.mkdir(exist_ok=True)
    (ext_dir / "eta-mcp-ready.js").write_text(_pi_mcp_ready_extension_js(), encoding="utf-8")

    mcp_json = {
        "mcpServers": {
            mcp_server_key: {
                "url": mcp_url,
                "transport": "streamable-http",
                "headers": {"Authorization": f"Bearer {mcp_token}"},
                "exposure": "direct",
                "timeout": DEFAULT_MCP_TIMEOUT_S,
            }
        }
    }
    mcp_path = rig_dir / "mcp.json"
    mcp_path.write_text(json.dumps(mcp_json, indent=2), encoding="utf-8")
    os.chmod(mcp_path, 0o600)

    ns = re.sub(r"[^A-Za-z0-9_]", "_", mcp_server_key.strip())
    return {
        "PI_CODING_AGENT_DIR": str(rig_dir),
        "PI_OFFLINE": "1",
        "PI_TELEMETRY": "0",
        "ETA_PI_MCP_TOOL_PREFIX": f"mcp__{ns}__",
        "ETA_PI_MCP_MIN_TOOLS": str(max(1, int(expected_mcp_tool_count))),
        "ETA_PI_MCP_STARTUP_TIMEOUT_MS": str(max(120_000, int(min(timeout_s, DEFAULT_MCP_TIMEOUT_S) * 1000))),
    }


def _find_numeric_site_packages() -> list[Path]:
    cands: list[Path] = []
    extra = os.environ.get("ETA_NUMERIC_SITE_PACKAGES", "").strip()
    if extra:
        for item in extra.split(os.pathsep):
            if item.strip() and Path(item.strip()).is_dir():
                cands.append(Path(item.strip()))
    venv_sp = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if venv_sp.is_dir():
        cands.append(venv_sp)
    for item in sys.path:
        p = Path(item)
        if p.name in ("site-packages", "dist-packages") and p.is_dir() and p not in cands:
            cands.append(p)
    return cands


def _build_bwrap_entry(
    *,
    pi_bin: Path,
    desk: Path,
    workspace: Path,
    sdk_dir: Path,
    uds_path: Path,
    port: int,
) -> str:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bwrap (bubblewrap) is required to isolate the pi agent from NUC/FR3")
    relay_py = Path(__file__).resolve().with_name("relay.py")
    modules = pi_bin.parent.parent
    argv = [
        bwrap,
        "--die-with-parent",
        "--unshare-all",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/etc",
    ]
    for path in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/hosts", "/etc/passwd", "/etc/group"):
        if Path(path).exists():
            argv += ["--ro-bind", path, path]

    site_bases = _find_numeric_site_packages()
    for pkg in (
        "numpy", "numpy.libs",
        "scipy", "scipy.libs",
        "PIL", "pillow.libs",
        "cv2", "opencv_python.libs", "opencv_contrib_python.libs", "opencv_python_headless.libs",
    ):
        for base in site_bases:
            if (base / pkg).is_dir():
                argv += ["--ro-bind", str(base / pkg), "/opt/numeric/" + pkg]
                break

    argv += [
        "--setenv", "PYTHONPATH", f"/opt/numeric:{workspace / 'robot_sdk'}:{workspace}",
        "--symlink", "/usr/bin/python3", "/opt/bin/python",
        "--ro-bind", str(modules), str(modules),
        "--bind", str(desk), str(desk),
        "--ro-bind", str(sdk_dir), str(workspace / "robot_sdk"),
        "--ro-bind", str(uds_path), "/run/gateway.sock",
        "--ro-bind", str(relay_py), "/relay.py",
        "--chdir", str(workspace),
        "/usr/bin/python3", "-I", "/relay.py", str(port), str(pi_bin),
    ]
    wrapper = desk.parent / "entry_pi"
    path_env = f"export PATH={shlex.quote(str(pi_bin.parent))}:/opt/bin:/usr/bin:/bin\n"
    wrapper.write_text("#!/bin/sh\n" + path_env + "exec " + shlex.join(argv) + ' "$@"\n', encoding="utf-8")
    wrapper.chmod(0o700)
    return str(wrapper)


async def _run_pi_subprocess(
    *,
    entry_bin: str,
    workspace: Path,
    client_cfg_dir: Path,
    artifact_dir: Path,
    tmp_dir: Path,
    base_url: str,
    model_name: str,
    model_token: str,
    mcp_url: str,
    mcp_token: str,
    mcp_server_key: str,
    sys_prompt: str,
    user_prompt: str,
    thinking: str,
    expected_mcp_tool_count: int,
    timeout_s: float,
) -> tuple[bool, dict[str, Any]]:
    pi_env = _prepare_pi_config(
        client_cfg_dir=client_cfg_dir,
        base_url=base_url,
        model_name=model_name,
        model_token=model_token,
        mcp_url=mcp_url,
        mcp_token=mcp_token,
        mcp_server_key=mcp_server_key,
        expected_mcp_tool_count=expected_mcp_tool_count,
        timeout_s=timeout_s,
    )
    home_dir = client_cfg_dir / "home"
    home_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home_dir),
        "TMPDIR": str(tmp_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        **pi_env,
    }
    argv = [
        entry_bin, "-p", "--mode", "json", "--no-session", "--no-context-files",
        "--no-skills", "--no-prompt-templates", "--no-themes", "--offline",
        "--model", f"eta_pi/{model_name}", "--thinking", thinking,
        "--tools", f"read,bash,edit,write,mcp__{mcp_server_key}__*",
        "--system-prompt", sys_prompt, user_prompt,
    ]
    events_out = artifact_dir / "pi.events.jsonl"
    stderr_out = artifact_dir / "pi.stderr.log"

    with events_out.open("wb") as out_fh, stderr_out.open("wb") as err_fh:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(workspace),
            env=env,
            stdout=out_fh,
            stderr=err_fh,
            start_new_session=True,
        )
        timed_out = False
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
    exit_code = int(proc.returncode if proc.returncode is not None else -1)
    return (exit_code == 0 and not timed_out), {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "termination_reason": "timeout" if timed_out else ("completed" if exit_code == 0 else "error"),
    }


def _resolve_pi_bin(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise RuntimeError(f"Configured --pi-bin not found: {p}")
    env_pi = os.environ.get("ETA_PI_BIN", "").strip()
    if env_pi and Path(env_pi).is_file():
        return Path(env_pi).resolve()
    which_pi = shutil.which("pi")
    if which_pi:
        return Path(which_pi).resolve()
    local_pi = Path.cwd() / "node_modules" / ".bin" / "pi"
    if local_pi.is_file():
        return local_pi.resolve()
    raise RuntimeError(
        "Missing 'pi' binary (@earendil-works/pi-coding-agent). "
        "Install it with `npm install @earendil-works/pi-coding-agent` or pass `--pi-bin /path/to/pi`."
    )


async def run_episode(args: argparse.Namespace) -> dict[str, Any]:
    api_key = os.environ.get("ETA_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set ETA_LLM_API_KEY (or OPENAI_API_KEY) in environment")

    pi_bin = _resolve_pi_bin(args.pi_bin)
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.jsonl"

    client = NucControlClient(args.nuc_host, args.nuc_port)
    cams = LabZedCameraProvider(
        state_fn=client.state,
        pc2_config_path=args.pc2_config,
        record_video_dir=(out_dir / "video") if args.record_video else None,
        record_fps=args.video_fps,
    )
    # Open ZED cameras BEFORE connecting NUC 50 Hz TCP stream so ZED SDK init never stalls _rx_loop.
    cams.open()
    caps_init = client.connect()
    if str(client.state().get("machine_state") or "") == "DISARMED":
        client.arm()
    def_mode = str(caps_init.get("default_mode") or "cartesian_impedance")
    client.configure({"mode": def_mode})

    with tempfile.TemporaryDirectory(prefix="realv1-", dir="/tmp") as tmp_root:
        root = Path(tmp_root).resolve()
        desk = root / "desk"
        workspace = desk / "workspace"
        for sub in ("workspace", "tmp", "cli", "artifacts"):
            (desk / sub).mkdir(parents=True, exist_ok=True)
        (workspace / "work").mkdir(parents=True, exist_ok=True)

        # Reserve a directory for the read-only bind mount before backend SDK staging.
        (workspace / "robot_sdk").mkdir()
        sdk_dir = stage_robot_sdk(stage_parent=root / "sdk-cache")
        backend = RealRobotBackend(
            episode_id=out_dir.name,
            task_prompt=args.task,
            workspace_dir=workspace,
            nuc_client=client,
            camera_provider=cams,
            timeout_s=float(args.timeout) if args.timeout and args.timeout > 0 else 3600.0,
            python_bin="/usr/bin/python3",
            pixel_origin="center",
            camera_frame_target="base",
        )
        upstream_model = str(args.model or "").strip()
        if not upstream_model or upstream_model.lower() == "auto":
            async with httpx.AsyncClient(timeout=10.0, trust_env=False) as hc:
                mr = await hc.get(
                    args.base_url.rstrip("/") + "/models",
                    headers={"Authorization": "Bearer " + api_key},
                )
                mr.raise_for_status()
                mdata = mr.json().get("data") or []
                if not mdata:
                    raise RuntimeError("No models returned by upstream /v1/models")
                upstream_model = str(mdata[0]["id"])
        print(f"[REAL-V1] Resolved upstream model: {upstream_model}", flush=True)

        facade = build_real_control_v1_server(backend)
        gw = RealRobotGateway(
            facade=facade,
            api_key=api_key,
            base_url=args.base_url,
            upstream_model=upstream_model,
            events_path=events_path,
            max_calls=args.max_calls if args.max_calls > 0 else None,
        )

        loop = asyncio.get_running_loop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, backend.request_stop, "signal_stop")
            except NotImplementedError:
                pass

        try:
            uds_path = root / "gateway.sock"
            async with serve_gateway(gw, uds_path) as port:
                entry = _build_bwrap_entry(
                    pi_bin=pi_bin,
                    desk=desk,
                    workspace=workspace,
                    sdk_dir=sdk_dir,
                    uds_path=uds_path,
                    port=port,
                )
                base = f"http://127.0.0.1:{port}"
                timeout_eff = float(args.timeout) if args.timeout and args.timeout > 0 else 86400.0
                sys_prompt = build_real_robot_system_prompt(
                    backend.robot_spec,
                    python_bin=backend.python_bin,
                    timeout_s=backend.timeout_s,
                    has_curobo=backend.curobo_planner is not None,
                    available_packages=("numpy", "PIL", "scipy", "cv2"),
                )
                (out_dir / "system_prompt.txt").write_text(sys_prompt, encoding="utf-8")
                (out_dir / "robot_spec.json").write_text(
                    (workspace / "robot" / "robot_spec.json").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )

                ok, info = await _run_pi_subprocess(
                    entry_bin=entry,
                    workspace=workspace,
                    client_cfg_dir=desk / "cli",
                    artifact_dir=desk / "artifacts",
                    tmp_dir=desk / "tmp",
                    base_url=base + "/v1",
                    model_name="eta-rl-live",
                    model_token=gw.model_token,
                    mcp_url=base + "/mcp",
                    mcp_token=gw.mcp_token,
                    mcp_server_key="eta_control",
                    sys_prompt=sys_prompt,
                    user_prompt=args.task,
                    thinking=args.thinking,
                    expected_mcp_tool_count=len(backend.tool_schemas()),
                    timeout_s=timeout_eff,
                )

            for folder in ("obs", "traces", "work"):
                src = workspace / folder
                if src.is_dir():
                    shutil.copytree(src, out_dir / folder, dirs_exist_ok=True)
            if (desk / "artifacts").is_dir():
                shutil.copytree(desk / "artifacts", out_dir / "artifacts", dirs_exist_ok=True)

            summary = {
                "ok": bool(ok),
                "submitted": bool(backend._submitted),
                "turns": gw.count,
                "total_output_tokens": gw.total_output_tokens,
                "segments": backend._segment_count,
                "captures": backend._capture_count,
                "info": info,
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
            return summary
        finally:
            try:
                backend.close()
            finally:
                cams.close()
                client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="PC2 Real-Robot Control live pi runner")
    ap.add_argument("--task", required=True, help="Task prompt for the robot")
    ap.add_argument("--output", required=True, help="Output directory for episode logs/obs/traces/video")
    ap.add_argument("--nuc-host", default="172.16.0.2", help="NUC control server host/IP")
    ap.add_argument("--nuc-port", type=int, default=4243, help="NUC control server TCP port")
    ap.add_argument("--pc2-config", default=str(DEFAULT_PC2_CONFIG), help="PC2 camera config JSON path")
    ap.add_argument("--pi-bin", default=None, help="Path to @earendil-works/pi-coding-agent binary (or ETA_PI_BIN)")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible /v1 inference endpoint")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Upstream model ID or 'auto'")
    ap.add_argument("--thinking", default="medium")
    ap.add_argument("--max-calls", type=int, default=0, help="0 = unlimited turns")
    ap.add_argument("--timeout", type=float, default=0.0, help="0 = no hard runtime cap")
    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--video-fps", type=float, default=10.0)
    args = ap.parse_args()
    asyncio.run(run_episode(args))


if __name__ == "__main__":
    main()
