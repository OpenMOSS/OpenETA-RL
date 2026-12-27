"""Thin clean MCP Streamable HTTP MCP server for RealRobotBackend.

Reuses ``eta_runtime.mcp.result`` image/error helpers and publishes compact,
capability-driven real-robot schemas with zero simulation leaks and explicit
``force_peak_n: null`` preservation when force telemetry is unavailable.
"""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations

from eta_runtime.mcp.result import CameraFrame, error_result, image_content

from .backend import RealRobotBackend

_OBSERVE_ANN = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_SET_CTRL_ANN = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_EXECUTE_ANN = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)
_SUBMIT_ANN = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False)


def _real_tool_result(payload: dict[str, Any], frames: list[CameraFrame]) -> CallToolResult:
    """Serialize real-robot lean payload WITHOUT dropping explicit null fields (e.g. force_peak_n: null)."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    content: list[Any] = [TextContent(type="text", text=text)]
    for frame in frames:
        content.append(TextContent(type="text", text=f"camera: {frame.name}"))
        content.append(image_content(frame))
    return CallToolResult(content=content, structured_content=None, is_error=False)


class RealRobotMCP:
    """Capability-driven Clean MCP façade over :class:`RealRobotBackend`."""

    def __init__(self, backend: RealRobotBackend) -> None:
        self.backend = backend
        self._schemas = backend.tool_schemas()
        caps = backend.capabilities
        modes = set(caps.get("modes") or ())
        sc_extras: list[str] = []
        if caps.get("supports_local_frame_compliance"):
            sc_extras.append("local-frame compliance")
        if "hybrid_force" in modes and caps.get("has_ft_sensor"):
            sc_extras.append("hybrid force")
        if "custom" in modes:
            sc_extras.append("closed-loop `custom` policy (`code` or `code_path`)")
        sc_desc = "Configure persistent controller mode and gains" + (f", plus {', '.join(sc_extras)}" if sc_extras else "") + "; settings persist across `execute` calls."
        ex_parts = ["Run one bounded motion segment (`include_images=false` by default)."]
        if caps.get("supports_per_call_gain_override"):
            ex_parts.append("Per-call gain/wrench overrides apply to this segment only and auto-rollback.")
        if any(m in modes for m in ("osc", "cartesian_impedance")):
            ex_parts.append("Without wrench_ff, an OSC or impedance move that stalls outside tolerance returns `settled` and skips the final gripper command.")
        self._descriptions = {
            "observe": "Capture RGB-D (`delivery='images'` or `'files'`), read raw proprioception (`delivery='state'`), or query normalized [0,1] 3D points on a prior `capture_id` without re-capturing.",
            "set_controller": sc_desc,
            "execute": " ".join(ex_parts),
            "submit": "Preempt and stop robot cleanly, then end the episode (idempotent).",
            "curobo_plan_motion": "Collision-checked motion planning from current joints to target poses.",
            "curobo_solve_ik": "Collision-checked inverse kinematics for a target pose.",
        }
        self._annotations = {
            "observe": _OBSERVE_ANN,
            "set_controller": _SET_CTRL_ANN,
            "execute": _EXECUTE_ANN,
            "submit": _SUBMIT_ANN,
            "curobo_plan_motion": _OBSERVE_ANN,
            "curobo_solve_ik": _OBSERVE_ANN,
        }

    async def list_tools(self) -> list[Tool]:
        return [
            Tool(
                name=name,
                description=self._descriptions[name],
                input_schema=schema,
                annotations=self._annotations[name],
            )
            for name, schema in self._schemas.items()
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        args = dict(arguments or {})
        try:
            if name not in self._schemas:
                return error_result(f"Unknown tool {name!r}")
            schema = self._schemas[name]
            # Some clients send explicit nulls for omitted optional arguments.
            for key in schema["properties"]:
                if args.get(key) is None and key not in schema.get("required", ()):
                    args.pop(key, None)
            json.dumps(args, allow_nan=False)
            error = next(Draft202012Validator(schema).iter_errors(args), None)
            if error:
                return error_result(f"{name}{error.json_path[1:]}: {error.message}")
            if name == "observe":
                payload, frames = await self.backend.observe(
                    delivery=args.get("delivery", "images"),
                    camera_names=args.get("camera_names"),
                    capture_id=args.get("capture_id"),
                    point_queries=args.get("point_queries"),
                    include_state=args.get("include_state"),
                )
            elif name == "set_controller":
                payload, frames = await self.backend.set_controller(args)
            elif name == "execute":
                payload, frames = await self.backend.execute(args)
            elif name == "submit":
                payload, frames = await self.backend.submit(
                    reason=args.get("reason"),
                    feedback=args.get("feedback"),
                )
            elif name == "curobo_plan_motion" and self.backend.curobo_planner is not None:
                res = self.backend.curobo_planner.plan_motion(**args)
                payload, frames = dict(res), []
            elif name == "curobo_solve_ik" and self.backend.curobo_planner is not None:
                res = self.backend.curobo_planner.solve_ik(**args)
                payload, frames = dict(res), []
            else:
                return error_result(f"Unknown tool {name!r}")
        except Exception as exc:
            return error_result(str(exc))
        return _real_tool_result(payload, frames)

    def build_mcp_server(self) -> MCPServer:
        """Bind handlers onto a standard ``mcp==2.2.0`` Streamable HTTP ``MCPServer`` for ``pi``."""
        facade = self

        class _RealMCPServer(MCPServer):
            async def list_tools(self) -> list[Tool]:
                return await facade.list_tools()

            async def call_tool(
                self,
                name: str,
                arguments: dict[str, Any],
                context: Any = None,
            ) -> CallToolResult:
                return await facade.call_tool(name, arguments)

        return _RealMCPServer("eta-real-v1")


def build_real_control_v1_server(backend: RealRobotBackend) -> RealRobotMCP:
    return RealRobotMCP(backend)


__all__ = ["RealRobotMCP", "build_real_control_v1_server"]
