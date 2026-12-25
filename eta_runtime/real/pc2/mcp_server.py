"""Thin clean MCP Streamable HTTP MCP server for RealRobotBackend.

Reuses ``eta_runtime.mcp.result`` image/error helpers and publishes compact,
capability-driven real-robot schemas with zero simulation leaks and explicit
``force_peak_n: null`` preservation when force telemetry is unavailable.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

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


def _validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Strict, dependency-free JSON-schema subset validator for Clean MCP tool inputs."""
    if "anyOf" in schema:
        errs: list[str] = []
        for sub in schema["anyOf"]:
            try:
                _validate_schema(value, sub, path)
                return
            except ValueError as exc:
                errs.append(str(exc))
        raise ValueError(f"{path} did not match any allowed schema ({'; '.join(errs[:2])})")

    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} must be one of {schema['enum']!r}, got {value!r}")

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object, got {type(value).__name__}")
        props = schema.get("properties") or {}
        for req_k in schema.get("required") or ():
            if req_k not in value:
                raise ValueError(f"{path} missing required field {req_k!r}")
        addl = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                _validate_schema(v, props[k], f"{path}.{k}")
            elif addl is False:
                raise ValueError(f"{path} has unknown field {k!r}")
            elif isinstance(addl, dict):
                _validate_schema(v, addl, f"{path}.{k}")
    elif expected_type == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} must be a list, got {type(value).__name__}")
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise ValueError(f"{path} length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise ValueError(f"{path} length {len(value)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate_schema(item, item_schema, f"{path}[{idx}]")
    elif expected_type == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path} must be a string, got {type(value).__name__}")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise ValueError(f"{path} length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.match(str(schema["pattern"]), value) is None:
            raise ValueError(f"{path} {value!r} does not match pattern {schema['pattern']!r}")
    elif expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path} must be a finite number, got {type(value).__name__}")
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"{path} must be finite, got {value!r}")
        if "minimum" in schema and fv < float(schema["minimum"]):
            raise ValueError(f"{path}={fv} < minimum {schema['minimum']}")
        if "maximum" in schema and fv > float(schema["maximum"]):
            raise ValueError(f"{path}={fv} > maximum {schema['maximum']}")
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"{path} must be a boolean, got {type(value).__name__}")


class RealRobotMCP:
    """Capability-driven Clean MCP façade over :class:`RealRobotBackend`."""

    def __init__(self, backend: RealRobotBackend) -> None:
        self.backend = backend
        self._schemas = backend.tool_schemas()
        self._descriptions = {
            "observe": "Capture RGB-D (`delivery='images'` or `'files'`), read raw proprioception (`delivery='state'`), or query normalized [0,1] 3D points on a prior `capture_id` without re-capturing.",
            "set_controller": "Configure persistent controller mode, gains, local-frame compliance, hybrid force, or install a closed-loop `custom` policy (`code` or `code_path`); settings persist across `execute` calls.",
            "execute": "Run one bounded motion segment toward pose/joint/custom/gripper targets (`include_images=false` by default); per-call gain/wrench overrides apply to this segment only and auto-rollback.",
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
        if name not in self._schemas:
            return error_result(f"Unknown tool {name!r}")
        args = dict(arguments or {})
        try:
            _validate_schema(args, self._schemas[name], name)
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

        return _RealMCPServer("eta-real")


def build_real_mcp_server(backend: RealRobotBackend) -> RealRobotMCP:
    return RealRobotMCP(backend)


__all__ = ["RealRobotMCP", "build_real_mcp_server"]
