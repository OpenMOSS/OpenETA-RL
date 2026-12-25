"""Translate backend results into MCP ``CallToolResult`` objects.

Two channels are kept separate, as the MCP 2026-07-28 tools spec recommends:

* ``content`` -- what the model reads: a human summary plus the serialized
  structured result (for backwards compatibility) and image blocks;
* ``structuredContent`` -- what the application reads: the validated Pydantic
  model, matching the tool's published ``outputSchema``.

Images are content blocks, never base64 inside structured content.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

from mcp.types import CallToolResult, ImageContent, TextContent
from pydantic import BaseModel


@dataclass(frozen=True)
class CameraFrame:
    """One camera frame returned by a bench backend."""

    name: str
    mime_type: str
    data: bytes
    width: int | None = None
    height: int | None = None


def image_content(frame: CameraFrame) -> ImageContent:
    return ImageContent(
        type="image",
        data=base64.b64encode(frame.data).decode("ascii"),
        mime_type=frame.mime_type,
    )


def tool_result(
    model: BaseModel,
    *,
    summary: str,
    frames: list[CameraFrame] | None = None,
) -> CallToolResult:
    """Return a successful tool result with text, JSON, and images."""
    payload: Any = model.model_dump(mode="json")
    text = f"{summary}\n\n{model.model_dump_json()}"
    content: list[Any] = [TextContent(type="text", text=text)]
    for frame in frames or []:
        content.append(TextContent(type="text", text=f"camera: {frame.name}"))
        content.append(image_content(frame))
    return CallToolResult(
        content=content,
        structured_content=payload,
        is_error=False,
    )


def error_result(message: str) -> CallToolResult:
    """Return an actionable tool execution error (``isError: true``).

    Per the spec, execution errors are for conditions the model can recover
    from (bad arguments, blocked motion, unknown episode handle).  Protocol
    errors are reserved for malformed requests and server bugs.
    """
    return CallToolResult(
        content=[TextContent(type="text", text=message)],
        structured_content=None,
        is_error=True,
    )
