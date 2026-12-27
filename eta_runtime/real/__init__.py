"""Real-Robot Control runtime (NUC 1 kHz control daemon + PC2 Clean MCP backend).

Top-level package import has zero side effects and pulls no heavy dependencies so
NUC deployments stay strictly Python + NumPy + franky (>= 2.1.0).
"""

from __future__ import annotations

PROTOCOL_VERSION = 1

__all__ = ["PROTOCOL_VERSION"]
