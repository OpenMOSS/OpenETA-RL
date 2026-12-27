#!/usr/bin/env python3
"""CLI entrypoint for PC2 real-robot live ``pi`` runner."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eta_runtime.real.pc2.pi_runner import main

if __name__ == "__main__":
    main()
