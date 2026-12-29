# ETA Real-Robot Runtime (`eta_runtime/real`)

A clean, safety-first split **NUC / PC2** runtime for agentic real-robot manipulation on a **Franka Research 3 (FR3)** with **Robotiq 2F-85** gripper, multi-view **ZED RGB-D** cameras, a lean **Clean MCP** control surface, and a read-only workspace **`robot_sdk`**.

## Architecture

```text
┌────────────────────────────────────────────────────────────────────┐
│ PC2 (Perception, MCP Gateway & Isolated Agent)                     │
│                                                                    │
│  ┌──────────────────────────────┐     UDS / Streamable HTTP        │
│  │ bwrap-isolated `pi` agent    │ ───────────────────────────┐     │
│  │ • bash / read / edit / write │                            ▼     │
│  │ • read-only staged robot_sdk │   RealRobotGateway (/mcp + /v1)  │
│  └──────────────────────────────┘            │                     │
│                                              ▼                     │
│  LabZedCameraProvider (3x ZED) ──► RealRobotBackend (Clean MCP)    │
│  + optional TriCamRecorder         • observe / set_controller      │
│                                    • execute / submit              │
│                                    • immutable trace_NNNN.npz      │
└──────────────────────────────────────────────┬─────────────────────┘
                                               │ TCP JSON-Lines (50 Hz state,
                                               │ 200 ms deadman lease, seq/ack)
                                               ▼
┌────────────────────────────────────────────────────────────────────┐
│ Real-Time NUC (Exclusive Hardware Owner)                           │
│                                                                    │
│  eta_runtime.real.nuc.server ────► RealControlEngine               │
│  • Single-writer session            • Workspace & gain clamping    │
│  • 5 ms watchdog / deadman stop     • Joint traj / Impedance /     │
│  • No MCP / LLM / user code           Hybrid force / 5–100Hz custom│
│                                              │                     │
│                                              ▼                     │
│                                     FR3HardwareAdapter (franky>=2.1)│
│                                     • 1 kHz native force/time stops│
│                                     • Robotiq 2F-85 + FT sensor    │
└────────────────────────────────────────────────────────────────────┘
```

### Design Highlights
- **Strict Privilege Separation**: The real-time NUC exclusively owns FCI, gripper, and force-torque hardware with zero LLM/MCP/user-code imports. The agent runs inside a network-isolated `bwrap` sandbox (with Linux Landlock support in `eta_runtime/landlock.py`) and reaches hardware solely through the authenticated MCP gateway.
- **Safety-First Motion Supervision**:
  - Standard-library TCP JSON-Lines transport (`wire.py`) with monotonic session/sequence numbering, 50 Hz telemetry push, and a **200 ms default deadman lease** (`250 ms` max sample age).
  - Native 1 kHz `franky` reaction guards (`Measure.FORCE_X/Y/Z` norm + `Measure.REL_TIME`) attached *before* motion start.
  - Explicit machine-state lifecycle (`DISARMED → IDLE → RUNNING → STOPPING → IDLE`, latched `FAULT` requiring manual recovery — never silently auto-clearing reflexes).
- **Capability-Driven Clean MCP Contract**: `observe`, `set_controller`, `execute`, and `submit` schemas plus `robot/robot_spec.json` are auto-generated directly from live NUC `get_capabilities()` telemetry.
- **Unified Geometry & Vision SDK (`robot_sdk`)**: Pure-NumPy SE(3), `quat_wxyz` math, calibrated axial-Z RGB-D unprojection/projection, foreground-protected patch depth, and linkage-accurate Robotiq 2F-85 `gripper_world_bounds`.

## Quickstart

Run these commands from the checkout root after [installing the relevant extras](../../README.md#installation) with `uv`. Replace the example ports with the actual serial devices, and omit `FT_PORT` if no external force-torque sensor is attached.

### 1. Start the NUC Server (Dedicated Isolated Robot Ethernet Link Only)
> **Network Safety**: Run the NUC control daemon only on a dedicated isolated robot Ethernet link (e.g., `BIND_HOST=172.16.0.2`), never on a shared or public network.

```bash
FR3_HOST=172.16.0.3 \
BIND_HOST=172.16.0.2 \
GRIPPER_TYPE=robotiq_2f85 \
GRIPPER_PORT=/dev/serial/by-id/<your-gripper-rs485> \
FT_PORT=/dev/serial/by-id/<your-ft-rs485> \
bash scripts/start_nuc_server.sh
```
The daemon starts **DISARMED** with remote arming disabled. Arming can fully open and close the Robotiq gripper during activation—verify the hardware emergency stop and clear the jaws and workspace before restarting with `--armed` (or `--allow-remote-arm` on a trusted isolated link).

### 2. Configure PC2 Cameras & Run 4-Step HIL Acceptance
Create `configs/pc2.json` from `configs/pc2.example.json`, pointing `calibration` to a JSON file mapping `<serial>_left` to 6-DoF extrinsics (`[x, y, z, rx, ry, rz]` meters / extrinsic XYZ Euler rad; `base_T_cam` for static cameras and `eef_T_cam` for the wrist camera):

```json
{
  "10000001_left": {"pose": [0.55, -0.45, 0.50, -2.1, 0.0, 0.78]},
  "10000002_left": {"pose": [0.55,  0.45, 0.50, -2.1, 0.0, 2.35]},
  "10000003_left": {"pose": [0.05,  0.00, 0.03,  0.0, 0.0, 1.57]}
}
```

Then run the 4-step HIL checks one at a time under supervision:
```bash
cp configs/pc2.example.json configs/pc2.json  # fill in ZED serials & calibration
uv run python scripts/hil_verify.py --host 172.16.0.2 --pc2-config configs/pc2.json --step 1
# Verify E-stop & clear workspace, restart NUC with --armed, then run steps 2–4:
uv run python scripts/hil_verify.py --host 172.16.0.2 --step 2
uv run python scripts/hil_verify.py --host 172.16.0.2 --step 3
uv run python scripts/hil_verify.py --host 172.16.0.2 --step 4
```

### 3. Run a Live Real-Robot Evaluation Episode
Set `ETA_LLM_API_KEY` in the PC2 environment and replace the endpoint URL. Video recording requires FFmpeg.

```bash
export ETA_LLM_API_KEY="your-api-key"
uv run python scripts/run_real_pi.py \
  --task "Pick up the red block and place it inside the basket." \
  --output runs/demo-01 \
  --nuc-host 172.16.0.2 \
  --pc2-config configs/pc2.json \
  --base-url https://your-openai-compatible-endpoint/v1 \
  --model OpenMOSS-Team/ETA-RL-27B \
  --record-video
```

### 4. Offline Tests (No Hardware Required)
```bash
uv run pytest -q tests/test_real_stack.py
```

## Safety Notice

Workspace bounds, gain limits, force guards, and software deadman leases are defense-in-depth layers and **never replace** Franka FCI safety configuration, physical guarding, or an independent hardware emergency stop (E-stop). Always validate with unloaded low-speed HIL tests after any hardware, gripper, load, or calibration change.
