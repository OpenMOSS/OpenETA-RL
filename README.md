# OpenETA-RL

**OpenETA-RL** is an embodied agent reinforcement learning and evaluation framework built around **Default-Transparent, Denylist-Only** robot workspaces, a **Clean MCP** control interface, **zero-overhead default execution with opt-in `robot_sdk/`**, kernel-level **Landlock + UID isolation**, **5 open-source coding harnesses**, a **1 kHz real-robot Franka FR3 control runtime**, and a **compute-agnostic RLVR core** (PEAR Top-K Score Centering, token-level TIS, mean-only GRPO advantage centering, equal-episode `episode_token_mean` loss aggregation, pass-only effort-conditioned channel-weighted length regularization, and mass-conserving Signed Rebalance).

---

## Repository Layout

```text
OpenETA-RL/
├── eta_runtime/
│   ├── control_v1/        # Simulation environments (LIBERO, LIBERO-Pro, LIBERO-Pro2, RoboSuite,
│   │                      # RoboCasa, RoboTwin 2.0, and VLABench), Clean MCP server,
│   │                      # cuRobo bridge, deterministic verifiers, and opt-in robot_sdk/
│   ├── real/              # Real-robot runtime (1 kHz Franka FR3 NUC daemon + PC2 MCP/ZED/pi runner)
│   ├── landlock.py        # Kernel Landlock LSM + setpriv UID isolation & robot_sdk staging
│   └── mcp/               # Minimal MCP result & feedback helpers
├── eta_rl/
│   ├── harnesses/         # Wiring for 5 open-source coding harnesses (pi, codex, kimi_code,
│   │                      # opencode, deepseek_harness) + pi-cached-compaction extension
│   ├── isolation/         # Sanitized child environment & MuJoCo GL resolution
│   ├── contracts/         # Benchmark catalog, episode summary, stats, and atomic filesystem helpers
│   ├── eval/              # Standardized Clean MCP evaluation planner, local OpenAI-compatible runner & scorer
│   └── rl/                # Core RLVR training algorithm (PEAR Top-K, TIS, GRPO / mean-only centering,
│                          # episode_token_mean, Signed Rebalance, sparse top-K packing, chunked LM-head FSDP2)
├── datasets/control_v1/   # Frozen evaluation manifests (fullbench438.json, ood72.json)
├── configs/               # FR3 + Robotiq 2F-85 geometry and PC2 camera example configs
├── scripts/
│   ├── eval_control_v1.py # Standardized evaluation CLI (plan / preflight / run / score)
│   ├── run_real_pi.py     # Real-robot FR3 + pi evaluation runner
│   ├── start_nuc_server.sh# 1 kHz Franka FR3 NUC control daemon launcher
│   ├── hil_verify.py      # 4-step real-robot hardware-in-the-loop verification
│   └── hw_audit.py        # Real-robot controller & 3-camera projection audit
└── tests/                 # Offline unit tests (real-robot stack, Clean MCP/eval, RLVR core)
```

---

## 1. Installation

```bash
# Evaluation & simulation runtime
pip install -e ".[eval,sim]"

# RLVR training algorithm core (PyTorch + FSDP2 + safetensors)
pip install -e ".[train]"

# Real-robot NUC (1 kHz Franka FR3 + Robotiq 2F-85 daemon — minimal dependencies)
pip install -e ".[real-nuc]"

# Real-robot PC2 (MCP server, ZED cameras, pi runner)
pip install -e ".[real-pc2]"
```

---

## 2. Standardized Evaluation (Clean MCP + 5 Open-Source Coding Harnesses)

OpenETA-RL evaluates any OpenAI-compatible multimodal endpoint (**vLLM**, **SGLang**, etc.) using the **Clean MCP** interface across 5 open-source coding harnesses (`pi`, `codex`, `kimi_code`, `opencode`, `deepseek_harness`).

### Preflight & Plan Generation (CPU-only)

```bash
# Verify manifests and installed open harnesses in PATH
python scripts/eval_control_v1.py preflight

# Compile a deterministic evaluation plan for Full-Bench 438t or OOD-72
python scripts/eval_control_v1.py plan \
  --suite fullbench438 \
  --preset default \
  --out /tmp/plan_fullbench438.json
```

Available presets:
- `default`: Clean MCP, cuRobo MCP planner, clarified task instructions, read-only public criteria.
- `no_criteria`: Same as `default` with `task_checker.py` and `success_criteria.json` unlinked from the workspace.
- `raw_prompt`: Unmodified upstream benchmark instructions with criteria unlinked.
- `curobo_lib`: Same as `default` using the cuRobo Python library interface instead of MCP tools.

### Run & Score Locally Against Any OpenAI-Compatible Server

```bash
# Run planned groups against a local vLLM / SGLang / OpenAI-compatible server
python scripts/eval_control_v1.py run \
  --suite ood72 \
  --preset default \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3.8-27B \
  --max-concurrency 4 \
  --output-dir /tmp/eval_ood72

# Score finalized group statistics
python scripts/eval_control_v1.py score \
  --eval-dir /tmp/eval_ood72 \
  --plan /tmp/eval_ood72/bus/eval_plan.json \
  --out-md /tmp/eval_ood72/report.md
```

---

## 3. Real-Robot Evaluation (`eta_runtime/real`)

The real-robot stack mirrors the simulation **Clean MCP + `robot_sdk/`** contract on a physical **Franka Research 3 (FR3)** + **Robotiq 2F-85** gripper + **3× ZED RGB-D cameras** split across two machines:

1. **NUC (Real-Time Control Daemon, 1 kHz `franky` on dedicated robot Ethernet link)**:
   ```bash
   FR3_HOST=172.16.0.3 \
   BIND_HOST=172.16.0.2 \
   GRIPPER_PORT=/dev/ttyUSB0 \
   bash scripts/start_nuc_server.sh
   ```
2. **Hardware-in-the-Loop Verification (PC2)**:
   ```bash
   cp configs/pc2.example.json configs/pc2.json  # fill in your camera serials & extrinsics
   python scripts/hil_verify.py --host 172.16.0.2 --pc2-config configs/pc2.json --step 1
   python scripts/hil_verify.py --host 172.16.0.2 --step 2
   python scripts/hil_verify.py --host 172.16.0.2 --step 3
   python scripts/hil_verify.py --host 172.16.0.2 --step 4
   ```
3. **Run Real-Robot Evaluation with `pi`**:
   ```bash
   ETA_LLM_API_KEY=<your-api-key> python scripts/run_real_pi.py \
     --output runs/demo-01 \
     --nuc-host 172.16.0.2 \
     --pc2-config configs/pc2.json \
     --base-url https://<your-openai-compatible-endpoint>/v1 \
     --model <your-model-name> \
     --task "Pick up the red block and place it into the basket."
   ```

See [eta_runtime/real/README.md](eta_runtime/real/README.md) for the full wire protocol, safety envelopes, and controller modes (`joint_traj`, `cartesian_impedance`, `hybrid_force`, and sandboxed `custom`).

---

## 4. Core RLVR Training Algorithm (`eta_rl/rl/`)

The `eta_rl/rl/` package exposes the compute-agnostic core of our RLVR training algorithm in pure PyTorch + FSDP2, cleanly separated from cluster orchestration:

- **`eta_rl/rl/pear_loss.py`**:
  - **PEAR Top-K Score Centering** (`K=32`) with exact tail-mass absorption (`log(1 - sum_K p_i)`).
  - **Token-level Truncated Importance Sampling (TIS)** (`C=2.0`, bypass-REINFORCE, `KL=0`).
  - **Episode-level GRPO advantages** defaulting to **mean-only group centering** without std division (`norm_adv_by_std_in_grpo=False`, avoiding extreme-group `1/std` gradient spikes; multi-chain compaction aware).
  - **Equal-episode loss aggregation** defaulting to `loss_agg_mode="episode_token_mean"` (weighting each valid episode equally by `1 / T_e`, alongside `"token_mean"`).
  - **Mass-conserving Signed Rebalance** (`kappa=1.5`) with pure-PyTorch solver fallback.
- **`eta_rl/rl/length_reg.py`**: Pass-only, effort-conditioned (`low` / `medium` / `xhigh`), channel-weighted (`(1, 1, 5)` over `<think>`, tool calls, and text/handoff) length regularization gated on `>= 2` group passes and anchored at the online group passing median `L_q`.
- **`eta_rl/rl/batching.py`**: Sparse top-K trajectory unpacking, VLM multimodal collation, and token-balanced microbatch partitioning.
- **`eta_rl/rl/train_step.py`**: Standard FSDP2 / HuggingFace training step (`build_verl_train_step_fn`, `install_chunked_lm_head`) with loss-only chunked fused LM-head backward to avoid materializing `[B, T, V]` logits.
- **`eta_rl/rl/trajectory_records.py`**: Compact sparse top-K `safetensors` serialization & group outcome classification.
- **`eta_rl/rl/reward.py`**: Deterministic verifier verdict-to-reward conversion with strict separation of environment/harness failures (`is_infra`) from `0.0` policy failures.

---

## 5. Acknowledgements

OpenETA-RL builds upon and draws inspiration from many outstanding open-source projects and research efforts. We gratefully acknowledge:

- **[PEAR](https://github.com/mit-han-lab/pear)** (MIT HAN Lab) — for embodied reasoning RL insights and simulation-to-robot training design.
- **[Score Centering](https://github.com/martin-marek/score-centering)** (`arXiv:2609.20807`) — for the additive off-policy score-centering formulation that inspired our Top-K score-centering objective.
- **[MiMo](https://github.com/XiaomiMiMo)** and **[verl](https://github.com/verl-project/verl)** — for open-source RLVR training infrastructure, FSDP2/Ulysses sequence-parallelism foundations, and the mass-conserving Signed Rebalance formulation.
- **[cuRobo](https://github.com/NVlabs/curobo)** (NVIDIA) — for GPU-accelerated collision-free motion generation and kinematics.
- **[franky](https://github.com/TimSchneider42/franky)** & **[libfranka](https://github.com/frankarobotics/libfranka)** — for high-rate 1 kHz real-time Franka Research 3 impedance and trajectory control.
- **Open-Source Coding Harnesses**: **[pi](https://github.com/earendil-works/pi)** (`@mariozechner/pi-coding-agent`) & **[pi-cached-compaction](https://github.com/nicobailon/pi-cached-compaction)**, **[OpenAI Codex CLI](https://github.com/openai/codex)**, **[Kimi Code](https://github.com/MoonshotAI/kimi-code)** ([kimi-cli](https://github.com/MoonshotAI/kimi-cli)), **[OpenCode](https://github.com/anomalyco/opencode)**, and **[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)**.
- **Embodied Manipulation Benchmarks & Simulators**: **[MuJoCo](https://github.com/google-deepmind/mujoco)** & **[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)**, **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)**, **[LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO)**, **[LIBERO-Pro 2.0](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0)**, **[RoboSuite](https://github.com/ARISE-Initiative/robosuite)**, **[RoboCasa](https://github.com/robocasa/robocasa)**, **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)**, **[VLABench](https://github.com/OpenMOSS/VLABench)**.

---

## License

Released under the [Apache License 2.0](LICENSE).
