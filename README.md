<div align="center">

# η₀-RL (OpenETA-RL): Towards General Embodied Intelligence

<p>
  <a href="https://openmoss.ai/OpenETA-RL/"><img src="https://img.shields.io/badge/Project%20Page-openmoss.ai%2FOpenETA--RL-487AB0?style=flat-square" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.45317"><img src="https://img.shields.io/badge/arXiv-2612.45317-B31B1B?style=flat-square" alt="arXiv:2612.45317"></a>
  <a href="https://openmoss.ai/OpenETA-RL/ETA0-RL.pdf"><img src="https://img.shields.io/badge/Paper-PDF-2E5AA8?style=flat-square" alt="Technical Report PDF"></a>
  <a href="https://huggingface.co/OpenMOSS-Team/ETA-RL-27B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-ETA--RL--27B-FFD21E?style=flat-square" alt="Hugging Face Model"></a>
  <a href="https://huggingface.co/OpenMOSS-Team/ETA-RL-27B-DSpine"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20DSpine-ETA--RL--27B--DSpine-F9A825?style=flat-square" alt="Hugging Face DSpine Drafter"></a>
  <a href="https://arxiv.org/abs/2608.03924"><img src="https://img.shields.io/badge/Prior%20Work%20(OpenETA)-arXiv%3A2608.03924-B31B1B?style=flat-square" alt="OpenETA arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2E7D32?style=flat-square" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square" alt="Python 3.10+">
</p>

<p>
  <a href="https://arxiv.org/abs/2612.45317">arXiv</a> •
  <a href="assets/ETA0-RL.pdf">Paper (PDF)</a> •
  <a href="#demo-video">Video</a> •
  <a href="#method-overview">Method</a> •
  <a href="#main-results">Results</a> •
  <a href="#real-world-zero-shot-transfer">Real-World Transfer</a> •
  <a href="#installation">Installation</a> •
  <a href="#evaluation">Evaluation</a> •
  <a href="#real-robot-stack">Real-Robot Stack</a> •
  <a href="#rlvr-core">RLVR Core</a> •
  <a href="#citation">Citation</a>
</p>

<img src="assets/fig1_overview.png" alt="η₀-RL Overview: A general Robot-Use Agent trained purely in simulation" width="100%">

</div>

---

## Demo Video

https://github.com/user-attachments/assets/869eb36a-dca5-4569-aa3d-0842fb7d8195

> *Watch the full 1080p bilingual (EN / 中文) launch film on the [Project Page](https://openmoss.ai/OpenETA-RL/#launch-film).*

---

## Overview

Building embodied agents that generalize reliably across tasks, environments, and robots has long centered on specialist policies trained from robot demonstrations. Recent frontier multimodal agents point to a complementary paradigm: treating physical manipulation as a native agentic domain solved through perception, code, and tools, so that embodied capability extends a general model alongside its broad intelligence.

**η₀-RL** (**OpenETA-RL**) is a general **Robot-Use Agent (RUA)** trained from `Qwen3.8-27B` purely via simulation reinforcement learning with verifiable rewards (**RLVR**) and **zero human demonstrations**. We pair a flexible, transparent robotics environment across five open-source coding harnesses with automated trajectory and environment auditing, allowing RL to orchestrate the model's native reasoning, coding, and control priors through closed-loop physical feedback.

> **Paper:** [arXiv:2612.45317](https://arxiv.org/abs/2612.45317) ([PDF](https://openmoss.ai/OpenETA-RL/ETA0-RL.pdf)) &nbsp;|&nbsp; **Project Page:** [openmoss.ai/OpenETA-RL](https://openmoss.ai/OpenETA-RL/) &nbsp;|&nbsp; **Model Weights:** [OpenMOSS-Team/ETA-RL-27B](https://huggingface.co/OpenMOSS-Team/ETA-RL-27B) &nbsp;|&nbsp; **DSpine Drafter:** [OpenMOSS-Team/ETA-RL-27B-DSpine](https://huggingface.co/OpenMOSS-Team/ETA-RL-27B-DSpine) &nbsp;|&nbsp; **HF Collection:** [OpenMOSS-Team/openeta](https://huggingface.co/collections/OpenMOSS-Team/openeta)

### Key Highlights

- **Demonstration-Free Simulation RLVR (`11.2% → 79.3%`)**: Trained across 186 simulation tasks with deterministic verifiers only, η₀-RL lifts `Qwen3.8-27B` from **11.2%** to **79.3%** across 438 multi-simulator tasks (*Audited + Criteria*; **79.7%** with verifiers hidden; **68.2%** under raw prompts, still surpassing every baseline).
- **Strong Out-of-Distribution & Cross-Harness Transfer**: Reaches **82.2%** on unseen **LIBERO-Pro** (200 perturbation tasks), **76.0%** zero-shot on unseen **VLABench** (50 tasks), leads all three unseen **RoboDojo** tasks (**69.3%** / **28.7%** / **21.3%**), and improves all five open-source coding harnesses (`Codex`, `Kimi Code`, `DeepSeek`, `pi`, `OpenCode`) by **+63.1 to +75.1 pp**.
- **Zero-Shot Real-Robot Transfer Across Embodiments**: Transfers directly from simulation to physical robots with zero real-robot fine-tuning — reaching **86.7%** on a **Franka Research 3** (**100%** Clean table, **100%** Stack plates, **60%** Slot insertion vs. **13.3%** base) alongside four open-ended physical tasks, and generalizing zero-shot to an unseen **Dual-Arm PiPER** platform (**70%** / **20%** / **20%**).
- **Emergent Physical Self-Debugging**: Autonomously writes diagnostic Python scripts, cross-checks forward kinematics against RGB-D obstacles, switches low-level controllers (`OSC`, `joint_pd`, `cartesian_impedance`, or custom `100 Hz` control laws), and recovers from physical stalls.
- **Preserves & Improves General Intelligence**: Improves over the base model on every benchmark across 7 spatial, visual, and coding evaluations (17,046 samples): **74.17% → 75.44% (+1.26 pp)**, including **ERQA (+2.75 pp)**, **BLINK (+2.00 pp)**, **3DSRBench (+1.83 pp)**, and **LiveCodeBench v6 (+0.47 pp)**.

---

## Method Overview

<p align="center">
  <img src="assets/fig3_method.png" alt="η₀-RL Method Overview: Multi-turn rollout, off-policy RLVR, and closed-loop auditing" width="100%">
</p>

1. **Sandboxed Coding Workspace & Transparent Robot Stack**: Each episode runs inside a kernel-isolated workspace (`Landlock LSM` + `setpriv` UID isolation) wired to a lightweight Clean MCP interface (`observe`, `set_controller`, `execute`, `submit`) across five open-source coding harnesses (`pi`, `codex`, `kimi_code`, `opencode`, `deepseek_harness`). Privileged simulator ground truth stays hidden, while robot specifications, URDF/MJCF models, sensor logs, `robot_sdk/` utilities, and switchable low-level controllers—up to hot-loaded custom `100 Hz` control laws—remain transparently inspectable and opt-in.
2. **Closed-Loop Coding-Agent Auditing**: Automated pre-admission checks and online trajectory forensics continuously audit prompts, verifiers, physics/SDK edge cases, and task curricula so simulation rewards stay clean and faithful as policy capability scales.
3. **Off-Policy RLVR with Turn-Level Credit**: Combines deterministic binary verifiers, defect-turn rebalancing, pass-only effort-conditioned channel-weighted length regularization, token-level Truncated Importance Sampling (TIS), mean-only GRPO centering, and PEAR Top-K score centering with equal-episode loss aggregation.

---

## Main Results

### Multi-Simulator & Zero-Shot Unseen Benchmarks

Simulation success rates across standard suites (**LIBERO**, **RoboCasa**, **RoboTwin 2.0**) and unseen benchmarks (**LIBERO-Pro**, **RoboDojo**, **VLABench**), averaged over 5 fixed seeds per task under a matched 250K output-token budget:

| Model | LIBERO (40) | RoboCasa (47) | RoboTwin (50) | LIBERO-Pro (200) | RoboDojo: General Pick-up | RoboDojo: Stack Bowls | RoboDojo: Solve Equation | VLABench (50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen Base (`Qwen3.8-27B`) | 9.7% | 8.2% | 14.5% | 8.8% | 26.7% | 0.0% | 0.0% | 24.0% |
| PEAR | 72.0% | 25.1% | 17.2% | 61.5% | 39.9% | 0.7% | 12.2% | 17.2% |
| Neso-27B | 26.5% | 28.9% | 10.8% | 23.9% | 60.0% | 4.0% | 11.3% | 3.6% |
| **η₀-RL (Ours)** | **87.0%** | **60.9%** | **66.0%** | **82.2%** | **69.3%** | **28.7%** | **21.3%** | **76.0%** |

> Unseen benchmarks (`LIBERO-Pro`, `RoboDojo`, `VLABench`) use raw task prompts. On dual-arm RoboTwin 2.0, η₀-RL transfers at parity between held-out and trained tasks (**67.1%** on 17 OOD tasks vs. **65.5%** on 33 trained tasks).

### Held-Out OOD Scaling & Multi-Harness Transfer

<p align="center">
  <img src="assets/fig4_scaling.png" alt="Held-out OOD benchmark scaling and multi-harness transfer during RL" width="100%">
</p>

### Prompt & Verifier Protocol Ablation

<p align="center">
  <img src="assets/fig5_ablation.png" alt="Prompt and verifier protocol ablation across benchmarks" width="100%">
</p>

*Audited + Criteria* performs on par with *Audited Prompt* (verifiers hidden), confirming that resolving instruction ambiguity drives the gain. Even under unmodified *Raw Prompt* without verifier files, η₀-RL outperforms every baseline across all suites.

### Emergent Physical Self-Debugging ("Aha Moment")

<p align="center">
  <img src="assets/fig2_aha_moment.png" alt="Emergent physical self-debugging on a contact-rich RoboCasa task" width="100%">
</p>

When default OSC stalls against a mixer head (`30.4 N` peak contact force), η₀-RL inspects telemetry logs, runs forward kinematics against the RGB-D obstacle box, discovers that all four IK branches collide at `wrist1`, reconfigures via collision-free IK under `joint_pd`, clears the obstacle, and completes placement with zero safety violations.

### General Spatial, Visual & Coding Benchmarks

RL in physical simulation preserves and strengthens general intelligence across all 7 general benchmarks (17,046 samples):

<details open>
<summary><strong>View 7-Benchmark Breakdown (74.17% → 75.44%, +1.26 pp)</strong></summary>

| Benchmark (Metric) | Samples | Qwen Base (%) | η₀-RL (%) | Δ (pp) |
| :--- | :---: | :---: | :---: | :---: |
| ERQA (`acc`) | 400 | 64.50 | **67.25** | +2.75 |
| RealWorldQA (`acc`) | 765 | 82.75 | **83.40** | +0.65 |
| VSI-Bench (`8-cat macro`) | 5,130 | 54.36 | **55.41** | +1.05 |
| 3DSRBench (`Circular`) | 5,157 | 68.11 | **69.94** | +1.83 |
| CV-Bench (`acc`) | 2,638 | 90.98 | **91.08** | +0.10 |
| BLINK (`acc`) | 1,901 | 79.54 | **81.54** | +2.00 |
| LiveCodeBench v6 (`pass@1`) | 1,055 | 78.96 | **79.43** | +0.47 |
| **7-Bench Mean** | **17,046** | **74.17** | **75.44** | **+1.26** |

</details>

---

## Real-World Zero-Shot Transfer

Deployed directly from simulation without any real-robot fine-tuning across both a **Franka Research 3** (`1 kHz` control runtime) and an unseen **Dual-Arm PiPER** embodiment (10 trials per task):

<p align="center">
  <img src="assets/fig6_real_world.png" alt="Zero-shot real-world transfer on Franka FR3 and unseen Dual-Arm PiPER" width="100%">
</p>

Beyond quantitative tasks, η₀-RL solves open-ended real-world manipulation and drawing tasks—including multi-tier cup pyramid stacking, active hidden-block search with fall-recovery re-grasping, reference-image mascot sketching, and observational pumpkin sketching:

<p align="center">
  <img src="assets/fig7_real_demos.png" alt="Open-ended real-world physical demos on Franka FR3" width="100%">
</p>

---

## Repository Layout

```text
OpenETA-RL/
├── eta_runtime/   # Sim envs (LIBERO/Pro, RoboSuite, RoboCasa, RoboTwin 2.0, VLABench), Clean MCP, cuRobo, Landlock, 1 kHz real FR3 stack
├── eta_rl/        # 5 coding harnesses (pi, codex, kimi_code, opencode, deepseek_harness), Clean MCP eval runner, and RLVR core
├── datasets/      # Frozen evaluation manifests (fullbench438.json, ood72.json, ood_holdout.json)
├── configs/       # Franka FR3 + Robotiq 2F-85 geometry & PC2 camera configs
├── scripts/       # eval_control_v1.py, train_rlvr_example.py, demo_real_sim.py, run_real_pi.py, start_nuc_server.sh, hil_verify.py, hw_audit.py
└── tests/         # Offline unit tests
```

---

## Installation

We recommend using [uv](https://docs.astral.sh/uv/) to manage the Python environment:

```bash
uv venv --python 3.10
source .venv/bin/activate

# Install the extras you need:
uv pip install -e ".[eval,sim]"   # Evaluation & simulation runtime
uv pip install -e ".[train]"      # RLVR training core (PyTorch + FSDP2 + safetensors)
uv pip install -e ".[real-nuc]"   # Real-robot NUC (1 kHz FR3 + Robotiq 2F-85 daemon)
uv pip install -e ".[real-pc2]"   # Real-robot PC2 (MCP server, ZED cameras, pi runner)

# Optional: offline unit tests
uv pip install -e ".[dev]" && uv run pytest
```

---

## Evaluation

Evaluate any OpenAI-compatible multimodal endpoint (`vLLM`, `SGLang`, etc.) across the 5 coding harnesses (`pi`, `codex`, `kimi_code`, `opencode`, `deepseek_harness`):

```bash
# 1. Verify manifests & installed harnesses
uv run python scripts/eval_control_v1.py preflight

# 2. Run on OOD-72 or Full-Bench 438t (presets: default | no_criteria | raw_prompt | curobo_lib)
uv run python scripts/eval_control_v1.py run \
  --suite ood72 --preset default \
  --base-url http://127.0.0.1:8000/v1 --model OpenMOSS-Team/ETA-RL-27B \
  --max-concurrency 4 --output-dir /tmp/eval_ood72

# 3. Score results
uv run python scripts/eval_control_v1.py score \
  --eval-dir /tmp/eval_ood72 \
  --plan /tmp/eval_ood72/bus/eval_plan.json \
  --out-md /tmp/eval_ood72/report.md
```

---

## Real-Robot Stack

Mirrors the simulation Clean MCP + `robot_sdk/` contract on a physical **Franka Research 3** + **Robotiq 2F-85** + **3× ZED RGB-D** setup (see [eta_runtime/real/README.md](eta_runtime/real/README.md) for wire protocol, safety limits, and controller modes):

```bash
# 1. NUC: launch 1 kHz daemon (starts DISARMED for read-only HIL Step 1)
FR3_HOST=172.16.0.3 BIND_HOST=172.16.0.2 GRIPPER_PORT=/dev/ttyUSB0 bash scripts/start_nuc_server.sh

# 2. PC2: fill configs/pc2.json and run read-only HIL Step 1
cp configs/pc2.example.json configs/pc2.json
uv run python scripts/hil_verify.py --host 172.16.0.2 --pc2-config configs/pc2.json --step 1

# 3. Verify E-stop & clear workspace, restart NUC with --armed (or --allow-remote-arm on an isolated link),
#    complete HIL Steps 2–4, then run a physical task with pi:
ETA_LLM_API_KEY=<api-key> uv run python scripts/run_real_pi.py \
  --output runs/demo-01 --nuc-host 172.16.0.2 --pc2-config configs/pc2.json \
  --base-url https://<endpoint>/v1 --model OpenMOSS-Team/ETA-RL-27B \
  --task "Pick up the red block and place it into the basket."
```

---

## RLVR Core

`eta_rl/rl/` provides the compute-agnostic RLVR training core in pure PyTorch + FSDP2:

| Module | Description |
| :--- | :--- |
| `pear_loss.py` | PEAR Top-K score centering (`K=32`), token-level TIS (`C=2.0`), mean-only GRPO centering, `episode_token_mean` aggregation, and mass-conserving Signed Rebalance (`kappa=1.5`). |
| `length_reg.py` | Pass-only, effort-conditioned, channel-weighted length regularization anchored at the online passing median. |
| `batching.py` | Sparse top-K trajectory unpacking, VLM multimodal collation, and token-balanced microbatching. |
| `train_step.py` | FSDP2 / HuggingFace training step with chunked fused LM-head backward. |
| `trajectory_records.py` | Sparse top-K `safetensors` serialization and group outcome classification. |
| `reward.py` | Deterministic verifier reward mapping keeping environment/harness faults (`is_infra`) separate from `0.0` failures. |

---

## Citation

If you find **η₀-RL (OpenETA-RL)** or **OpenETA** useful in your research, please consider citing:

```bibtex
@article{openeta2026eta0rl,
  title         = {$\eta_0$-RL: Towards General Embodied Intelligence},
  author        = {{OpenETA Team}},
  journal       = {arXiv preprint arXiv:2612.45317},
  archivePrefix = {arXiv},
  eprint        = {2612.45317},
  primaryClass  = {cs.RO},
  year          = {2026},
  url           = {https://arxiv.org/abs/2612.45317}
}

@article{chen2026openeta,
  author        = {Yitong Chen and Zezheng Huai and Sixian Li and Yubang Wang and Haozhe Zhang and Yifei Zhang and Hechang Chen and Jingjing Gong and Yu-Gang Jiang and Xipeng Qiu},
  title         = {ETA: A New Agentic Paradigm for Embodied Tasks},
  journal       = {arXiv preprint arXiv:2608.03924},
  archivePrefix = {arXiv},
  eprint        = {2608.03924},
  year          = {2026}
}
```

---

## Acknowledgements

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
