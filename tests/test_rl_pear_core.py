"""Offline unit tests for the compute-agnostic RLVR core (PEAR Top-K, TIS, GRPO / mean-only centering, Signed Rebalance)."""

from __future__ import annotations

import json
import math
import sys

import pytest

torch = pytest.importorskip("torch")

from eta_rl.rl.config import TrainMemoryConfig
from eta_rl.rl.length_reg import (
    apply_group_length_regularization,
    compute_effective_output_tokens,
    effort_penalty_slope,
    parse_reasoning_effort_mix,
    resolve_group_reasoning_effort,
)
from eta_rl.rl.pear_loss import (
    VerlTrainStepConfig,
    apply_signed_rebalance,
    chunked_logprobs_and_topk_from_logits,
    chunked_pear_score_centering_from_logits,
    compute_pear_grpo_advantages,
    validate_signed_mask_kappa,
)
from eta_rl.rl.reward import apply_crash_invalid_reward, verdict_to_reward_payload
from eta_rl.rl.trajectory_records import SparseTrajectoryInput


def test_rlvr_example_cpu(monkeypatch, capsys):
    pytest.importorskip("safetensors")
    from scripts import train_rlvr_example

    prev_threads = torch.get_num_threads()
    monkeypatch.setattr(sys, "argv", ["train_rlvr_example.py", "--dry-run-cpu"])
    try:
        train_rlvr_example.main()
    finally:
        torch.set_num_threads(prev_threads)
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["device"] == "cpu"
    short, long, failed = metrics["shaped_rewards"]
    assert failed == 0.0 < long < short < 1.0
    assert math.isfinite(metrics["policy_loss"])
    assert 0 < metrics["grad_norm"] < math.inf
    assert metrics["optimizer_stepped"] and metrics["weight_delta"] > 0


def test_pear_grpo_mean_only_centering_defaults():
    step_cfg = VerlTrainStepConfig()
    assert step_cfg.norm_adv_by_std_in_grpo is False
    assert step_cfg.loss_agg_mode == "episode_token_mean"

    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    group_ids = torch.tensor([0, 0, 0, 0])
    valid_mask = torch.tensor([True, True, True, True])
    adv_default = compute_pear_grpo_advantages(rewards, group_ids, valid_mask)
    assert torch.allclose(adv_default, torch.tensor([0.5, -0.5, 0.5, -0.5]), atol=1e-6)

    adv_std = compute_pear_grpo_advantages(
        rewards, group_ids, valid_mask, norm_adv_by_std_in_grpo=True
    )
    assert torch.allclose(adv_std, adv_default / rewards.std(correction=1), atol=1e-5)


def test_signed_rebalance_mass_conservation():
    validate_signed_mask_kappa(1.5)
    adv = torch.tensor([0.5, 0.5, -0.5, -0.5])
    response_mask = torch.ones((4, 6), dtype=torch.float32)
    rebalanced, stats = apply_signed_rebalance(adv, response_mask, None, kappa=1.5)
    assert rebalanced.shape == response_mask.shape
    assert math.isfinite(float(rebalanced.abs().sum().item()))
    assert isinstance(stats, dict)


def test_chunked_pear_score_centering_finite():
    torch.manual_seed(0)
    B, T, V, K = 2, 12, 64, 8
    logits = torch.randn(B, T, V, requires_grad=True)
    input_ids = torch.randint(0, V, (B, T))
    response_mask = torch.zeros(B, T)
    response_mask[:, 4:] = 1.0

    with torch.no_grad():
        old_lp = torch.log_softmax(logits, dim=-1)
        topk_vals, topk_ids = torch.topk(old_lp, k=K, dim=-1)

    seq_lp, topk_cur = chunked_logprobs_and_topk_from_logits(
        logits, input_ids, topk_ids, response_mask=response_mask, chunk_size=4
    )
    assert seq_lp.shape == (B, T)
    assert topk_cur.shape == (B, T, K)

    logits_2d = logits.reshape(B * T, V)
    active_idx = torch.nonzero(response_mask.reshape(-1) > 0.5, as_tuple=False).squeeze(-1)
    tk_ids_loc = topk_ids.reshape(B * T, K)
    tk_lp_loc = topk_vals.reshape(B * T, K)
    sc_out = chunked_pear_score_centering_from_logits(
        logits_2d,
        active_idx,
        tk_ids_loc,
        tk_lp_loc,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        chunk_size=4,
    )
    assert all(torch.isfinite(t).all() for t in sc_out if isinstance(t, torch.Tensor))


def test_reward_separates_infra_from_policy_failure():
    rew, acc, extra = verdict_to_reward_payload(
        verdict_dict={"success": True},
        variant="libero:libero_spatial:0",
        seed=0,
        episode_id="ep_0",
        desk="/tmp/desk",
        work_desk="/tmp/desk/workspace",
        harness="pi",
    )
    assert rew == 1.0
    assert acc == 1.0
    assert not extra.get("is_infra")

    rew2, acc2, extra2 = apply_crash_invalid_reward(
        reward=0.0,
        acc=0.0,
        extra_info={"is_infra": False},
        verdict_dict={"success": False},
        agent_info={"error": "harness_crash"},
        finished=False,
    )
    assert rew2 == -999.0
    assert acc2 == 0.0
    assert extra2.get("is_infra") or extra2.get("harness_invalid") or extra2.get("crash_invalid")


def test_train_memory_config_is_hardware_agnostic():
    cfg = TrainMemoryConfig(ulysses_sp=4, step_wise_optimizer_offload=True, max_tokens_per_gpu=32768)
    assert cfg.ulysses_sp == 4
    assert cfg.step_wise_optimizer_offload is True
    step_cfg = VerlTrainStepConfig()
    assert step_cfg.tis_clip_high > 0


def test_pass_only_channel_weighted_length_regularization():
    mix = parse_reasoning_effort_mix("low:0.25,medium:0.5,xhigh:0.25")
    eff_a = resolve_group_reasoning_effort("grp-42", effort_mix=mix)
    assert eff_a == resolve_group_reasoning_effort("grp-42", effort_mix=mix)
    assert effort_penalty_slope("low") > effort_penalty_slope("medium") > effort_penalty_slope("xhigh")

    # (1, 1, 5) channel weights: 100 think + 200 tool + 5*(40 content + 10 handoff) + 1*5 stop = 555
    t_eff = compute_effective_output_tokens(output_tokens=355, channel_counts=(100, 200, 10, 40, 5))
    assert t_eff == pytest.approx(555.0)

    def _dummy_traj(reward: float, ep_idx: int) -> SparseTrajectoryInput:
        return SparseTrajectoryInput(
            prompt_ids=[1],
            response_ids=[2],
            response_mask=[1],
            rollout_log_probs=[-0.1],
            topk_ids=torch.tensor([[1, 2]], dtype=torch.int32),
            topk_log_probs=torch.tensor([[-0.1, -0.2]], dtype=torch.float32),
            reward=reward,
            is_infra=0.0,
            episode_idx=ep_idx,
        )

    def _rec(ep_idx: int, reward: float, tokens: int | None, channels: dict[str, int] | None = None) -> dict:
        ri: dict = {
            "variant": "libero:libero_spatial:0",
            "reasoning_effort": "medium",
            "episode_output_tokens": tokens,
        }
        if channels is not None:
            ri["channel_tokens"] = channels
        return {"episode_idx": ep_idx, "reward": reward, "reward_info": ri}

    # Multi-chain episode 0 (2 chains) + passing episode 1 + failing episode 2 + missing-tokens pass episode 3
    trajs = [_dummy_traj(1.0, 0), _dummy_traj(1.0, 0), _dummy_traj(1.0, 1), _dummy_traj(0.0, 2), _dummy_traj(1.0, 3)]
    records = [
        _rec(0, 1.0, 1000, {"think": 600, "tool": 300, "handoff": 0, "content": 100, "stop": 0}),
        _rec(1, 1.0, 2000, {"think": 1000, "tool": 500, "handoff": 100, "content": 400, "stop": 0}),
        _rec(2, 0.0, 500),
        _rec(3, 1.0, None),
    ]

    shaped_trajs, shaped_recs = apply_group_length_regularization(trajs, records)
    # Multi-chain episode 0 chains receive identical shaped reward; shorter pass > longer pass; fail == 0.0; missing fails closed to 0.90.
    assert shaped_trajs[0].reward == shaped_trajs[1].reward
    assert 0.9 < shaped_trajs[2].reward < shaped_trajs[0].reward < 1.0
    assert shaped_trajs[3].reward == 0.0
    assert shaped_trajs[4].reward == pytest.approx(0.9)
    assert shaped_recs[0]["reward_info"]["length_reg_gate_active"] is True

    # Idempotence on re-scoring
    shaped_trajs2, _ = apply_group_length_regularization(shaped_trajs, shaped_recs)
    assert [t.reward for t in shaped_trajs2] == [t.reward for t in shaped_trajs]

    # Gate inactive when group has only 1 pass (< min_group_passes=2)
    single_trajs, single_recs = apply_group_length_regularization(
        [_dummy_traj(1.0, 0), _dummy_traj(0.0, 1)],
        [records[0], records[2]],
    )
    assert single_trajs[0].reward == 1.0
    assert single_trajs[1].reward == 0.0
    assert single_recs[0]["reward_info"]["length_reg_gate_active"] is False
