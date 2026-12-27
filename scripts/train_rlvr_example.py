#!/usr/bin/env python3
"""Run one RLVR update on three toy rollouts with CPU PyTorch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run_step() -> dict:
    import torch
    from torch import nn

    from eta_rl.rl.config import TrainMemoryConfig
    from eta_rl.rl.length_reg import apply_group_length_regularization
    from eta_rl.rl.pear_loss import VerlTrainStepConfig
    from eta_rl.rl.train_step import build_verl_train_step_fn
    from eta_rl.rl.trajectory_records import SparseTrajectoryInput

    vocab_size, top_k = 48, 8

    class TinyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, 16, device="cpu")
            self.lm_head = nn.Linear(16, vocab_size, device="cpu")

        def forward(self, input_ids, attention_mask=None):
            embeddings = self.embedding(input_ids)
            prefix_lengths = torch.arange(1, input_ids.shape[-1] + 1, device=input_ids.device)
            return self.lm_head(embeddings.cumsum(dim=-2) / prefix_lengths[:, None])

    # Seed only the CPU random number generator and restore it after model initialization.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = TinyCausalLM()

    prompt = [1, 2]
    trajectories, outcomes = [], []
    for episode, (response, reward) in enumerate([([3, 4], 1.0), ([3, 5, 6, 7], 1.0), ([8, 9, 10], 0.0)]):
        with torch.no_grad():
            tokens = torch.tensor(prompt + response, device="cpu")
            # A small behavior-policy offset makes the rollout and actor distributions differ.
            logits = model(tokens)[len(prompt) - 1 : -1]
            logits[:, 3] += 0.25
            rollout_log_probs = logits.log_softmax(dim=-1)
            topk_log_probs, topk_ids = rollout_log_probs.topk(top_k, dim=-1)
            sampled = rollout_log_probs.gather(-1, tokens[len(prompt):, None]).squeeze(-1)

        trajectories.append(SparseTrajectoryInput(
            prompt_ids=prompt, response_ids=response, response_mask=[1] * len(response),
            rollout_log_probs=sampled.tolist(), topk_ids=topk_ids, topk_log_probs=topk_log_probs,
            reward=reward, episode_idx=episode,
            repetition_mask=[0] * (len(response) - 1) + [int(reward == 0.0)],
        ))
        outcomes.append({
            "episode_idx": episode, "reward": reward,
            "reward_info": {"episode_output_tokens": len(response), "reasoning_effort": "medium"},
        })

    trajectories, _ = apply_group_length_regularization(trajectories, outcomes)
    before = model.lm_head.weight.detach().clone()
    profile = TrainMemoryConfig()
    # The standalone train step round-trips SparseTrajectoryInput through the sparse codec,
    # centers rewards within the group, applies Signed Rebalance, and backpropagates PEAR loss.
    train_step = build_verl_train_step_fn(
        VerlTrainStepConfig(topk_k=top_k, micro_batch_size=len(trajectories)),
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
    )
    metrics = train_step(profile, [{"group_uid": "toy", "trajectories": trajectories}], profile)
    return {
        "device": model.lm_head.weight.device.type,
        "shaped_rewards": [trajectory.reward for trajectory in trajectories],
        "policy_loss": metrics["actor/pg_loss"],
        "grad_norm": metrics["actor/grad_norm"],
        "optimizer_stepped": bool(metrics["optimizer_stepped"]),
        "weight_delta": float((model.lm_head.weight.detach() - before).norm()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run a single in-memory CPU update (the default).")
    parser.parse_args()

    import torch

    torch.set_num_threads(1)
    print(json.dumps(run_step(), allow_nan=False))


if __name__ == "__main__":
    main()
