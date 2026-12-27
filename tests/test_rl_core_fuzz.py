"""Deterministic CPU properties for the sparse RLVR training path."""

import math
import random
import statistics
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from eta_rl.rl.batching import (
    _compute_sample_multi_modal_inputs,
    _compute_sample_position_ids,
    partition_linear_token_micro_batches,
    reconstruct_sparse_ppo_batch,
)
from eta_rl.rl.length_reg import apply_group_length_regularization, effort_penalty_slope
from eta_rl.rl.pear_loss import (
    VerlTrainStepConfig,
    apply_signed_rebalance,
    chunked_logprobs_and_topk_from_logits,
    chunked_pear_score_centering_from_logits,
    compute_pear_grpo_advantages,
)
from eta_rl.rl.reward import apply_crash_invalid_reward, verdict_to_reward_payload
from eta_rl.rl.trajectory_records import (
    CodecAlignmentError,
    SparseTrajectoryInput,
    classify_group,
    pack_sparse_group_tensors,
    unpack_sparse_group_tensors,
)


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def rng():
    return torch.Generator(device="cpu").manual_seed(71053)


def test_grpo_compacted_groups_against_episode_reference():
    # Each tuple is (reward, valid chains). Reuse episode IDs across groups.
    groups = [
        [(0, [True])] * 8, [(1, [True])] * 8, [(math.nan, [False]), (1, [False])],
        [(1, [True])], [(1, [True])] + [(0, [True])] * 7, [(0, [True])] + [(1, [True])] * 7,
        [(1, [True, False]), (0, [True]), (0.5, [True] * 3), (1, [True, True])],
    ]
    rows = []
    for group, episodes in enumerate(groups):
        valid = [reward for reward, chains in episodes if all(chains)]
        std = statistics.stdev(valid) if len(valid) > 1 else 0
        for episode, (reward, chains) in enumerate(episodes):
            centered = reward - statistics.mean(valid) if all(chains) else 0
            for ok in chains:
                rows.append((reward, group, episode, ok, centered, centered / (std + 1e-6)))
    random.Random(109).shuffle(rows)
    rewards, gids, eids, mask, mean_only, normalized = (torch.tensor(col) for col in zip(*rows))
    for normalize, expected in [(False, mean_only), (True, normalized)]:
        actual = compute_pear_grpo_advantages(
            rewards, gids, mask, episode_ids=eids, norm_adv_by_std_in_grpo=normalize,
        )
        torch.testing.assert_close(actual, expected)


def test_grpo_rejects_inconsistent_chains():
    with pytest.raises(ValueError, match="Inconsistent rewards"):
        compute_pear_grpo_advantages(
            torch.tensor([0.0, 1.0]), torch.tensor([3, 3]), torch.tensor([True, True]),
            episode_ids=torch.tensor([5, 5]),
        )


@pytest.mark.parametrize("kappa", [1.0, 1.5])
def test_signed_weighted_mass_and_scale_limits(rng, kappa):
    for i in range(60):
        b, t = torch.randint(1, 18, (2,), generator=rng).tolist()
        adv = torch.randn(b, generator=rng)
        adv = (adv, adv.abs(), -adv.abs(), torch.zeros_like(adv))[i % 4]
        weights = torch.rand(b, generator=rng) + 0.01
        valid = torch.rand(b, t, generator=rng) < (i % 6) / 5
        repeat = torch.rand(b, t, generator=rng) < (i % 5) / 4
        before = adv[:, None] * valid
        out, stats = apply_signed_rebalance(adv, valid.clone(), repeat, kappa=kappa, row_weights=weights)
        assert out.shape == valid.shape and torch.isfinite(out).all()
        assert not out[~valid].any()
        torch.testing.assert_close(out[repeat], before[repeat].clamp_max(0) * kappa)
        for sign, name in [(1, "pos"), (-1, "neg")]:
            mass = (sign * before.double()).clamp_min(0) * weights[:, None]
            clean, hit = mass[~repeat].sum().item(), mass[repeat].sum().item()
            # Only clean tokens can compensate for hits, up to the configured scale limits.
            target = min(clean + hit, 2 * clean) if sign == 1 else max(clean + hit, kappa * hit + 0.5 * clean)
            actual = ((sign * out.double()).clamp_min(0) * weights[:, None]).sum().item()
            assert actual == pytest.approx(target, rel=1e-7, abs=1e-8)
            selected = (sign * before > 0) & ~repeat
            torch.testing.assert_close(out[selected], before[selected] * stats[f"penalty/signed/{name}_scale"])


def test_signed_empty_shard_participates_in_reduction():
    def reduce_remote(vec):
        assert vec.tolist() == [0.0] * 6
        vec.add_(vec.new_tensor([1, 4, 2, 8, 3, 5]))

    out, stats = apply_signed_rebalance(
        torch.empty(0), torch.empty(0, 7), None, kappa=1.5, local_empty_shard=True, all_reduce_fn=reduce_remote,
    )
    assert out.shape == (0, 7)
    assert stats["penalty/signed/pos_scale"] == 1.25
    assert stats["penalty/signed/neg_scale"] == 0.75


def test_signed_zero_kappa_disables_scaling_with_shadow_counts():
    assert VerlTrainStepConfig(signed_mask_kappa=0.0).signed_mask_kappa == 0.0
    adv = torch.tensor([0.5, -0.5])
    valid = torch.tensor([[True, True, False], [True, True, True]])
    repeat = torch.tensor([[True, False, True], [False, True, True]])
    out, stats = apply_signed_rebalance(adv, valid, repeat, kappa=0.0)
    torch.testing.assert_close(out, adv[:, None] * valid.float())
    assert stats["penalty/signed/pos_hit_tokens"] == 1.0
    assert stats["penalty/signed/neg_hit_tokens"] == 2.0
    assert stats["penalty/signed/pos_mass_removed"] == 0.0
    assert stats["penalty/signed/pos_scale"] == 1.0
    assert stats["penalty/signed/neg_scale"] == 1.0


@pytest.mark.parametrize("kappa", [-1, 0.01, 0.99, math.nan, math.inf])
def test_signed_invalid_kappa(kappa):
    with pytest.raises(ValueError, match="kappa"):
        apply_signed_rebalance(torch.ones(1), torch.ones(1, 2), None, kappa=kappa)


@pytest.mark.parametrize("case", ["uniform", "peaked", "opposite", "random"])
def test_chunked_values_and_gradients_against_dense(rng, case):
    b, t, v, k = 2, 13, 19, 5
    logits = torch.empty(b, t, v).uniform_(-40, 40, generator=rng)
    old = torch.randn(b, t, v, generator=rng)
    if case == "uniform":
        logits.fill_(40)
        old.zero_()
    elif case in ("peaked", "opposite"):
        logits.fill_(-40)[..., 0] = 40
        old.fill_(-40)[..., int(case == "opposite")] = 40
    logits.requires_grad_()
    old_lp, ids = old.log_softmax(-1).topk(k)
    tokens = torch.randint(v, (b, t), generator=rng)
    mask = torch.rand(b, t, generator=rng) > 0.2
    mask[:, 0] = False
    active = mask.flatten().nonzero().flatten()
    dense = logits.log_softmax(-1)
    shifted = dense.roll(1, dims=1)
    token_lp = shifted.gather(-1, tokens[..., None]).squeeze(-1) * mask
    head_lp = shifted.gather(-1, ids) * mask[..., None]

    # The score-centering backward treats the importance residual as a fixed coefficient.
    actor = dense.gather(-1, ids)[mask]
    p, q = actor.detach().exp(), old_lp[mask].exp()
    pm, qm = p.sum(-1), q.sum(-1)
    tail_ratio = (1 - qm).clamp_min(1e-6) / (1 - pm).clamp_min(1e-6)
    residual = torch.minimum(p, 2 * q) - (2 * tail_ratio).clamp_max(1)[:, None] * p
    score = (residual * actor).sum(-1)
    sampled = dense.gather(-1, tokens[..., None]).squeeze(-1)[mask]
    reference = (token_lp, head_lp, score, score.detach(), qm, pm, sampled)

    def gradient(outputs):
        token, head, sc, _, _, _, sample = outputs
        loss = token.sum() + head.mean() + sc.sum() - 0.25 * sample.sum()
        return torch.autograd.grad(loss, logits)[0]

    ref_grad = gradient(reference)
    for size in (1, 7, b * t):
        lp = chunked_logprobs_and_topk_from_logits(logits, tokens, ids, response_mask=mask, chunk_size=size)
        sc = chunked_pear_score_centering_from_logits(
            logits.reshape(-1, v), active, ids.reshape(-1, k), old_lp.reshape(-1, k),
            clip_ratio_low=0.2, clip_ratio_high=0.28, chunk_size=size,
            sampled_ids_loc=tokens.flatten(), return_head_masses=True,
        )
        outputs = (*lp, *sc)
        grad = gradient(outputs)
        for actual, expected in zip((*outputs, grad), (*reference, ref_grad), strict=True):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-5)


def trajectory(ep=0, reward=1.0, **changes):
    return replace(SparseTrajectoryInput(
        episode_idx=ep, reward=reward, prompt_ids=[1, 2], response_ids=[3, 4], response_mask=[1, 0],
        rollout_log_probs=[-1.0, -2.0], topk_ids=torch.tensor([[3, 7], [4, 8]]),
        topk_log_probs=torch.tensor([[-1.0, -2.0], [-2.0, -3.0]]),
    ), **changes)


def record(ep=0, reward=1.0, **info):
    return {"episode_idx": ep, "reward": reward, "reward_info": info}


def test_length_pass_gate_counts_episodes():
    passed = record(episode_output_tokens=100)
    failed = record(1, 0.0, episode_output_tokens=50)
    chains = [trajectory(), trajectory(chain_idx=1), trajectory(1, 0.0)]
    with pytest.raises(ValueError, match="min_group_passes"):
        apply_group_length_regularization(chains, [passed, failed], min_group_passes=0)
    for threshold, expected in [(1, 0.9875), (2, 1.0)]:
        shaped, records = apply_group_length_regularization(chains, [passed, failed], min_group_passes=threshold)
        assert [t.reward for t in shaped] == [expected, expected, 0.0]
        assert records[0]["reward_info"]["length_reg_group_pass_count"] == 1
    shaped, _ = apply_group_length_regularization([chains[-1]], [failed], min_group_passes=1)
    assert shaped[0].reward == 0.0


@pytest.mark.parametrize("tokens", [None, 0, True, False, -1, math.nan, math.inf])
def test_length_unaccounted_pass_fails_closed(tokens):
    info = {} if tokens is None else {"episode_output_tokens": tokens}
    shaped, records = apply_group_length_regularization([trajectory()], [record(**info)], c_max=0.2)
    assert shaped[0].reward == 0.8
    assert records[0]["reward_info"]["length_reg_group_pass_count"] == 0


def test_length_median_effort_exclusions_and_idempotence():
    channels = {"think": 10, "tool": 0, "handoff": 10, "content": 30, "stop": 0}
    trajs = [trajectory(1), trajectory(), trajectory(1, chain_idx=1), trajectory(2, 0.5), trajectory(3, is_infra=1)]
    slopes = [effort_penalty_slope(e) for e in ("low", "medium", "xhigh")]
    assert slopes[0] > slopes[1] > slopes[2] > 0
    for effort, slope in zip(("low", "medium", "xhigh"), slopes, strict=True):
        records = [
            record(0, episode_output_tokens=100, channel_tokens=channels, reasoning_effort=effort),
            record(1, episode_output_tokens=50, channel_tokens=channels, reasoning_effort=effort),
            record(2, 0.5, variant="ObstacleWipe", episode_output_tokens=1),
            record(3, is_infra=1, episode_output_tokens=9999),
        ]
        # Episode 0 falls back to the reported total, episode 1 costs 10 + 5 * 40.
        short, long = [round(1 - slope * cost / 155, 6) for cost in (100, 210)]
        shaped, updated = trajs, records
        for iteration in range(3):
            shaped, updated = apply_group_length_regularization(shaped, updated)
            assert [t.reward for t in shaped] == [long, short, long, 0.5, 1.0]
            assert updated[2:] == records[2:]
            assert [r["reward_info"]["effective_output_tokens"] for r in updated[:2]] == [100, 210]
            assert updated[0]["reward_info"]["length_reg_group_ref_tokens"] == 155
            if iteration == 0:
                first = updated
            assert updated == first


def test_infra_rewards_stay_excluded_through_shaping_and_batching():
    rewards = [math.nan, math.inf, -math.inf, -999.0, 1.0, 1.0, 0.0]
    flags = [0, 0, 0, 0, 1, 0, 0]
    for end, status, count in [(5, "all_infra", 0), (6, "all1", 1), (7, "mid", 2)]:
        group = classify_group(rewards[:end], flags[:end])
        assert (group.status, group.valid_count, group.total_count, group.keep_tensors) == (status, count, end, count > 1)
    trajs = [trajectory(i, r, is_infra=flags[i]) for i, r in enumerate(rewards)]
    records = [record(i, r, is_infra=flags[i], episode_output_tokens=10) for i, r in enumerate(rewards)]
    shaped, updated = apply_group_length_regularization(trajs, records)
    batch = reconstruct_sparse_ppo_batch([{"trajectories": shaped}], topk_k=2)
    assert batch["valid_mask"].tolist() == [False] * 5 + [True, True]
    assert batch["response_mask"].sum(1).tolist() == [0] * 5 + [1, 1]
    assert updated[:5] == records[:5]
    assert shaped[5].reward == 1.0


def test_infra_without_a_verdict_bypasses_length_shaping():
    records = [{"is_infra": 1, "reward": None}]
    shaped, updated = apply_group_length_regularization([trajectory(reward=-999.0, is_infra=1)], records)
    assert updated == records
    assert shaped[0].reward == -999.0


@pytest.mark.parametrize("flag", [math.nan, math.inf, -math.inf])
def test_nonfinite_infra_flag_excludes_row(flag):
    batch = reconstruct_sparse_ppo_batch([{"trajectories": [trajectory(is_infra=flag)]}], topk_k=2)
    assert not batch["valid_mask"].any()
    assert classify_group([1.0], [flag]).status == "all_infra"


def test_reward_patch_threshold_safety_and_checker_precedence():
    edge = math.nextafter(0.85, 0.0)
    for a, b, expected in [(edge, edge, 0.0), (edge, 0.85, 0.5), (0.85, edge, 0.5), (0.85, 0.85, 1.0)]:
        for collision in (0, 1):
            verdict = {"total_markers": 2, "region1_coverage": a, "region2_coverage": b, "obstacle_collision_steps": collision}
            reward, acc, info = verdict_to_reward_payload(
                verdict_dict=verdict, variant="ObstacleWipe", seed=1, episode_id="test", desk="", work_desk="",
            )
            assert (reward, acc, info["is_infra"]) == (0.0 if collision else expected, 0.0, 0.0)
    reward, acc, info = apply_crash_invalid_reward(
        reward=1.0, acc=1.0, extra_info={"sft_eligible": True},
        verdict_dict={"success": True, "checker_error": "bad trace"}, agent_info={}, finished=True,
    )
    assert (reward, acc, info["is_infra"], info["sft_eligible"]) == (-999.0, 0.0, 1.0, False)


@pytest.mark.parametrize("k", [1, 5, 32])
def test_sparse_roundtrip_and_batch_offsets(rng, k):
    rows = []
    for i, n in enumerate((0, 1, 7, 8, 9, 17, 31)):
        mask = torch.rand(n, generator=rng) < (i % 4) / 3
        lp, ids = torch.randn(n, 41, generator=rng).log_softmax(-1).topk(k)
        rows.append(trajectory(
            i // 2, chain_idx=i % 2, prompt_ids=list(range(1, i + 2)), response_ids=ids[:, 0],
            response_mask=mask, repetition_mask=~mask, tool_call_error_mask=mask.flip(0),
            rollout_log_probs=lp[:, 0], topk_ids=ids, topk_log_probs=lp, multi_modal_bytes=bytes(range(i)),
        ))
    packed = pack_sparse_group_tensors(rows, topk=k)
    sparse = [replace(t, topk_ids=t.topk_ids[t.response_mask], topk_log_probs=t.topk_log_probs[t.response_mask])
              for t in rows]
    torch.testing.assert_close(pack_sparse_group_tensors(sparse, topk=k), packed, rtol=0, atol=0)
    decoded = unpack_sparse_group_tensors(packed, strict_finite=True)
    batch = reconstruct_sparse_ppo_batch([{"trajectories": sparse}], topk_k=k, lazy_pixels=True)
    for i, (src, dst) in enumerate(zip(rows, decoded, strict=True)):
        mask = src.response_mask
        p, n = len(src.prompt_ids), len(mask)
        assert (dst.episode_idx, dst.chain_idx, dst.multi_modal_bytes) == (i // 2, i % 2, bytes(range(i)))
        assert dst.prompt_ids.tolist() == src.prompt_ids
        assert torch.equal(dst.response_ids, src.response_ids)
        assert torch.equal(dst.nnz_resp_indices, mask.nonzero().flatten())
        assert torch.equal(dst.lm_positions_nnz, mask.nonzero().flatten() + p - 1)
        for field in ("response_mask", "repetition_mask", "tool_call_error_mask"):
            assert torch.equal(getattr(dst, field), getattr(src, field))
        for field in ("topk_ids", "topk_log_probs", "rollout_log_probs"):
            actual = getattr(dst, field)
            assert torch.equal(actual[mask], getattr(src, field)[mask].to(actual.dtype))
            assert not actual[~mask].any()
        assert dst.topk_log_probs.dtype == torch.float16
        assert torch.equal(batch["response_mask"][i, p:p+n], mask)
        assert torch.equal(batch["topk_ids"][i, p:p+n], dst.topk_ids)
        assert torch.equal(batch["topk_log_probs"][i, p:p+n], dst.topk_log_probs)


def test_codec_rejects_misaligned_inputs_and_corrupt_payloads():
    for bad in (trajectory(response_mask=[1]), trajectory(topk_ids=torch.ones(3, 2)),
                trajectory(topk_log_probs=torch.zeros(2, 3)), trajectory(rollout_log_probs=[])):
        with pytest.raises(CodecAlignmentError):
            pack_sparse_group_tensors([bad], topk=2)
    packed = pack_sparse_group_tensors([trajectory()], topk=2)
    for field in ("lm_positions_nnz", "resp_indices_nnz"):
        with pytest.raises(CodecAlignmentError):
            unpack_sparse_group_tensors({**packed, field: packed[field] + 1})
    for field in ("topk_ids_nnz", "topk_log_probs_nnz", "repetition_mask_bits", "tool_call_error_mask_bits"):
        with pytest.raises(CodecAlignmentError):
            unpack_sparse_group_tensors({**packed, field: packed[field][..., :-1]})


def test_dynamic_token_budget_properties():
    rng = random.Random(3217)
    for n in range(64):
        cap = rng.randint(1, 100)
        lengths = [rng.randint(1, 120) for _ in range(n)]
        minimum = rng.randint(0, n + 3)
        base = partition_linear_token_micro_batches(lengths, cap)
        bins = partition_linear_token_micro_batches(lengths, cap, min_bins=minimum)
        assert bins == partition_linear_token_micro_batches(lengths, cap, min_bins=minimum)
        assert len(bins) == max(len(base), min(n, minimum))
        assert sorted(i for batch in bins for i in batch) == list(range(n))
        assert all(batch and (len(batch) == 1 or sum(lengths[i] for i in batch) <= cap) for batch in bins)
        # First-fit must not leave two bins that could be merged before DP splitting.
        loads = sorted(sum(lengths[i] for i in batch) for batch in base)
        assert len(loads) < 2 or loads[0] + loads[1] > cap


def test_vlm_processor_fallback_and_mrope_positions():
    class DummyVLMProcessor:
        image_token_id = 99
        tokenizer = None

        def __call__(self, *, text, images, return_tensors, do_sample_frames):
            return {
                "input_ids": torch.tensor([[1, 99, 99, 2]]),
                "pixel_values": torch.ones((len(images), 3)),
                "image_grid_thw": torch.tensor([[1, 1, 2]]),
            }

        def get_rope_index(self, *, input_ids, attention_mask, image_grid_thw=None, video_grid_thw=None, mm_token_type_ids=None):
            seq_len = input_ids.shape[1]
            return torch.arange(seq_len).view(1, 1, seq_len).expand(3, 1, seq_len), None

    proc = DummyVLMProcessor()
    ids = torch.tensor([1, 99, 99, 2], dtype=torch.long)
    mm = _compute_sample_multi_modal_inputs(ids, {"images": ["img0"]}, processor=proc)
    assert set(mm) == {"pixel_values", "image_grid_thw", "images_seqlens"}
    assert mm["images_seqlens"].tolist() == [2]
    pos_with_mm = _compute_sample_position_ids(ids, {**mm, "mm_token_type_ids": torch.ones((1, 4), dtype=torch.long)}, processor=proc)
    pos_text_only = _compute_sample_position_ids(ids, {}, processor=proc)
    assert pos_with_mm.shape == pos_text_only.shape == (4, 4)
