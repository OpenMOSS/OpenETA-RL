"""Exercise the sparse wire format through trainer reconstruction and PEAR."""

import pytest
import torch
from safetensors.torch import save_file

from eta_rl.rl.batching import reconstruct_sparse_ppo_batch
from eta_rl.rl.pear_loss import _compute_pear_sc_stats
from eta_rl.rl.trajectory_records import (
    SparseTrajectoryInput,
    load_sparse_group_safetensors,
    pack_sparse_group_tensors,
)


def _pack(lp, mask=1):
    k = len(lp)
    return pack_sparse_group_tensors(
        [
            SparseTrajectoryInput(
                prompt_ids=[1],
                response_ids=[2, 3],
                response_mask=[mask, 0],
                rollout_log_probs=[-0.12345678, 0.0],
                topk_ids=[list(range(k))] * 2,
                topk_log_probs=torch.stack([lp, torch.full_like(lp, torch.nan)]),
            )
        ],
        topk=k,
    )


@pytest.mark.parametrize("ragged", [False, True])
def test_tail_mass_through_archive_and_trainer(tmp_path, ragged):
    head = torch.arange(1, 33, dtype=torch.float64).pow(-2)
    q = (head / head.sum() * 0.999).log()
    p = (head / head.sum() * 0.998).log()
    wire = _pack(q)
    new = wire["topk_log_probs_nnz"]
    assert new.dtype == torch.float16 and new.nbytes == 64
    assert torch.equal(new[0], q.half())
    assert wire["rollout_log_probs_nnz"].dtype == torch.float32
    path = tmp_path / "group.safetensors"
    save_file(wire, path)
    batch = reconstruct_sparse_ppo_batch(
        [{"payload_path": path, "rewards": [1.0], "is_infra": [0.0]}],
        ragged_topk=ragged,
    )
    lp = batch["ragged_topk_log_probs"][0][0] if ragged else batch["topk_log_probs"][0, 1]
    assert lp.dtype == new.dtype and torch.equal(lp, new[0])

    # Simulate the old writer from the original input, never double-round FP16.
    legacy = q.bfloat16()
    save_file({**wire, "topk_log_probs_nnz": legacy[None]}, path)
    (old,) = load_sparse_group_safetensors(path, strict_finite=True)
    assert torch.equal(old.topk_log_probs[0], legacy) and not old.topk_log_probs[1].any()
    assert old.rollout_log_probs[0] == wire["rollout_log_probs_nnz"][0]

    def tail_and_ratio(sample):
        _, _, qm, pm = _compute_pear_sc_stats(
            p,
            sample,
            use_tis=True,
            tis_clip_high=2.0,
            clip_low=0.2,
            clip_high=0.2,
        )
        return 1 - qm.item(), (1 - qm.item()) / (1 - pm.item())

    ref = 1 - q.exp().sum().item()
    rho = ref / (1 - p.exp().sum().item())
    for actual, baseline, target in zip(tail_and_ratio(lp), tail_and_ratio(legacy), (ref, rho), strict=True):
        assert abs(actual / target - 1) < 0.01
        assert abs(baseline / target - 1) > 0.20


def test_fp16_padding_and_rounding():
    lp = torch.tensor([-(2.0**-26), -(2.0**-24), -1e8, -torch.inf])
    expected = torch.tensor([[-0.0, -(2.0**-24), -65504.0, -torch.inf]], dtype=torch.half)
    assert torch.equal(_pack(lp)["topk_log_probs_nnz"], expected)
    empty = _pack(lp, mask=0)["topk_log_probs_nnz"]
    assert empty.shape == (0, 4) and empty.dtype == torch.half
    for bad in (torch.nan, torch.inf, 1e8):
        with pytest.raises(ValueError, match="NaN/\\+inf"):
            _pack(torch.tensor([bad]))


@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("legacy_archive", [False, True])
def test_bf16_finite_tail_contributes_actor_mass(tmp_path, ragged, legacy_archive):
    head = torch.tensor([0.6, 0.4, 0.0, 0.0]).log().bfloat16()
    head[2] = -1e8
    wire = _pack(head)
    if legacy_archive:
        wire["topk_log_probs_nnz"] = head[None]
    path = tmp_path / "group.safetensors"
    save_file(wire, path)
    batch = reconstruct_sparse_ppo_batch(
        [{"payload_path": path, "rewards": [1.0], "is_infra": [0.0]}],
        ragged_topk=ragged,
    )
    lp = batch["ragged_topk_log_probs"][0][0] if ragged else batch["topk_log_probs"][0, 1]
    assert lp.dtype == torch.float16 and lp[2:].tolist() == [-65504.0, -torch.inf]
    *_, mass = _compute_pear_sc_stats(
        torch.tensor([0.3, 0.2, 0.4, 0.1]).log(),
        lp,
        use_tis=True,
        tis_clip_high=2.0,
        clip_low=0.2,
        clip_high=0.2,
    )
    assert mass.item() == pytest.approx(0.9, abs=1e-7)
