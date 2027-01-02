# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch

from areal.api.cli_args import PPOActorConfig, RejectionSamplingConfig
from areal.trainer.ppo.policy_loss import compute_policy_surrogate
from areal.utils import npo
from areal.utils.functional.loss_aggregation import TokenMean

VOCAB, K = 11, 4


def _sampler_head(logits: torch.Tensor, k: int = K):
    """Top-k head of a sampler with these logits."""
    log_probs = torch.log_softmax(logits.double(), -1)
    values, ids = log_probs.topk(k, -1)
    return ids, values.float()


def _reference(
    logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    ids: torch.Tensor,
    log_mu: torch.Tensor,
    sampled: torch.Tensor,
):
    """NPO statistics by direct enumeration of {head tokens, tail}, in FP64."""
    out = []
    for row in range(logits.shape[0]):
        mu = log_mu[row].double().exp()
        tail_ids = [v for v in range(VOCAB) if v not in ids[row].tolist()]
        mu = torch.cat([mu, (1 - mu.sum()).reshape(1)])

        def partition(row_logits, head=ids[row], tail=tail_ids):
            p = torch.softmax(row_logits.double(), -1)
            return torch.cat([p[head], p[tail].sum().reshape(1)]).log()

        pi, phi = partition(logits[row]), partition(anchor_logits[row])
        kl_pi = (mu * (mu.log() - pi)).sum()
        kl_phi = (mu * (mu.log() - phi)).sum()
        d = pi - phi
        var = (mu * (d - (mu * d).sum()) ** 2).sum()
        log_ratio = (
            torch.log_softmax(logits[row].double(), -1)
            - torch.log_softmax(anchor_logits[row].double(), -1)
        )[sampled[row]]
        out.append((log_ratio + kl_pi - kl_phi, var))
    return torch.stack([h for h, _ in out]), torch.stack([v for _, v in out])


def test_partition_statistics_match_direct_enumeration_and_backpropagate():
    torch.manual_seed(0)
    n = 9
    sampler = torch.randn(n, VOCAB)
    anchor_logits = torch.randn(n, VOCAB)
    logits = torch.randn(n, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(sampler)
    sampled = torch.randint(0, VOCAB, (n,))

    anchor = npo.partition_statistics(anchor_logits, ids, log_mu, sampled)
    assert anchor["head_log_probs"].shape == (n, K)
    assert not anchor["kl"].requires_grad

    # Two rows per chunk: output must not depend on chunking.
    policy = npo.partition_statistics(
        logits,
        ids,
        log_mu,
        sampled,
        support_complete=None,
        anchor_head_log_probs=anchor["head_log_probs"].double(),
        anchor_tail_log_prob=anchor["tail_log_prob"].double(),
        chunk_size=2,
    )
    h = policy["log_probs"] - anchor["log_probs"] + policy["kl"] - anchor["kl"]
    h_ref, var_ref = _reference(logits, anchor_logits.double(), ids, log_mu, sampled)
    torch.testing.assert_close(h, h_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(policy["var"], var_ref, atol=1e-5, rtol=1e-5)
    assert (policy["var"] >= 0).all()
    assert (policy["kl"] >= -1e-9).all()

    advantages = torch.randn(n, dtype=torch.float64)
    (grad,) = torch.autograd.grad((-advantages * h + policy["var"] / 2).sum(), logits)
    (grad_ref,) = torch.autograd.grad((-advantages * h_ref + var_ref / 2).sum(), logits)
    torch.testing.assert_close(grad, grad_ref, atol=1e-6, rtol=1e-5)


def test_policy_at_anchor_has_zero_variance_and_centered_gradient():
    torch.manual_seed(1)
    logits = torch.randn(5, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(torch.randn(5, VOCAB))
    sampled = ids[:, 0]
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled)
    policy = npo.partition_statistics(
        logits,
        ids,
        log_mu,
        sampled,
        anchor_head_log_probs=anchor["head_log_probs"].double(),
        anchor_tail_log_prob=anchor["tail_log_prob"].double(),
    )
    torch.testing.assert_close(
        policy["var"], torch.zeros(5, dtype=torch.float64), atol=1e-12, rtol=0
    )
    (grad_var,) = torch.autograd.grad(policy["var"].sum(), logits, retain_graph=True)
    torch.testing.assert_close(grad_var, torch.zeros_like(grad_var), atol=1e-5, rtol=0)
    (grad_h,) = torch.autograd.grad((policy["log_probs"] + policy["kl"]).sum(), logits)
    assert torch.isfinite(grad_h).all()
    assert grad_h.abs().sum() > 0


def test_full_and_complete_heads_have_no_tail():
    torch.manual_seed(2)
    logits = torch.randn(3, VOCAB)
    ids, log_mu = _sampler_head(torch.randn(3, VOCAB), k=VOCAB)
    full = npo.partition_statistics(logits, ids, log_mu, ids[:, 0])
    expected = (
        log_mu.double().exp()
        * (log_mu.double() - torch.log_softmax(logits.double(), -1).gather(-1, ids))
    ).sum(-1)
    torch.testing.assert_close(full["kl"], expected, atol=1e-5, rtol=1e-5)

    # A truncated sampler head holding all mass.
    ids, log_mu = _sampler_head(torch.randn(3, VOCAB))
    log_mu = log_mu - log_mu.double().logsumexp(-1, keepdim=True).float()
    complete = npo.partition_statistics(
        logits, ids, log_mu, ids[:, 0], support_complete=torch.ones(3, dtype=torch.bool)
    )
    assert torch.isfinite(complete["kl"]).all()
    assert torch.isfinite(complete["tail_log_prob"]).all()
    with pytest.raises(ValueError, match="at most one"):
        npo.partition_statistics(logits, ids, log_mu + 0.1, ids[:, 0])


def test_zero_tail_with_neg_inf_tail_logits_has_finite_grad():
    logits = torch.tensor(
        [[2.0, 1.0, float("-inf")]], dtype=torch.float64, requires_grad=True
    )
    ids = torch.tensor([[0, 1]])
    # Within 1e-4 FP32 tolerance of unit mass.
    log_mu = torch.tensor([[math.log(0.50003), math.log(0.50002)]], dtype=torch.float32)
    sampled = torch.tensor([0])
    anchor = npo.partition_statistics(
        logits.detach(), ids, log_mu, sampled, support_complete=torch.tensor([True])
    )
    policy = npo.partition_statistics(
        logits,
        ids,
        log_mu,
        sampled,
        support_complete=torch.tensor([True]),
        anchor_head_log_probs=anchor["head_log_probs"],
        anchor_tail_log_prob=anchor["tail_log_prob"],
    )
    assert anchor["tail_log_prob"].item() == 0.0
    (grad,) = torch.autograd.grad(
        (policy["log_probs"] + policy["kl"] + policy["var"]).sum(), logits
    )
    assert torch.isfinite(grad).all()
    assert grad[0, 2].item() == 0.0


def test_anchor_swap_follows_recursion_and_restores_policy():
    torch.manual_seed(3)
    policy = torch.nn.Linear(3, 2).to(torch.bfloat16)
    beta, alpha = 0.9, 0.7
    slow = npo.init_slow_average(policy)
    m = {k: v.detach().float().clone() for k, v in policy.named_parameters()}
    for _ in range(5):
        with torch.no_grad():
            for p in policy.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        npo.update_slow_average(policy, slow, beta)
        before = {k: v.detach().clone() for k, v in policy.named_parameters()}
        with npo.anchor_weights(policy, slow, alpha):
            for name, param in policy.named_parameters():
                m[name] = beta * m[name] + (1.0 - beta) * before[name].float()
                expected = (alpha * before[name].float() + (1.0 - alpha) * m[name]).to(
                    torch.bfloat16
                )
                torch.testing.assert_close(param.data, expected, atol=0, rtol=0)
        for name, param in policy.named_parameters():
            assert torch.equal(param.data, before[name])
    assert all(
        value.dtype == torch.float32 and value.device.type == "cpu"
        for value in slow.values()
    )

    # Exceptions inside the context still restore theta.
    before = {k: v.detach().clone() for k, v in policy.named_parameters()}
    with (
        pytest.raises(RuntimeError, match="boom"),
        npo.anchor_weights(policy, slow, alpha),
    ):
        raise RuntimeError("boom")
    for name, param in policy.named_parameters():
        assert torch.equal(param.data, before[name])

    with pytest.raises(ValueError, match="zero dropout"):
        npo.validate_no_dropout(torch.nn.Sequential(torch.nn.Dropout(0.1)))
    npo.validate_no_dropout(
        torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(2, 2))
    )


def test_compute_policy_surrogate_npo_end_to_end_and_padded_rows():
    torch.manual_seed(4)
    total = 10
    loss_mask = torch.tensor([0, 0, 1, 1, 1, 0, 1, 1, 1, 0], dtype=torch.bool)
    sampler = torch.randn(total, VOCAB)
    ids, log_mu = _sampler_head(sampler)
    # Prompt/padding rows carry all -inf logprobs in AReaL trajectories.
    log_mu = torch.where(loss_mask.unsqueeze(-1), log_mu, float("-inf"))
    ids = torch.where(loss_mask.unsqueeze(-1), ids, 0)
    sampled = torch.randint(0, VOCAB, (total,))
    anchor_logits = torch.randn(total, VOCAB)
    logits = torch.randn(total, VOCAB, dtype=torch.float64, requires_grad=True)
    advantages = torch.randn(total, dtype=torch.float64)

    safe_ids, safe_q, complete, _, _ = npo.sanitize_padded_heads(ids, log_mu)
    with torch.no_grad():
        anchor = npo.partition_statistics(
            anchor_logits, safe_ids, safe_q, sampled, support_complete=complete
        )
    safe_ids, safe_q, complete, safe_ah, safe_at = npo.sanitize_padded_heads(
        ids, log_mu, anchor["head_log_probs"], anchor["tail_log_prob"]
    )
    policy = npo.partition_statistics(
        logits,
        safe_ids,
        safe_q,
        sampled,
        support_complete=complete,
        anchor_head_log_probs=safe_ah,
        anchor_tail_log_prob=safe_at,
    )

    input_data = {
        "logprobs": torch.zeros(total, dtype=torch.float32),
        "advantages": advantages,
    }
    loss, stat, _, _ = compute_policy_surrogate(
        policy["log_probs"],
        input_data,
        loss_mask,
        TokenMean(loss_mask),
        eps_clip=0.2,
        eps_clip_higher=None,
        c_clip=None,
        use_npo_loss=True,
        npo_kl=policy["kl"],
        npo_var=policy["var"],
        npo_anchor_log_probs=anchor["log_probs"],
        npo_anchor_kl=anchor["kl"],
    )

    active = loss_mask.nonzero(as_tuple=True)[0]
    h_ref, var_ref = _reference(
        logits[active],
        anchor_logits[active].double(),
        ids[active],
        log_mu[active],
        sampled[active],
    )
    expected = (-advantages[active] * h_ref + var_ref / 2).mean()
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)

    (grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
    (grad_ref,) = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(grad, grad_ref, atol=1e-6, rtol=1e-5)
    # Prompt/padding rows must have zero gradient.
    assert torch.equal(grad[~loss_mask], torch.zeros_like(grad[~loss_mask]))
    assert {
        "npo_var",
        "npo_kl",
        "npo_anchor_kl",
        "npo_log_ratio",
        "npo_log_ratio_abs",
    } <= set(stat)
    torch.testing.assert_close(
        stat["npo_var"][active].double().mean(), var_ref.mean(), atol=1e-5, rtol=1e-5
    )


def _valid_npo_actor_kwargs(**overrides):
    base = dict(
        backend="fsdp:d4p1t1",
        use_npo_loss=True,
        npo_beta=0.99,
        npo_alpha=0.9,
        loss_aggregation="token_mean",
        ppo_n_minibatches=1,
        temperature=1.0,
        recompute_logprob=False,
        use_decoupled_loss=False,
        use_score_centering=False,
        use_kl_loss=False,
        kl_ctl=0.0,
        disable_dropout=True,
        rejection_sampling=None,
    )
    base.update(overrides)
    return base


def test_npo_config_validation():
    cfg = PPOActorConfig(**_valid_npo_actor_kwargs())
    assert (cfg.npo_beta, cfg.npo_alpha) == (0.99, 0.9)
    assert not cfg.should_compute_prox_logp()

    for name in ("npo_beta", "npo_alpha"):
        for bad in (0.0, 1.0, -0.1, 1.5, float("nan"), True):
            with pytest.raises(ValueError, match=name):
                PPOActorConfig(**_valid_npo_actor_kwargs(**{name: bad}))

    for field_name, bad_value, match in (
        ("backend", "megatron:d4p1t1", "FSDP2"),
        ("use_lora", True, "LoRA"),
        ("loss_aggregation", "seq_mean", "token_mean"),
        ("ppo_n_minibatches", 2, "ppo_n_minibatches"),
        ("temperature", 0.8, "temperature"),
        ("recompute_logprob", True, "recompute_logprob"),
        ("use_decoupled_loss", True, "disable those flags"),
        ("use_score_centering", True, "disable those flags"),
        ("use_kl_loss", True, "use_kl_loss"),
        ("kl_ctl", 0.01, "kl_ctl"),
        ("disable_dropout", False, "disable_dropout"),
        (
            "rejection_sampling",
            RejectionSamplingConfig(
                level="token", metric="ratio", action="clamp", upper=2.0
            ),
            "disable those flags",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            PPOActorConfig(**_valid_npo_actor_kwargs(**{field_name: bad_value}))


def test_slow_average_checkpoint_roundtrip_and_validation(tmp_path):
    policy = torch.nn.Linear(3, 2)
    slow = npo.init_slow_average(policy)
    npo.save_slow_average(slow, str(tmp_path), rank=0)
    loaded = npo.load_slow_average(policy, str(tmp_path), rank=0)
    assert loaded is not None
    assert all(torch.equal(loaded[k], slow[k]) for k in slow)
    assert npo.load_slow_average(policy, str(tmp_path / "missing"), rank=0) is None

    # Corrupt key set and dtype must raise rather than silently falling back.
    torch.save({"weight": slow["weight"]}, tmp_path / "npo_slow_rank_0.pt")
    with pytest.raises(RuntimeError, match="keys"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)
    torch.save(
        {k: v.to(torch.bfloat16) for k, v in slow.items()},
        tmp_path / "npo_slow_rank_0.pt",
    )
    with pytest.raises(RuntimeError, match="mismatch"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)


def test_npo_anchor_mode_validation():
    from areal.api.cli_args import PPOActorConfig

    cfg = PPOActorConfig(npo_anchor_mode="param")
    assert cfg.npo_anchor_mode == "param"
    cfg_dist = PPOActorConfig(npo_anchor_mode="dist")
    assert cfg_dist.npo_anchor_mode == "dist"
    with pytest.raises(ValueError, match="npo_anchor_mode"):
        PPOActorConfig(npo_anchor_mode="invalid")


def test_blend_anchor_stats_matches_param_interpolation_first_order():
    torch.manual_seed(42)
    alpha = 0.9
    eps = 1e-4
    x = torch.randn(6, 8, dtype=torch.float64)
    w_m = torch.randn(8, VOCAB, dtype=torch.float64)
    w_theta = w_m + eps * torch.randn_like(w_m)
    w_phi = alpha * w_theta + (1.0 - alpha) * w_m

    ids, log_mu = _sampler_head(torch.randn(6, VOCAB, dtype=torch.float64))
    sampled = torch.randint(0, VOCAB, (6,))
    adv = torch.randn(6, dtype=torch.float64)
    mask = torch.ones(6, dtype=torch.bool)

    a_param = npo.partition_statistics(x @ w_phi, ids, log_mu, sampled)
    w_p1 = w_theta.clone().requires_grad_(True)
    s_param = npo.partition_statistics(
        x @ w_p1, ids, log_mu, sampled,
        anchor_head_log_probs=a_param["head_log_probs"],
        anchor_tail_log_prob=a_param["tail_log_prob"],
    )
    loss_param, _ = npo.compute_npo_token_loss(
        log_probs=s_param["log_probs"],
        kl=s_param["kl"],
        var=s_param["var"],
        anchor_log_probs=a_param["log_probs"],
        anchor_kl=a_param["kl"],
        advantages=adv,
        loss_mask=mask,
    )
    (grad_param,) = torch.autograd.grad(loss_param.mean(), w_p1)

    a_dist = npo.blend_anchor_stats(
        npo.partition_statistics(x @ w_theta, ids, log_mu, sampled),
        npo.partition_statistics(x @ w_m, ids, log_mu, sampled),
        alpha,
    )
    w_p2 = w_theta.clone().requires_grad_(True)
    s_dist = npo.partition_statistics(
        x @ w_p2, ids, log_mu, sampled,
        anchor_head_log_probs=a_dist["head_log_probs"],
        anchor_tail_log_prob=a_dist["tail_log_prob"],
    )
    loss_dist, _ = npo.compute_npo_token_loss(
        log_probs=s_dist["log_probs"],
        kl=s_dist["kl"],
        var=s_dist["var"],
        anchor_log_probs=a_dist["log_probs"],
        anchor_kl=a_dist["kl"],
        advantages=adv,
        loss_mask=mask,
    )
    (grad_dist,) = torch.autograd.grad(loss_dist.mean(), w_p2)

    assert torch.allclose(loss_dist, loss_param, rtol=1e-3, atol=1e-8)
    assert torch.allclose(s_dist["var"], s_param["var"], rtol=1e-2, atol=1e-12)
    assert torch.allclose(grad_dist, grad_param, rtol=1e-4, atol=1e-7)
    with pytest.raises(KeyError):
        npo.blend_anchor_stats({"log_probs": s_dist["log_probs"]}, a_param, alpha)


def test_blend_anchor_stats_avoids_bf16_underflow():
    torch.manual_seed(7)
    alpha = 0.9
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    w_m = torch.randn(32, VOCAB, dtype=torch.float32)
    w_theta = (w_m + 5e-3 * torch.randn_like(w_m)).to(torch.bfloat16)
    w_m_bf16 = w_m.to(torch.bfloat16)
    w_phi_bf16 = (alpha * w_theta.float() + (1.0 - alpha) * w_m_bf16.float()).to(torch.bfloat16)
    w_phi_fp64 = alpha * w_theta.double() + (1.0 - alpha) * w_m_bf16.double()

    ids, log_mu = _sampler_head(torch.randn(16, VOCAB, dtype=torch.float32))
    sampled = torch.randint(0, VOCAB, (16,))

    a_ref = npo.partition_statistics(x.double() @ w_phi_fp64, ids, log_mu, sampled)
    s_ref = npo.partition_statistics(
        x.double() @ w_theta.double(), ids, log_mu, sampled,
        anchor_head_log_probs=a_ref["head_log_probs"],
        anchor_tail_log_prob=a_ref["tail_log_prob"],
    )
    a_param = npo.partition_statistics(x @ w_phi_bf16, ids, log_mu, sampled)
    s_param = npo.partition_statistics(
        x @ w_theta, ids, log_mu, sampled,
        anchor_head_log_probs=a_param["head_log_probs"],
        anchor_tail_log_prob=a_param["tail_log_prob"],
    )
    a_dist = npo.blend_anchor_stats(
        npo.partition_statistics(x @ w_theta, ids, log_mu, sampled),
        npo.partition_statistics(x @ w_m_bf16, ids, log_mu, sampled),
        alpha,
    )
    s_dist = npo.partition_statistics(
        x @ w_theta, ids, log_mu, sampled,
        anchor_head_log_probs=a_dist["head_log_probs"],
        anchor_tail_log_prob=a_dist["tail_log_prob"],
    )
    assert (s_dist["var"].mean() - s_ref["var"].mean()).abs() < (s_param["var"].mean() - s_ref["var"].mean()).abs() * 0.25
