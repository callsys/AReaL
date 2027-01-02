# SPDX-License-Identifier: Apache-2.0
"""Nesterov Policy Optimization (NPO).

Per response token, with sampler ``mu``, policy ``pi`` and anchor ``phi``:

    h    = log(pi / phi)(a) + KL(mu || pi) - KL(mu || phi)
    loss = -A * h + Var_{v ~ mu}[log(pi / phi)(v)] / 2        (mean over response tokens)

The KL terms and variance are evaluated on the sampler's recorded partition of
the vocabulary: its top-k head (``gconfig.score_centering_top_k``) plus one
tail bucket for the rest. A CPU FP32 slow average ``m`` of each rank's local
parameter shards is updated after every finite optimizer step of ``theta``;
before each batch's anchor forward, the actor's weights are temporarily swapped
to the Nesterov lookahead anchor ``phi`` so policy and anchor run through the
exact same forward path with zero extra GPU-resident model memory:

    m   <- beta * m + (1 - beta) * theta
    phi <- alpha * theta + (1 - alpha) * m

Reference: Zhao et al. (2026), "Nesterov Policy Optimization", arXiv:2612.41057.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

# Rows per chunk of the full-vocabulary workspace; recomputed in backward instead of stored.
CHUNK_SIZE = 256


def _local_shard(param: torch.nn.Parameter) -> torch.Tensor:
    """Local tensor backing ``param`` (the rank's shard for DTensor/FSDP2, or ``param.data``)."""
    data = param.data
    return getattr(data, "_local_tensor", data)


def _reshard_fsdp2(module: torch.nn.Module) -> None:
    """Reshard every FSDP2 submodule so all parameters are back in their sharded local layout."""
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        return
    for sub in module.modules():
        if isinstance(sub, FSDPModule):
            sub.reshard()


@torch.no_grad()
def init_slow_average(policy: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot the initial policy shards into CPU FP32 as ``m_0 = theta_0``."""
    _reshard_fsdp2(policy)
    return {
        name: _local_shard(param)
        .detach()
        .to(device="cpu", dtype=torch.float32, copy=True)
        for name, param in policy.named_parameters()
    }


@torch.no_grad()
def update_slow_average(
    policy: torch.nn.Module, slow: dict[str, torch.Tensor], beta: float
) -> None:
    """Advance the CPU FP32 slow average ``m <- beta * m + (1 - beta) * theta``."""
    _reshard_fsdp2(policy)
    for name, param in policy.named_parameters():
        theta = _local_shard(param).detach().to(device="cpu", dtype=torch.float32)
        if name not in slow:
            slow[name] = theta.clone()
        slow[name].mul_(beta).add_(theta, alpha=1.0 - beta)


def _gather_errors(
    error: str | None, group: dist.ProcessGroup | None = None
) -> list[str]:
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size(group)
        errors: list[str | None] = [None] * world_size
        dist.all_gather_object(errors, error, group=group)
        return [err for err in errors if err is not None]
    return [error] if error is not None else []


def save_slow_average(
    slow: dict[str, torch.Tensor],
    local_path: str,
    rank: int,
    group: dist.ProcessGroup | None = None,
) -> None:
    """Atomically write every rank's FP32 slow-average shard; abort cleanly on failure."""
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    tmp_path = f"{path}.tmp"
    error = None
    try:
        os.makedirs(local_path, exist_ok=True)
        torch.save(slow, tmp_path)
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    failed = _gather_errors(error, group=group)
    if failed:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError("Failed to save NPO slow average: " + "; ".join(failed))
    replace_error = None
    try:
        os.replace(tmp_path, path)
    except Exception as exc:
        replace_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    replace_failed = _gather_errors(replace_error, group=group)
    if replace_failed:
        raise RuntimeError(
            "Failed to publish NPO slow average: " + "; ".join(replace_failed)
        )


def load_slow_average(
    policy: torch.nn.Module,
    local_path: str,
    rank: int,
    group: dist.ProcessGroup | None = None,
) -> dict[str, torch.Tensor] | None:
    """Load and validate this rank's slow-average shard, or return None if every rank lacks one.

    Raises RuntimeError on partial presence (some ranks missing a shard) or key/shape/dtype mismatch.
    """
    _reshard_fsdp2(policy)
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    exists = os.path.exists(path)
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size(group)
        flags: list[bool | None] = [None] * world_size
        dist.all_gather_object(flags, exists, group=group)
        if any(flags) and not all(flags):
            missing = [r for r, ok in enumerate(flags) if not ok]
            raise RuntimeError(
                f"Incomplete NPO slow-average checkpoint in {local_path!r}: missing ranks {missing}."
            )
    if not exists:
        return None
    loaded: dict[str, torch.Tensor] | None = None
    error: str | None = None
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        expected = {
            name: _local_shard(param).shape for name, param in policy.named_parameters()
        }
        if not isinstance(loaded, dict) or set(loaded.keys()) != set(expected.keys()):
            raise RuntimeError(
                f"NPO slow-average keys in {path!r} do not match the policy parameters."
            )
        for name, shape in expected.items():
            tensor = loaded[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.float32
                or tensor.shape != shape
            ):
                raise RuntimeError(
                    f"NPO slow-average mismatch for {name} in {path!r}: "
                    f"expected FP32 {shape}, got {getattr(tensor, 'dtype', type(tensor))} "
                    f"{getattr(tensor, 'shape', None)}."
                )
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    failed = _gather_errors(error, group=group)
    if failed:
        raise RuntimeError("Failed to load NPO slow average: " + "; ".join(failed))
    return loaded


@contextmanager
def anchor_weights(
    policy: torch.nn.Module, slow: dict[str, torch.Tensor], alpha: float
):
    """Temporarily replace ``policy``'s local shards with ``phi = alpha * theta + (1 - alpha) * m``."""
    saved: dict[str, torch.Tensor] = {}
    _reshard_fsdp2(policy)
    try:
        with torch.no_grad():
            for name, param in policy.named_parameters():
                if name not in slow:
                    continue
                local = _local_shard(param)
                if local.shape != slow[name].shape:
                    raise RuntimeError(
                        f"NPO anchor shard shape mismatch on {name}: "
                        f"expected {slow[name].shape}, got {local.shape}."
                    )
                saved[name] = local.detach().to(device="cpu", copy=True)
                theta_fp32 = saved[name].to(dtype=torch.float32)
                phi = slow[name].mul(1.0 - alpha).add(theta_fp32, alpha=alpha)
                local.copy_(phi.to(dtype=local.dtype))
        yield
    finally:
        _reshard_fsdp2(policy)
        with torch.no_grad():
            for name, param in policy.named_parameters():
                if name in saved:
                    local = _local_shard(param)
                    if local.shape != saved[name].shape:
                        raise RuntimeError(
                            f"NPO restore shape mismatch on {name}: "
                            f"expected {saved[name].shape}, got {local.shape}."
                        )
                    local.copy_(saved[name])


def validate_no_dropout(module: torch.nn.Module) -> None:
    """The policy (train mode) and anchor (eval mode) must be the same function of their weights."""
    for path, child in module.named_modules():
        if isinstance(child, torch.nn.modules.dropout._DropoutNd) and child.p != 0:
            raise ValueError(f"NPO requires zero dropout: {path}.p={child.p}.")
        for name, value in vars(child).items():
            if (
                "dropout" in name
                and isinstance(value, (float, int))
                and not isinstance(value, bool)
                and value != 0
            ):
                raise ValueError(f"NPO requires zero dropout: {path}.{name}={value}.")


def _partition_stats(
    logits: torch.Tensor,
    ids: torch.Tensor,
    log_mu: torch.Tensor,
    mu_tail: torch.Tensor,
    sampled_ids: torch.Tensor,
    anchor_head: torch.Tensor | None = None,
    anchor_tail: torch.Tensor | None = None,
):
    """Statistics of one chunk of rows on the partition {head tokens, tail bucket} of the sampler.

    The full-vocabulary workspace is FP32 (or wider); reductions are accumulated in FP64.
    The tail of the model is a logsumexp over its tail logits, so a small tail is not lost.
    """
    work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    work = work - work.max(-1, keepdim=True).values.detach()
    log_z = work.logsumexp(-1).double()
    head = work.gather(-1, ids).double() - log_z.unsqueeze(-1)
    sampled = work.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1).double() - log_z
    has_tail = mu_tail > 0
    if ids.shape[-1] == work.shape[-1]:  # the head is the whole vocabulary: no tail
        log_tail = torch.zeros_like(log_z)
    else:
        # Rows with zero sampler tail mass do not use the tail; give them finite dummy logits
        # before logsumexp so all-(-inf) tail logits cannot produce NaN gradients in backward.
        tail_work = torch.where(
            has_tail.unsqueeze(-1), work.scatter(-1, ids, float("-inf")), 0.0
        )
        log_tail = torch.where(has_tail, tail_work.logsumexp(-1).double() - log_z, 0.0)

    w_head, w_tail = log_mu.exp(), mu_tail
    has_head = w_head > 0
    # KL(mu || model); categories without sampler mass contribute zero
    kl = (w_head * torch.where(has_head, log_mu - head, 0.0)).sum(-1)
    kl = kl + w_tail * torch.where(
        has_tail,
        w_tail.clamp_min(torch.finfo(torch.float64).tiny).log() - log_tail,
        0.0,
    )
    if anchor_head is None:
        return sampled, kl, head.float(), log_tail.float()

    assert anchor_tail is not None
    # Var_{v ~ mu}[log model(v) - log anchor(v)]
    d_head = torch.where(has_head, head - anchor_head.double(), 0.0)
    d_tail = torch.where(has_tail, log_tail - anchor_tail.double(), 0.0)
    mean = (w_head * d_head).sum(-1) + w_tail * d_tail
    var = (
        w_head * torch.where(has_head, d_head - mean.unsqueeze(-1), 0.0).square()
    ).sum(-1)
    var = var + w_tail * torch.where(has_tail, d_tail - mean, 0.0).square()
    return sampled, kl, var


def partition_statistics(
    logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_log_probs: torch.Tensor,
    sampled_ids: torch.Tensor,
    support_complete: torch.Tensor | None = None,
    anchor_head_log_probs: torch.Tensor | None = None,
    anchor_tail_log_prob: torch.Tensor | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, torch.Tensor]:
    """Sampled-token log-probability, KL to the sampler, and NPO variance of a model, per row.

    Args:
        logits: Model logits, shape (N, V), with or without gradient.
        topk_ids: Sampler head token ids, shape (N, K), unique per row.
        topk_log_probs: Sampler log-probabilities of ``topk_ids``, shape (N, K); -inf is allowed.
        sampled_ids: The token each row predicts, shape (N,).
        support_complete: Rows whose head holds all of the sampler's mass, shape (N,), bool.
        anchor_head_log_probs: Anchor log-probabilities of ``topk_ids``, shape (N, K).
        anchor_tail_log_prob: Anchor log-probability of the tail bucket, shape (N,).
        chunk_size: Rows per checkpointed chunk.

    Returns:
        ``log_probs`` and ``kl`` (FP64, shape (N,)). With the anchor, ``var`` (FP64, shape (N,));
        without it, ``head_log_probs`` (N, K) and ``tail_log_prob`` (N,) of the model in FP32,
        which is what a later call takes as the anchor.
    """
    if logits.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError("NPO expects 2D logits (N, V) and sampler heads (N, K).")
    n, vocab = logits.shape
    if (
        topk_ids.shape != topk_log_probs.shape
        or topk_ids.shape[0] != n
        or not 0 < topk_ids.shape[1] <= vocab
    ):
        raise ValueError(
            "NPO needs logits (N, V) and sampler heads (N, K) with K <= V."
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    ids, sampled_ids = topk_ids.long(), sampled_ids.long()
    log_mu = topk_log_probs.detach().double()
    log_mass = log_mu.logsumexp(-1)
    if not torch.isfinite(log_mass).all() or (log_mass > math.log1p(1e-4)).any():
        raise ValueError(
            "The sampler head must have positive probability mass, at most one."
        )
    # A head that holds the whole mass is normalized (recorded FP32 probabilities sum to ~1).
    whole = log_mass > 0
    if topk_ids.shape[1] == vocab:
        whole = torch.ones_like(whole)
    elif support_complete is not None:
        whole = whole | support_complete.bool()
    log_mu = log_mu - torch.where(whole, log_mass, 0.0).unsqueeze(-1)
    mu_tail = torch.where(whole, 0.0, -torch.expm1(log_mass))

    with_anchor = anchor_head_log_probs is not None
    if with_anchor and anchor_tail_log_prob is None:
        raise ValueError(
            "anchor_tail_log_prob must be provided with anchor_head_log_probs."
        )
    outputs = []
    if n > 0:
        tensors = [logits, ids, log_mu, mu_tail, sampled_ids]
        if with_anchor:
            assert anchor_head_log_probs is not None
            assert anchor_tail_log_prob is not None
            tensors += [anchor_head_log_probs.detach(), anchor_tail_log_prob.detach()]
        chunks = zip(*(t.split(chunk_size, dim=0) for t in tensors), strict=True)
        for args in chunks:
            if torch.is_grad_enabled() and logits.requires_grad:
                outputs.append(checkpoint(_partition_stats, *args, use_reentrant=False))
            else:
                outputs.append(_partition_stats(*args))
    names = (
        ("log_probs", "kl", "var")
        if with_anchor
        else ("log_probs", "kl", "head_log_probs", "tail_log_prob")
    )
    if not outputs:
        zero = logits.sum(-1, dtype=torch.float64) * 0
        return {
            name: zero.new_zeros((0, topk_ids.shape[1]), dtype=torch.float32)
            if name == "head_log_probs"
            else (
                zero.new_zeros((0,), dtype=torch.float32)
                if name == "tail_log_prob"
                else zero
            )
            for name in names
        }
    return {
        name: torch.cat(values)
        for name, values in zip(names, zip(*outputs, strict=True), strict=True)
    }


def sanitize_padded_heads(
    ids: torch.Tensor,
    log_mu: torch.Tensor,
    anchor_head: torch.Tensor | None = None,
    anchor_tail: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Replace prompt/padding rows (all -inf sampler logprobs) with a valid uniform dummy head.

    Those rows lie outside ``loss_mask`` and never contribute to the NPO loss,
    but ``partition_statistics`` validates finite sampler mass on every row.
    """
    k = ids.shape[-1]
    has_mass = torch.isfinite(log_mu).any(dim=-1)
    dummy_ids = torch.arange(k, device=ids.device, dtype=ids.dtype)
    safe_ids = torch.where(has_mass.unsqueeze(-1), ids, dummy_ids)
    safe_log_mu = torch.where(has_mass.unsqueeze(-1), log_mu, -math.log(k))
    support_complete = ~has_mass
    safe_anchor_head = anchor_head
    safe_anchor_tail = anchor_tail
    if anchor_head is not None:
        safe_anchor_head = torch.where(
            has_mass.unsqueeze(-1), anchor_head, -math.log(k)
        )
    if anchor_tail is not None:
        safe_anchor_tail = torch.where(has_mass, anchor_tail, 0.0)
    return (
        safe_ids,
        safe_log_mu,
        support_complete,
        safe_anchor_head,
        safe_anchor_tail,
    )


def compute_npo_token_loss(
    log_probs: torch.Tensor,
    kl: torch.Tensor,
    var: torch.Tensor,
    anchor_log_probs: torch.Tensor,
    anchor_kl: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-token NPO loss and detached diagnostic tensors.

    Per response token:
        h = (log_probs - anchor_log_probs) + (kl - anchor_kl)
        token_loss = -advantages * h + 0.5 * var
    """
    mask = loss_mask.bool()
    lp = log_probs.double()
    anchor_lp = anchor_log_probs.detach().double()
    kl_d = kl.double()
    anchor_kl_d = anchor_kl.detach().double()
    var_d = var.double()
    adv_d = advantages.detach().double()

    log_ratio = lp - anchor_lp
    h = log_ratio + kl_d - anchor_kl_d
    token_loss = torch.where(mask, -adv_d * h + 0.5 * var_d, 0.0)
    if not torch.isfinite(token_loss).all():
        raise ValueError("The NPO loss is not finite on a response token.")
    metrics = {
        "npo_var": var_d.detach().float(),
        "npo_kl": kl_d.detach().float(),
        "npo_anchor_kl": anchor_kl_d.detach().float(),
        "npo_log_ratio": log_ratio.detach().float(),
        "npo_log_ratio_abs": log_ratio.detach().abs().float(),
    }
    return token_loss, metrics


def validate_npo_actor_config(cfg: Any) -> None:
    """Validate NPO hyperparameters and actor configuration invariants."""
    for name in ("npo_beta", "npo_alpha"):
        value = getattr(cfg, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not 0.0 < value < 1.0
        ):
            raise ValueError(
                f"{name} must be a finite float strictly in (0, 1), got {value!r}."
            )

    anchor_mode = getattr(cfg, "npo_anchor_mode", "param")
    if anchor_mode not in ("param", "dist"):
        raise ValueError(
            f"npo_anchor_mode must be 'param' or 'dist', got {anchor_mode!r}."
        )

    if not cfg.use_npo_loss:
        return

    if (
        not cfg.backend.startswith("fsdp:")
        or cfg.enable_tree_training
        or cfg.is_critic
        or cfg.use_lora
    ):
        raise ValueError(
            "NPO requires a full fine-tuning FSDP2 actor (not critic, tree training, or LoRA)."
        )
    if cfg.losses:
        raise ValueError("NPO is not supported with explicit named actor.losses.")
    if cfg.loss_aggregation != "token_mean":
        raise ValueError(
            "NPO requires actor.loss_aggregation='token_mean', "
            f"got {cfg.loss_aggregation!r}."
        )
    if cfg.ppo_n_minibatches != 1:
        raise ValueError(
            "NPO requires actor.ppo_n_minibatches=1 (one optimizer step per batch), "
            f"got {cfg.ppo_n_minibatches}."
        )
    if cfg.temperature != 1.0 or cfg.recompute_logprob:
        raise ValueError(
            "NPO requires actor.temperature=1.0 and actor.recompute_logprob=False "
            "to preserve sampler probabilities."
        )
    if (
        cfg.use_score_centering
        or cfg.use_sapo_loss
        or cfg.use_cispo_loss
        or cfg.use_decoupled_loss
        or cfg.m2_threshold is not None
        or cfg.rejection_sampling is not None
        or cfg.importance_sampling_level != "token"
    ):
        raise ValueError(
            "NPO replaces clipped PPO / decoupled / score-centering / SAPO / CISPO / "
            "M2PO / rejection sampling surrogates; disable those flags when use_npo_loss=True."
        )
    if cfg.uses_explicit_kl_loss() or cfg.kl_ctl != 0.0:
        raise ValueError(
            "NPO regularizes toward its moving Nesterov anchor; set "
            "actor.use_kl_loss=False and actor.kl_ctl=0.0."
        )
    if not cfg.disable_dropout:
        raise ValueError(
            "NPO requires actor.disable_dropout=True so policy and anchor forwards match."
        )


def compute_fsdp_npo_partition_stats(
    logits: torch.Tensor,
    mb_input: dict[str, Any],
    model_inputs: dict[str, Any],
    pad_length: int,
    ulysses_pad_size: int,
    *,
    mb_index: int | None,
    capture: bool,
    anchor_cache: dict[int, dict[str, torch.Tensor]],
    chunk_size: int,
    tp_size: int = 1,
    sp_size: int = 1,
    sp_group: dist.ProcessGroup | None = None,
    sp_all_gather: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute NPO partition statistics for FSDP anchor capture or policy update."""
    if tp_size > 1:
        raise ValueError("FSDP NPO currently requires tensor_parallel_size=1.")
    if "sampler_head_ids" not in mb_input or "sampler_head_logprobs" not in mb_input:
        raise ValueError(
            "NPO requires SGLang sampler heads (gconfig.score_centering_top_k > 0)."
        )
    ids = mb_input["sampler_head_ids"]
    q = mb_input["sampler_head_logprobs"]
    n = mb_input["input_ids"].numel()
    if ids.ndim != 2 or ids.shape[0] != n or ids.shape != q.shape:
        raise ValueError("Packed sampler heads must have shape [real_tokens, K].")
    padding = pad_length + ulysses_pad_size
    ids = torch.cat([ids, ids.new_zeros((padding, ids.shape[1]))])
    q = torch.cat([q, q.new_full((padding, q.shape[1]), float("-inf"))])
    if sp_size > 1:
        sp_rank = dist.get_rank(sp_group)
        ids = ids.chunk(sp_size, dim=0)[sp_rank]
        q = q.chunk(sp_size, dim=0)[sp_rank]
    labels = model_inputs.get("rolled_input_ids")
    if labels is None:
        labels = torch.roll(model_inputs["input_ids"], shifts=-1, dims=-1)
    labels = labels.reshape(-1)

    if mb_index is None:
        raise RuntimeError("NPO micro-batch index is not set.")

    anchor_head = None
    anchor_tail = None
    cached = None
    if not capture:
        cached = anchor_cache.get(mb_index)
        if cached is None:
            raise RuntimeError(
                "NPO anchor forward was not captured for this micro-batch."
            )
        anchor_head = cached["head_log_probs"].to(device=logits.device)
        anchor_tail = cached["tail_log_prob"].to(device=logits.device)

    safe_ids, safe_q, support_complete, safe_anchor_head, safe_anchor_tail = (
        sanitize_padded_heads(ids, q, anchor_head, anchor_tail)
    )
    stats = partition_statistics(
        logits,
        safe_ids,
        safe_q,
        labels,
        support_complete=support_complete,
        anchor_head_log_probs=safe_anchor_head,
        anchor_tail_log_prob=safe_anchor_tail,
        chunk_size=chunk_size,
    )
    if capture:
        anchor_cache[mb_index] = {
            "log_probs": stats["log_probs"].detach(),
            "kl": stats["kl"].detach(),
            "head_log_probs": stats["head_log_probs"].detach(),
            "tail_log_prob": stats["tail_log_prob"].detach(),
        }
        return stats

    assert cached is not None
    log_probs = stats["log_probs"]
    kl = stats["kl"]
    var = stats["var"]
    anchor_log_probs = cached["log_probs"].to(device=logits.device)
    anchor_kl = cached["kl"].to(device=logits.device)
    if sp_size > 1:
        assert sp_all_gather is not None
        log_probs = sp_all_gather(log_probs)
        kl = sp_all_gather(kl)
        var = sp_all_gather(var)
        anchor_log_probs = sp_all_gather(anchor_log_probs)
        anchor_kl = sp_all_gather(anchor_kl)
    return {
        "log_probs": log_probs[:n],
        "kl": kl[:n],
        "var": var[:n],
        "anchor_log_probs": anchor_log_probs[:n],
        "anchor_kl": anchor_kl[:n],
    }


def blend_anchor_stats(
    policy_stats: dict[str, torch.Tensor],
    slow_stats: dict[str, torch.Tensor],
    alpha: float,
    keys: tuple[str, ...] = ("log_probs", "kl", "head_log_probs", "tail_log_prob"),
) -> dict[str, torch.Tensor]:
    """Geometric interpolation on the sampler partition ``{top-k, tail}`` in FP64."""
    for key in keys:
        if (key in policy_stats) != (key in slow_stats):
            raise KeyError(f"Asymmetric NPO anchor key {key!r}: policy={key in policy_stats}, slow={key in slow_stats}.")
    out = dict(slow_stats)
    for key in keys:
        if key in policy_stats:
            p_val, s_val = policy_stats[key], slow_stats[key]
            blended = alpha * p_val.double() + (1.0 - alpha) * s_val.double()
            out[key] = blended.to(dtype=s_val.dtype)
    return out


@contextmanager
def fsdp_npo_anchor_context(
    engine: Any,
    mb_list: Any,
    *,
    transport_dummy_key: str,
    context_cls: type,
):
    """Capture NPO anchor statistics before a batch and clear the cache afterwards."""
    if not getattr(engine.config, "use_npo_loss", False):
        yield
        return
    if engine._npo_slow_average is None:
        raise RuntimeError("NPO slow average is not initialized on FSDPEngine.")
    engine._npo_anchor_cache.clear()
    try:
        was_training = engine.model.training
        engine.model.eval()
        try:
            anchor_mode = getattr(engine.config, "npo_anchor_mode", "param")

            def _run_capture(target_cache: dict[int, dict[str, torch.Tensor]]) -> None:
                mb_idx = [0]

                def capture_output(
                    logits: torch.Tensor, ctx_dict: dict[str, Any]
                ) -> None:
                    ctx = context_cls(**ctx_dict)
                    idx = mb_idx[0]
                    mb_idx[0] += 1
                    if ctx.mb_input.get(transport_dummy_key) is True:
                        return None
                    compute_fsdp_npo_partition_stats(
                        logits,
                        ctx.mb_input,
                        ctx.model_inputs,
                        ctx.pad_length,
                        ctx.ulysses_pad_size,
                        mb_index=idx,
                        capture=True,
                        anchor_cache=target_cache,
                        chunk_size=engine.config.logprobs_chunk_size,
                        tp_size=engine.parallel_helper.tp_size,
                        sp_size=engine.parallel_helper.sp_size,
                        sp_group=engine.sp_group,
                        sp_all_gather=engine._sp_all_gather,
                    )
                    return None

                engine.forward_backward_batch(
                    mb_list, capture_output, forward_only=True
                )

            with torch.no_grad():
                if anchor_mode == "dist":
                    policy_cache: dict[int, dict[str, torch.Tensor]] = {}
                    slow_cache: dict[int, dict[str, torch.Tensor]] = {}
                    _run_capture(policy_cache)
                    with anchor_weights(engine.model, engine._npo_slow_average, 0.0):
                        _run_capture(slow_cache)
                    alpha = engine.config.npo_alpha
                    if set(policy_cache.keys()) != set(slow_cache.keys()):
                        raise RuntimeError("Mismatched microbatch indices between policy and slow NPO anchor caches.")
                    for idx in list(slow_cache.keys()):
                        engine._npo_anchor_cache[idx] = blend_anchor_stats(
                            policy_cache.pop(idx), slow_cache.pop(idx), alpha
                        )
                    del policy_cache, slow_cache
                else:
                    with anchor_weights(
                        engine.model, engine._npo_slow_average, engine.config.npo_alpha
                    ):
                        _run_capture(engine._npo_anchor_cache)
        finally:
            engine.model.train(was_training)
        yield
    finally:
        engine._npo_anchor_cache.clear()
