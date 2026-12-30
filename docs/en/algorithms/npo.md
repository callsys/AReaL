# Nesterov Policy Optimization (NPO)

Last updated: 12/30/2026.

[[Paper](https://arxiv.org/abs/2612.41057)] [[Official Reproduction & Logs](https://github.com/callsys/NPO)]

**Nesterov Policy Optimization (NPO)** ([Zhao et al., 2026](https://arxiv.org/abs/2612.41057)) is an
off-policy RL algorithm derived from Policy Mirror Descent with a Nesterov-updated anchor policy.
The anchor combines slow parameter averaging (to damp short-term drift) with lookahead (to track the
current policy). By regularizing updates toward this moving anchor, NPO's ratio-free mirror-descent
objective stabilizes learning from stale, mismatched rollouts—preventing collapse, improving task
accuracy over strong off-policy baselines, and keeping general-text perplexity close to the base
model.

## Method

<p align="center">
  <img src="https://raw.githubusercontent.com/callsys/NPO/main/assets/npo_teaser.png" alt="NPO overview: moving Nesterov anchor and Countdown trajectory" width="80%">
</p>

*Figure 1 from [Zhao et al. (2026)](https://arxiv.org/abs/2612.41057) — Advancing task-specific
capability without forgetting. **(Left)** Unanchored RL drifts into high-perplexity regions and
misses the high-reward optimum, while a frozen anchor limits task progress; NPO tethers updates to a
moving Nesterov anchor to suppress spurious drift while reaching high-reward policies close to
$\pi_0$. **(Right)** Training trajectories on Countdown: NPO climbs to high Pass@1 while staying
close to base-model perplexity, whereas every baseline peaks early and drifts toward higher
perplexity.*

For a response token $a$ sampled from the rollout policy $\mu$, with current policy $\pi_{\theta}$,
anchor $\pi_{\phi}$, and response advantage $A$:

$$
h = \log\frac{\pi_{\theta}(a)}{\pi_{\phi}(a)} + \mathrm{KL}(\mu \,\|\, \pi_{\theta}) - \mathrm{KL}(\mu \,\|\, \pi_{\phi}),
\qquad
L_{\mathrm{NPO}} = \mathrm{mean}_{\text{tokens}}\Big[-A\,h + \frac{1}{2}\,\mathrm{Var}_{v \sim \mu}\big[\log\frac{\pi_{\theta}(v)}{\pi_{\phi}(v)}\big]\Big].
$$

- **$h$** centres the policy-to-anchor log-ratio under the sampler: when the recorded head covers
  the sampler's support, $\mathbb{E}_{a \sim \mu}[h] = 0$ exactly (and with a truncated top-k head,
  the tail bucket approximates this centring), suppressing zero-advantage drift from
  training-inference mismatch.
- The variance term $\frac{1}{2}\mathrm{Var}_{v \sim \mu}[\cdot]$ regularizes the policy toward the
  anchor on the sampler's support and vanishes when $\pi_{\theta} = \pi_{\phi}$. Both KL and
  variance are evaluated on the sampler's top-k tokens plus one tail bucket
  (`gconfig.score_centering_top_k`).

After every finite optimizer step of $\theta$, a CPU FP32 slow average $m$ is updated and combined
with $\theta$ to form the lookahead anchor $\phi$ (evaluated through the actor's own forward pass
via temporary weight swap, with zero extra GPU-resident model memory):

$$
m \leftarrow \beta\,m + (1-\beta)\,\theta, \qquad \phi \leftarrow \alpha\,\theta + (1-\alpha)\,m .
$$

Default hyperparameters: `actor.npo_beta=0.99` ($\beta$) and `actor.npo_alpha=0.9` ($\alpha$).

## Usage & Recipe

Add these overrides to an FSDP2 + SGLang asynchronous RL launch (`actor.ppo_n_minibatches=1`,
`actor.loss_aggregation=token_mean`, no KL/entropy penalty, `actor.disable_dropout=true`, full
fine-tuning):

```bash
python3 examples/math/gsm8k_npo.py \
  --config examples/math/gsm8k_npo.yaml \
  scheduler.type=local
```

Key NPO settings in `examples/math/gsm8k_npo.yaml`:

```yaml
gconfig:
  temperature: 1.0
  top_k: -1
  top_p: 1.0
  greedy: false
  score_centering_top_k: 128

actor:
  backend: "fsdp:d4p1t1"
  use_npo_loss: true
  npo_beta: 0.99
  npo_alpha: 0.9
  loss_aggregation: token_mean
  ppo_n_minibatches: 1
  temperature: 1.0
  recompute_logprob: false
  use_decoupled_loss: false
  use_kl_loss: false
  kl_ctl: 0.0
  rejection_sampling: null
  disable_dropout: true
```

Logged metrics (under `ppo_actor/update`): `npo_var` (variance regularizer), `npo_kl`
($\mathrm{KL}(\mu \,\|\, \pi_{\theta})$), `npo_anchor_kl`
($\mathrm{KL}(\mu \,\|\, \pi_{\phi})$), `npo_log_ratio`, and `npo_log_ratio_abs`.

## Results

<p align="center">
  <img src="https://raw.githubusercontent.com/callsys/NPO/main/assets/npo_training_dynamics.png" alt="NPO training dynamics on Countdown, Math (AIME), and Agentic RL" width="80%">
</p>

*Figure 2 from [Zhao et al. (2026)](https://arxiv.org/abs/2612.41057): training dynamics on
`Qwen3.6-35B-A3B` under asynchronous RL with FP4-quantized rollouts across Countdown, Math
(AIME 24–26), and Agentic RL. **(a–c)** Task performance (Pass@1 / mean success), **(d–f)**
general-text perplexity (base model PPL $\approx 6.46$), and **(g–i)** actor gradient norm versus
policy updates. NPO steadily climbs to the highest task accuracy while keeping general-text
perplexity near the base model and gradient norms stable, whereas unanchored baselines peak early
and degrade.*

## Citation

```bibtex
@article{zhao2026nesterov,
  title={Nesterov Policy Optimization},
  author={Zhao, Yuzhong and Jiang, Lingjie and Jia, Yilin and Wu, Xun and Cheng, Daixuan and Lv, Tengchao and Peng, Zhiliang and Huang, Shaohan and Dong, Li and Cui, Lei and others},
  journal={arXiv preprint arXiv:2612.41057},
  year={2026}
}
```
