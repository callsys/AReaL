# Nesterov 策略优化（NPO）

最后更新：2026-12-30。

[[论文](https://arxiv.org/abs/2612.41057)] [[官方复现与日志](https://github.com/callsys/NPO)]

**Nesterov 策略优化（Nesterov Policy Optimization, NPO）**（[Zhao et al., 2026](https://arxiv.org/abs/2612.41057)）是一种由带 Nesterov 更新锚点策略（moving anchor）的 Policy Mirror Descent 推导而来的离策略（off-policy）强化学习算法。该锚点将参数慢平均（用于抑制短期漂移）与前瞻（lookahead，用于紧跟当前策略）相结合。通过将策略更新正则化到这一移动锚点，NPO 的无重要度比率（ratio-free）镜像下降目标能够在过时、存在训练-推理失配的 rollout 上稳定学习——避免训练崩溃，在任务准确率上超越强离策略基线，同时将通用文本困惑度保持在基座模型附近。

## 方法

<p align="center">
  <img src="https://raw.githubusercontent.com/callsys/NPO/main/assets/npo_teaser.png" alt="NPO 概览：移动 Nesterov 锚点与 Countdown 训练轨迹" width="80%">
</p>

*图 1 引自 [Zhao et al. (2026)](https://arxiv.org/abs/2612.41057) —— 在不遗忘通用能力的前提下提升特定任务能力。**(左)** 无锚点 RL 会漂移至高困惑度区域并错过高奖励最优解，而固定锚点会限制任务上限；NPO 将更新锚定到移动 Nesterov 锚点，在抑制虚假漂移的同时到达靠近 $\pi_0$ 的高奖励策略。**(右)** Countdown 任务训练轨迹：NPO 持续攀升至高 Pass@1 且困惑度贴近基座模型，而所有基线均提前见顶并向高困惑度漂移。*

对于由采样策略 $\mu$ 生成的回复 token $a$，给定当前策略 $\pi_{\theta}$、锚点策略 $\pi_{\phi}$ 以及回复优势 $A$：

$$
h = \log\frac{\pi_{\theta}(a)}{\pi_{\phi}(a)} + \mathrm{KL}(\mu \,\|\, \pi_{\theta}) - \mathrm{KL}(\mu \,\|\, \pi_{\phi}),
\qquad
L_{\mathrm{NPO}} = \mathrm{mean}_{\text{tokens}}\Big[-A\,h + \frac{1}{2}\,\mathrm{Var}_{v \sim \mu}\big[\log\frac{\pi_{\theta}(v)}{\pi_{\phi}(v)}\big]\Big].
$$

- **$h$** 在采样分布下对策略-锚点对数比率进行中心化：当记录的头部 token 覆盖采样器完整支撑集时，严格满足 $\mathbb{E}_{a \sim \mu}[h] = 0$（当采用截断 top-k 头部时，由尾桶近似该中心化），从而抑制训练-推理失配带来的零优势漂移。
- 方差项 $\frac{1}{2}\mathrm{Var}_{v \sim \mu}[\cdot]$ 在采样器支撑集上将策略向锚点正则化，并在 $\pi_{\theta} = \pi_{\phi}$ 时为零。KL 与方差均在采样器 top-k token 加一个尾桶上计算（`gconfig.score_centering_top_k`）。

在 $\theta$ 的每次有限梯度优化器步之后，更新位于 CPU 的 FP32 慢平均 $m$，并与 $\theta$ 组合得到前瞻锚点 $\phi$（通过临时权重切换直接复用 actor 自身前向路径，**零额外常驻 GPU 显存**）：

$$
m \leftarrow \beta\,m + (1-\beta)\,\theta, \qquad \phi \leftarrow \alpha\,\theta + (1-\alpha)\,m .
$$

默认超参数：`actor.npo_beta=0.99`（$\beta$）和 `actor.npo_alpha=0.9`（$\alpha$）。

## 用法与配方

在 FSDP2 + SGLang 异步 RL 启动配置中加入以下参数（`actor.ppo_n_minibatches=1`、`actor.loss_aggregation=token_mean`、关闭 KL/熵惩罚、`actor.disable_dropout=true`、全参数微调）：

```bash
python3 examples/math/gsm8k_npo.py \
  --config examples/math/gsm8k_npo.yaml \
  scheduler.type=local
```

`examples/math/gsm8k_npo.yaml` 中的关键 NPO 配置：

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

记录的指标（位于 `ppo_actor/update` 下）：`npo_var`（方差正则项）、`npo_kl`（$\mathrm{KL}(\mu \,\|\, \pi_{\theta})$）、`npo_anchor_kl`（$\mathrm{KL}(\mu \,\|\, \pi_{\phi})$）、`npo_log_ratio` 与 `npo_log_ratio_abs`。

## 实验结果

<p align="center">
  <img src="https://raw.githubusercontent.com/callsys/NPO/main/assets/npo_training_dynamics.png" alt="NPO 在 Countdown、数学（AIME）与 Agentic RL 上的训练动态" width="80%">
</p>

*图 2 引自 [Zhao et al. (2026)](https://arxiv.org/abs/2612.41057)：`Qwen3.6-35B-A3B` 在带 FP4 量化 rollout 的异步 RL 下于 Countdown、数学（AIME 24–26）与 Agentic RL 上的训练动态。**(a–c)** 任务表现（Pass@1 / 平均成功率），**(d–f)** 通用文本困惑度（基座模型 PPL $\approx 6.46$），**(g–i)** actor 梯度范数随策略更新步的变化。NPO 稳步攀升至最高任务准确率，同时将通用困惑度保持在基座附近且梯度范数平稳，而无锚点基线均过早见顶并退化。*

## 引用

```bibtex
@article{zhao2026nesterov,
  title={Nesterov Policy Optimization},
  author={Zhao, Yuzhong and Jiang, Lingjie and Jia, Yilin and Wu, Xun and Cheng, Daixuan and Lv, Tengchao and Peng, Zhiliang and Huang, Shaohan and Dong, Li and Cui, Lei and others},
  journal={arXiv preprint arXiv:2612.41057},
  year={2026}
}
```
