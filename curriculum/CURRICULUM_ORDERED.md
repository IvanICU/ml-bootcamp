# ML Bootcamp — 完整 Hands-On 课程(最优教学顺序版)

> 一套 **hands-on、机器判分** 的 ML 训练营。**172 个小编码任务**,每个 = 「你亲手写 X → 一个机器测试当场抓你的 bug」。
> **AI 从不替你写代码,只在你试过之后指出错的那一行。**

## 北极星 —— 写完这 172 个任务,你 =
> **一个 50 年经验、什么都能写、写得快、还几乎不出错的顶级 ML 工程师。**

拆成三条,每条课程里都有对应的练法:
- **什么都能建**(不只是懂)—— 172 个任务覆盖了整个 ML:预训练/后训练/RL/生成/agent/系统全在里面,每个都亲手建一遍。
- **写得快** —— 靠反复 + 限时从零重写(贯穿的 `drill_timed`):同一个 attention/反传/KV-cache,第 5 遍就是肌肉,不是思考。
- **几乎不出错** —— 靠机器检查 + **经典 bug 库**(见文末):你会**亲手踩过并一眼认得**这一行的 24 个经典失败签名。别人踩一次要几天,你在这里一个下午踩完、认得、以后绕开。

**难点从来不是概念(你都懂),是两样 IQ 省不掉、只随次数压缩的肌肉:① 手感(快)+ ② 自检(不出错)。这门课就是锻这两样的架子。**

## 核心原则:做中自然懂(不是先学后做)
> **每个任务 = 一句话点破本质 → 直接上手写 → 在卡住/踩坑那一刻,你自然懂了为什么非要这个东西(那个 bug 就是老师)→ 绿灯确认你懂对了。**

- 理论是"做"挤出来的**副产品**,从不单独讲、不前置灌。
- 你**不是**"学完 attention 再写 attention",是"**写 attention 的过程里,attention 是什么自己浮出来**"。
- 所以每个任务的"你写什么"只给最小脚手架(留空你填),"本质"只有一句;剩下的理解,是你**动手时长出来的**,不是我塞给你的。
- 这条是**审课程时的第一标准**:任何一个任务如果"必须先讲一段理论才能做",就是设计失败,要拆得更小、让做本身把理论带出来。

## 怎么用
- 每个任务:读一句本质 → 你在 notebook/src 里亲手写 → 跑机器检查 → 绿了进下一个,红了我只指错行。
- 顺序按『**写起来最顺**』排,不是机械依赖树:最小可赢先上 · 每个复用上一个练出的肌肉 · 难概念间隔开。
- **★主干**(52 个)= 必做骨架,累进出 3 个 capstone,是"什么都能建"的最小闭环。
- **○可跳** = 加深/支线,想更全就写,赶时间可先跳(你是数学家,分支多半读一下就懂,写一遍是为手感)。

## 全景
| 段 | 内容 | 任务数 |
|---|---|---|
| P0 | 先让机器动起来，拿到第一个『我让它学会了』 | 8 |
| P1 | 一个数 → 一条线 → 一个网 | 29 |
| P2 | 从检索到 Transformer | 10 |
| P3 | 预训练 + 解码 + 数据卫生  → 【CAPSTONE 1】 | 14 |
| P4 | 后训练(SFT / RM / DPO / GRPO)  → 【CAP | 24 |
| P5 | RL 本体(score-function 那一跳) | 16 |
| P6 | Agent + 评测  → 【CAPSTONE 3】 | 16 |
| P7 | 单机上的代理版(FSDP/flash/collectives 模拟成 | 18 |
| 支线A | 架构分支 | 6 |
| 支线B | 生成模型 | 7 |
| 支线C | 可解释 | 7 |
| 支线D | 现象复现 | 5 |
| 支线E | 经典 ML | 4 |
| 支线F | 数学地基 | 5 |
| 贯穿 | 反射训练 | 3 |
| **合计** | | **172** |


---

# 脊柱(主线,P0→P7)


### P0 · 手指开机 — 先让机器动起来，拿到第一个『我让它学会了』

*纯 Python + 形状 + √2 那个 loop。目标:手指开机、拿到第一滴多巴胺。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 1 | ★主干 | **dev_loop** — Traceback surgery: 6 broken scripts | drill | Fix the ONE buggy line in each of 6 tiny (~10-line) scripts: off-by-one slice, w | `pytest tests/test_dev_loop.py -q` — 6 tests, each a concrete value assert (e.g. |
| 2 | ○可跳 | **py_essentials** — 20 tiny Python-motor-skill functions | build | 20 one-screen functions: closure counter, `*args/**kwargs` merger, list/dict/set | `pytest tests/test_py_essentials.py -q` — one concrete-value assert per function |
| 3 | ★主干 | **numpy_core** — NumPy shape calculus | build | `batched_affine(x,W,b)`, `masked_mean(x,mask)`, `stable_softmax(x)`, and an `ein | `assert out.shape == (B,d_out)` per call; `assert np.allclose(stable_softmax(x), |
| 4 | ★主干 | **pytorch_core** — Torch tensors, autograd boundary, tiny | build | Port `numpy_core`'s 3 functions to `torch`; demo `view/reshape/transpose/.contig | `assert t.transpose(0,1).is_contiguous() is False` then `assert t.transpose(0,1) |
| 5 | ○可跳 | **pytorch_internals** — Custom `autograd.Function` + numeric g | build | A `torch.autograd.Function` subclass implementing forward+backward BY HAND for a | `assert torch.autograd.gradcheck(ClippedReLU.apply, (torch.randn(20,dtype=torch. |
| 6 | ○可跳 | **reproducibility** — Bit-exact checkpoint/resume (toy scale | reproduce | `run_fn(total_steps,seed)->final_state`, `ckpt_fn(at_step,seed)->ckpt`, `resume_ | Direct reuse of `probes.probe_exact_resume(run_fn,ckpt_fn,resume_fn)` — `assert  |
| 7 | ○可跳 | **jax_xla** — Port one numpy fn to JAX, jit it, grad | build | `jax_stable_softmax(x)` (mirrors `numpy_core`'s version), wrapped with `jax.jit` | `assert jnp.allclose(jax_stable_softmax(x), stable_softmax(np.asarray(x)), atol= |
| 8 | ○可跳 | **software_engineering** — Tested, profiled, packaged module | build | A package `mlutils/` (from the `math_stats_expdesign` functions below, or any 3+ | `pytest --cov=mlutils --cov-report=term-missing` then `assert coverage_pct >= 90 |


### P1 · 学习的引擎 — 一个数 → 一条线 → 一个网

*整个监督学习的骨架:猜→定错→分功劳(反传)→更新。亲手写反传 + 训练循环。练出 Gate A 的肌肉。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 9 | ★主干 | **math_infotheory** — Entropy / cross-entropy / KL / MI from | build | `entropy(p)`, `cross_entropy(p,q)`, `kl_div(p,q)`, `mutual_info(joint_pq)` — pur | `assert kl_div(p,p) < 1e-10` for random `p` (self-KL is 0); `assert cross_entrop |
| 10 | ★主干 | **cross_entropy** — Cross-entropy = NLL of a categorical | build |  |  |
| 11 | ★主干 | **mse** — MSE = NLL of a Gaussian | build |  |  |
| 12 | ○可跳 | **rx_loss_is_nll** — Where do MSE and cross-entropy 'come f | build |  |  |
| 13 | ○可跳 | **fwd_vs_reverse_kl** — Forward vs reverse KL (the direction m | build |  |  |
| 14 | ★主干 | **linear_regression** — Linear regression = the whole method i | build |  |  |
| 15 | ★主干 | **mlp** — MLP = compose linear + nonlinearity | build |  |  |
| 16 | ★主干 | **activations** — Activations: ReLU/GELU/SwiGLU | build |  |  |
| 17 | ★主干 | **backprop** — Backprop = the chain rule, run backwar | build |  |  |
| 18 | ★主干 | **gen_credit** — CREDIT — how is goodness attributed? | build |  |  |
| 19 | ★主干 | **gen_update** — UPDATE — how does the system change? | build |  |  |
| 20 | ★主干 | **adam** — Adam = per-parameter adaptive step siz | build |  |  |
| 21 | ★主干 | **train_loop** — The training loop + failure signatures | build |  |  |
| 22 | ○可跳 | **gen_stabilize** — STABILIZE — keep the dynamics from exp | build |  |  |
| 23 | ○可跳 | **rx_init** — Xavier/He init | build |  |  |
| 24 | ○可跳 | **rx_gradclip** — Gradient clipping | build |  |  |
| 25 | ○可跳 | **rx_lr_schedule** — LR warmup + cosine | build |  |  |
| 26 | ○可跳 | **rx_weightdecay** — Weight decay = Gaussian MAP; AdamW dec | build |  |  |
| 27 | ○可跳 | **rx_losscurve** — Loss collapses to ~0 vs loss plateaus  | build |  |  |
| 28 | ○可跳 | **rx_adam_vs_sgd** — Why Adam>SGD for transformers | build |  |  |
| 29 | ○可跳 | **optimizers_frontier** — Optimizers beyond Adam (Muon/Shampoo/L | build |  |  |
| 30 | ○可跳 | **gen_source** — SOURCE — what law produces the data/tr | build |  |  |
| 31 | ○可跳 | **gen_represent** — REPRESENT — the model/policy/state/wor | build |  |  |
| 32 | ○可跳 | **gen_score** — SCORE — what defines goodness? | build |  |  |
| 33 | ○可跳 | **gen_act** — ACT — internal representation → extern | build |  |  |
| 34 | ○可跳 | **rx_target_axis** — What single knob generates pretraining | build |  |  |
| 35 | ○可跳 | **axis_generalize** — AXIS: GENERALIZE | build |  |  |
| 36 | ○可跳 | **axis_scale** — AXIS: SCALE & SYSTEMS | build |  |  |
| 37 | ○可跳 | **axis_safety** — AXIS: SAFETY & OVERSIGHT | build |  |  |


### P2 · 会读文字的机器 — 从检索到 Transformer

*attention 是什么、为什么除√d、mask 为什么加-∞;拼出 transformer block。复用已建好的 attention/transformer gate。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 38 | ★主干 | **tokenization** — Tokenization (BPE/WordPiece/SentencePi | build |  |  |
| 39 | ★主干 | **softmax_stable** — Softmax + logsumexp max-subtraction | build |  |  |
| 40 | ★主干 | **positional** — Positional encoding (sinusoidal/learne | build |  |  |
| 41 | ★主干 | **attention** — Attention = a soft, data-dependent dic | build |  |  |
| 42 | ★主干 | **rx_mask** — Why is a causal mask done with -inf, n | build |  |  |
| 43 | ★主干 | **multihead_attention** — Multi-head attention + W_O | build |  |  |
| 44 | ○可跳 | **gqa_mqa** — GQA / MQA (KV-cache shrink) | build |  |  |
| 45 | ★主干 | **rx_residual** — What do the two jobs of a residual con | build |  |  |
| 46 | ○可跳 | **rx_prenorm** — Pre-LN vs Post-LN | build |  |  |
| 47 | ★主干 | **transformer** — Transformer = attention + MLP + residu | build |  |  |


### P3 · 造个小语言模型 — 预训练 + 解码 + 数据卫生  → 【CAPSTONE 1】

*把 GPT 拼起来、训练、采样、KV-cache、精确断点续;数据去重/去污染。累进成第一个 capstone。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 48 | ○可跳 | **mixed_precision** — Mixed precision + the memory budget | build |  |  |
| 49 | ★主干 | **pretraining** — Pretraining = predict the next token,  | build |  |  |
| 50 | ★主干 | **sampling** — Sampling: temperature / top-k / nucleu | build |  |  |
| 51 | ○可跳 | **search_decode** — Search: beam / best-of-N / MCTS | build |  |  |
| 52 | ★主干 | **kv_cache** — KV-cache + continuous batching | build |  |  |
| 53 | ○可跳 | **rx_kvcache** — Why does KV-cache turn O(T²) generatio | build |  |  |
| 54 | ★主干 | **data_layer** — DATA — the dominant lever (bigger than | build |  |  |
| 55 | ○可跳 | **data_quality** — Quality filtering + classifiers | build |  |  |
| 56 | ○可跳 | **data_dedup** — Dedup (MinHash / exact-substring) | build |  |  |
| 57 | ○可跳 | **decontamination** — Decontamination / contamination detect | build |  |  |
| 58 | ○可跳 | **data_mixing** — Domain mixing ratios | build |  |  |
| 59 | ○可跳 | **synthetic_data** — Synthetic data + self-distillation | build |  |  |
| 60 | ○可跳 | **data_infra** — Data infrastructure | build |  |  |
| 61 | ★主干 | **cap_pretrain** — CAPSTONE 1 — a tiny pretraining system | build |  |  |


### P4 · 让它听话 — 后训练(SFT / RM / DPO / GRPO)  → 【CAPSTONE 2】

*SFT→奖励模型→DPO→group-relative verifier;reward-hacking 实验;行为规范。复用 DPO + reward-hack gate。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 62 | ★主干 | **sft** — SFT = pretraining, but the target is a | build |  |  |
| 63 | ○可跳 | **sft_data_curation** — SFT instruction-data curation | build |  |  |
| 64 | ★主干 | **reward_model** — Reward model = predict which output a  | build |  |  |
| 65 | ○可跳 | **preference_data_quality** — Preference / RM-data quality | build |  |  |
| 66 | ★主干 | **rlhf** — RLHF = push the policy up the reward,  | build |  |  |
| 67 | ★主干 | **dpo** — DPO = the RLHF optimum has a closed fo | build |  |  |
| 68 | ○可跳 | **rx_dpo** — In one sentence, what did DPO prove? | build |  |  |
| 69 | ○可跳 | **iterative_rlhf** — Iterative / online RLHF | build |  |  |
| 70 | ★主干 | **rlvr** — RLVR — reinforcement learning from VER | build |  |  |
| 71 | ★主干 | **verifiable_reward** — Verifiable reward design | build |  |  |
| 72 | ○可跳 | **prm_orm** — Process vs Outcome reward (PRM/ORM) | build |  |  |
| 73 | ○可跳 | **r1_recipe** — Verifier-reward reasoning-RL recipe | build |  |  |
| 74 | ○可跳 | **self_consistency** — Self-consistency (majority vote) | build |  |  |
| 75 | ○可跳 | **rejection_sampling** — Rejection-sampling FT (RAFT/ReST/STaR) | build |  |  |
| 76 | ○可跳 | **verifier_robustness** — Verifier robustness | build |  |  |
| 77 | ○可跳 | **model_spec** — Model Spec / deliberative alignment /  | build |  |  |
| 78 | ○可跳 | **model_spec_doc** — The Model Spec document | build |  |  |
| 79 | ○可跳 | **rbr** — Rule-based rewards (RBR) | build |  |  |
| 80 | ○可跳 | **deliberative_alignment** — Deliberative alignment | build |  |  |
| 81 | ○可跳 | **instruction_hierarchy** — Instruction hierarchy | build |  |  |
| 82 | ○可跳 | **constitutional_ai** — Constitutional AI / RLAIF (Anthropic's | build |  |  |
| 83 | ○可跳 | **sycophancy** — Open problems: sycophancy / over-refus | build |  |  |
| 84 | ○可跳 | **portfolio_eval** — BUILD: personalization-boundary sycoph | build |  |  |
| 85 | ★主干 | **cap_posttrain** — CAPSTONE 2 — a post-training/RL system | build |  |  |


### P5 · 会试错的机器 — RL 本体(score-function 那一跳)

*唯一真正新的概念跳跃:采样分布随θ动。REINFORCE→baseline→GAE→PPO→GRPO;Bellman/Q;model-based。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 86 | ★主干 | **axiom_rl** — AXIOM-RL: maximize return over a polic | build |  |  |
| 87 | ★主干 | **reinforce** — REINFORCE + baselines/advantage | build |  |  |
| 88 | ★主干 | **gae** — GAE (generalized advantage estimation) | build |  |  |
| 89 | ○可跳 | **actor_critic** — Actor-critic | build |  |  |
| 90 | ★主干 | **ppo** — PPO (bandit horizon=1 for RLHF) | build |  |  |
| 91 | ★主干 | **grpo** — GRPO (the reasoning-model RL you'll ac | build |  |  |
| 92 | ○可跳 | **q_learning** — Q-learning / DQN | build |  |  |
| 93 | ○可跳 | **deadly_triad** — The deadly triad | build |  |  |
| 94 | ○可跳 | **exploration** — Exploration vs exploitation | build |  |  |
| 95 | ○可跳 | **control_as_inference** — Control-as-inference (the RL↔KL bridge | build |  |  |
| 96 | ○可跳 | **world_model** — World model = learn p(s'|s,a) [pure ML | build |  |  |
| 97 | ○可跳 | **model_based_rl** — Model-based RL / world models | build |  |  |
| 98 | ○可跳 | **dyna** — Dyna (synthetic rollouts) | build |  |  |
| 99 | ○可跳 | **planning_mpc** — Planning / MPC | build |  |  |
| 100 | ○可跳 | **mcts_muzero** — MCTS / MuZero | build |  |  |
| 101 | ○可跳 | **environment_engineering** — RL environment engineering | build |  |  |


### P6 · 会用工具 + 会被量 — Agent + 评测  → 【CAPSTONE 3】

*类型化工具环境、ReAct、agent 状态机;eval harness、校准、防泄漏。累进成第三个 capstone。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 102 | ★主干 | **agents** — Agents & tool-use (its own discipline) | build |  |  |
| 103 | ★主干 | **tool_calling** — Function/tool calling (schemas) | build |  |  |
| 104 | ★主干 | **react** — ReAct (reason + act loop) | build |  |  |
| 105 | ○可跳 | **agent_orchestration** — Multi-step orchestration / planning | build |  |  |
| 106 | ○可跳 | **agent_state** — Long-horizon agent state | build |  |  |
| 107 | ○可跳 | **agent_rl_env** — Tool-integrated RL environments | build |  |  |
| 108 | ○可跳 | **computer_use** — Computer/browser use | build |  |  |
| 109 | ○可跳 | **test_time_compute** — Test-time compute / CoT / o1-o3 reason | build |  |  |
| 110 | ○可跳 | **cot** — Chain-of-thought | build |  |  |
| 111 | ○可跳 | **budget_scaling** — Inference-compute scaling | build |  |  |
| 112 | ★主干 | **evals** — Evals: golden sets, LLM-judge, leak-ch | build |  |  |
| 113 | ○可跳 | **agentic_eval** — Agentic / task-completion eval | build |  |  |
| 114 | ★主干 | **heldout_design** — Held-out / contamination-safe eval des | build |  |  |
| 115 | ○可跳 | **humaneval_method** — Human-eval methodology | build |  |  |
| 116 | ★主干 | **calibration** — Calibration / uncertainty | build |  |  |
| 117 | ★主干 | **cap_agent_eval** — CAPSTONE 3 — an agent + eval environme | build |  |  |


### P7 · 系统深水 — 单机上的代理版(FSDP/flash/collectives 模拟成 N 个假 rank)

*内存账、grad-checkpoint、flash-attention、多rank all-reduce/shard、量化/投机解码/蒸馏/RAG。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 118 | ★主干 | **oom_levers** — Memory budget + OOM levers (ranked) | build |  |  |
| 119 | ○可跳 | **grad_checkpointing** — Gradient checkpointing | build |  |  |
| 120 | ★主干 | **flash_attention** — Flash-attention / kernel fusion | build |  |  |
| 121 | ○可跳 | **cuda_triton** — GPU execution model + Triton | build |  |  |
| 122 | ○可跳 | **fp8** — fp8 / precision beyond mixed | build |  |  |
| 123 | ★主干 | **ddp_fsdp_zero** — DDP / FSDP / ZeRO | build |  |  |
| 124 | ○可跳 | **collectives** — Collectives & topology | build |  |  |
| 125 | ○可跳 | **parallelism_3d** — 3D parallelism (tensor/pipeline/sequen | build |  |  |
| 126 | ○可跳 | **moe_parallel** — Expert parallelism | build |  |  |
| 127 | ○可跳 | **distributed** — DDP/FSDP/ZeRO + grad checkpointing | build |  |  |
| 128 | ○可跳 | **online_rl_systems** — Online-RL systems | build |  |  |
| 129 | ○可跳 | **fault_tolerance** — Fault tolerance at scale | build |  |  |
| 130 | ○可跳 | **training_observability** — Training observability | build |  |  |
| 131 | ○可跳 | **inference_serving** — Inference serving stack | build |  |  |
| 132 | ★主干 | **quantization** — Quantization (PTQ/QAT, GPTQ/AWQ, int4/ | build |  |  |
| 133 | ○可跳 | **speculative_decoding** — Speculative decoding | build |  |  |
| 134 | ★主干 | **distillation** — Distillation (flagship→mini) | build |  |  |
| 135 | ★主干 | **rag** — Retrieval / RAG | build |  |  |


---

# 支线(挂在对应脊柱阶段之后,○可跳)


### 支线A · 架构分支(P2 之后随时)

*CNN/RNN-SSM/MoE/RoPE/ViT/VLM —— 都做成真 build。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 136 | ○可跳 | **cnn** — CNN = weight-sharing across space | build |  |  |
| 137 | ○可跳 | **rnn_ssm** — RNN/LSTM → SSM/Mamba | build |  |  |
| 138 | ○可跳 | **moe** — Mixture-of-Experts (MoE) | build |  |  |
| 139 | ○可跳 | **long_context** — Long context: RoPE / YaRN / ring-atten | build |  |  |
| 140 | ○可跳 | **vit** — Vision Transformer / patchification | build |  |  |
| 141 | ○可跳 | **vlm** — Vision-language fusion | build |  |  |


### 支线B · 生成模型(P3 之后)

*VAE/flow/diffusion/GAN/contrastive —— 独立一条,写一遍才真懂。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 142 | ○可跳 | **vae** — VAE (ELBO / variational inference) | build |  |  |
| 143 | ○可跳 | **normalizing_flows** — Normalizing flows (exact likelihood) | build |  |  |
| 144 | ○可跳 | **diffusion** — Diffusion = learn to denoise; sampling | build |  |  |
| 145 | ○可跳 | **gan** — GAN (the non-MLE regime) | build |  |  |
| 146 | ○可跳 | **contrastive** — Contrastive / SSL (InfoNCE, CLIP, BYOL | build |  |  |
| 147 | ○可跳 | **infonce** — InfoNCE = NLL of a similarity model (c | build |  |  |
| 148 | ○可跳 | **vqvae** — Image tokenization (VQ-VAE) | build |  |  |


### 支线C · 可解释(P4 之后)

*SAE 复原植入特征、activation patching 定位电路、steering 移方向。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 149 | ○可跳 | **interp_layer** — Mechanistic interpretability | build |  |  |
| 150 | ○可跳 | **saes** — Sparse autoencoders (SAEs) / features | build |  |  |
| 151 | ○可跳 | **circuits_superposition** — Circuits + superposition | build |  |  |
| 152 | ○可跳 | **activation_patching** — Probing / activation patching / causal | build |  |  |
| 153 | ○可跳 | **steering_vectors** — Steering / persona vectors | build |  |  |
| 154 | ○可跳 | **red_teaming** — Red-teaming + specification gaming | build |  |  |
| 155 | ○可跳 | **cot_monitorability** — Scalable oversight & CoT monitorabilit | build |  |  |


### 支线D · 现象复现(P3 之后,复现曲线)

*grokking/double-descent/emergence/scaling —— 不是读,是把曲线跑出来。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 156 | ○可跳 | **scaling_laws** — Scaling laws (Kaplan→Chinchilla) | build |  |  |
| 157 | ○可跳 | **mup** — muP / hyperparameter transfer | build |  |  |
| 158 | ○可跳 | **double_descent** — Double descent / grokking / emergence | build |  |  |
| 159 | ○可跳 | **grokking** — Grokking | build |  |  |
| 160 | ○可跳 | **emergent_abilities** — Emergent abilities (+ the debunk) | build |  |  |


### 支线E · 经典 ML(P1 之后,可选)

*kNN/SVM/树/GBM/偏差-方差 —— 小 from-scratch build。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 161 | ○可跳 | **classical_ml** — Shared eval harness for classical base | build | `confusion_matrix(y_true,y_pred)`, `accuracy(y_true,y_pred)`, `precision_recall( | `assert np.array_equal(confusion_matrix(...), sklearn.metrics.confusion_matrix(. |
| 162 | ○可跳 | **svm_knn** — kNN from scratch + hard-margin linear  | build | `knn_predict(X_train,y_train,X_test,k)` brute-force distance kNN; `svm_train(X,y | `assert np.array_equal(knn_predict(...), sklearn.neighbors.KNeighborsClassifier( |
| 163 | ○可跳 | **trees_gbms** — CART decision tree (Gini) + 2-round gr | build | `build_tree(X,y,max_depth)` recursive Gini-impurity binary splitter; `predict_tr | On a 4-quadrant XOR-style toy set: `assert accuracy(predict_tree(build_tree(X,y, |
| 164 | ○可跳 | **bias_variance** — Empirical bias-variance decomposition  | experiment | `bias_variance_decompose(fit_fn,X_pool,y_pool,X_test,y_test_true,n_bootstrap,deg | `assert abs((bias_sq+variance+noise) - total_error) < 1e-6` (the decomposition i |


### 支线F · 数学地基(随取随用,不 gate)

*信息论已在 P1;线代/优化/概率/OT/统计做成小 build 当参考。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 165 | ○可跳 | **math_linalg** — Power iteration + orthogonal projectio | build | `power_iteration(A,n_iter)->(eigval,eigvec)` for the top eigenpair of symmetric  | `assert np.allclose(A@v, eigval*v, atol=1e-4)` and `assert abs(eigval - np.linal |
| 166 | ○可跳 | **math_opt** — Gradient descent + constrained GD + Ro | build | `gd(grad_f,x0,lr,steps)->x`; `projected_gd(grad_f,x0,lr,steps,project_fn)->x` fo | `assert np.linalg.norm(gd(...) - true_minimizer) < 1e-3` for `lr < 2/L` (L = top |
| 167 | ○可跳 | **math_prob** — Conjugate Bayes update + rejection sam | build | `beta_bernoulli_posterior(alpha,beta,data)->(alpha_post,beta_post)` implementing | `assert (alpha_post,beta_post) == (alpha+data.sum(), beta+len(data)-data.sum())` |
| 168 | ○可跳 | **math_ot** — Sinkhorn algorithm vs exact optimal as | build | `sinkhorn(cost,a,b,reg,n_iter)->P` implementing entropic-regularized Sinkhorn-Kn | `assert np.allclose(P.sum(1), a, atol=1e-3)` and `assert np.allclose(P.sum(0), b |
| 169 | ○可跳 | **math_stats_expdesign** — Bootstrap CI + permutation test, calib | experiment | `bootstrap_ci(data,stat_fn,n_boot,alpha)->(lo,hi)`; `permutation_test(x,y,stat_f | Calibration check (operationalizes Ivan's own null-test law as code): draw 500 f |


### 贯穿 · 反射训练(每天穿插)

*限时从零重写、bug 猎、真实数字校准。*

| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |
|---|---|---|---|---|---|
| 170 | ○可跳 | **drill_timed** — Timed from-scratch (attention/backprop | build |  |  |
| 171 | ○可跳 | **drill_bugs** — Bug-hunt drills + personal failure lib | build |  |  |
| 172 | ○可跳 | **drill_numbers** — Calibrated real numbers | build |  |  |


---

# 附:经典 bug 库(写完这套你会亲手踩过并一眼认得的 24 个失败签名)

*这一栏就是「几乎不出错」那块肌肉的清单 —— 每个 bug 都由某个任务的机器检查逼你复现、认得、绕开。*

| # | 经典 bug | 症状(为什么可怕:不报错) | 哪个任务教你认它 |
|---|---|---|---|
| 1 | 手推反传漏链式项 | 梯度看着能跑,结果学歪 | backprop |
| 2 | mask 用×0 不是加-∞ → 偷看未来 | 训练分超高、上线崩 | rx_mask / attention |
| 3 | target 忘了 +1 shift → 学成 identity | loss 降得漂亮却什么没学到 | rx_target_axis / train_loop |
| 4 | 忘了 +位置编码 → 各位置同输出 | 模型对顺序无感 | positional / transformer |
| 5 | Q/K 转置错 / 漏 ÷√d → softmax 饱和 | 过度自信、梯度消失 | attention |
| 6 | loss 写成 MSE 不是 CE | 初始 loss 不对、收敛怪 | cross_entropy / mse |
| 7 | softmax 不减 max → overflow/NaN | 大 logit 直接炸 | softmax_stable |
| 8 | 断点续训不 bit 一致(RNG/优化器没存) | 复现失败、玄学 | reproducibility |
| 9 | shape 两维搞反(batch↔seq) | 静默跑错、结果天差地别 | numpy_core / pytorch_core |
| 10 | residual 掉了 → 梯度不流 | 深了就学不动 | rx_residual |
| 11 | init 方差错 → 梯度爆/消 | 一开始就 NaN 或不动 | rx_init |
| 12 | LR 太大发散 / 太小不动 | 两种典型病态曲线 | rx_losscurve / rx_lr_schedule |
| 13 | score-function 漏 ∇logπ → 估计有偏 | RL 梯度系统性偏 | reinforce |
| 14 | baseline 依赖动作 → 引入偏差 | 以为降方差实则搞偏 | gae |
| 15 | PPO clip 分支写错 | 更新失控 | ppo |
| 16 | DPO 引用配对错 / 常数没消 | 偏好学反 | dpo |
| 17 | reward 代理被刷(Goodhart) | proxy↑ 真目标↓ | verifier_robustness |
| 18 | KV-cache 缓存与非缓存输出不一致 | 加速后答案变了 | kv_cache |
| 19 | 投机解码分布不精确 | 偷偷改了输出分布 | speculative_decoding |
| 20 | 数据泄漏 / 没去污染 | eval 虚高、上线打脸 | decontamination / heldout_design |
| 21 | 数据重复没去 → 记忆 | 泛化崩 | data_dedup |
| 22 | ECE / 校准实现错 | 置信度不可信 | calibration |
| 23 | 混精度 / 内存账算错 → OOM | 一放大就爆显存 | oom_levers |
| 24 | 集合通信(all-reduce/shard)算错 | 多卡结果 ≠ 单卡 | collectives / ddp_fsdp_zero |


---

## 还漏什么(诚实)
- **系统类是单机代理版**:FSDP/collectives/3D并行是"N 个假 rank 在一个进程里"的模拟,不是真多机 —— 逼真度到此为止,真多机得上集群。
- **`computer_use`** 是离线格子屏模拟,不是真浏览器。
- **数学地基(支线F)不 gate**:你是数学家,按需取用,别当拦路关。
- **每个任务的机器检查已设计,但绝大多数 probe 还没落成代码**(只有 Gate A/B 的 ~15 个已实现并正负对照过)。落地是下一步。
- 顺序是我的最优判断,**请你转发的那对 AI 重点审这个顺序 + 每个『机器怎么判』是否真能抓错**。
