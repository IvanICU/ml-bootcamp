#!/usr/bin/env python3
"""Re-sequence the 172 tasks into a fluency-optimal curriculum (not the dependency tree).
Spine = smallest-win-first, each task reuses the last's muscle, hard ideas spaced.
Branches = side-quests attached after the spine phase that unlocks them.
Emits CURRICULUM_ORDERED.md (self-contained, for external review) + a coverage assert."""
import sqlite3, json, os, re, glob

# Was an absolute path to the author's working directory. This file lives in curriculum/,
# so the repository root is its parent.
import pathlib; BASE = str(pathlib.Path(__file__).resolve().parent.parent)
SCR="/tmp/claude-1000/-home-ivan/21fcf45d-0ec5-46a6-9aa2-86f302017c89/scratchpad"
TASKS=SCR+"/tasks"

# ── parse the 7 cluster tables -> SPEC[slug] = {title,type,writes,check,reuse,timebox} ──
SPEC={}
for f in glob.glob(TASKS+"/c*.md"):
    for line in open(f):
        s=line.strip()
        if not s.startswith("|"): continue
        if re.match(r"^\|[\s\-:|]+\|$", s): continue
        cells=[c.strip() for c in s.split("|")[1:-1]]
        if len(cells)<8 or cells[0] in ("atom_slug",): continue
        slug=cells[0]
        SPEC[slug]={"title":cells[1],"type":cells[2],"writes":cells[3],
                    "check":cells[4],"reuse":cells[5],"timebox":cells[6]}

# DB titles as fallback + the authoritative slug set
c=sqlite3.connect(BASE+"/ml_calculus.db")
DBT={s:t for s,t,a in c.execute("SELECT slug,title,attrs FROM atom") if json.loads(a or '{}').get('grain')!='superseded'}
ALL=set(DBT)

# ── the fluency-optimal order (spine phases + side-quest branches) ──
SPINE=[
("P0 · 手指开机 — 先让机器动起来，拿到第一个『我让它学会了』",
 "纯 Python + 形状 + √2 那个 loop。目标:手指开机、拿到第一滴多巴胺。",
 ["dev_loop","py_essentials","numpy_core","pytorch_core","pytorch_internals","reproducibility","jax_xla","software_engineering"]),
("P1 · 学习的引擎 — 一个数 → 一条线 → 一个网",
 "整个监督学习的骨架:猜→定错→分功劳(反传)→更新。亲手写反传 + 训练循环。练出 Gate A 的肌肉。",
 ["math_infotheory","cross_entropy","mse","rx_loss_is_nll","fwd_vs_reverse_kl","linear_regression","mlp","activations",
  "backprop","gen_credit","gen_update","adam","train_loop","gen_stabilize","rx_init","rx_gradclip","rx_lr_schedule",
  "rx_weightdecay","rx_losscurve","rx_adam_vs_sgd","optimizers_frontier","gen_source","gen_represent","gen_score",
  "gen_act","rx_target_axis","axis_generalize","axis_scale","axis_safety"]),
("P2 · 会读文字的机器 — 从检索到 Transformer",
 "attention 是什么、为什么除√d、mask 为什么加-∞;拼出 transformer block。复用已建好的 attention/transformer gate。",
 ["tokenization","softmax_stable","positional","attention","rx_mask","multihead_attention","gqa_mqa","rx_residual","rx_prenorm","transformer"]),
("P3 · 造个小语言模型 — 预训练 + 解码 + 数据卫生  → 【CAPSTONE 1】",
 "把 GPT 拼起来、训练、采样、KV-cache、精确断点续;数据去重/去污染。累进成第一个 capstone。",
 ["mixed_precision","pretraining","sampling","search_decode","kv_cache","rx_kvcache",
  "data_layer","data_quality","data_dedup","decontamination","data_mixing","synthetic_data","data_infra","cap_pretrain"]),
("P4 · 让它听话 — 后训练(SFT / RM / DPO / GRPO)  → 【CAPSTONE 2】",
 "SFT→奖励模型→DPO→group-relative verifier;reward-hacking 实验;行为规范。复用 DPO + reward-hack gate。",
 ["sft","sft_data_curation","reward_model","preference_data_quality","rlhf","dpo","rx_dpo","iterative_rlhf",
  "rlvr","verifiable_reward","prm_orm","r1_recipe","self_consistency","rejection_sampling","verifier_robustness",
  "model_spec","model_spec_doc","rbr","deliberative_alignment","instruction_hierarchy","constitutional_ai","sycophancy","portfolio_eval","cap_posttrain"]),
("P5 · 会试错的机器 — RL 本体(score-function 那一跳)",
 "唯一真正新的概念跳跃:采样分布随θ动。REINFORCE→baseline→GAE→PPO→GRPO;Bellman/Q;model-based。",
 ["axiom_rl","reinforce","gae","actor_critic","ppo","grpo","q_learning","deadly_triad","exploration",
  "control_as_inference","world_model","model_based_rl","dyna","planning_mpc","mcts_muzero","environment_engineering"]),
("P6 · 会用工具 + 会被量 — Agent + 评测  → 【CAPSTONE 3】",
 "类型化工具环境、ReAct、agent 状态机;eval harness、校准、防泄漏。累进成第三个 capstone。",
 ["agents","tool_calling","react","agent_orchestration","agent_state","agent_rl_env","computer_use","test_time_compute",
  "cot","budget_scaling","evals","agentic_eval","heldout_design","humaneval_method","calibration","cap_agent_eval"]),
("P7 · 系统深水 — 单机上的代理版(FSDP/flash/collectives 模拟成 N 个假 rank)",
 "内存账、grad-checkpoint、flash-attention、多rank all-reduce/shard、量化/投机解码/蒸馏/RAG。",
 ["oom_levers","grad_checkpointing","flash_attention","cuda_triton","fp8","ddp_fsdp_zero","collectives",
  "parallelism_3d","moe_parallel","distributed","online_rl_systems","fault_tolerance","training_observability",
  "inference_serving","quantization","speculative_decoding","distillation","rag"]),
]
BRANCH=[
("支线A · 架构分支(P2 之后随时)","CNN/RNN-SSM/MoE/RoPE/ViT/VLM —— 都做成真 build。",
 ["cnn","rnn_ssm","moe","long_context","vit","vlm"]),
("支线B · 生成模型(P3 之后)","VAE/flow/diffusion/GAN/contrastive —— 独立一条,写一遍才真懂。",
 ["vae","normalizing_flows","diffusion","gan","contrastive","infonce","vqvae"]),
("支线C · 可解释(P4 之后)","SAE 复原植入特征、activation patching 定位电路、steering 移方向。",
 ["interp_layer","saes","circuits_superposition","activation_patching","steering_vectors","red_teaming","cot_monitorability"]),
("支线D · 现象复现(P3 之后,复现曲线)","grokking/double-descent/emergence/scaling —— 不是读,是把曲线跑出来。",
 ["scaling_laws","mup","double_descent","grokking","emergent_abilities"]),
("支线E · 经典 ML(P1 之后,可选)","kNN/SVM/树/GBM/偏差-方差 —— 小 from-scratch build。",
 ["classical_ml","svm_knn","trees_gbms","bias_variance"]),
("支线F · 数学地基(随取随用,不 gate)","信息论已在 P1;线代/优化/概率/OT/统计做成小 build 当参考。",
 ["math_linalg","math_opt","math_prob","math_ot","math_stats_expdesign"]),
("贯穿 · 反射训练(每天穿插)","限时从零重写、bug 猎、真实数字校准。",
 ["drill_timed","drill_bugs","drill_numbers"]),
]

placed=[s for _,_,ss in SPINE for s in ss]+[s for _,_,ss in BRANCH for s in ss]
miss=ALL-set(placed); dup=[s for s in placed if placed.count(s)>1]
print("MISSING:",sorted(miss)); print("DUP:",sorted(set(dup)))
assert not miss and not dup, "coverage mismatch — fix the phase lists"

# ── 主干(必做骨架)vs 可跳(加深/支线)──
TRUNK={
 "dev_loop","numpy_core","pytorch_core",
 "math_infotheory","cross_entropy","mse","linear_regression","mlp","activations","backprop","adam","train_loop","gen_credit","gen_update",
 "tokenization","softmax_stable","positional","attention","rx_mask","multihead_attention","rx_residual","transformer",
 "pretraining","sampling","kv_cache","data_layer","cap_pretrain",
 "sft","reward_model","rlhf","dpo","rlvr","verifiable_reward","cap_posttrain",
 "axiom_rl","reinforce","gae","ppo","grpo",
 "agents","tool_calling","react","evals","calibration","heldout_design","cap_agent_eval",
 "oom_levers","flash_attention","ddp_fsdp_zero","quantization","distillation","rag",
}

# ── 经典 bug 库:写完这套你会【亲手踩过并一眼认得】的失败签名 ──
BUGS=[
("手推反传漏链式项","梯度看着能跑,结果学歪","backprop"),
("mask 用×0 不是加-∞ → 偷看未来","训练分超高、上线崩","rx_mask / attention"),
("target 忘了 +1 shift → 学成 identity","loss 降得漂亮却什么没学到","rx_target_axis / train_loop"),
("忘了 +位置编码 → 各位置同输出","模型对顺序无感","positional / transformer"),
("Q/K 转置错 / 漏 ÷√d → softmax 饱和","过度自信、梯度消失","attention"),
("loss 写成 MSE 不是 CE","初始 loss 不对、收敛怪","cross_entropy / mse"),
("softmax 不减 max → overflow/NaN","大 logit 直接炸","softmax_stable"),
("断点续训不 bit 一致(RNG/优化器没存)","复现失败、玄学","reproducibility"),
("shape 两维搞反(batch↔seq)","静默跑错、结果天差地别","numpy_core / pytorch_core"),
("residual 掉了 → 梯度不流","深了就学不动","rx_residual"),
("init 方差错 → 梯度爆/消","一开始就 NaN 或不动","rx_init"),
("LR 太大发散 / 太小不动","两种典型病态曲线","rx_losscurve / rx_lr_schedule"),
("score-function 漏 ∇logπ → 估计有偏","RL 梯度系统性偏","reinforce"),
("baseline 依赖动作 → 引入偏差","以为降方差实则搞偏","gae"),
("PPO clip 分支写错","更新失控","ppo"),
("DPO 引用配对错 / 常数没消","偏好学反","dpo"),
("reward 代理被刷(Goodhart)","proxy↑ 真目标↓","verifier_robustness"),
("KV-cache 缓存与非缓存输出不一致","加速后答案变了","kv_cache"),
("投机解码分布不精确","偷偷改了输出分布","speculative_decoding"),
("数据泄漏 / 没去污染","eval 虚高、上线打脸","decontamination / heldout_design"),
("数据重复没去 → 记忆","泛化崩","data_dedup"),
("ECE / 校准实现错","置信度不可信","calibration"),
("混精度 / 内存账算错 → OOM","一放大就爆显存","oom_levers"),
("集合通信(all-reduce/shard)算错","多卡结果 ≠ 单卡","collectives / ddp_fsdp_zero"),
]

def render(groups, start, branch=False):
    out=[]; n=start
    for title,desc,slugs in groups:
        out.append(f"\n\n### {title}\n\n*{desc}*\n")
        out.append("| # | 主干? | 任务 | 类型 | 你写什么 | 机器怎么判 |")
        out.append("|---|---|---|---|---|---|")
        for s in slugs:
            sp=SPEC.get(s,{}); n+=1
            title_s=sp.get('title',DBT.get(s,s))
            tag="★主干" if (s in TRUNK and not branch) else "○可跳"
            out.append(f"| {n} | {tag} | **{s}** — {title_s[:38]} | {sp.get('type','build')} | {sp.get('writes','')[:80]} | {sp.get('check','')[:80]} |")
    return "\n".join(out), n

hdr=f"""# ML Bootcamp — 完整 Hands-On 课程(最优教学顺序版)

> 一套 **hands-on、机器判分** 的 ML 训练营。**{len(ALL)} 个小编码任务**,每个 = 「你亲手写 X → 一个机器测试当场抓你的 bug」。
> **AI 从不替你写代码,只在你试过之后指出错的那一行。**

## 北极星 —— 写完这 {len(ALL)} 个任务,你 =
> **一个 50 年经验、什么都能写、写得快、还几乎不出错的顶级 ML 工程师。**

拆成三条,每条课程里都有对应的练法:
- **什么都能建**(不只是懂)—— {len(ALL)} 个任务覆盖了整个 ML:预训练/后训练/RL/生成/agent/系统全在里面,每个都亲手建一遍。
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
- **★主干**({len([s for s in TRUNK])} 个)= 必做骨架,累进出 3 个 capstone,是"什么都能建"的最小闭环。
- **○可跳** = 加深/支线,想更全就写,赶时间可先跳(你是数学家,分支多半读一下就懂,写一遍是为手感)。

## 全景
| 段 | 内容 | 任务数 |
|---|---|---|"""
lines=[hdr]
for title,desc,slugs in SPINE: lines.append(f"| {title.split(' · ')[0]} | {title.split(' — ')[-1][:34]} | {len(slugs)} |")
for title,desc,slugs in BRANCH: lines.append(f"| {title.split(' · ')[0]} | {title.split(' · ')[1].split('(')[0][:34]} | {len(slugs)} |")
lines.append(f"| **合计** | | **{len(ALL)}** |")

body1,n=render(SPINE,0)
lines.append("\n\n---\n\n# 脊柱(主线,P0→P7)"); lines.append(body1)
body2,_=render(BRANCH,n,branch=True)
lines.append("\n\n---\n\n# 支线(挂在对应脊柱阶段之后,○可跳)"); lines.append(body2)

# ── 经典 bug 库 ──
bug=["\n\n---\n\n# 附:经典 bug 库(写完这套你会亲手踩过并一眼认得的 24 个失败签名)\n",
     "*这一栏就是「几乎不出错」那块肌肉的清单 —— 每个 bug 都由某个任务的机器检查逼你复现、认得、绕开。*\n",
     "| # | 经典 bug | 症状(为什么可怕:不报错) | 哪个任务教你认它 |","|---|---|---|---|"]
for i,(b,sym,where) in enumerate(BUGS,1):
    bug.append(f"| {i} | {b} | {sym} | {where} |")
lines.append("\n".join(bug))

lines.append(f"""\n\n---\n\n## 还漏什么(诚实)
- **系统类是单机代理版**:FSDP/collectives/3D并行是"N 个假 rank 在一个进程里"的模拟,不是真多机 —— 逼真度到此为止,真多机得上集群。
- **`computer_use`** 是离线格子屏模拟,不是真浏览器。
- **数学地基(支线F)不 gate**:你是数学家,按需取用,别当拦路关。
- **每个任务的机器检查已设计,但绝大多数 probe 还没落成代码**(只有 Gate A/B 的 ~15 个已实现并正负对照过)。落地是下一步。
- 顺序是我的最优判断,**请你转发的那对 AI 重点审这个顺序 + 每个『机器怎么判』是否真能抓错**。
""")
dest=SCR+"/CURRICULUM_ORDERED.md"
open(dest,"w").write("\n".join(lines))
t=open(dest).read()
print(f"wrote {dest}: {len(t.splitlines())} lines, {len(ALL)} tasks placed, 0 missing, 0 dup")
