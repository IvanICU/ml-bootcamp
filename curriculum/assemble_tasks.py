#!/usr/bin/env python3
"""Assemble the 7 cluster task-tables into one master hands-on curriculum.
Concatenates the markdown, counts tasks (table rows), assigns global H01.. ids."""
import os, re, glob

D = "/tmp/claude-1000/-home-ivan/21fcf45d-0ec5-46a6-9aa2-86f302017c89/scratchpad/tasks"
ORDER = [
    ("c1_foundations.md", "基础:编码手感 + 数学 + 经典ML (L0-L1)"),
    ("c2_engine.md",      "核心引擎:loss/反传/优化/训练循环 (L2)"),
    ("c3_arch.md",        "架构 + 预训练 + 数据 (L3-L4a)"),
    ("c4_posttrain.md",   "后训练 + 安全/可解释 (L5-L5b)"),
    ("c5_rl_gen.md",      "RL + 生成模型 (L6-L7)"),
    ("c6_inference.md",   "推理/解码 + 评测 (L8-L9)"),
    ("c7_systems.md",     "系统 + 泛化 + capstone (L10-L12)"),
]
missing = [f for f, _ in ORDER if not os.path.exists(os.path.join(D, f))]
if missing:
    print("STILL MISSING:", missing); raise SystemExit(1)

def rows(md):
    # count data rows: lines starting with '| ' that aren't header/sep
    out = []
    for l in md.splitlines():
        s = l.strip()
        if s.startswith("|") and not re.match(r"^\|[\s\-:|]+\|$", s) \
           and "atom_slug" not in s and "task title" not in s.lower():
            out.append(l)
    return out

parts = ["# ML Bootcamp — 完整 Hands-On 任务清单(能写的全写一遍)\n",
         "每个 atom = 一个 build/复现/实验任务 + 一个**机器检查**(不是「解释」)。你打代码,机器判,我只指错行。\n"]
total = 0
counts = []
for f, title in ORDER:
    md = open(os.path.join(D, f)).read()
    r = rows(md)
    total += len(r); counts.append((title, len(r)))
    parts.append(f"\n\n---\n\n## {title}  ({len(r)} 个)\n")
    # keep the table as-is (strip the file's own H1 header line if present)
    body = "\n".join(l for l in md.splitlines() if not l.startswith("# "))
    parts.append(body)

hdr = ["\n**总计:**", f"{total} 个 hands-on 任务\n", "\n| 段 | 任务数 |", "|---|---|"]
for t, n in counts: hdr.append(f"| {t} | {n} |")
hdr.append(f"| **合计** | **{total}** |\n")
parts.insert(2, "\n".join(hdr))

dest = os.path.join(os.path.dirname(D), "MASTER_TASKS.md")
open(dest, "w").write("\n".join(parts))
print(f"wrote {dest}")
print(f"TOTAL {total} tasks:")
for t, n in counts: print(f"  {n:3}  {t}")
