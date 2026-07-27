# ml-bootcamp

**A hands-on ML curriculum you learn by doing: 121 notebooks from Python reflexes to post-training,
where the machine checks your answer and never shows it to you.** Built for one learner — me — and
published because a course that grades you is worth more than a course that talks at you.

```bash
python3 verify.py       # 14 checks, under a second, standard library only
```

That command does not teach you anything. It proves the course arrived whole: the graders are
present and can fail, no file reaches for a path that exists only on my machine, and my own learning
record was removed before publication. Then open `START/README.md`.

> ### Read these three things before you decide whether this is for you
>
> **1 · The notebooks are in Chinese.** The material, the prompts and the explanations are written in
> Chinese. This README, `verify.py` and the structure are in English. If you do not read Chinese,
> the 121 notebooks are not usable to you, and no amount of the rest makes up for it.
>
> **2 · Only 65 of the 121 notebooks are actually machine-graded.** Three different things happen,
> and `verify.py` counts them rather than taking my word: **65** use `ml.grade()`, where the check
> sits in a database, you never see it, and it decides. **11** use plain `assert` — real checks, but
> visible above your work, so spoilable. **45** — all of `4_post_training_L31-75` — use
> `ml.check(slug, ok)`, where **you pass the verdict in yourself**. That last one is a logbook, not a
> grader. This page used to say "every notebook is machine-graded"; it was wrong for 45 of them.
>
> **3 · Nobody has finished this, including me.** It is a curriculum I built while learning from it.
> There is no cohort, no completion data, no evidence any of it works better than any other course,
> and the pedagogy behind the sequencing is my judgement — see `LIMITS.md`.

---

## What is in it

| track | notebooks | what it is |
|---|---:|---|
| **`START/1_fluency/`** | 35 | Python → numpy → torch as reflex. Short, most-important-first, ordered by how often each idiom actually appears later in the course. |
| **`START/2_foundations_L01-30/`** | 31 | The dev loop, tensors, autograd, cross-entropy, attention, pretraining, sampling, data infrastructure. |
| **`START/3_gpt_from_scratch/`** | 10 | The same material as one continuous build: micrograd by hand → numpy backprop → bigram → attention → block → GPT → trained and generating. |
| **`START/4_post_training_L31-75/`** | 45 | SFT, reward models, DPO, RLVR, actor-critic, distributed training, evaluation, observability. **Self-marked — see limit 2 above.** |

`ml_calculus.db` is the course: 99 lessons carrying **2,994 machine checks**, plus the curriculum
graph. `harness/` is a separate pytest suite of graders for the systems-level tasks. `curriculum/`
holds the plan the tracks were derived from, including what was cut and why.

## How a lesson works

```python
import sys, pathlib
_root = pathlib.Path.cwd().resolve()
while _root != _root.parent and not (_root / 'mlbootcamp.py').exists(): _root = _root.parent
sys.path.insert(0, str(_root))
import importlib, mlbootcamp as ml; importlib.reload(ml)
ml.trace('py_builtins')
```

That is cell one of every notebook. You write code in the cells below it; `ml.grade('slug', n)` pulls
the hidden check for cell *n* out of the database and runs it against your variables. On a pass it
prints the reveal — *after* you solved it. On a fail it says *not yet* and nothing else. It will not
show you the answer, ever, and that is the whole design.

**`ml.trace()` records every cell you run** — your source, the wall time, whether it raised — into a
local SQLite file. **Local only: nothing leaves your machine, there is no network call anywhere in
this repository.** It exists so you can review your own session. Delete the `ml.trace(...)` line and
everything still works.

## Requirements

`python3` for `verify.py` — standard library only. The notebooks want Jupyter, `numpy` and `torch`;
`3_gpt_from_scratch` trains a small character-level GPT and is much happier with a GPU, though it
runs without one. Nothing is downloaded at import time and no dataset is bundled.

## Licence and lineage

MIT — see `LICENSE`. The curriculum, the notebooks, the graders and the database are mine.

The build arc in `3_gpt_from_scratch` — micrograd, then a character-level GPT — is the teaching
sequence Andrej Karpathy made standard, and several lessons name `nanoGPT` and `micrograd` as the
reference implementation to compare against. **No code is copied from either**; `THIRD_PARTY.md`
states exactly what the relationship is.
