# Start here

Four folders, in the order you do them. Nothing else in this directory is for you.

| | what it is | how many |
|---|---|---|
| **`1_fluency/`** | Python → numpy → torch, as reflex. Short, most-important-first. Do these until the idioms are automatic. | 35 modules |
| **`2_foundations_L01-30/`** | The ML curriculum: dev loop, tensors, autograd, attention, pretraining, sampling, data infra. | 31 files — lessons 01–30, plus the 02b drill companion |
| **`3_gpt_from_scratch/`** | The same material as one coherent build — micrograd by hand, then a char-level GPT, trained and generating. | 10 chapters |
| **`4_post_training_L31-75/`** | SFT, reward models, DPO, RLVR, actor-critic, distributed training, observability. | 45 lessons |

**How it works.** You do not read a lecture and then practise — the doing *is* the lesson.

**Who decides whether you got it right, and it is not the same everywhere.** This page used to say
*"every notebook is machine-graded"*. Counted by `verify.py`, it is three different things:

| | notebooks | who decides |
|---|---:|---|
| `ml.grade(slug, n)` | **65** | **the machine.** The check lives in `ml_calculus.db`, you never see it, and it passes or says *not yet* without showing the answer |
| `assert` | **11** | **the machine, but you can read the check.** It is in the cell above your work — real, and spoilable |
| `ml.check(slug, ok)` | **45** | **you do.** You pass `ok` yourself; the function *records* the attempt, it does not reach a verdict. This is a logbook, not a grader |

The 45 are all of `4_post_training_L31-75`, and that is the honest state of the course rather than a
plan: the material is written, the automatic checks for it are not. Treat that track as guided
exercises you mark yourself.

**What you need.** Nothing. The kernel already has numpy and torch.

Open `1_fluency/01_py_builtins.ipynb` and run the first cell.
