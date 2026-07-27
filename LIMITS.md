# What this course cannot support

In my own words, before anyone else has to find it. Everything numbered here is either measured by
`verify.py` or stated as unmeasured.

## 1 · It is in Chinese, and that is not a detail — CONFIRMED

All 121 notebooks are written in Chinese. `README.md`, `verify.py` and the directory structure are in
English, which is enough to evaluate the artifact and not remotely enough to use it. There is an
`_i18n/` translation apparatus in the source project; its state file is an empty list. **No
translation exists.** If you do not read Chinese this repository is a specimen, not a course.

## 2 · 45 of 121 notebooks are not machine-graded — CONFIRMED, and it was claimed otherwise

Counted by `verify.py`: **65** notebooks call `ml.grade()`, where the check is in the database and
you never see it. **11** use plain `assert`, which is a real check sitting in the cell above your
work — visible, therefore spoilable. **45**, the whole of `4_post_training_L31-75`, call
`ml.check(slug, ok)` — and `ok` is an argument **you** pass. Read the function: it writes an attempt
row and updates a column. It never evaluates anything.

`START/README.md` said *"Every notebook is machine-graded"* until this file was written. It was true
of just over half. The material in that track is written; the automatic checks for it are not, and
calling a logbook a grader is the more serious of the two facts.

## 3 · Nobody has completed it, including its author — CONFIRMED

The source database recorded 8 tasks marked passed out of 221 atoms. There is no cohort, no
completion data, no dropout data, and no comparison against any other way of learning this material.
Every claim about *how well it teaches* is unmeasured. The sequencing — fluency before foundations,
RL before post-training, cross-cutting topics as a DAG rather than a line — comes from design notes
in the `governance` table, which are my reasoning, not evidence.

## 4 · A grader proves a check can fail, not that it is right — CONFIRMED

`verify.py` runs one check against an empty namespace and confirms it raises. That is a positive
control on the instrument: it establishes the graders are capable of failing, which is the thing a
suite of 2,994 checks most easily stops doing. **It establishes nothing about whether any individual
check tests the right property.** I wrote the checks and the exercises together, which is exactly the
condition under which a check ends up asserting what the author happened to write.

## 5 · The telemetry is local, and it is on by default — CONFIRMED

`ml.trace(slug)` in cell one registers an IPython hook that records every cell you run — your source,
the elapsed milliseconds, whether it raised — into a local SQLite file. **There is no network call
anywhere in this repository.** Nothing is transmitted. But it is on unless you delete the line, and a
reader who does not read cell one will not know it is happening. Deleting `ml.trace(...)` leaves
everything else working.

## 6 · What was removed before publication, and how you can tell — CONFIRMED

The source database was a live working copy. It held **404 `exec` rows, 395 of them carrying my typed
source code** — some over a thousand characters, including in-progress solutions to the exercises —
plus `cell`, `edit` and `attempt` histories, 8 tasks marked passed, and my own timestamps. All of it
is deleted in the shipped copy; 8 rows of curriculum design decisions are kept because they are
content. `verify.py` re-derives this: it reads the `src` field of every remaining governance row and
fails if any is non-empty. **That is a check, not a promise** — but it only looks at that one field,
so a solution stored anywhere else would not be caught by it.

Nine further lesson atoms were removed entirely: they belonged to a different project
(`persona-audit-verify`), imported a module that does not ship here, and hardcoded a path into my
home directory. No shipped notebook referenced them.

## 7 · The absolute-path defect, measured rather than remembered — CONFIRMED

Before packaging, **111 of the 121 notebooks** opened with
`sys.path.insert(0, '<my home directory>')` on the **first cell**. Every clone died there, on cell
one, before any content. It is fixed by walking up from the notebook's own directory to find
`mlbootcamp.py`, and `verify.py` now searches every shipped file for a home-directory prefix with no
exemptions — including itself, which is why the needle in that check is assembled at runtime instead
of written out.

## 8 · `harness/` is not covered by anything above — UNVERIFIED

`harness/` is a pytest suite of graders for systems-level tasks with its own `run_gates.sh`. It needs
torch and it is not run by `verify.py`, so its state is asserted by nobody here. I fixed a hardcoded
interpreter path in it; I did not otherwise audit it, and I have not run it since packaging.

## 9 · Scale

| | |
|---|---|
| notebooks | 121 |
| machine checks in the database | 2,994 across 99 lessons |
| repository size | ~7 MB, extracted from a 1,022 MB working directory |
| what the working directory held | a 1.2 GB virtualenv, 19 MB of backup notebooks, a build tree, and ~60 loose authoring scripts — none of it here |
