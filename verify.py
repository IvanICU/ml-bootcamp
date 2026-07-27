#!/usr/bin/env python3
"""One command. Standard library only, no torch, no network, no install, under a second.

WHAT THIS CAN AND CANNOT TELL YOU. It checks that the course is INTACT and PORTABLE — that the
graders are present and loadable, that they can fail, that no notebook reaches for a path that only
exists on the author's machine, and that the personal learning record was actually removed before
publication. It does NOT check that any lesson teaches well, and it does not run torch. The
notebooks themselves are the product; this is the gate that says they arrived whole.

Every check prints PROPERTY (what I want) / PROXY (what this code measures), because they are never
the same thing and the gap is where a green run lies to you.

    python3 verify.py           # all checks
    python3 verify.py -v        # + the proxy ledger for each
"""
import json, pathlib, re, sqlite3, sys

ROOT = pathlib.Path(__file__).resolve().parent
V = "-v" in sys.argv
FAILS = []
N = 0

G, R, Y, X = "\033[32m", "\033[31m", "\033[33m", "\033[0m"


def check(name, ok, detail="", prop="", proxy=""):
    global N
    N += 1
    print(f"  [{G}PASS{X}]" if ok else f"  [{R}FAIL{X}]", name)
    if detail:
        print(f"         {detail}")
    if V and prop:
        print(f"         {Y}PROPERTY{X} {prop}\n         {Y}PROXY{X}    {proxy}")
    if not ok:
        FAILS.append(name)


TRACKS = {
    "1_fluency": 35,
    "2_foundations_L01-30": 31,
    "3_gpt_from_scratch": 10,
    "4_post_training_L31-75": 45,
}

print("\nml-bootcamp — is the course intact and portable?\n")

# ── 1 · the four tracks are present at the sizes START/README.md advertises ──────────────
for t, want in TRACKS.items():
    got = len(list((ROOT / "START" / t).glob("*.ipynb")))
    check(f"{t}: {want} notebooks", got == want, f"found {got}",
          prop="the reader receives the course START/README.md describes",
          proxy="counts *.ipynb per track against a table hardcoded here — if BOTH this file and "
                "that README were edited together with a wrong number, this passes")

nbs = sorted(ROOT.glob("START/*/*.ipynb"))
check(f"121 notebooks in total", len(nbs) == 121, f"found {len(nbs)}")

# ── 2 · no notebook reaches for the author's machine ─────────────────────────────────────
# This is the defect that made every previous clone die on cell 1: 111 of 121 notebooks opened
# with sys.path.insert(0, '<the author's home directory>'). It is checked by literal byte search,
# NOT by importing — an import test would pass on this machine and only fail on yours.
# The needle is BUILT, never written literally, so this file does not match itself and needs no
# exemption. The first version wrote it out and duly reported verify.py as a leak — and the tempting
# repair was to skip verify.py, which would have carved a hole in the gate exactly where the gate
# lives. An exemption is a place a check does not look; there is one fewer here.
NEEDLES = ("/" + "home" + "/", "/" + "Users" + "/")
leaks = []
for p in ROOT.rglob("*"):
    if not p.is_file() or p.suffix == ".pyc":
        continue
    body = p.read_text(errors="ignore")
    if any(n in body for n in NEEDLES):
        leaks.append(p.relative_to(ROOT))
check("no file contains an absolute path into a home directory", not leaks,
      f"{len(leaks)} file(s)" + (f": {leaks[:3]}" if leaks else "checked every file, no exemptions"),
      prop="a clone runs anywhere",
      proxy="searches every shipped file for a literal home-directory prefix — a path assembled at "
            "runtime from os.environ, or a Windows drive letter, would not match")

# ── 3 · cell one resolves the repository root from where a notebook actually sits ─────────
# ⚠ THE FIRST VERSION OF THIS CHECK COULD NOT FAIL. It looked for the substring
# "import mlbootcamp", and no notebook here contains it — the real line is
# "import importlib, mlbootcamp as ml". So the loop body never ran, `bad` stayed empty, and the
# check reported PASS over a population of zero, next to a detail line saying "49 import it" that
# was counting something else again. A gate whose population is empty is not lenient, it is absent.
importers = []
for p in nbs:
    src = "".join("".join(c["source"]) for c in json.loads(p.read_text())["cells"]
                  if c["cell_type"] == "code")
    if re.search(r"\bimport\b[^\n]*\bmlbootcamp\b", src):
        importers.append((p, src))
bad = [p.name for p, src in importers if "mlbootcamp.py" not in src]
check("every notebook that imports the module first locates it",
      bool(importers) and not bad,
      f"{len(bad)} of {len(importers)} do not" if bad
      else f"{len(importers)} of {len(nbs)} import it, all of them locate the root first",
      prop="cell 1 works from the directory the notebook is opened in",
      proxy="looks for the root-finding sentinel in the same cell, and REFUSES to pass on an empty "
            "population — it does not execute the cell, so a syntactically broken snippet still passes")

# ── 4 · the graders shipped, and they are the thing that makes this a course ──────────────
db = ROOT / "ml_calculus.db"
check("the lesson database is present", db.exists(), f"{db.stat().st_size/1048576:.2f} MB" if db.exists() else "MISSING")
if db.exists():
    c = sqlite3.connect(db)
    lessons = c.execute("select count(*) from atom where lesson is not null").fetchone()[0]
    check("graders are loadable", lessons > 0, f"{lessons} lessons carry checks",
          prop="ml.grade() can grade", proxy="counts non-null lesson JSON; does not parse every one")

    total = 0
    for (blob,) in c.execute("select lesson from atom where lesson is not null"):
        try:
            total += sum(1 for cell in json.loads(blob)
                         if isinstance(cell, dict) and cell.get("check"))
        except Exception:
            pass
    check("machine checks across the course", total > 500, f"{total} checks")

    # POSITIVE CONTROL. A grader that cannot fail is not a grader. Run one against an empty
    # namespace: it must raise. A suite that has never been observed failing is a suite that has
    # never been observed.
    row = c.execute("select lesson from atom where lesson is not null limit 1").fetchone()
    chk = next((x.get("check") for x in json.loads(row[0])
                if isinstance(x, dict) and x.get("check")), None)
    fired = False
    try:
        exec(chk, {})
    except Exception:
        fired = True
    check("a grader fails on an empty namespace (positive control)", fired,
          "it raises rather than passing vacuously",
          prop="a wrong answer is rejected",
          proxy="runs ONE check with nothing defined — proves it can fail, not that it is correct")

    # ── 5 · the author's learning record is gone ──────────────────────────────────────────
    # The source database recorded every cell its author ran: 404 exec rows, 395 of them carrying
    # his typed source, some over a thousand characters. That is both a privacy leak and an
    # answer key, and this is the check that says it was removed rather than promised.
    leak = 0
    for (a,) in c.execute("select attrs from governance"):
        try:
            if (json.loads(a or "{}").get("src") or "").strip():
                leak += 1
        except Exception:
            pass
    check("no captured source code in the shipped database", leak == 0,
          f"{leak} row(s) carry source" if leak else "governance holds design decisions only",
          prop="no reader receives the author's solutions or session history",
          proxy="reads the 'src' field of every governance row — a solution stored in some other "
                "column, or in a lesson body, is outside what this looks at")
    passed = c.execute("select count(*) from atom where passed=1").fetchone()[0]
    check("no task ships pre-marked as passed", passed == 0, f"{passed} marked passed")

# ── 6 · WHICH notebooks are actually machine-graded, counted rather than claimed ──────────
# START/README.md used to say "Every notebook is machine-graded". Three different things are
# happening and only the first is that:
#   ml.grade(slug, n)  the check lives in the database, the learner never sees it, it decides
#   assert             the check is in the notebook — real, but the answer is visible above it
#   ml.check(slug, ok) the LEARNER passes `ok`. It RECORDS a verdict; it does not reach one.
# The third is not grading, and 45 notebooks use it. Counted here so the number cannot drift.
MECH = {"graded (hidden, database)": r"ml\.grade\(",
        "asserted (visible in notebook)": r"(?<!ml\.)\bassert\s",
        "self-reported (learner passes ok)": r"ml\.check\("}
tally = {k: 0 for k in MECH}
for p in nbs:
    src = "".join("".join(c["source"]) for c in json.loads(p.read_text())["cells"]
                  if c["cell_type"] == "code")
    for k, rx in MECH.items():
        if re.search(rx, src):
            tally[k] += 1
            break
check("the three verification mechanisms are counted, not claimed",
      tally["graded (hidden, database)"] > 0 and sum(tally.values()) == len(nbs),
      " · ".join(f"{v} {k}" for k, v in tally.items()),
      prop="a reader knows which notebooks decide correctness for them",
      proxy="classifies each notebook by the FIRST mechanism found, in the order above — a notebook "
            "using two is counted once, under the strongest")

print()
if FAILS:
    print(f"{R}{len(FAILS)} of {N} checks FAILED{X} — {', '.join(FAILS[:3])}\n")
    sys.exit(1)
print(f"{G}{N}/{N} checks passed{X} — the course is intact and carries no path to any machine but yours.\n")
print("Start at START/README.md, then open START/1_fluency/01_py_builtins.ipynb and run the first cell.\n")
