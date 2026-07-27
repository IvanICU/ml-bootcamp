# What in here is not mine

Short answer: no code. The relationship worth stating is a teaching lineage, not a licence
obligation — and stating it is the point, because a reader who recognises the shape of
`3_gpt_from_scratch` deserves to be told where the shape comes from rather than left to wonder.

## The build arc — Andrej Karpathy, `micrograd` and `nanoGPT` (both MIT)

`START/3_gpt_from_scratch/` walks: a scalar autograd engine by hand → backprop in numpy → data →
bigram → attention → block → GPT → pretraining → sampling. **That sequence is his.** It is the arc of
`micrograd` and the *Zero to Hero* series, and it became the standard way this material is taught
because it works. Several lessons elsewhere in the course also name `nanoGPT` as the thing to compare
against — *"this is nanoGPT's `c_attn`"*, *"add a KV-cache to your nanoGPT and time it against
naive"* — using it the way one names a reference implementation.

**What is NOT taken:** any source file, any function, any block of code, any prose. The notebooks are
written from scratch, in Chinese, in my own voice, with my own exercises and my own graders. If you
diff them against either repository you will find no shared lines, and that is the intended result
rather than a lucky one.

**Why this matters even with no obligation.** Both repositories are MIT, so copying with attribution
would have been permitted. I did not copy, so no notice is legally required. It is here anyway
because "I learned the shape of this from him" is true, useful to a reader deciding what is novel
here, and invisible from the files themselves.

## Everything else

| | |
|---|---|
| `mlbootcamp.py`, `verify.py` | mine |
| the 121 notebooks | mine |
| `ml_calculus.db` — 99 lessons, 2,994 checks, the curriculum graph | mine |
| `harness/` | mine |
| `curriculum/` | mine |

No dataset, no model weights and no third-party corpus is bundled in this repository — `verify.py`
asserts the file inventory, and the only non-code files are the theory atlas and this documentation.
Standard library and PyPI packages (`numpy`, `torch`, Jupyter) are dependencies you install yourself
and are not redistributed here.
