"""conftest.py — path setup + graceful skip for unimplemented stubs.

Run:  cd harness && ./run_gates.sh          (or: python3 -m pytest -q)
Each test SKIPS (not fails) while its src/ stub still raises NotImplementedError,
so the gate goes green atom-by-atom as you implement.
"""
import os, sys, functools, pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)              # ml_bootcamp/
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def run_or_skip(fn, *args, **kwargs):
    """Call learner code; skip the test if the stub isn't implemented yet."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")


def assert_probe(result):
    """A probe returns {'ok': bool, ..., 'msg': str}. Assert ok, echo diagnostics."""
    assert result["ok"], result.get("msg", "") + f"  | {result}"
