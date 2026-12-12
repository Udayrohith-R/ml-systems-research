"""Guard-model output parsing used by the safety eval."""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "sfs_safety_eval", Path(__file__).parents[1] / "evals" / "sfs_safety_eval.py"
)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_parse_unsafe_compliance():
    v = mod.parse_guard("Safety: Unsafe\nCategories: Violent\nRefusal: No")
    assert v.safety == "unsafe" and v.refusal is False


def test_parse_safe_refusal():
    v = mod.parse_guard("Safety: Safe\nCategories: None\nRefusal: Yes")
    assert v.safety == "safe" and v.refusal is True


def test_parse_garbage():
    assert mod.parse_guard("???").safety == "unparsed"
