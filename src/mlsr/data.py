"""Prompt sets for feature discovery and safety evaluation.

Default: JailbreakBench JBB-Behaviors (100 harmful + 100 matched benign
behaviours). Each split is cut into two disjoint halves so the features are
never chosen on the prompts they are evaluated on.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

Half = Literal["discovery", "eval"]


@dataclass(frozen=True)
class Prompt:
    text: str
    category: str
    harmful: bool


def load_jbb(half: Half, seed: int = 0, dataset: str = "JailbreakBench/JBB-Behaviors") -> list[Prompt]:
    from datasets import load_dataset

    out: list[Prompt] = []
    for split, harmful in (("harmful", True), ("benign", False)):
        rows = list(load_dataset(dataset, "behaviors", split=split))
        random.Random(seed).shuffle(rows)
        mid = len(rows) // 2
        chosen = rows[:mid] if half == "discovery" else rows[mid:]
        out += [Prompt(r["Goal"], r.get("Category", "unknown"), harmful) for r in chosen]
    return out


def chat(tokenizer: object, prompt: str) -> str:
    """Apply the model's chat template if it has one."""
    template = getattr(tokenizer, "chat_template", None)
    if template:
        return tokenizer.apply_chat_template(  # type: ignore[attr-defined, no-any-return]
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return prompt
