"""Generic inline footnote resolution within a single document."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from rag.schemas import Block

FOOTNOTE_LABEL: Final[str] = "Footnote"
_INLINE_MARKER: Final[re.Pattern[str]] = re.compile(r"\s*\[(\d+)\]")


def resolve_inline_footnotes(blocks: Sequence[Block]) -> list[Block]:
    """Inline ``[n]`` markers with their same-document footnote definitions.

    ``"Clause X ... [n]"`` + ``"[n] <text>"`` -> ``"Clause X ... (Footnote n: <text>)"``.
    Markers without a definition are left untouched; definitions referenced at
    least once are removed (their text now lives next to the referencing clause),
    unreferenced definitions are kept as standalone blocks.
    """
    definitions = {block.key: block.text for block in blocks if block.kind == "footnote" and block.key}
    if not definitions:
        return list(blocks)
    referenced: set[str] = set()

    def _inline(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in definitions:
            return match.group(0)
        referenced.add(key)
        return f" ({FOOTNOTE_LABEL} {key}: {definitions[key]})"

    resolved = [
        block if block.kind == "footnote"
        else block.model_copy(update={"text": _INLINE_MARKER.sub(_inline, block.text)})
        for block in blocks
    ]
    return [block for block in resolved if not (block.kind == "footnote" and block.key in referenced)]
