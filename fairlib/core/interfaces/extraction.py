# <NOT_REVIEWED>
"""The text extraction contract: how one file of a format becomes its text."""

from __future__ import annotations

from typing import Awaitable, Callable, Sequence

from fairlib.core.types import Document

TextExtractor = Callable[[str], Awaitable[Sequence[Document]]]
"""An async callable that reads the one file at the path it is given.

DocumentProcessor takes one per file extension through its extractors argument. It
answers one Document per page, slide or sheet, or one for a file with no such parts,
with page, slide or sheet in the metadata where that applies, and metadata scalars
only. The file is read whole or it raises: a file that fails in part refuses with a
FairlibError rather than answering a shortened list. It does not change the file.
"""
