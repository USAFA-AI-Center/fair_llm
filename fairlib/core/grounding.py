"""Value types for two-sided RAG grounding.

Pre-generation grounding numbers retrieved documents as [S1]..[Sn] and
asks the model to cite only those markers. Post-generation verification
checks extracted citations against that allowed set and, when a locator
is present, against an optional external lookup. Fabrication rate
excludes citations that could not be checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional, Sequence
from urllib.parse import urlparse, urlunparse

from fairlib.core.types import Document

# Trailing punctuation commonly glued to a URL in prose.
_URL_TRAIL = ".,;:)]}>'\""

_MARKER_RE = re.compile(r"\[S(\d+)\]")
_URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_DOI_RE = re.compile(r"\b(?:doi:\s*)?(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", re.IGNORECASE)
_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Z0-9]+$", re.IGNORECASE)
_MARKER_IN_CONTENT_RE = re.compile(r"\[S(\d+)\]")

_LOCATOR_KEYS = ("url", "uri", "href", "doi", "locator")
_DOI_URL_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)
# Longer tokens first so END_SOURCE does not split END_GROUNDED_SOURCES.
_DELIMITER_ESCAPES = (
    ("BEGIN_GROUNDED_SOURCES", "BEGIN-GROUNDED-SOURCES"),
    ("END_GROUNDED_SOURCES", "END-GROUNDED-SOURCES"),
    ("END_SOURCE", "END-SOURCE"),
)


class CitationCheckStatus(str, Enum):
    """Outcome of one citation check.

    verified: the citation maps to an injected source, and any external
        lookup that ran succeeded.
    not_found: a check ran and the citation is not in the allowed set, or
        an external locator was looked up and does not exist.
    could_not_check: no check could complete (missing lookup, timeout,
        egress denial, or a locator with no lookup configured).
    """

    VERIFIED = "verified"
    NOT_FOUND = "not_found"
    COULD_NOT_CHECK = "could_not_check"


class SourceLookupStatus(str, Enum):
    """Outcome of an external locator lookup."""

    FOUND = "found"
    ABSENT = "absent"
    UNAVAILABLE = "unavailable"


class CitationKind(str, Enum):
    """How a citation span was recognized in generated text."""

    MARKER = "marker"
    URL = "url"
    DOI = "doi"


@dataclass(frozen=True)
class GroundedSource:
    """One retrieved hit exposed to the model with a stable marker."""

    marker: str
    content: str
    metadata: Mapping[str, object]
    locator: Optional[str] = None
    index: int = 1


@dataclass(frozen=True)
class GroundedContext:
    """Injected sources plus the prompt block the model must honor."""

    sources: tuple[GroundedSource, ...]
    prompt_block: str

    def source_by_index(self, index: int) -> Optional[GroundedSource]:
        """Return the source numbered index (1-based), or None."""
        if index < 1 or index > len(self.sources):
            return None
        return self.sources[index - 1]

    def source_by_locator(self, locator: str) -> Optional[GroundedSource]:
        """Return the first source whose locator equals locator, or None."""
        needle = normalize_locator(locator)
        if not needle:
            return None
        for source in self.sources:
            if source.locator and normalize_locator(source.locator) == needle:
                return source
        return None


@dataclass(frozen=True)
class ExtractedCitation:
    """One citation span pulled from generated text."""

    text: str
    kind: CitationKind
    marker_index: Optional[int] = None
    locator: Optional[str] = None


@dataclass(frozen=True)
class CitationCheck:
    """Verification outcome for one extracted citation."""

    citation: str
    status: CitationCheckStatus
    reason: str = ""
    source_marker: Optional[str] = None


@dataclass(frozen=True)
class CitationReport:
    """Aggregate citation checks plus an honest fabrication rate.

    fabrication_rate is not_found / (verified + not_found). Citations
    with status could_not_check are excluded. None when nothing was
    checkable, rather than 0.0.
    """

    checks: tuple[CitationCheck, ...]
    fabrication_rate: Optional[float]

    @classmethod
    def from_checks(cls, checks: Sequence[CitationCheck]) -> "CitationReport":
        frozen = tuple(checks)
        return cls(checks=frozen, fabrication_rate=compute_fabrication_rate(frozen))

    @property
    def verified_count(self) -> int:
        return sum(1 for item in self.checks if item.status is CitationCheckStatus.VERIFIED)

    @property
    def not_found_count(self) -> int:
        return sum(1 for item in self.checks if item.status is CitationCheckStatus.NOT_FOUND)

    @property
    def could_not_check_count(self) -> int:
        return sum(
            1 for item in self.checks if item.status is CitationCheckStatus.COULD_NOT_CHECK
        )


@dataclass(frozen=True)
class SourceLookupResult:
    """Result of looking up one external locator."""

    status: SourceLookupStatus
    detail: str = ""


def compute_fabrication_rate(checks: Sequence[CitationCheck]) -> Optional[float]:
    """Return not_found / checkable, or None when nothing was checkable."""
    checkable = [
        item for item in checks if item.status is not CitationCheckStatus.COULD_NOT_CHECK
    ]
    if not checkable:
        return None
    not_found = sum(
        1 for item in checkable if item.status is CitationCheckStatus.NOT_FOUND
    )
    return not_found / len(checkable)


def normalize_locator(locator: str) -> str:
    """Canonicalize a URL or DOI for allowed-set comparison.

    Trailing slashes on http(s) locators, hostname case, and doi.org
    wrappers are treated as the same source so equivalent citations are
    not scored as not_found.
    """
    stripped = locator.strip()
    if not stripped:
        return ""
    lower = stripped.lower()
    for prefix in _DOI_URL_PREFIXES:
        if lower.startswith(prefix):
            return stripped[len(prefix):].strip().rstrip("/").lower()
    if _BARE_DOI_RE.match(stripped):
        return stripped.rstrip("/").lower()
    if lower.startswith("http://") or lower.startswith("https://"):
        parsed = urlparse(stripped.rstrip("/"))
        return urlunparse(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                parsed.path,
                parsed.params,
                parsed.query,
                parsed.fragment,
            )
        )
    return stripped


def escape_grounding_delimiters(text: str) -> str:
    """Break delimiter tokens and [S#] markers inside untrusted retrieved text."""
    escaped = text
    for token, replacement in _DELIMITER_ESCAPES:
        escaped = escaped.replace(token, replacement)
    return _MARKER_IN_CONTENT_RE.sub(r"[S-\1]", escaped)


def locator_from_metadata(metadata: Optional[Mapping[str, object]]) -> Optional[str]:
    """Pull a URL or DOI from document metadata when present."""
    if not metadata:
        return None
    for key in _LOCATOR_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    source = metadata.get("source")
    if isinstance(source, str):
        stripped = source.strip()
        lower = stripped.lower()
        if lower.startswith("http://") or lower.startswith("https://"):
            return stripped
        if _BARE_DOI_RE.match(stripped):
            return stripped
    return None


def documents_from_hits(hits: Sequence[object]) -> list[Document]:
    """Normalize retriever hits to Document objects."""
    documents: list[Document] = []
    for item in hits:
        if isinstance(item, Document):
            documents.append(item)
        elif isinstance(item, str):
            documents.append(Document(page_content=item))
        else:
            documents.append(Document(page_content=str(item)))
    return documents


def extract_citations(text: str) -> tuple[ExtractedCitation, ...]:
    """Extract [S#] markers, URLs, and DOIs from generated text.

    Spans are returned in left-to-right order. A URL or DOI that sits
    inside a larger URL match is not emitted twice.
    """
    if not text:
        return ()

    spans: list[tuple[int, int, ExtractedCitation]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        for left, right in occupied:
            if start < right and end > left:
                return True
        return False

    # Occupy URL spans first so a marker token inside a path is not
    # counted as an independent citation.
    for match in _URL_RE.finditer(text):
        raw = match.group(0).rstrip(_URL_TRAIL)
        end = match.start() + len(raw)
        if _overlaps(match.start(), end):
            continue
        citation = ExtractedCitation(
            text=raw,
            kind=CitationKind.URL,
            locator=raw,
        )
        spans.append((match.start(), end, citation))
        occupied.append((match.start(), end))

    for match in _MARKER_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        citation = ExtractedCitation(
            text=match.group(0),
            kind=CitationKind.MARKER,
            marker_index=int(match.group(1)),
        )
        spans.append((match.start(), match.end(), citation))
        occupied.append((match.start(), match.end()))

    for match in _DOI_RE.finditer(text):
        doi = match.group(1).rstrip(".,;:)]}>'\"")
        start = match.start(1)
        end = start + len(doi)
        if not doi or _overlaps(start, end):
            continue
        citation = ExtractedCitation(
            text=doi,
            kind=CitationKind.DOI,
            locator=doi,
        )
        spans.append((start, end, citation))
        occupied.append((start, end))

    spans.sort(key=lambda item: item[0])
    return tuple(item[2] for item in spans)
