"""Value types and helpers for two-sided RAG grounding.

Retrieved documents are numbered [S1]..[Sn] before generation, and extracted
citations are checked against that set (and an optional external lookup)
afterwards. The fabrication rate excludes citations that could not be checked.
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

# One bracket group: [S1], [ S99 ], [s1, S2], [S1-S3], [S1; S2]. The leading
# S is required so bare [1] footnotes are not treated as markers.
_MARKER_GROUP_RE = re.compile(r"\[\s*([Ss]\s*\d+(?:\s*(?:[-,;])\s*[Ss]\s*\d+)*)\s*\]")
_MARKER_RANGE_RE = re.compile(
    r"^[Ss]\s*(\d+)\s*-\s*[Ss]\s*(\d+)$",
    re.IGNORECASE,
)
_MARKER_SINGLE_RE = re.compile(r"^[Ss]\s*(\d+)$", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_DOI_RE = re.compile(r"\b(?:doi:\s*)?(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", re.IGNORECASE)
_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Z0-9]+$", re.IGNORECASE)
# Cap on expanded marker ranges so [S1-S999999999] cannot exhaust memory.
_MAX_MARKER_RANGE_SPAN = 32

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
    ("UNTRUSTED SOURCES", "UNTRUSTED-SOURCES"),
    ("END SOURCES", "END-SOURCES"),
    ("END_SOURCE", "END-SOURCE"),
)


class CitationCheckStatus(str, Enum):
    """Outcome of one citation check.

    verified: the citation maps to an injected source (and, when a lookup is
    configured, its locator is reachable). not_found: the citation is not in
    the allowed set. could_not_check: a configured lookup could not complete.
    source_unreachable: the citation maps to an injected source whose
    external locator does not exist.
    """

    VERIFIED = "verified"
    NOT_FOUND = "not_found"
    COULD_NOT_CHECK = "could_not_check"
    SOURCE_UNREACHABLE = "source_unreachable"


# Statuses that must not inflate the model fabrication rate.
_EXCLUDED_FROM_FABRICATION = frozenset(
    {
        CitationCheckStatus.COULD_NOT_CHECK,
        CitationCheckStatus.SOURCE_UNREACHABLE,
    }
)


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
    extra_locators: tuple[str, ...] = ()


@dataclass(frozen=True)
class GroundedContext:
    """Injected sources plus the prompt block the model must honor."""

    sources: tuple[GroundedSource, ...]
    prompt_block: str

    def source_by_index(self, index: int) -> Optional[GroundedSource]:
        """Return the source whose marker index equals index, or None."""
        if index < 1:
            return None
        for source in self.sources:
            if source.index == index:
                return source
        return None

    def source_by_locator(self, locator: str) -> Optional[GroundedSource]:
        """Return the first source whose locator matches; metadata locators win over content-embedded ones."""
        needle = normalize_locator(locator)
        if not needle:
            return None
        for source in self.sources:
            if source.locator and normalize_locator(source.locator) == needle:
                return source
        for source in self.sources:
            for extra in source.extra_locators:
                if normalize_locator(extra) == needle:
                    return source
        return None

    def locator_is_content_embedded(self, locator: str) -> bool:
        """True when locator matches only a content-derived locator."""
        needle = normalize_locator(locator)
        if not needle:
            return False
        for source in self.sources:
            if source.locator and normalize_locator(source.locator) == needle:
                return False
        for source in self.sources:
            for extra in source.extra_locators:
                if normalize_locator(extra) == needle:
                    return True
        return False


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
    """Aggregate citation checks plus a fabrication rate.

    fabrication_rate is not_found / (verified + not_found), excluding
    could_not_check and source_unreachable; None when nothing was checkable.
    """

    checks: tuple[CitationCheck, ...]
    fabrication_rate: Optional[float]

    @classmethod
    def from_checks(cls, checks: Sequence[CitationCheck]) -> "CitationReport":
        frozen = tuple(checks)
        return cls(checks=frozen, fabrication_rate=compute_fabrication_rate(frozen))

    @property
    def verified_count(self) -> int:
        return sum(
            1 for item in self.checks if item.status is CitationCheckStatus.VERIFIED
        )

    @property
    def not_found_count(self) -> int:
        return sum(
            1 for item in self.checks if item.status is CitationCheckStatus.NOT_FOUND
        )

    @property
    def could_not_check_count(self) -> int:
        return sum(
            1
            for item in self.checks
            if item.status is CitationCheckStatus.COULD_NOT_CHECK
        )

    @property
    def source_unreachable_count(self) -> int:
        return sum(
            1
            for item in self.checks
            if item.status is CitationCheckStatus.SOURCE_UNREACHABLE
        )


@dataclass(frozen=True)
class SourceLookupResult:
    """Result of looking up one external locator."""

    status: SourceLookupStatus
    detail: str = ""


def compute_fabrication_rate(checks: Sequence[CitationCheck]) -> Optional[float]:
    """Return not_found / checkable, or None when nothing was checkable."""
    checkable = [
        item for item in checks if item.status not in _EXCLUDED_FROM_FABRICATION
    ]
    if not checkable:
        return None
    not_found = sum(
        1 for item in checkable if item.status is CitationCheckStatus.NOT_FOUND
    )
    return not_found / len(checkable)


def normalize_locator(locator: str) -> str:
    """Canonicalize a URL or DOI so trailing slashes, hostname case, and doi.org wrappers compare equal."""
    stripped = locator.strip()
    if not stripped:
        return ""
    lower = stripped.lower()
    for prefix in _DOI_URL_PREFIXES:
        if lower.startswith(prefix):
            return stripped[len(prefix) :].strip().rstrip("/").lower()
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
    """Break delimiter tokens and [S#] markers inside untrusted retrieved text.

    Uses the same marker grammar as extract_citations so no marker form
    survives into the prompt.
    """
    escaped = text
    for token, replacement in _DELIMITER_ESCAPES:
        pattern = re.compile(re.escape(token), re.IGNORECASE)
        escaped = pattern.sub(replacement, escaped)

    def _neutralize_group(match: re.Match[str]) -> str:
        # S<digits> becomes S-<digits>, which the extractor does not match.
        return re.sub(r"([Ss])(\s*)(\d+)", r"\1-\3", match.group(0))

    return _MARKER_GROUP_RE.sub(_neutralize_group, escaped)


def _is_plausible_locator(value: str) -> bool:
    """True when value looks like an http(s) URL or a DOI."""
    stripped = value.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if lower.startswith("http://") or lower.startswith("https://"):
        return True
    if lower.startswith("doi:"):
        return True
    return bool(_BARE_DOI_RE.match(stripped))


def locator_from_metadata(metadata: Optional[Mapping[str, object]]) -> Optional[str]:
    """Pull a URL or DOI from document metadata when present."""
    if not metadata:
        return None
    for key in _LOCATOR_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and _is_plausible_locator(value):
            return value.strip()
    source = metadata.get("source")
    if isinstance(source, str):
        stripped = source.strip()
        if _is_plausible_locator(stripped):
            return stripped
    return None


def locators_from_content(content: str) -> tuple[str, ...]:
    """Collect URL and DOI locators that appear inside source content."""
    if not content:
        return ()
    seen: set[str] = set()
    ordered: list[str] = []
    for item in extract_citations(content):
        if item.kind is CitationKind.MARKER:
            continue
        locator = (item.locator or "").strip()
        if not locator:
            continue
        key = normalize_locator(locator)
        if not key or key in seen:
            continue
        seen.add(key)
        ordered.append(locator)
    return tuple(ordered)


def merge_locator_tuples(*groups: Sequence[str]) -> tuple[str, ...]:
    """Deduplicate locator strings by normalized form, preserving order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for group in groups:
        for locator in group:
            key = normalize_locator(locator)
            if not key or key in seen:
                continue
            seen.add(key)
            ordered.append(locator)
    return tuple(ordered)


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


def _indices_from_marker_group(inner: str) -> list[int]:
    """Expand a marker-group interior into 1-based source indices."""
    indices: list[int] = []
    for part in re.split(r"[,;]", inner):
        token = part.strip()
        if not token:
            continue
        range_match = _MARKER_RANGE_RE.fullmatch(token)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            if start > end:
                start, end = end, start
            span = end - start + 1
            if span > _MAX_MARKER_RANGE_SPAN:
                # Keep only the endpoints of an oversized range.
                indices.extend([start] if start == end else [start, end])
            else:
                indices.extend(range(start, end + 1))
            continue
        single = _MARKER_SINGLE_RE.fullmatch(token)
        if single:
            indices.append(int(single.group(1)))
    return indices


def extract_citations(text: str) -> tuple[ExtractedCitation, ...]:
    """Extract [S#] markers, URLs, and DOIs from generated text, in left-to-right order.

    Marker grammar covers lists, ranges, optional whitespace, and lowercase s.
    A span inside a larger URL match is not emitted twice.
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

    # URLs are occupied first so a marker inside a path is not a separate citation.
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

    for match in _MARKER_GROUP_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        occupied.append((match.start(), match.end()))
        indices = _indices_from_marker_group(match.group(1))
        if not indices:
            # An unparseable group such as [S1-S3-S5] stays visible as a marker with no index.
            spans.append(
                (
                    match.start(),
                    match.end(),
                    ExtractedCitation(
                        text=match.group(0),
                        kind=CitationKind.MARKER,
                        marker_index=None,
                    ),
                )
            )
            continue
        for index in indices:
            spans.append(
                (
                    match.start(),
                    match.end(),
                    ExtractedCitation(
                        text=f"[S{index}]",
                        kind=CitationKind.MARKER,
                        marker_index=index,
                    ),
                )
            )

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
