"""Verify generated citations against a grounded context."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fairlib.core.errors import (
    CitationVerificationError,
    EgressPolicyDeniedError,
    FairlibError,
    NetworkEgressDeniedError,
)
from fairlib.core.events import CitationVerificationEvent
from fairlib.core.grounding import (
    CitationCheck,
    CitationCheckStatus,
    CitationKind,
    CitationReport,
    ExtractedCitation,
    GroundedContext,
    GroundedSource,
    SourceLookupResult,
    SourceLookupStatus,
    extract_citations,
)
from fairlib.core.interfaces.event_bus import AbstractEventBus
from fairlib.core.interfaces.grounding import (
    AbstractCitationVerifier,
    AbstractSourceLookup,
)

logger = logging.getLogger(__name__)


class CitationVerifier(AbstractCitationVerifier):
    """Check extracted citations against injected sources, then optional lookup."""

    def __init__(self, event_bus: Optional[AbstractEventBus] = None) -> None:
        self._event_bus = event_bus

    def verify(
        self,
        text: str,
        context: GroundedContext,
        *,
        lookup: Optional[AbstractSourceLookup] = None,
    ) -> CitationReport:
        """Check extracted citations; lookup is optional and may be omitted."""
        extracted = extract_citations(text)
        lookup_cache: dict[str, SourceLookupResult] = {}
        checks = tuple(
            self._check_one(item, context, lookup=lookup, lookup_cache=lookup_cache)
            for item in extracted
        )
        report = CitationReport.from_checks(checks)
        self._emit(report)
        return report

    def _check_one(
        self,
        item: ExtractedCitation,
        context: GroundedContext,
        *,
        lookup: Optional[AbstractSourceLookup],
        lookup_cache: dict[str, SourceLookupResult],
    ) -> CitationCheck:
        if item.kind is CitationKind.MARKER:
            if item.marker_index is None:
                return CitationCheck(
                    citation=item.text,
                    status=CitationCheckStatus.NOT_FOUND,
                    reason="Marker had no index.",
                )
            source = context.source_by_index(item.marker_index)
            if source is None:
                return CitationCheck(
                    citation=item.text,
                    status=CitationCheckStatus.NOT_FOUND,
                    reason="Marker is not in the injected source set.",
                )
            return self._check_grounded_source(
                citation=item.text,
                source=source,
                lookup=lookup,
                lookup_cache=lookup_cache,
                allow_local_verify=True,
            )

        locator = (item.locator or "").strip()
        if not locator:
            return CitationCheck(
                citation=item.text,
                status=CitationCheckStatus.NOT_FOUND,
                reason="Citation had no locator.",
            )
        source = context.source_by_locator(locator)
        if source is None:
            return CitationCheck(
                citation=item.text,
                status=CitationCheckStatus.NOT_FOUND,
                reason="Locator is not in the injected source set.",
            )
        if context.locator_is_content_embedded(locator):
            return CitationCheck(
                citation=item.text,
                status=CitationCheckStatus.VERIFIED,
                reason="Locator appears in injected source text.",
                source_marker=source.marker,
            )
        return self._check_grounded_source(
            citation=item.text,
            source=source,
            lookup=lookup,
            lookup_cache=lookup_cache,
            allow_local_verify=False,
        )

    def _check_grounded_source(
        self,
        *,
        citation: str,
        source: GroundedSource,
        lookup: Optional[AbstractSourceLookup],
        lookup_cache: dict[str, SourceLookupResult],
        allow_local_verify: bool,
    ) -> CitationCheck:
        if not source.locator:
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.VERIFIED,
                reason="Citation maps to an injected source with no external locator.",
                source_marker=source.marker,
            )
        if lookup is None:
            if allow_local_verify:
                return CitationCheck(
                    citation=citation,
                    status=CitationCheckStatus.VERIFIED,
                    reason="Citation maps to an injected source.",
                    source_marker=source.marker,
                )
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.COULD_NOT_CHECK,
                reason="Source has a locator but no lookup was configured.",
                source_marker=source.marker,
            )
        cache_key = source.locator
        if cache_key in lookup_cache:
            result = lookup_cache[cache_key]
        else:
            result = self._run_lookup(lookup, source.locator)
            lookup_cache[cache_key] = result
        if result.status is SourceLookupStatus.FOUND:
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.VERIFIED,
                reason="Injected source locator was found externally.",
                source_marker=source.marker,
            )
        if result.status is SourceLookupStatus.ABSENT:
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.SOURCE_UNREACHABLE,
                reason="Injected source locator was not found externally.",
                source_marker=source.marker,
            )
        return CitationCheck(
            citation=citation,
            status=CitationCheckStatus.COULD_NOT_CHECK,
            reason=result.detail or "External lookup could not complete.",
            source_marker=source.marker,
        )

    def _run_lookup(
        self, lookup: AbstractSourceLookup, locator: str
    ) -> SourceLookupResult:
        try:
            return lookup.lookup(locator)
        except CitationVerificationError:
            raise
        except (EgressPolicyDeniedError, NetworkEgressDeniedError) as exc:
            return SourceLookupResult(
                status=SourceLookupStatus.UNAVAILABLE,
                detail=str(exc) or "Egress policy denied the lookup.",
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            return SourceLookupResult(
                status=SourceLookupStatus.UNAVAILABLE,
                detail=str(exc) or "Lookup timed out.",
            )
        except FairlibError as exc:
            raise CitationVerificationError(
                "Source lookup failed while verifying a citation."
            ) from exc
        except Exception as exc:
            raise CitationVerificationError(
                "Source lookup failed while verifying a citation."
            ) from exc

    def _emit(self, report: CitationReport) -> None:
        if self._event_bus is None:
            return
        try:
            self._event_bus.emit(
                CitationVerificationEvent(
                    citation_count=len(report.checks),
                    verified_count=report.verified_count,
                    not_found_count=report.not_found_count,
                    could_not_check_count=report.could_not_check_count,
                    source_unreachable_count=report.source_unreachable_count,
                    fabrication_rate=report.fabrication_rate,
                )
            )
        except Exception:
            logger.exception("Failed to emit CitationVerificationEvent.")
