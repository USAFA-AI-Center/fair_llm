# <NOT_REVIEWED>
# fairlib/modules/memory/citation_verifier.py
"""Verify generated citations against a grounded context."""

from __future__ import annotations

import asyncio
from typing import Optional

from fairlib.core.errors import (
    CitationVerificationError,
    EgressPolicyDeniedError,
    FairlibError,
    NetworkEgressDeniedError,
)
from fairlib.core.event_bus import AgentEventBus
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
from fairlib.core.interfaces.grounding import SourceLookup
from fairlib.core.limits import exact_isinstance, exception_text, type_name
from fairlib.core.log import get_logger

logger = get_logger(__name__)


class CitationVerifier:
    """Check extracted citations against injected sources, then optional lookup."""

    def __init__(self, event_bus: Optional[AgentEventBus] = None) -> None:
        self._event_bus = event_bus

    async def verify(
        self,
        text: str,
        context: GroundedContext,
        *,
        lookup: Optional[SourceLookup] = None,
    ) -> CitationReport:
        """Check extracted citations against the injected allowed set.

        The context's markers are read from the text verbatim, and the [S<n>]
        family by its grammar, as extract_citations does. Any citation that
        resolves to an injected source is verified when no lookup is configured
        (marker or locator alike). When a lookup is
        provided, sources with external locators are also checked for
        reachability (found / source_unreachable / could_not_check), one
        after another, each locator once.

        Raises:
            CitationVerificationError: When the lookup raises, other than an
                egress refusal or a timeout (both read as unavailable), or
                answers anything but a SourceLookupResult.
        """
        extracted = extract_citations(
            text, markers=tuple(source.marker for source in context.sources)
        )
        lookup_cache: dict[str, SourceLookupResult] = {}
        checks = [
            await self._check_one(
                item, context, lookup=lookup, lookup_cache=lookup_cache
            )
            for item in extracted
        ]
        report = CitationReport.from_checks(tuple(checks))
        self._emit(report)
        return report

    async def _check_one(
        self,
        item: ExtractedCitation,
        context: GroundedContext,
        *,
        lookup: Optional[SourceLookup],
        lookup_cache: dict[str, SourceLookupResult],
    ) -> CitationCheck:
        if item.kind is CitationKind.MARKER:
            if item.marker is None:
                return CitationCheck(
                    citation=item.text,
                    status=CitationCheckStatus.NOT_FOUND,
                    reason="Marker group could not be read.",
                )
            source = context.source_by_marker(item.marker)
            if source is None:
                return CitationCheck(
                    citation=item.text,
                    status=CitationCheckStatus.NOT_FOUND,
                    reason="Marker is not in the injected source set.",
                )
            return await self._check_grounded_source(
                citation=item.text,
                source=source,
                lookup=lookup,
                lookup_cache=lookup_cache,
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
            if lookup is None:
                return CitationCheck(
                    citation=item.text,
                    status=CitationCheckStatus.VERIFIED,
                    reason="Locator appears in injected source text.",
                    source_marker=source.marker,
                )
            # When a lookup is configured, reachability of the cited
            # content locator must still be checked (do not launder
            # fabrication_rate via attacker-controlled body text).
            return await self._lookup_locator(
                citation=item.text,
                locator=locator,
                source_marker=source.marker,
                lookup=lookup,
                lookup_cache=lookup_cache,
                found_reason="Content locator was found externally.",
                absent_reason="Content locator was not found externally.",
            )
        return await self._check_grounded_source(
            citation=item.text,
            source=source,
            lookup=lookup,
            lookup_cache=lookup_cache,
        )

    async def _check_grounded_source(
        self,
        *,
        citation: str,
        source: GroundedSource,
        lookup: Optional[SourceLookup],
        lookup_cache: dict[str, SourceLookupResult],
    ) -> CitationCheck:
        if not source.locator:
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.VERIFIED,
                reason="Citation maps to an injected source with no external locator.",
                source_marker=source.marker,
            )
        if lookup is None:
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.VERIFIED,
                reason="Citation maps to an injected source.",
                source_marker=source.marker,
            )
        return await self._lookup_locator(
            citation=citation,
            locator=source.locator,
            source_marker=source.marker,
            lookup=lookup,
            lookup_cache=lookup_cache,
            found_reason="Injected source locator was found externally.",
            absent_reason="Injected source locator was not found externally.",
        )

    async def _lookup_locator(
        self,
        *,
        citation: str,
        locator: str,
        source_marker: Optional[str],
        lookup: SourceLookup,
        lookup_cache: dict[str, SourceLookupResult],
        found_reason: str,
        absent_reason: str,
    ) -> CitationCheck:
        if locator in lookup_cache:
            result = lookup_cache[locator]
        else:
            result = await self._run_lookup(lookup, locator)
            lookup_cache[locator] = result
        if result.status is SourceLookupStatus.FOUND:
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.VERIFIED,
                reason=found_reason,
                source_marker=source_marker,
            )
        if result.status is SourceLookupStatus.ABSENT:
            return CitationCheck(
                citation=citation,
                status=CitationCheckStatus.SOURCE_UNREACHABLE,
                reason=absent_reason,
                source_marker=source_marker,
            )
        return CitationCheck(
            citation=citation,
            status=CitationCheckStatus.COULD_NOT_CHECK,
            reason=result.detail or "External lookup could not complete.",
            source_marker=source_marker,
        )

    async def _run_lookup(
        self, lookup: SourceLookup, locator: str
    ) -> SourceLookupResult:
        try:
            result = await lookup(locator)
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
                detail=exception_text(exc) or "Lookup timed out.",
            )
        except FairlibError as exc:
            raise CitationVerificationError(
                "Source lookup failed while verifying a citation."
            ) from exc
        except Exception as exc:
            raise CitationVerificationError(
                "Source lookup failed while verifying a citation."
            ) from exc
        if not exact_isinstance(result, SourceLookupResult):
            raise CitationVerificationError(
                "A source lookup must answer a SourceLookupResult; got "
                f"{type_name(result)}."
            )
        return result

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
