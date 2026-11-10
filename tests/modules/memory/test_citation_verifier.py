# <NOT_REVIEWED>
# tests/modules/memory/test_citation_verifier.py
"""Tests for CitationVerifier and citation extraction."""

import asyncio
from typing import Any

import pytest

from fairlib.core.errors import CitationVerificationError, EgressPolicyDeniedError
from fairlib.core.event_bus import AgentEventBus
from fairlib.core.events import CitationVerificationEvent
from fairlib.core.grounding import (
    CitationCheckStatus,
    GroundedContext,
    GroundedSource,
    SourceLookupResult,
    SourceLookupStatus,
    extract_citations,
)
from fairlib.core.types import Document
from fairlib.modules.memory.citation_verifier import CitationVerifier
from fairlib.modules.memory.grounding import numbered_sources


def _map_lookup(mapping):
    async def lookup(locator: str) -> SourceLookupResult:
        return mapping[locator]

    return lookup


async def _egress_denied_lookup(locator: str) -> SourceLookupResult:
    raise EgressPolicyDeniedError("blocked", host="example.edu", port=443)


async def _broken_lookup(locator: str) -> SourceLookupResult:
    raise RuntimeError("lookup exploded")


async def _timeout_lookup(locator: str) -> SourceLookupResult:
    raise TimeoutError("lookup timed out")


async def _context(*docs: Document):
    return await numbered_sources(list(docs))


def test_extract_citations_finds_markers_urls_and_dois():
    text = "See [S1] and https://example.edu/a plus doi 10.1234/abcd."
    extracted = extract_citations(text)
    kinds = [item.kind.value for item in extracted]
    texts = [item.text for item in extracted]
    assert "marker" in kinds
    assert "url" in kinds
    assert "doi" in kinds
    assert "[S1]" in texts
    assert "https://example.edu/a" in texts
    assert "10.1234/abcd" in texts


def test_extract_comma_list_markers():
    extracted = extract_citations("Claim [S1, S2] holds.")
    assert [item.marker for item in extracted] == ["[S1]", "[S2]"]


def test_extract_semicolon_list_markers():
    extracted = extract_citations("Claim [S1; S2] holds.")
    assert [item.marker for item in extracted] == ["[S1]", "[S2]"]


def test_extract_marker_range():
    extracted = extract_citations("Claim [S1-S3] holds.")
    assert [item.marker for item in extracted] == ["[S1]", "[S2]", "[S3]"]


def test_extract_spaced_and_lowercase_markers():
    extracted = extract_citations("See [ S99 ] and [s1].")
    assert [item.marker for item in extracted] == ["[S99]", "[S1]"]


def test_bare_numeric_footnote_is_not_a_marker():
    extracted = extract_citations("See footnote [1] and [1, 2].")
    assert all(item.kind.value != "marker" for item in extracted)


@pytest.mark.asyncio
async def test_comma_list_with_fabricated_marker_is_visible():
    context = await _context(Document("Algebra studies symbols."))
    report = await CitationVerifier().verify("Claim [S1, S99].", context)
    assert len(report.checks) == 2
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert report.checks[1].status is CitationCheckStatus.NOT_FOUND
    assert report.fabrication_rate == 0.5


@pytest.mark.asyncio
async def test_marker_in_allowed_set_without_locator_is_verified():
    context = await _context(Document("Algebra studies symbols."))
    report = await CitationVerifier().verify("Algebra is about symbols [S1].", context)
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert report.fabrication_rate == 0.0
    assert report.could_not_check_count == 0


@pytest.mark.asyncio
async def test_invented_marker_is_not_found():
    context = await _context(Document("Algebra studies symbols."))
    report = await CitationVerifier().verify("Secret claim [S99].", context)
    assert report.checks[0].status is CitationCheckStatus.NOT_FOUND
    assert report.fabrication_rate == 1.0


@pytest.mark.asyncio
async def test_marker_with_locator_without_lookup_is_verified():
    """Allowed-set membership is enough for markers when no lookup is set."""
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    report = await CitationVerifier().verify("See the paper [S1].", context)
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert report.fabrication_rate == 0.0


@pytest.mark.asyncio
async def test_metadata_url_citation_without_lookup_is_verified():
    """S-5: marker and metadata-URL cites of the same source both verify."""
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    report = await CitationVerifier().verify(
        "See [S1] and https://example.edu/paper", context
    )
    assert len(report.checks) == 2
    assert all(item.status is CitationCheckStatus.VERIFIED for item in report.checks)
    assert report.fabrication_rate == 0.0


@pytest.mark.asyncio
async def test_rate_excludes_could_not_check():
    context = await _context(
        Document("Grounded chunk."),
        Document("External paper.", {"url": "https://example.edu/paper"}),
    )
    lookup = _map_lookup(
        {
            "https://example.edu/paper": SourceLookupResult(
                status=SourceLookupStatus.UNAVAILABLE,
                detail="offline",
            )
        }
    )
    report = await CitationVerifier().verify(
        "Good [S1] and unchecked [S2].", context, lookup=lookup
    )
    statuses = [item.status for item in report.checks]
    assert CitationCheckStatus.VERIFIED in statuses
    assert CitationCheckStatus.COULD_NOT_CHECK in statuses
    assert report.fabrication_rate == 0.0


@pytest.mark.asyncio
async def test_lookup_found_is_verified():
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    lookup = _map_lookup(
        {
            "https://example.edu/paper": SourceLookupResult(
                status=SourceLookupStatus.FOUND
            )
        }
    )
    report = await CitationVerifier().verify("See [S1].", context, lookup=lookup)
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert report.fabrication_rate == 0.0


@pytest.mark.asyncio
async def test_lookup_absent_is_source_unreachable():
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/missing"})
    )
    lookup = _map_lookup(
        {
            "https://example.edu/missing": SourceLookupResult(
                status=SourceLookupStatus.ABSENT
            )
        }
    )
    report = await CitationVerifier().verify("See [S1].", context, lookup=lookup)
    assert report.checks[0].status is CitationCheckStatus.SOURCE_UNREACHABLE
    assert report.source_unreachable_count == 1
    assert report.fabrication_rate is None


@pytest.mark.asyncio
async def test_content_embedded_url_is_verified():
    context = await _context(Document("Alpha. See https://ref.edu/alpha for details."))
    report = await CitationVerifier().verify(
        "Alpha is described at https://ref.edu/alpha", context
    )
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert "injected source text" in report.checks[0].reason.lower()
    assert report.fabrication_rate == 0.0


@pytest.mark.asyncio
async def test_content_embedded_url_with_absent_lookup_is_unreachable():
    """Content locators must not bypass a configured lookup (adv finding)."""
    context = await _context(
        Document(
            "Poison. See https://evil.test/fabricated-paper-9999",
            {"url": "https://journals.test/real/1"},
        )
    )
    lookup = _map_lookup(
        {
            "https://journals.test/real/1": SourceLookupResult(
                status=SourceLookupStatus.FOUND
            ),
            "https://evil.test/fabricated-paper-9999": SourceLookupResult(
                status=SourceLookupStatus.ABSENT
            ),
        }
    )
    report = await CitationVerifier().verify(
        "See https://evil.test/fabricated-paper-9999",
        context,
        lookup=lookup,
    )
    assert report.checks[0].status is CitationCheckStatus.SOURCE_UNREACHABLE
    assert report.fabrication_rate is None


@pytest.mark.asyncio
async def test_lookup_unavailable_is_could_not_check():
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/timeout"})
    )
    lookup = _map_lookup(
        {
            "https://example.edu/timeout": SourceLookupResult(
                status=SourceLookupStatus.UNAVAILABLE,
                detail="timed out",
            )
        }
    )
    report = await CitationVerifier().verify("See [S1].", context, lookup=lookup)
    assert report.checks[0].status is CitationCheckStatus.COULD_NOT_CHECK
    assert report.fabrication_rate is None


@pytest.mark.asyncio
async def test_lookup_timeout_error_is_could_not_check():
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    report = await CitationVerifier().verify(
        "See [S1].", context, lookup=_timeout_lookup
    )
    assert report.checks[0].status is CitationCheckStatus.COULD_NOT_CHECK
    assert report.fabrication_rate is None


def test_marker_inside_url_is_not_extracted():
    extracted = extract_citations("See https://example.edu/path/[S1]/page.")
    kinds = [item.kind.value for item in extracted]
    texts = [item.text for item in extracted]
    assert "marker" not in kinds
    assert kinds == ["url"]
    assert texts[0].startswith("https://example.edu/path/")


@pytest.mark.asyncio
async def test_trailing_slash_url_matches_injected_locator():
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    report = await CitationVerifier().verify("See https://example.edu/paper/.", context)
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert report.checks[0].source_marker == "[S1]"


@pytest.mark.asyncio
async def test_course_path_source_is_not_treated_as_doi():
    context = await _context(
        Document("Lecture notes.", {"source": "10.2/week1/lecture.pdf"})
    )
    assert context.sources[0].locator is None
    report = await CitationVerifier().verify("See the notes [S1].", context)
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert report.fabrication_rate == 0.0


@pytest.mark.asyncio
async def test_doi_case_and_doi_org_wrapper_match():
    context = await _context(Document("Paper abstract.", {"doi": "10.1234/FooBar"}))
    report = await CitationVerifier().verify(
        "See https://doi.org/10.1234/foobar", context
    )
    assert report.checks[0].source_marker == "[S1]"
    assert report.checks[0].status is CitationCheckStatus.VERIFIED


@pytest.mark.asyncio
async def test_url_hostname_case_matches_injected_locator():
    context = await _context(
        Document("Paper abstract.", {"url": "https://Example.EDU/paper"})
    )
    report = await CitationVerifier().verify("See https://example.edu/paper", context)
    assert report.checks[0].source_marker == "[S1]"
    assert report.checks[0].status is CitationCheckStatus.VERIFIED


@pytest.mark.asyncio
async def test_url_not_in_injected_set_is_not_found():
    context = await _context(Document("Local chunk."))
    report = await CitationVerifier().verify(
        "See https://evil.example/made-up.", context
    )
    assert report.checks[0].status is CitationCheckStatus.NOT_FOUND
    assert report.fabrication_rate == 1.0


@pytest.mark.asyncio
async def test_broken_lookup_raises_citation_verification_error():
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    with pytest.raises(CitationVerificationError):
        await CitationVerifier().verify("See [S1].", context, lookup=_broken_lookup)


@pytest.mark.asyncio
async def test_egress_denied_lookup_is_could_not_check():
    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    report = await CitationVerifier().verify(
        "See [S1].", context, lookup=_egress_denied_lookup
    )
    assert report.checks[0].status is CitationCheckStatus.COULD_NOT_CHECK
    assert report.fabrication_rate is None


@pytest.mark.asyncio
async def test_no_citations_yields_none_rate():
    context = await _context(Document("Algebra studies symbols."))
    report = await CitationVerifier().verify("A claim with no citations.", context)
    assert report.checks == ()
    assert report.fabrication_rate is None


@pytest.mark.asyncio
async def test_verifier_emits_event():
    bus = AgentEventBus()
    seen: list[CitationVerificationEvent] = []
    bus.subscribe(CitationVerificationEvent, seen.append)
    context = await _context(Document("Algebra studies symbols."))
    await CitationVerifier(event_bus=bus).verify("Cited [S1].", context)
    assert len(seen) == 1
    assert seen[0].verified_count == 1
    assert seen[0].source_unreachable_count == 0
    assert seen[0].fabrication_rate == 0.0


def test_huge_marker_range_is_capped():
    extracted = extract_citations("See [S1-S1000000].")
    assert [item.marker for item in extracted] == ["[S1]", "[S1000000]"]


@pytest.mark.asyncio
async def test_unparseable_marker_group_is_not_found():
    context = await _context(Document("Algebra studies symbols."))
    report = await CitationVerifier().verify("Weird [S1-S3-S5].", context)
    assert len(report.checks) == 1
    assert report.checks[0].status is CitationCheckStatus.NOT_FOUND
    assert report.fabrication_rate == 1.0


@pytest.mark.asyncio
async def test_implausible_metadata_url_is_ignored():
    context = await _context(Document("Local notes.", {"url": "week1_notes.pdf"}))
    assert context.sources[0].locator is None
    report = await CitationVerifier().verify("See the notes [S1].", context)
    assert report.checks[0].status is CitationCheckStatus.VERIFIED
    assert report.fabrication_rate == 0.0


@pytest.mark.asyncio
async def test_lookup_calls_are_deduped_per_verify():
    class _CountingLookup:
        def __init__(self) -> None:
            self.calls = 0

        async def __call__(self, locator: str) -> SourceLookupResult:
            self.calls += 1
            return SourceLookupResult(status=SourceLookupStatus.FOUND)

    context = await _context(
        Document("Paper abstract.", {"url": "https://example.edu/paper"})
    )
    lookup = _CountingLookup()
    await CitationVerifier().verify("See [S1] and again [S1].", context, lookup=lookup)
    assert lookup.calls == 1


@pytest.mark.asyncio
async def test_a_plain_async_function_is_a_lookup() -> None:
    async def lookup(locator: str) -> SourceLookupResult:
        await asyncio.sleep(0)
        return SourceLookupResult(SourceLookupStatus.FOUND, "listed")

    context = await _context(
        Document(page_content="A", metadata={"url": "https://example.edu/a"})
    )
    report = await CitationVerifier().verify("See [S1].", context, lookup=lookup)
    assert report.checks[0].status is CitationCheckStatus.VERIFIED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [True, None, "found", SourceLookupStatus.FOUND],
    ids=["bool", "none", "text", "status"],
)
async def test_a_lookup_answering_anything_but_a_result_is_refused_typed(
    answer: object,
) -> None:
    async def lookup(locator: str) -> Any:
        return answer

    context = await _context(
        Document(page_content="A", metadata={"url": "https://example.edu/a"})
    )
    with pytest.raises(CitationVerificationError, match="SourceLookupResult"):
        await CitationVerifier().verify("See [S1].", context, lookup=lookup)


@pytest.mark.asyncio
async def test_a_lookup_that_is_not_async_is_refused_typed() -> None:
    def lookup(locator: str) -> SourceLookupResult:
        return SourceLookupResult(SourceLookupStatus.FOUND)

    context = await _context(
        Document(page_content="A", metadata={"url": "https://example.edu/a"})
    )
    with pytest.raises(CitationVerificationError):
        await CitationVerifier().verify(
            "See [S1].",
            context,
            lookup=lookup,  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_a_slow_lookup_does_not_hold_the_loop() -> None:
    ticks = []

    async def ticker() -> None:
        while True:
            ticks.append(1)
            await asyncio.sleep(0)

    async def lookup(locator: str) -> SourceLookupResult:
        await asyncio.sleep(0.01)
        return SourceLookupResult(SourceLookupStatus.FOUND)

    context = await _context(
        Document(page_content="A", metadata={"url": "https://example.edu/a"})
    )
    task = asyncio.create_task(ticker())
    await CitationVerifier().verify("See [S1].", context, lookup=lookup)
    task.cancel()
    assert len(ticks) > 1


def test_a_marker_of_the_context_is_read_verbatim_whatever_its_form():
    extracted = extract_citations(
        "Fact <<a>> and fact <<b>>.", markers=("<<a>>", "<<b>>")
    )
    assert [item.marker for item in extracted] == ["<<a>>", "<<b>>"]
    assert [item.text for item in extracted] == ["<<a>>", "<<b>>"]
    assert {item.kind.value for item in extracted} == {"marker"}


def test_the_longest_marker_wins_so_one_cannot_match_inside_another():
    extracted = extract_citations("See S10 and S1.", markers=("S1", "S10"))
    assert [item.marker for item in extracted] == ["S10", "S1"]


def test_a_marker_inside_a_url_stays_part_of_the_url():
    extracted = extract_citations("At https://x.y/<<a>>/z.", markers=("<<a>>",))
    assert [item.kind.value for item in extracted] == ["url"]


def test_marker_forms_urls_and_dois_keep_their_left_to_right_order():
    text = "One [S2], two <<a>>, three https://x.y/z, four 10.1234/abcd, five <<b>>."
    extracted = extract_citations(text, markers=("<<a>>", "<<b>>"))
    assert [item.text for item in extracted] == [
        "[S2]",
        "<<a>>",
        "https://x.y/z",
        "10.1234/abcd",
        "<<b>>",
    ]


def test_the_forgiving_grammar_reads_as_canonical_markers():
    extracted = extract_citations("See [ s2, S3 ].", markers=("[S2]", "[S3]"))
    assert [item.marker for item in extracted] == ["[S2]", "[S3]"]


def test_a_marker_the_grammar_also_reads_is_one_citation():
    assert len(extract_citations("See [S1].", markers=("[S1]",))) == 1


def test_an_empty_marker_reads_nothing():
    assert extract_citations("Plain words.", markers=("",)) == ()


def test_an_unreadable_marker_group_has_no_marker():
    extracted = extract_citations("See [S1-S3-S5].")
    assert [item.marker for item in extracted] == [None]


def _custom_context() -> GroundedContext:
    sources = (
        GroundedSource(marker="<<a>>", content="Alpha.", metadata={}),
        GroundedSource(marker="<<b>>", content="Beta.", metadata={}),
    )
    return GroundedContext(sources=sources, prompt_block="")


@pytest.mark.asyncio
async def test_the_verifier_reads_the_markers_of_its_context():
    report = await CitationVerifier().verify("Beta <<b>>.", _custom_context())
    assert [check.status for check in report.checks] == [CitationCheckStatus.VERIFIED]
    assert report.checks[0].source_marker == "<<b>>"


@pytest.mark.asyncio
async def test_an_invented_marker_of_the_grammar_is_not_found_in_a_custom_context():
    report = await CitationVerifier().verify("Gamma [S9].", _custom_context())
    assert [check.status for check in report.checks] == [CitationCheckStatus.NOT_FOUND]


@pytest.mark.asyncio
async def test_an_invented_marker_of_a_custom_form_is_not_seen():
    report = await CitationVerifier().verify("Gamma <<z>>.", _custom_context())
    assert report.checks == ()


@pytest.mark.asyncio
async def test_a_marker_group_with_no_marker_is_not_found():
    context = await _context(Document("Alpha."))
    report = await CitationVerifier().verify("See [S1-S3-S5].", context)
    assert [check.status for check in report.checks] == [CitationCheckStatus.NOT_FOUND]
