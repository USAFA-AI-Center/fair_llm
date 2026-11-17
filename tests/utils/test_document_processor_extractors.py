# tests/utils/test_document_processor_extractors.py
"""DocumentProcessor drives a TextExtractor and a Chunker of the adopter's, free of models."""

import asyncio
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, List, Sequence

import pytest

import fairlib.utils.document_processor as dp_mod
from fairlib.conformance import TextExtractorCase, check_conformance
from fairlib.core.errors import (
    ConfigurationError,
    DocumentProcessingError,
    FairlibError,
)
from fairlib.core.optional_deps import MissingExtraError
from fairlib.core.types import Document
from fairlib.utils.document_processor import DocumentProcessor


async def _read_pages(path: str) -> Sequence[Document]:
    """A format of the test's own: one Document per form feed, numbered from 1."""
    text = await asyncio.to_thread(Path(path).read_text, encoding="utf-8")
    return [
        Document(page, {"page": number})
        for number, page in enumerate(text.split("\f"), start=1)
    ]


def _processor(tmp_path: Path, **kwargs: Any) -> DocumentProcessor:
    return DocumentProcessor(
        {
            "files_directory": str(tmp_path),
            "supported_extensions": {".txt"},
            "max_chunk_chars": 20,
            "chunking_strategy": "fixed",
        },
        **kwargs,
    )


def _write(tmp_path: Path, name: str, data: str = "alpha") -> str:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    return str(path)


def test_extract_segments_gives_documents(tmp_path):
    processor = _processor(tmp_path)
    path = _write(tmp_path, "notes.txt", "line one\nline two")

    segments = asyncio.run(processor.extract_segments(path))

    assert [type(segment) for segment in segments] == [Document]
    assert segments[0].page_content == "line one\nline two"
    assert segments[0].metadata == {"filename": "notes.txt", "type": ".txt"}


def test_a_custom_format_runs_through_labels_and_chunking(tmp_path):
    processor = _processor(tmp_path, extractors={".pages": _read_pages})
    path = _write(tmp_path, "book.pages", "x" * 30 + "\fsecond page")

    documents = asyncio.run(processor.process_file(path))

    assert [doc.metadata["source"] for doc in documents] == [
        "book.pages - Page 1 (Segment 1) (Chunk 1)",
        "book.pages - Page 1 (Segment 1) (Chunk 2)",
        "book.pages - Page 2 (Segment 2)",
    ]
    assert [doc.page_content for doc in documents] == [
        "x" * 20,
        "x" * 10,
        "second page",
    ]
    assert documents[0].metadata == {
        "filename": "book.pages",
        "page": 1,
        "segment_index": 0,
        "chunk_index": 0,
        "source": "book.pages - Page 1 (Segment 1) (Chunk 1)",
    }


def test_a_metadata_filename_of_the_extractors_own_stands(tmp_path):
    async def named(path: str) -> Sequence[Document]:
        return [Document("text", {"filename": "original.scan"})]

    processor = _processor(tmp_path, extractors={".pages": named})
    documents = asyncio.run(processor.process_file(_write(tmp_path, "a.pages")))

    assert documents[0].metadata["filename"] == "original.scan"
    assert documents[0].metadata["source"] == "original.scan"


def test_a_filename_that_is_a_number_still_makes_a_label(tmp_path):
    async def numbered(path: str) -> Sequence[Document]:
        return [Document("text", {"filename": 7})]

    processor = _processor(tmp_path, extractors={".pages": numbered})
    documents = asyncio.run(processor.process_file(_write(tmp_path, "a.pages")))

    assert documents[0].metadata["source"] == "7"


@pytest.mark.parametrize(
    ("key", "label"),
    [("slide", "Slide"), ("sheet", "Sheet")],
)
def test_the_slide_and_sheet_labels_read_for_a_custom_format(tmp_path, key, label):
    async def one(path: str) -> Sequence[Document]:
        return [Document("text", {key: "7"})]

    processor = _processor(tmp_path, extractors={".deck": one})
    documents = asyncio.run(processor.process_file(_write(tmp_path, "a.deck")))

    assert documents[0].metadata["source"] == f"a.deck - {label} 7"


def test_a_custom_extension_joins_the_folder_walks(tmp_path):
    processor = _processor(tmp_path, extractors={".pages": _read_pages})
    _write(tmp_path, "top.txt", "plain")
    _write(tmp_path, "sub/book.pages", "first\fsecond")
    _write(tmp_path, "skipped.bin", "not a document")

    chunks = asyncio.run(processor.load_documents_from_folder())
    whole = asyncio.run(processor.load_whole_documents())

    assert sorted(doc.metadata["source"] for doc in chunks) == [
        "sub/book.pages - Page 1 (Segment 1)",
        "sub/book.pages - Page 2 (Segment 2)",
        "top.txt",
    ]
    assert {doc.metadata["source"]: doc.page_content for doc in whole} == {
        "sub/book.pages": "first\nsecond",
        "top.txt": "plain",
    }


def test_read_file_text_joins_a_custom_formats_pages(tmp_path):
    processor = _processor(tmp_path, extractors={".pages": _read_pages})
    path = _write(tmp_path, "book.pages", "first\f  \fthird")

    assert asyncio.run(processor.read_file_text(path)) == "first\nthird"


def test_a_key_replaces_a_shipped_extractor(tmp_path):
    async def shouting(path: str) -> Sequence[Document]:
        return [Document(Path(path).read_text(encoding="utf-8").upper())]

    processor = _processor(tmp_path, extractors={".txt": shouting})
    path = _write(tmp_path, "a.txt", "quiet")

    assert asyncio.run(processor.read_file_text(path)) == "QUIET"


def test_a_key_makes_an_image_extension_a_document_with_ocr_off(tmp_path):
    async def describe(path: str) -> Sequence[Document]:
        return [Document("a picture of a river")]

    processor = _processor(tmp_path, extractors={".png": describe})
    path = _write(tmp_path, "river.png")

    assert asyncio.run(processor.read_file_text(path)) == "a picture of a river"


def test_an_extension_with_no_extractor_is_still_refused(tmp_path):
    processor = _processor(tmp_path, extractors={".pages": _read_pages})

    with pytest.raises(DocumentProcessingError, match=r"\.bin"):
        asyncio.run(processor.extract_segments(_write(tmp_path, "a.bin")))


def test_a_missing_file_raises_its_own_error_before_the_extractor(tmp_path):
    called: List[str] = []

    async def noting(path: str) -> Sequence[Document]:
        called.append(path)
        return []

    processor = _processor(tmp_path, extractors={".pages": noting})

    with pytest.raises(FileNotFoundError):
        asyncio.run(processor.extract_segments(str(tmp_path / "gone.pages")))
    assert called == []


@pytest.mark.parametrize(
    "key",
    ["html", ".HTML", ".tar.gz", ".", "", "a.html", 3, None, b".html"],
)
def test_a_bad_key_is_refused_at_construction(tmp_path, key):
    with pytest.raises(ConfigurationError, match="extractors"):
        _processor(tmp_path, extractors={key: _read_pages})


@pytest.mark.parametrize("value", [None, "read_html", 3])
def test_a_value_that_cannot_be_called_is_refused_at_construction(tmp_path, value):
    with pytest.raises(ConfigurationError, match="extractors"):
        _processor(tmp_path, extractors={".html": value})


def test_extractors_that_are_not_a_mapping_are_refused(tmp_path):
    with pytest.raises(ConfigurationError, match="extractors"):
        _processor(tmp_path, extractors=[".html"])


def test_a_raw_failure_is_wrapped_with_its_cause(tmp_path):
    failure = ValueError("the parser gave up")

    async def broken(path: str) -> Sequence[Document]:
        raise failure

    processor = _processor(tmp_path, extractors={".pages": broken})

    with pytest.raises(DocumentProcessingError) as caught:
        asyncio.run(processor.process_file(_write(tmp_path, "a.pages")))

    assert caught.value.__cause__ is failure
    assert "a.pages" in str(caught.value)
    assert "ValueError: the parser gave up" in str(caught.value)


def test_a_hostile_message_stays_typed(tmp_path):
    class _Hostile(Exception):
        def __str__(self) -> str:
            raise RuntimeError("no message for you")

    async def broken(path: str) -> Sequence[Document]:
        raise _Hostile()

    processor = _processor(tmp_path, extractors={".pages": broken})

    with pytest.raises(DocumentProcessingError, match="unrenderable _Hostile"):
        asyncio.run(processor.read_file_text(_write(tmp_path, "a.pages")))


@pytest.mark.parametrize(
    "raised",
    [
        DocumentProcessingError("page 3 of a.pages is torn"),
        MissingExtraError("needs the html extra", extra="html", package="trafilatura"),
    ],
)
def test_the_two_typed_failures_pass_through_as_they_are(tmp_path, raised):
    async def broken(path: str) -> Sequence[Document]:
        raise raised

    processor = _processor(tmp_path, extractors={".pages": broken})

    with pytest.raises(type(raised)) as caught:
        asyncio.run(processor.extract_segments(_write(tmp_path, "a.pages")))
    assert caught.value is raised


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_a_custom_format_that_fails_stops_a_folder_load(tmp_path, reader):
    async def broken(path: str) -> Sequence[Document]:
        raise ValueError("torn")

    processor = _processor(tmp_path, extractors={".pages": broken})
    _write(tmp_path, "good.txt", "alpha")
    _write(tmp_path, "bad.pages")

    with pytest.raises(DocumentProcessingError, match="bad.pages"):
        asyncio.run(getattr(processor, reader)())


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(None, id="none"),
        pytest.param("text", id="a-str"),
        pytest.param("", id="an-empty-str"),
        pytest.param(b"", id="empty-bytes"),
        pytest.param({"text": "x", "metadata": {}}, id="a-mapping"),
        pytest.param([{"text": "x", "metadata": {}}], id="a-list-of-dict"),
        pytest.param(["text"], id="a-list-of-str"),
        pytest.param([Document(b"bytes")], id="bytes-content"),  # pyright: ignore[reportArgumentType]
        pytest.param([Document("x", {"page": [1]})], id="a-list-in-metadata"),
    ],
)
def test_an_answer_that_is_not_documents_names_the_file_and_extension(tmp_path, answer):
    async def wrong(path: str) -> Any:
        return answer

    processor = _processor(tmp_path, extractors={".pages": wrong})

    with pytest.raises(DocumentProcessingError) as caught:
        asyncio.run(processor.extract_segments(_write(tmp_path, "a.pages")))
    assert "a.pages" in str(caught.value)
    assert "'.pages'" in str(caught.value)


def test_a_sync_extractor_is_refused_when_it_answers(tmp_path):
    def sync(path: str) -> Sequence[Document]:
        return [Document("text")]

    processor = _processor(tmp_path, extractors={".pages": sync})

    with pytest.raises(DocumentProcessingError, match="a.pages"):
        asyncio.run(processor.extract_segments(_write(tmp_path, "a.pages")))


def test_a_tuple_of_documents_is_a_sequence(tmp_path):
    async def as_tuple(path: str) -> Sequence[Document]:
        return (Document("one"), Document("two"))

    processor = _processor(tmp_path, extractors={".pages": as_tuple})

    assert asyncio.run(processor.read_file_text(_write(tmp_path, "a.pages"))) == (
        "one\ntwo"
    )


def test_split_text_awaits_a_chunker_with_its_arguments(tmp_path):
    seen: List[Any] = []

    async def by_paragraph(text: str, max_chars: int) -> list[str]:
        seen.append((text, max_chars))
        return text.split("\n\n")

    processor = _processor(tmp_path)

    assert asyncio.run(processor.split_text("a\n\nb", strategy=by_paragraph)) == [
        "a",
        "b",
    ]
    assert seen == [("a\n\nb", 20)]


def test_a_config_chunker_runs_for_every_segment(tmp_path):
    async def whole(text: str, max_chars: int) -> list[str]:
        return [text]

    processor = DocumentProcessor(
        {
            "files_directory": str(tmp_path),
            "supported_extensions": {".txt"},
            "chunking_strategy": whole,
        }
    )
    path = _write(tmp_path, "a.txt", "x" * 5000)

    documents = asyncio.run(processor.process_file(path))

    assert [doc.page_content for doc in documents] == ["x" * 5000]


def test_a_chunkers_raw_failure_is_wrapped_with_its_cause(tmp_path):
    failure = ValueError("the embedder is down")

    async def broken(text: str, max_chars: int) -> list[str]:
        raise failure

    processor = _processor(tmp_path)

    with pytest.raises(DocumentProcessingError) as caught:
        asyncio.run(processor.split_text("text", strategy=broken))
    assert caught.value.__cause__ is failure
    assert "ValueError: the embedder is down" in str(caught.value)


def test_a_chunkers_typed_failure_passes_through(tmp_path):
    raised = ConfigurationError("this chunker needs a model")

    async def broken(text: str, max_chars: int) -> list[str]:
        raise raised

    processor = _processor(tmp_path)

    with pytest.raises(FairlibError) as caught:
        asyncio.run(processor.split_text("text", strategy=broken))
    assert caught.value is raised


@pytest.mark.parametrize(
    "answer", [None, "chunk", ("chunk",), [1], ["chunk", None], [b"chunk"]]
)
def test_a_chunker_answer_that_is_not_a_list_of_str_is_refused(tmp_path, answer):
    async def wrong(text: str, max_chars: int) -> Any:
        return answer

    processor = _processor(tmp_path)

    with pytest.raises(DocumentProcessingError, match="list of str"):
        asyncio.run(processor.split_text("text", strategy=wrong))


def test_a_sync_chunker_is_refused_when_it_answers(tmp_path):
    def sync(text: str, max_chars: int) -> list[str]:
        return [text]

    processor = _processor(tmp_path)

    with pytest.raises(DocumentProcessingError):
        asyncio.run(processor.split_text("text", strategy=sync))  # pyright: ignore[reportArgumentType]


def test_an_object_with_only_split_text_is_refused(tmp_path):
    class _Old:
        def split_text(self, text, *, max_chars):
            return [text]

    processor = _processor(tmp_path)

    with pytest.raises(ConfigurationError, match="chunking strategy"):
        asyncio.run(processor.split_text("text", strategy=_Old()))  # pyright: ignore[reportArgumentType]


def _blocking(seconds: float, then: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        time.sleep(seconds)
        return then(*args, **kwargs)

    return wrapper


async def _largest_gap_while(call: Awaitable[Any]) -> float:
    """The longest the loop went without running a heartbeat while call ran."""
    largest = 0.0
    done = asyncio.Event()

    async def heartbeat() -> None:
        nonlocal largest
        last = time.perf_counter()
        while not done.is_set():
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            largest = max(largest, now - last)
            last = now

    beating = asyncio.create_task(heartbeat())
    await asyncio.sleep(0)
    try:
        await call
    finally:
        done.set()
        await beating
    return largest


def test_a_slow_shipped_format_does_not_hold_the_loop(tmp_path, monkeypatch):
    path = _write(tmp_path, "a.txt")
    original = dp_mod.DocumentProcessor._extract_text
    monkeypatch.setattr(
        dp_mod.DocumentProcessor, "_extract_text", _blocking(0.6, original)
    )
    processor = _processor(tmp_path)

    assert asyncio.run(_largest_gap_while(processor.extract_segments(path))) < 0.3


def test_the_folder_walk_does_not_hold_the_loop(tmp_path, monkeypatch):
    _write(tmp_path, "a.txt")
    processor = _processor(tmp_path)
    monkeypatch.setattr(dp_mod.os, "walk", _blocking(0.6, dp_mod.os.walk))

    assert asyncio.run(_largest_gap_while(processor.load_whole_documents())) < 0.3
    assert asyncio.run(_largest_gap_while(processor.load_documents_from_folder())) < 0.3


def test_a_file_write_does_not_hold_the_loop(tmp_path, monkeypatch):
    processor = _processor(tmp_path)
    monkeypatch.setattr(dp_mod.os, "makedirs", _blocking(0.6, dp_mod.os.makedirs))

    assert (
        asyncio.run(
            _largest_gap_while(
                processor.save_uploaded_file({"name": "a.txt", "content": b"alpha"})
            )
        )
        < 0.3
    )
    assert (tmp_path / "a.txt").read_bytes() == b"alpha"


@pytest.mark.parametrize(
    "member",
    [
        "save_uploaded_file",
        "extract_segments",
        "split_text",
        "load_documents_from_folder",
        "process_file",
        "read_file_text",
        "load_whole_documents",
    ],
)
def test_each_reader_is_a_coroutine_function(member):
    assert asyncio.iscoroutinefunction(getattr(DocumentProcessor, member))


def test_the_adopters_path(tmp_path):
    async def read_html(path: str) -> Sequence[Document]:
        raw = await asyncio.to_thread(Path(path).read_bytes)
        try:
            return [Document(raw.decode("utf-8"))]
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError(f"{path} is not text.") from exc

    async def by_paragraph(text: str, max_chars: int) -> list[str]:
        return text.split("\n\n")

    async def run() -> None:
        report = await check_conformance(
            TextExtractorCase(
                make=lambda: read_html,
                sample=b"<p>hi</p>",
                suffix=".html",
                corrupt=b"\xff\xfe",
            )
        )
        assert report.ok, report.render()
        processor = DocumentProcessor(
            {"files_directory": str(tmp_path)}, extractors={".html": read_html}
        )
        documents = await processor.process_file(
            _write(tmp_path, "page.html", "<p>hi</p>")
        )
        assert documents[0].page_content == "<p>hi</p>"
        assert documents[0].metadata["source"] == "page.html"
        assert await processor.split_text("a\n\nb", strategy=by_paragraph) == [
            "a",
            "b",
        ]

    asyncio.run(run())
