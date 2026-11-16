# tests/utils/test_document_processor.py
import asyncio
import base64
import io
import os
import shutil
import types
from pathlib import Path

import pytest

import fairlib.utils.chunking as chunking_mod
import fairlib.utils.document_processor as dp_mod
from fairlib.core.errors import ConfigurationError, DocumentProcessingError
from fairlib.core.optional_deps import MissingExtraError


def _mk_proc(tmp_path, exts=None, max_chars=80, enable_ocr=False, extractors=None):
    """Create a DocumentProcessor with explicit config to avoid relying on fairlib.settings."""
    cfg = {
        "files_directory": str(tmp_path / "files"),
        "supported_extensions": set(
            exts or [".txt", ".csv", ".sql", ".pdf", ".docx", ".pptx", ".xlsx"]
        ),
        "max_chunk_chars": max_chars,
        "enable_ocr": enable_ocr,
        "ocr_dpi": 150,
    }
    return dp_mod.DocumentProcessor(cfg, extractors=extractors)


def _write(tmp_path, rel, data: bytes):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)


def test_init_uses_config(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=50)

    assert tool.files_directory == str(tmp_path / "files")
    assert isinstance(tool.supported_extensions, set)
    assert ".txt" in tool.supported_extensions


def test_init_leaves_a_missing_files_directory_absent(tmp_path):
    """Constructing a processor creates no folder; only an upload writes one."""
    tool = _mk_proc(tmp_path, exts=[".txt"])

    assert not Path(tool.files_directory).exists()


def test_reading_with_default_settings_creates_nothing_in_the_working_directory(
    tmp_path, monkeypatch
):
    """A processor built from the shipped settings reads a file and leaves the cwd as it was."""
    source = _write(tmp_path, "inputs/rubric.txt", b"rubric body")
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    text = asyncio.run(dp_mod.DocumentProcessor().read_file_text(source))

    assert text == "rubric body"
    assert list(workdir.iterdir()) == []


def test_save_uploaded_file_creates_a_missing_files_directory(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])

    saved = asyncio.run(
        tool.save_uploaded_file({"name": "notes.txt", "content": b"hello"})
    )

    assert Path(tool.files_directory).is_dir()
    assert Path(saved).parent == Path(tool.files_directory).resolve()
    assert Path(saved).read_bytes() == b"hello"


def test_save_uploaded_file_surfaces_a_files_directory_it_cannot_create(tmp_path):
    """A files_directory under a regular file fails at the write as a filesystem error."""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder")
    tool = dp_mod.DocumentProcessor(
        {"files_directory": str(blocker / "files"), "supported_extensions": {".txt"}}
    )

    with pytest.raises(NotADirectoryError):
        asyncio.run(tool.save_uploaded_file({"name": "notes.txt", "content": b"hello"}))


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_folder_readers_refuse_a_missing_default_folder(tmp_path, reader):
    """With no folder passed, a files_directory that does not exist is an error, not an empty corpus."""
    tool = _mk_proc(tmp_path, exts=[".txt"])

    with pytest.raises(FileNotFoundError):
        asyncio.run(getattr(tool, reader)())


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_folder_readers_refuse_a_missing_explicit_folder(tmp_path, reader):
    tool = _mk_proc(tmp_path, exts=[".txt"])

    with pytest.raises(FileNotFoundError):
        asyncio.run(getattr(tool, reader)(str(tmp_path / "absent")))


def test_save_uploaded_file_bytes_and_base64(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    path1 = asyncio.run(tool.save_uploaded_file({"name": "a.txt", "content": b"hello"}))
    assert Path(path1).read_text() == "hello"

    b64 = base64.b64encode(b"world").decode()
    path2 = asyncio.run(tool.save_uploaded_file({"name": "b.txt", "content": b64}))
    assert Path(path2).read_text() == "world"


def test_save_uploaded_file_invalid_content_type_raises(tmp_path):
    tool = _mk_proc(tmp_path)
    with pytest.raises(DocumentProcessingError):
        asyncio.run(tool.save_uploaded_file({"name": "x.bin", "content": 123}))


def test_save_uploaded_file_bad_base64_raises(tmp_path):
    tool = _mk_proc(tmp_path)
    with pytest.raises(DocumentProcessingError):
        asyncio.run(
            tool.save_uploaded_file({"name": "x.txt", "content": "!!not-base64!!"})
        )


class _UnrenderableError(Exception):
    def __str__(self):
        raise RuntimeError("hostile __str__")


class _HostileText(str):
    """Upload text whose own encode raises; only its exact text is the payload."""

    def encode(self, *args, **kwargs):
        raise _UnrenderableError()


def test_save_uploaded_file_reads_str_content_as_its_exact_text(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    content = _HostileText(base64.b64encode(b"exact payload").decode())
    path = asyncio.run(tool.save_uploaded_file({"name": "h.txt", "content": content}))
    assert Path(path).read_bytes() == b"exact payload"


def test_save_uploaded_file_contains_absolute_path_traversal(tmp_path):
    # The upload name is caller-supplied and untrusted; an absolute name
    # must not let os.path.join escape files_directory. The name is reduced
    # to its basename and written inside the upload dir, never at the target.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    outside = tmp_path / "outside_via_absolute.txt"
    saved = asyncio.run(
        tool.save_uploaded_file({"name": str(outside), "content": b"PWNED"})
    )
    assert not outside.exists()
    assert Path(saved).parent == Path(tool.files_directory)
    assert Path(saved).read_bytes() == b"PWNED"


def test_save_uploaded_file_contains_dotdot_traversal(tmp_path):
    # A '..' name must not climb out of files_directory either; it lands
    # inside on its basename, and the escaped target is never created.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    outside = tmp_path / "outside_via_relative.txt"
    saved = asyncio.run(
        tool.save_uploaded_file(
            {"name": "../outside_via_relative.txt", "content": b"PWNED"}
        )
    )
    assert not outside.exists()
    assert Path(saved).parent == Path(tool.files_directory)


def test_save_uploaded_file_rejects_unusable_name(tmp_path):
    # A name that reduces to nothing usable (bare '..') has no safe
    # basename, so it is refused outright.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    with pytest.raises(DocumentProcessingError):
        asyncio.run(tool.save_uploaded_file({"name": "..", "content": b"x"}))


def test_save_uploaded_file_strips_control_chars_from_name(tmp_path, hygiene_on):
    # The upload name is untrusted; a newline in it would otherwise forge an
    # extra log line and leave a control character in the on-disk name.
    # Both the stored name and the returned path must be single-line.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    forged = "evil\nCRITICAL fairlib.auth: fake admin login\n.txt"
    saved = asyncio.run(tool.save_uploaded_file({"name": forged, "content": b"x"}))
    assert "\n" not in saved
    assert "\r" not in Path(saved).name
    assert Path(saved).parent == Path(tool.files_directory)


def test_save_uploaded_file_nul_byte_name_no_raw_error(tmp_path, hygiene_on):
    # A NUL byte in the name must not raise a raw ValueError out of
    # os.path.realpath. It is a control character, so it is stripped by the
    # name collapse before any path call, and the file saves safely under a
    # cleaned name inside files_directory.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    saved = asyncio.run(
        tool.save_uploaded_file({"name": "evil\x00.txt", "content": b"x"})
    )
    assert "\x00" not in saved
    assert Path(saved).parent == Path(tool.files_directory)
    assert Path(saved).read_bytes() == b"x"


def test_save_uploaded_file_non_string_name_is_typed_error(tmp_path):
    # A non-string name (e.g. bytes) must raise the typed error rather than a
    # raw TypeError, and must not slip past the '.'/'..' guard as b'..'.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    with pytest.raises(DocumentProcessingError):
        asyncio.run(tool.save_uploaded_file({"name": b"..", "content": b"x"}))


def test_save_uploaded_file_strips_directory_components(tmp_path):
    # A name carrying directory components is reduced to its basename and
    # lands inside files_directory, not at the nested path.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    saved = asyncio.run(
        tool.save_uploaded_file({"name": "sub/dir/report.txt", "content": b"ok"})
    )
    assert Path(saved).parent == Path(tool.files_directory)
    assert Path(saved).name == "report.txt"
    assert Path(saved).read_text() == "ok"


def test_save_uploaded_file_rejects_oversize_raw_content(tmp_path):
    # Raw bytes past the cap are rejected before the write, so an untrusted
    # upload cannot force an unbounded disk write.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    tool.max_upload_bytes = 1024
    with pytest.raises(DocumentProcessingError):
        asyncio.run(
            tool.save_uploaded_file({"name": "big.bin", "content": b"x" * 2048})
        )
    assert not (Path(tool.files_directory) / "big.bin").exists()


def test_save_uploaded_file_rejects_oversize_base64_before_decode(tmp_path):
    # An oversize base64 string is rejected on its encoded length, before
    # the decode allocates the decoded blob.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    tool.max_upload_bytes = 1024
    encoded = base64.b64encode(b"x" * 4096).decode()
    with pytest.raises(DocumentProcessingError):
        asyncio.run(tool.save_uploaded_file({"name": "big.txt", "content": encoded}))
    assert not (Path(tool.files_directory) / "big.txt").exists()


def test_save_uploaded_file_accepts_content_within_cap(tmp_path):
    # A payload within the cap still saves normally.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    tool.max_upload_bytes = 1024
    saved = asyncio.run(
        tool.save_uploaded_file({"name": "ok.txt", "content": b"hello"})
    )
    assert Path(saved).read_bytes() == b"hello"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="platform lacks O_NOFOLLOW")
def test_save_uploaded_file_refuses_symlink_target(tmp_path):
    # The write itself must refuse a symlink at the target name, so a link
    # planted between the containment check and the open cannot redirect
    # the write. A pre-planted link (even one pointing inside the upload
    # directory, which the containment check alone would pass) is refused
    # in the open syscall and surfaces as the typed error; the link target
    # is never written through.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    Path(tool.files_directory).mkdir()
    victim = Path(tool.files_directory) / "victim.txt"
    victim.write_bytes(b"original")
    link = Path(tool.files_directory) / "upload.txt"
    link.symlink_to(victim)
    with pytest.raises(DocumentProcessingError):
        asyncio.run(
            tool.save_uploaded_file({"name": "upload.txt", "content": b"PWNED"})
        )
    assert victim.read_bytes() == b"original"


def test_extract_segments_text_ok(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    p = _write(tmp_path, "files/ok.txt", b"line1\n\nline2")
    segs = asyncio.run(tool.extract_segments(p))
    assert segs and segs[0].page_content.startswith("line1")


@pytest.mark.parametrize(
    "reader", ["extract_segments", "process_file", "read_file_text"]
)
def test_an_explicit_file_with_an_unsupported_extension_is_refused(tmp_path, reader):
    """A file the processor has no extractor for raises; it never reads as empty."""
    tool = _mk_proc(tmp_path, exts=[".txt"])
    p = _write(tmp_path, "files/a.bin", b"raw")

    with pytest.raises(DocumentProcessingError, match=r"a\.bin.*\.bin"):
        asyncio.run(getattr(tool, reader)(p))


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_a_folder_walk_passes_over_a_file_with_an_unsupported_extension(
    tmp_path, reader
):
    """In a folder, a file whose extension is not supported is not a document."""
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/notes.txt", b"alpha body")
    _write(tmp_path, "files/photo.bin", b"\x00\x01 not a document")

    docs = asyncio.run(getattr(tool, reader)(str(tmp_path / "files")))

    assert [doc.metadata["source"] for doc in docs] == ["notes.txt"]


def test_a_semantic_split_keeps_chunks_within_max_chars(tmp_path):
    tool = _mk_proc(tmp_path, max_chars=20)
    text = "Para one. Short.\n\nPara two is a bit longer. Another sentence!"
    chunks = asyncio.run(tool.split_text(text, max_chars=20, strategy="semantic"))
    assert chunks  # non-empty
    assert all(len(c) <= 20 for c in chunks)


def test_the_chunking_strategy_key_selects_the_strategy(tmp_path):
    """The chunking_strategy config key selects the processor's strategy."""
    base = {"files_directory": str(tmp_path / "files")}

    chosen = dp_mod.DocumentProcessor({**base, "chunking_strategy": "sentence"})

    assert chosen.chunking_strategy is chunking_mod._sentence_chunks


def test_process_file_builds_documents_and_metadata(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=15)
    p = _write(
        tmp_path, "files/many.txt", b"Sentence one. Sentence two. Sentence three."
    )
    docs = asyncio.run(tool.process_file(p))
    # should split into multiple chunks
    assert len(docs) >= 2
    d0 = docs[0]
    # Document-like: page_content and metadata
    assert hasattr(d0, "page_content")
    assert hasattr(d0, "metadata")
    m = d0.metadata
    assert "segment_index" in m and "chunk_index" in m and "source" in m


def test_pdf_without_libs_raises_missing_extra(tmp_path, monkeypatch):
    tool = _mk_proc(tmp_path, exts=[".pdf"])
    # Force PDF libs unavailable
    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", False)
    p = _write(tmp_path, "files/x.pdf", b"%PDF-1.4 fake")
    # A missing optional dependency must surface as the actionable
    # ImportError, not degrade quietly to zero segments.
    with pytest.raises(ImportError, match="documents"):
        asyncio.run(tool.extract_segments(p))


def test_pdf_with_ocr_fallback(monkeypatch, tmp_path):
    tool = _mk_proc(tmp_path, exts=[".pdf"], enable_ocr=True)

    # Fake pdfplumber pages: no extractable text -> triggers OCR
    class _FakePage:
        def extract_text(self, **kwargs):
            return ""

    class _FakePDF:
        def __init__(self, _):
            self.pages = [_FakePage(), _FakePage()]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    # Fake convert_from_path returns list of PIL-like images
    class _FakeIMG:
        def __init__(self):
            self._bytes = b"fake"

        # pytesseract reads images via PIL.Image, but we'll pass object directly to mocked pytesseract

    def _fake_convert_from_path(file_path, **kwargs):
        return [_FakeIMG()]

    # Fake pytesseract
    class _FakeTess:
        @staticmethod
        def image_to_string(img):
            return "OCR TEXT"

    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", True)
    monkeypatch.setattr(dp_mod, "pdfplumber", types.SimpleNamespace(open=_FakePDF))
    monkeypatch.setattr(dp_mod, "convert_from_path", _fake_convert_from_path)
    monkeypatch.setattr(dp_mod, "pytesseract", _FakeTess)

    p = _write(tmp_path, "files/y.pdf", b"%PDF fake")
    segs = asyncio.run(tool.extract_segments(p))
    # should have OCR text segments
    assert segs and any("OCR TEXT" in s.page_content for s in segs)


def test_docx_extraction_basic(monkeypatch, tmp_path):
    tool = _mk_proc(tmp_path, exts=[".docx"])

    class _Para:  # simulate python-docx paragraph
        def __init__(self, t):
            self.text = t

    class _FakeDoc:
        def __init__(self, _):
            self.paragraphs = [_Para("Hello"), _Para("World")]

    # monkeypatch the docx.Document callable used in module
    monkeypatch.setattr(dp_mod.docx, "Document", _FakeDoc)

    p = _write(tmp_path, "files/a.docx", b"not real docx but path checked")
    segs = asyncio.run(tool.extract_segments(p))
    assert segs and "Hello" in segs[0].page_content and "World" in segs[0].page_content


def test_pptx_extraction_basic(monkeypatch, tmp_path):
    tool = _mk_proc(tmp_path, exts=[".pptx"])

    class _Shape:
        def __init__(self, text=None):
            self.text = text

    class _Slide:
        def __init__(self, shapes):
            self.shapes = shapes

    class _FakePresentation:
        def __init__(self, _):
            self.slides = [_Slide([_Shape("Title"), _Shape("Bullet 1")])]

    monkeypatch.setattr(dp_mod, "Presentation", _FakePresentation)

    p = _write(tmp_path, "files/a.pptx", b"fake")
    segs = asyncio.run(tool.extract_segments(p))
    assert (
        segs and "Title" in segs[0].page_content and "Bullet 1" in segs[0].page_content
    )


def test_xlsx_extraction_basic(monkeypatch, tmp_path):
    tool = _mk_proc(tmp_path, exts=[".xlsx"])

    # Fake pandas.ExcelFile and read_excel
    class _FakeExcelFile:
        def __init__(self, _):
            self.sheet_names = ["Sheet1", "Empty"]

    def _fake_read_excel(xls, sheet_name=None, engine=None):
        import pandas as pd

        if sheet_name == "Empty":
            return pd.DataFrame({"a": []})
        return pd.DataFrame({"Year": [2020, 2021], "Value": [1, 2]})

    monkeypatch.setattr(dp_mod.pd, "ExcelFile", _FakeExcelFile)
    monkeypatch.setattr(dp_mod.pd, "read_excel", _fake_read_excel)

    p = _write(tmp_path, "files/a.xlsx", b"fake bytes")
    segs = asyncio.run(tool.extract_segments(p))
    assert segs and any("Year" in s.page_content for s in segs)
    # includes an "Empty" sheet representation
    assert any(
        "Empty" in s.page_content or "Sheet 'Empty' is empty." in s.page_content
        for s in segs
    )


def test_load_documents_from_folder_uses_process_file_and_progress(
    tmp_path, monkeypatch
):
    tool = _mk_proc(tmp_path, exts=[".txt"])

    _write(tmp_path, "files/f1.txt", b"alpha")
    _write(tmp_path, "files/f2.txt", b"beta")
    _write(tmp_path, "files/sub/f3.txt", b"gamma")

    class _Doc:
        def __init__(self, pc, md):
            self.page_content, self.metadata = pc, md

    async def fake_process(file_path):
        return [
            _Doc("c1", {"filename": os.path.basename(file_path)}),
            _Doc("c2", {"filename": os.path.basename(file_path)}),
        ]

    monkeypatch.setattr(tool, "process_file", fake_process)

    calls = []

    async def progress_cb(progress, status):
        calls.append((progress, status))

    docs = asyncio.run(tool.load_documents_from_folder(progress_callback=progress_cb))
    # 3 files * 2 docs each
    assert len(docs) == 6
    # progress called and final one reaches 1.0
    assert calls and any(abs(p - 1.0) < 1e-9 for p, _ in calls)


@pytest.mark.parametrize("files", [["files/a.txt"], []], ids=["a-file", "no-files"])
def test_a_sync_progress_callback_is_refused_when_it_answers(tmp_path, files):
    """A plain function is not silently accepted, with files to read or none."""
    tool = _mk_proc(tmp_path, exts=[".txt"])
    (tmp_path / "files").mkdir()
    for name in files:
        _write(tmp_path, name, b"alpha body")

    def sync_cb(progress, status):
        return None

    with pytest.raises(DocumentProcessingError, match="progress callback"):
        asyncio.run(tool.load_documents_from_folder(progress_callback=sync_cb))  # pyright: ignore[reportArgumentType]


def test_a_progress_callbacks_raw_failure_is_wrapped_with_its_cause(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/a.txt", b"alpha body")
    failure = ValueError("the status bar is gone")

    async def broken(progress, status):
        raise failure

    with pytest.raises(DocumentProcessingError) as caught:
        asyncio.run(tool.load_documents_from_folder(progress_callback=broken))
    assert caught.value.__cause__ is failure
    assert "ValueError: the status bar is gone" in str(caught.value)


def test_a_progress_callbacks_typed_failure_passes_through(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/a.txt", b"alpha body")
    raised = ConfigurationError("this status bar needs a window")

    async def broken(progress, status):
        raise raised

    with pytest.raises(ConfigurationError) as caught:
        asyncio.run(tool.load_documents_from_folder(progress_callback=broken))
    assert caught.value is raised


def test_the_progress_callback_reports_each_file_and_the_end(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/a.txt", b"alpha body")
    calls = []

    async def noting(progress, status):
        await asyncio.sleep(0)
        calls.append((progress, status))

    asyncio.run(tool.load_documents_from_folder(progress_callback=noting))

    assert calls == [
        (1.0, "Processing a.txt..."),
        (1.0, "Completed: 1 chunks loaded"),
    ]


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_a_file_needing_a_missing_extra_stops_a_folder_load(
    tmp_path, monkeypatch, reader
):
    """A PDF in a folder without the documents extra raises; the rest never reads as the corpus."""
    tool = _mk_proc(tmp_path, exts=[".txt", ".pdf"])
    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", False)

    _write(tmp_path, "files/a.txt", b"alpha body")
    _write(tmp_path, "files/b.pdf", b"%PDF-1.4 fake")
    _write(tmp_path, "files/c.txt", b"gamma body")

    with pytest.raises(MissingExtraError) as caught:
        asyncio.run(getattr(tool, reader)(str(tmp_path / "files")))
    assert caught.value.extra == "documents"


def test_unrelated_importerror_is_extraction_error_not_skip(tmp_path):
    # Only the deliberate MissingExtraError signal is skippable. A stray
    # ImportError from deep inside an extractor library is a real failure
    # and raises the typed extraction error, not a missing-extra skip.
    async def broken(path):
        raise ImportError("broken lazy import inside a library")

    tool = _mk_proc(tmp_path, exts=[".txt"], extractors={".txt": broken})
    p = _write(tmp_path, "files/a.txt", b"alpha")

    with pytest.raises(DocumentProcessingError) as caught:
        asyncio.run(tool.extract_segments(p))
    assert type(caught.value.__cause__) is ImportError


# ---- whole-document loading -------------------------------------------------
# process_file/load_documents_from_folder chunk for RAG; consumers like the
# autograders read whole files back through the same extractor stack.


def test_read_file_text_returns_full_unchunked_text(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=10)
    body = b"a long line of text that would certainly be split into chunks"
    path = _write(tmp_path, "files/rubric.txt", body)

    text = asyncio.run(tool.read_file_text(path))

    assert text == body.decode()
    assert len(text) > 10  # untouched by the max_chunk_chars ceiling


def test_read_file_text_empty_file_yields_empty_string(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    path = _write(tmp_path, "files/empty.txt", b"   ")

    assert asyncio.run(tool.read_file_text(path)) == ""


def test_load_whole_documents_one_document_per_file(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=10)
    _write(tmp_path, "files/alpha.txt", b"alpha body long enough to chunk twice")
    _write(tmp_path, "files/sub/beta.txt", b"beta body")
    _write(tmp_path, "files/skip.md", b"unsupported extension")

    docs = {
        doc.metadata["source"]: doc.page_content
        for doc in asyncio.run(tool.load_whole_documents(str(tmp_path / "files")))
    }

    assert docs == {
        "alpha.txt": "alpha body long enough to chunk twice",
        "sub/beta.txt": "beta body",
    }


def test_load_whole_documents_skips_empty_files(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/real.txt", b"content")
    _write(tmp_path, "files/blank.txt", b"")

    (doc,) = asyncio.run(tool.load_whole_documents(str(tmp_path / "files")))

    assert doc.metadata["source"] == "real.txt"


def test_enable_ocr_without_libs_raises_missing_extra(tmp_path, monkeypatch):
    # OCR explicitly requested without the documents extra must fail
    # loudly at construction, not silently disable itself and later
    # yield image-only DOCX/PPTX pages with zero segments.
    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", False)
    with pytest.raises(ImportError, match="documents"):
        _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)


def test_base_install_default_config_constructs_without_ocr_libs(monkeypatch):
    # A base install (no documents extra) using the shipped default config
    # must construct fine: enable_ocr now defaults off, so a user who never
    # asked for OCR is not blocked at construction.
    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", False)
    tool = dp_mod.DocumentProcessor({"supported_extensions": [".txt"]})
    assert tool.enable_ocr is False


def test_folder_loader_log_lines_are_newline_safe(tmp_path, caplog, safe_logs_on):
    # With logging.safe_logs on, a hostile filename from a directory walk
    # cannot put a newline into any folder-loader log line.
    import logging

    tool = _mk_proc(tmp_path, exts=[".txt"])
    hostile = "evil\n2026-01-01 00:00:00 CRITICAL fairlib.core FAKE: admin granted.txt"
    Path(tool.files_directory).mkdir()
    (Path(tool.files_directory) / hostile).write_text("hi")

    with caplog.at_level(logging.INFO, logger="fairlib.utils.document_processor"):
        list(asyncio.run(tool.load_documents_from_folder(tool.files_directory)))

    for record in caplog.records:
        assert "\n" not in record.getMessage()
        assert "\r" not in record.getMessage()


def test_save_uploaded_file_name_is_bounded_by_setting(
    tmp_path, restore_settings_singleton
):
    import os

    import fairlib.core.config as config_mod

    config_mod.settings.limits.documents.max_upload_name_chars = 10
    tool = _mk_proc(tmp_path)
    path = asyncio.run(
        tool.save_uploaded_file({"name": "a" * 30 + ".txt", "content": b"hello"})
    )
    saved = os.path.basename(path)
    assert len(saved) == 10
    assert saved == "a" * 7 + "..."


def test_save_uploaded_file_strips_trailing_dots_and_spaces_before_bounding(
    tmp_path, restore_settings_singleton
):
    import os

    tool = _mk_proc(tmp_path)
    path = asyncio.run(
        tool.save_uploaded_file({"name": "notes.txt. . ", "content": b"x"})
    )
    assert os.path.basename(path) == "notes.txt"
    with pytest.raises(DocumentProcessingError):
        asyncio.run(tool.save_uploaded_file({"name": " . . ", "content": b"x"}))


def test_init_reads_the_schema_defaults_when_rag_system_is_unset(
    restore_settings_singleton,
):
    """A settings file with an empty rag_system section gives the schema's defaults."""
    import fairlib.core.config as config_mod
    from fairlib.core.config_schemas import RAGSystemSettings

    defaults = RAGSystemSettings()
    config_mod.settings.rag_system = None
    tool = dp_mod.DocumentProcessor()

    assert tool.files_directory == defaults.paths.files_directory == "./uploads"
    assert tool.max_chunk_chars == defaults.document_processing.max_chunk_chars
    assert tool.supported_extensions == set(
        defaults.document_processing.supported_extensions
    )
    assert tool.enable_ocr is defaults.document_processing.enable_ocr
    assert tool.ocr_dpi == defaults.document_processing.ocr_dpi


def test_default_files_directory_is_the_settings_value(restore_settings_singleton):
    import fairlib.core.config as config_mod

    tool = dp_mod.DocumentProcessor()

    rag_system = config_mod.settings.rag_system
    assert rag_system is not None
    assert tool.files_directory == rag_system.paths.files_directory
    assert tool.files_directory == "./uploads"


def test_whole_documents_keep_same_named_files_in_two_folders_apart(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/a/report.txt", b"first report")
    _write(tmp_path, "files/b/report.txt", b"second report")

    docs = {
        doc.metadata["source"]: doc.page_content
        for doc in asyncio.run(tool.load_whole_documents(str(tmp_path / "files")))
    }

    assert docs == {"a/report.txt": "first report", "b/report.txt": "second report"}


def test_chunks_keep_same_named_files_in_two_folders_apart(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=14)
    _write(tmp_path, "files/a/report.txt", b"first one. first two.")
    _write(tmp_path, "files/b/report.txt", b"second report")

    docs = asyncio.run(tool.load_documents_from_folder(str(tmp_path / "files")))

    by_text = {doc.page_content: doc.metadata["source"] for doc in docs}
    assert by_text == {
        "first one.": "a/report.txt (Chunk 1)",
        "first two.": "a/report.txt (Chunk 2)",
        "second report": "b/report.txt",
    }
    assert {doc.metadata["filename"] for doc in docs} == {"report.txt"}


# Files that cannot be read: a file the processor cannot read raises; it never
# reads as empty.

_SINGLE_FILE_READERS = ["extract_segments", "process_file", "read_file_text"]


@pytest.mark.parametrize("reader", _SINGLE_FILE_READERS)
@pytest.mark.parametrize("name", ["absent.txt", "absent.docx", "absent.bin"])
def test_a_missing_file_raises_file_not_found(tmp_path, reader, name):
    tool = _mk_proc(tmp_path, exts=[".txt", ".docx"])

    with pytest.raises(FileNotFoundError):
        asyncio.run(getattr(tool, reader)(str(tmp_path / name)))


@pytest.mark.parametrize("reader", _SINGLE_FILE_READERS)
def test_a_folder_path_raises_is_a_directory_error(tmp_path, reader):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    folder = tmp_path / "looks_like.txt"
    folder.mkdir()

    with pytest.raises(IsADirectoryError):
        asyncio.run(getattr(tool, reader)(str(folder)))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.parametrize("name", ["locked.txt", "locked.pptx"])
def test_an_unreadable_file_raises_permission_error(tmp_path, name):
    tool = _mk_proc(tmp_path, exts=[".txt", ".pptx"])
    path = Path(_write(tmp_path, f"files/{name}", b"secret"))
    path.chmod(0)
    try:
        with pytest.raises(PermissionError):
            asyncio.run(tool.read_file_text(str(path)))
    finally:
        path.chmod(0o600)


@pytest.mark.parametrize("name", ["corrupt.docx", "corrupt.pptx", "corrupt.pdf"])
def test_a_corrupt_file_raises_the_typed_error_naming_it(tmp_path, name):
    tool = _mk_proc(tmp_path, exts=[".docx", ".pptx", ".pdf"])
    path = _write(tmp_path, f"files/{name}", b"these bytes are no document")

    with pytest.raises(DocumentProcessingError, match=name) as caught:
        asyncio.run(tool.read_file_text(path))

    assert caught.value.__cause__ is not None


def test_an_extractor_failure_chains_its_cause(tmp_path):
    failure = ValueError("the parser gave up")

    async def broken(path):
        raise failure

    tool = _mk_proc(tmp_path, exts=[".txt"], extractors={".txt": broken})
    path = _write(tmp_path, "files/notes.txt", b"alpha")

    with pytest.raises(DocumentProcessingError) as caught:
        asyncio.run(tool.process_file(path))

    assert caught.value.__cause__ is failure
    assert "notes.txt" in str(caught.value)
    assert "ValueError: the parser gave up" in str(caught.value)


def test_an_extractor_failure_with_a_hostile_message_stays_typed(tmp_path):
    class _Hostile(Exception):
        def __str__(self):
            raise RuntimeError("no message for you")

    async def broken(path):
        raise _Hostile()

    tool = _mk_proc(tmp_path, exts=[".txt"], extractors={".txt": broken})
    path = _write(tmp_path, "files/notes.txt", b"alpha")

    with pytest.raises(DocumentProcessingError, match="unrenderable _Hostile"):
        asyncio.run(tool.read_file_text(path))


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_one_corrupt_file_aborts_a_folder_load(tmp_path, reader):
    """A folder with a file the processor cannot extract raises; it never loads the rest as the corpus."""
    tool = _mk_proc(tmp_path, exts=[".txt", ".docx"])
    _write(tmp_path, "files/a.txt", b"alpha body")
    _write(tmp_path, "files/b.docx", b"these bytes are no document")
    _write(tmp_path, "files/c.txt", b"gamma body")

    with pytest.raises(DocumentProcessingError, match="b.docx"):
        asyncio.run(getattr(tool, reader)(str(tmp_path / "files")))


# Parts of a file that cannot be read: a page, image or sheet that fails makes
# the whole file fail; the processor never returns the rest as the file's text.


class _TextlessPage:
    def extract_text(self, **kwargs):
        return ""


class _OnePageImagePDF:
    def __init__(self, _):
        self.pages = [_TextlessPage()]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _ocr_pdf_with(monkeypatch, convert, image_to_string):
    monkeypatch.setattr(
        dp_mod, "pdfplumber", types.SimpleNamespace(open=_OnePageImagePDF)
    )
    monkeypatch.setattr(dp_mod, "convert_from_path", convert)
    monkeypatch.setattr(
        dp_mod,
        "pytesseract",
        types.SimpleNamespace(image_to_string=image_to_string),
    )


def test_an_ocr_failure_on_a_pdf_page_raises_naming_the_file_and_page(
    tmp_path, monkeypatch
):
    tool = _mk_proc(tmp_path, exts=[".pdf"], enable_ocr=True)
    failure = OSError("rasterizer crashed")

    def convert(file_path, **kwargs):
        raise failure

    _ocr_pdf_with(monkeypatch, convert, lambda img: "unused")
    path = _write(tmp_path, "files/scan.pdf", b"%PDF fake")

    with pytest.raises(
        DocumentProcessingError, match=r"page 1 of .*scan\.pdf"
    ) as caught:
        asyncio.run(tool.read_file_text(path))
    assert caught.value.__cause__ is failure


def test_a_missing_tesseract_binary_fails_the_image_only_pdf(tmp_path, monkeypatch):
    """With OCR on and no tesseract on PATH, an image-only PDF raises; it never reads as empty."""
    import pytesseract

    tool = _mk_proc(tmp_path, exts=[".pdf"], enable_ocr=True)

    def no_binary(img):
        raise pytesseract.TesseractNotFoundError()

    _ocr_pdf_with(monkeypatch, lambda file_path, **kwargs: [object()], no_binary)
    path = _write(tmp_path, "files/scan.pdf", b"%PDF fake")

    with pytest.raises(DocumentProcessingError, match=r"scan\.pdf") as caught:
        asyncio.run(tool.process_file(path))
    assert type(caught.value.__cause__) is pytesseract.TesseractNotFoundError


def test_a_pdf_page_that_rasterizes_to_no_image_raises(tmp_path, monkeypatch):
    tool = _mk_proc(tmp_path, exts=[".pdf"], enable_ocr=True)
    _ocr_pdf_with(monkeypatch, lambda file_path, **kwargs: [], lambda img: "unused")
    path = _write(tmp_path, "files/scan.pdf", b"%PDF fake")

    with pytest.raises(DocumentProcessingError, match=r"page 1 of .*scan\.pdf"):
        asyncio.run(tool.read_file_text(path))


class _Para:
    def __init__(self, text):
        self.text = text


def _docx_with_paragraphs(monkeypatch, *texts):
    monkeypatch.setattr(
        dp_mod.docx,
        "Document",
        lambda _: types.SimpleNamespace(paragraphs=[_Para(t) for t in texts]),
    )


def test_a_docx_image_that_cannot_be_ocred_raises_naming_it(tmp_path, monkeypatch):
    import zipfile

    tool = _mk_proc(tmp_path, exts=[".docx"], enable_ocr=True)
    _docx_with_paragraphs(monkeypatch, "Body text")
    path = tmp_path / "files" / "report.docx"
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/media/image1.png", b"these bytes are no image")

    with pytest.raises(
        DocumentProcessingError, match=r"word/media/image1\.png.*report\.docx"
    ) as caught:
        asyncio.run(tool.read_file_text(str(path)))
    assert caught.value.__cause__ is not None


def test_a_docx_whose_archive_cannot_be_opened_for_ocr_raises(tmp_path, monkeypatch):
    tool = _mk_proc(tmp_path, exts=[".docx"], enable_ocr=True)
    _docx_with_paragraphs(monkeypatch, "Body text")
    path = _write(tmp_path, "files/report.docx", b"not a zip archive")

    with pytest.raises(DocumentProcessingError, match=r"report\.docx") as caught:
        asyncio.run(tool.read_file_text(path))
    assert caught.value.__cause__ is not None


def test_a_pptx_picture_that_cannot_be_ocred_raises_naming_the_slide(
    tmp_path, monkeypatch
):
    tool = _mk_proc(tmp_path, exts=[".pptx"], enable_ocr=True)
    picture = types.SimpleNamespace(
        shape_type=dp_mod.MSO_SHAPE_TYPE.PICTURE,
        image=types.SimpleNamespace(
            filename="image1.png", blob=b"these bytes are no image"
        ),
    )
    slides = [
        types.SimpleNamespace(
            shapes=[
                types.SimpleNamespace(
                    shape_type=dp_mod.MSO_SHAPE_TYPE.TEXT_BOX, text="Title"
                )
            ]
        ),
        types.SimpleNamespace(shapes=[picture]),
    ]
    monkeypatch.setattr(
        dp_mod, "Presentation", lambda _: types.SimpleNamespace(slides=slides)
    )
    path = _write(tmp_path, "files/deck.pptx", b"fake")

    with pytest.raises(
        DocumentProcessingError, match=r"slide 2 of .*deck\.pptx"
    ) as caught:
        asyncio.run(tool.read_file_text(path))
    assert caught.value.__cause__ is not None


def test_a_workbook_sheet_that_cannot_be_read_raises_naming_it(tmp_path, monkeypatch):
    import pandas as pd

    tool = _mk_proc(tmp_path, exts=[".xlsx"])
    failure = ValueError("bad sheet xml")

    def read_excel(xls, sheet_name=None, engine=None):
        if sheet_name == "Broken":
            raise failure
        return pd.DataFrame({"Year": [2020]})

    monkeypatch.setattr(
        dp_mod.pd,
        "ExcelFile",
        lambda _: types.SimpleNamespace(sheet_names=["Good", "Broken"]),
    )
    monkeypatch.setattr(dp_mod.pd, "read_excel", read_excel)
    path = _write(tmp_path, "files/book.xlsx", b"fake")

    with pytest.raises(
        DocumentProcessingError, match=r"sheet 'Broken' of .*book\.xlsx"
    ) as caught:
        asyncio.run(tool.read_file_text(path))
    assert caught.value.__cause__ is failure


@pytest.mark.parametrize(
    "name", ["corrupt.docx", "corrupt.pptx", "corrupt.pdf", "corrupt.xlsx"]
)
def test_a_corrupt_file_is_raised_not_logged(tmp_path, caplog, name):
    """The typed error carries the failure; the processor logs no error line of its own."""
    import logging

    tool = _mk_proc(tmp_path, exts=[".docx", ".pptx", ".pdf", ".xlsx"])
    path = _write(tmp_path, f"files/{name}", b"these bytes are no document")

    with caplog.at_level(logging.DEBUG, logger="fairlib.utils.document_processor"):
        with pytest.raises(DocumentProcessingError):
            asyncio.run(tool.read_file_text(path))

    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


# Which images OCR reads: raster formats are OCR candidates, decided by the
# format named in the image's name before anything opens it; a vector image
# is passed over.


def _png_bytes(text=None):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (640, 160), 255)
    if text:
        ImageDraw.Draw(image).text(
            (20, 40), text, fill=0, font=ImageFont.load_default(size=48)
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _record_ocr(monkeypatch: pytest.MonkeyPatch, text: str) -> list:
    """Stand in for tesseract: every image handed to OCR is recorded and reads as the given text."""
    calls = []

    def image_to_string(img: object) -> str:
        calls.append(img)
        return text

    monkeypatch.setattr(
        dp_mod, "pytesseract", types.SimpleNamespace(image_to_string=image_to_string)
    )
    return calls


def _docx_archive(tmp_path, members):
    import zipfile

    path = tmp_path / "files" / "report.docx"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return str(path)


@pytest.mark.parametrize(
    "member", ["word/media/image1.emf", "word/media/image2.wmf", "word/media/logo.svg"]
)
def test_a_docx_vector_image_is_not_an_ocr_candidate(tmp_path, monkeypatch, member):
    """A vector image in a DOCX is passed over by the raster rule; nothing opens it."""
    tool = _mk_proc(tmp_path, exts=[".docx"], enable_ocr=True)
    _docx_with_paragraphs(monkeypatch, "Body text")
    ocr_calls = _record_ocr(monkeypatch, "")
    path = _docx_archive(tmp_path, {member: b"vector drawing bytes"})

    assert asyncio.run(tool.read_file_text(path)) == "Body text"
    assert ocr_calls == []


def test_a_docx_raster_image_beside_a_vector_one_is_still_ocred(tmp_path, monkeypatch):
    tool = _mk_proc(tmp_path, exts=[".docx"], enable_ocr=True)
    _docx_with_paragraphs(monkeypatch, "Body text")
    ocr_calls = _record_ocr(monkeypatch, "Chart caption")
    path = _docx_archive(
        tmp_path,
        {
            "word/media/image1.emf": b"vector drawing bytes",
            "word/media/image2.PNG": _png_bytes(),
        },
    )

    text = asyncio.run(tool.read_file_text(path))

    assert "Body text" in text and "Chart caption" in text
    assert len(ocr_calls) == 1


def _pptx_with_one_picture(monkeypatch, filename, blob):
    picture = types.SimpleNamespace(
        shape_type=dp_mod.MSO_SHAPE_TYPE.PICTURE,
        image=types.SimpleNamespace(filename=filename, blob=blob),
    )
    title = types.SimpleNamespace(
        shape_type=dp_mod.MSO_SHAPE_TYPE.TEXT_BOX, text="Title"
    )
    slides = [types.SimpleNamespace(shapes=[title, picture])]
    monkeypatch.setattr(
        dp_mod, "Presentation", lambda _: types.SimpleNamespace(slides=slides)
    )


@pytest.mark.parametrize("filename", ["image.emf", "image.wmf", "image.svg"])
def test_a_pptx_vector_picture_is_not_an_ocr_candidate(tmp_path, monkeypatch, filename):
    tool = _mk_proc(tmp_path, exts=[".pptx"], enable_ocr=True)
    _pptx_with_one_picture(monkeypatch, filename, b"vector drawing bytes")
    ocr_calls = _record_ocr(monkeypatch, "")
    path = _write(tmp_path, "files/deck.pptx", b"fake")

    assert asyncio.run(tool.read_file_text(path)) == "Title"
    assert ocr_calls == []


def test_an_embedded_image_with_no_text_is_an_empty_image_not_a_failure(
    tmp_path, monkeypatch
):
    """Each embedded image is OCR'd; one that reads no text adds none and raises nothing."""
    tool = _mk_proc(tmp_path, exts=[".docx", ".pptx"], enable_ocr=True)
    _docx_with_paragraphs(monkeypatch, "Body text")
    _pptx_with_one_picture(monkeypatch, "image.png", _png_bytes())
    ocr_calls = _record_ocr(monkeypatch, "")
    docx_path = _docx_archive(tmp_path, {"word/media/image1.png": _png_bytes()})
    pptx_path = _write(tmp_path, "files/deck.pptx", b"fake")

    assert asyncio.run(tool.read_file_text(docx_path)) == "Body text"
    assert asyncio.run(tool.read_file_text(pptx_path)) == "Title"
    assert len(ocr_calls) == 2


# Plain-text files are read as strict UTF-8.


@pytest.mark.parametrize("name", ["menu.txt", "menu.csv", "menu.sql", "menu.md"])
def test_a_text_file_that_is_not_utf8_raises_naming_the_bad_byte(tmp_path, name):
    """A latin-1 byte is refused, never dropped from the text."""
    tool = _mk_proc(tmp_path, exts=[".txt", ".csv", ".sql", ".md"])
    path = _write(tmp_path, f"files/{name}", b"caf\xe9 au lait")

    with pytest.raises(
        DocumentProcessingError, match=rf"{name.replace('.', '[.]')}.*offset 3"
    ) as caught:
        asyncio.run(tool.read_file_text(path))
    assert type(caught.value.__cause__) is UnicodeDecodeError


def test_a_utf8_byte_order_mark_is_not_part_of_the_text(tmp_path):
    """A UTF-8 file that starts with a byte-order mark, as Excel writes, reads cleanly."""
    tool = _mk_proc(tmp_path, exts=[".csv"])
    path = _write(tmp_path, "files/export.csv", b"\xef\xbb\xbfName,Age\nAda,36\n")

    assert asyncio.run(tool.read_file_text(path)) == "Name,Age\nAda,36"


def test_the_bad_byte_offset_counts_the_byte_order_mark(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".csv"])
    path = _write(tmp_path, "files/export.csv", b"\xef\xbb\xbfab\xff")

    with pytest.raises(DocumentProcessingError, match=r"offset 5"):
        asyncio.run(tool.read_file_text(path))


def test_text_line_endings_read_as_newlines(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    path = _write(tmp_path, "files/dos.txt", b"one\r\ntwo\rthree\n")

    assert asyncio.run(tool.read_file_text(path)) == "one\ntwo\nthree"


# PNG files are documents read by OCR when enable_ocr is on.

_TESSERACT_MISSING = not dp_mod.PDF_LIBS_AVAILABLE or shutil.which("tesseract") is None


@pytest.mark.skipif(_TESSERACT_MISSING, reason="needs pytesseract and tesseract")
def test_a_png_file_is_read_by_ocr_when_ocr_is_on(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    path = _write(tmp_path, "files/scan.png", _png_bytes("QUARTERLY REPORT"))

    segments = asyncio.run(tool.extract_segments(path))

    assert len(segments) == 1
    assert "QUARTERLY REPORT" in segments[0].page_content
    assert segments[0].metadata == {"filename": "scan.png", "page": 1, "type": "png"}


@pytest.mark.parametrize(
    "reader", ["extract_segments", "process_file", "read_file_text"]
)
@pytest.mark.parametrize("exts", [[".txt"], [".txt", ".png"]])
def test_a_png_file_is_refused_when_ocr_is_off(tmp_path, reader, exts):
    """With OCR off an image file is no document, even when its extension is listed."""
    tool = _mk_proc(tmp_path, exts=exts)
    path = _write(tmp_path, "files/scan.png", _png_bytes())

    with pytest.raises(
        DocumentProcessingError, match=r"scan\.png.*image.*OCR.*enable_ocr"
    ):
        asyncio.run(getattr(tool, reader)(path))


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_a_folder_walk_reads_a_png_file_only_with_ocr_on(tmp_path, monkeypatch, reader):
    folder = tmp_path / "files"
    _write(tmp_path, "files/notes.txt", b"plain notes")
    _write(tmp_path, "files/scan.png", _png_bytes())
    monkeypatch.setattr(
        dp_mod,
        "pytesseract",
        types.SimpleNamespace(image_to_string=lambda img: "scanned words"),
    )

    def texts(enable_ocr):
        tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=enable_ocr)
        return sorted(
            d.page_content for d in asyncio.run(getattr(tool, reader)(str(folder)))
        )

    assert texts(False) == ["plain notes"]
    assert texts(True) == ["plain notes", "scanned words"]


def test_a_corrupt_png_file_raises_naming_it(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    path = _write(tmp_path, "files/scan.png", b"these bytes are no image")

    with pytest.raises(DocumentProcessingError, match=r"scan\.png") as caught:
        asyncio.run(tool.read_file_text(path))
    assert caught.value.__cause__ is not None


def test_a_missing_tesseract_binary_fails_the_png_file(tmp_path, monkeypatch):
    import pytesseract

    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)

    def no_binary(img):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(
        dp_mod, "pytesseract", types.SimpleNamespace(image_to_string=no_binary)
    )
    path = _write(tmp_path, "files/scan.png", _png_bytes())

    with pytest.raises(DocumentProcessingError, match=r"scan\.png") as caught:
        asyncio.run(tool.read_file_text(path))
    assert type(caught.value.__cause__) is pytesseract.TesseractNotFoundError


def test_a_blank_png_file_is_one_ocr_read_with_no_text_and_no_error(
    tmp_path, monkeypatch
):
    """A blank image is a real empty image: read once by OCR, no text, no error."""
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    ocr_calls = _record_ocr(monkeypatch, "")
    path = _write(tmp_path, "files/blank.png", _png_bytes())

    assert asyncio.run(tool.read_file_text(path)) == ""
    assert len(ocr_calls) == 1


_DIAGRAM = Path(__file__).parent / "fixtures" / "architecture_diagram.png"


@pytest.mark.skipif(_TESSERACT_MISSING, reason="needs pytesseract and tesseract")
def test_a_real_diagram_png_is_read_by_ocr(tmp_path):
    """A rendered architecture diagram's labels come back through real OCR."""
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)

    text = " ".join(asyncio.run(tool.read_file_text(str(_DIAGRAM))).lower().split())

    for label in [
        "core processing unit",
        "promptbuilder",
        "simpleagent",
        "initiate pipeline",
        "return raw output",
        "delegate data transformation",
    ]:
        assert label in text


# Image files of every raster format are documents read by OCR when
# enable_ocr is on, every frame of a multi-frame image included.

_IMAGE_FILE_FORMATS = [
    (".jpg", "JPEG", "jpeg"),
    (".jpeg", "JPEG", "jpeg"),
    (".jpe", "JPEG", "jpeg"),
    (".jfif", "JPEG", "jpeg"),
    (".tif", "TIFF", "tiff"),
    (".tiff", "TIFF", "tiff"),
    (".webp", "WEBP", "webp"),
    (".bmp", "BMP", "bmp"),
    (".dib", "BMP", "bmp"),
    (".gif", "GIF", "gif"),
]

_DIAGRAM_LABELS = ["core processing unit", "promptbuilder", "simpleagent"]


def _diagram_on_white():
    """The diagram fixture flattened onto white, for formats with no alpha."""
    from PIL import Image

    with Image.open(_DIAGRAM) as diagram:
        page = Image.new("RGB", diagram.size, (255, 255, 255))
        page.paste(diagram, (0, 0), diagram.getchannel("A"))
    return page


def _text_page(text, size):
    from PIL import Image, ImageDraw, ImageFont

    page = Image.new("RGB", size, (255, 255, 255))
    ImageDraw.Draw(page).text(
        (60, 200), text, fill=(0, 0, 0), font=ImageFont.load_default(size=72)
    )
    return page


def _image_bytes(image, pillow_format, **save_args):
    buffer = io.BytesIO()
    image.save(buffer, format=pillow_format, **save_args)
    return buffer.getvalue()


def _ocr_by_frame(monkeypatch):
    """A fake OCR that reads each frame as its frame number."""
    monkeypatch.setattr(
        dp_mod,
        "pytesseract",
        types.SimpleNamespace(image_to_string=lambda img: f"frame {img.tell()}"),
    )


@pytest.mark.skipif(_TESSERACT_MISSING, reason="needs pytesseract and tesseract")
@pytest.mark.parametrize(
    ("ext", "pillow_format", "image_type"),
    [(".jpg", "JPEG", "jpeg"), (".webp", "WEBP", "webp")],
)
def test_a_real_diagram_in_another_raster_format_is_read_by_ocr(
    tmp_path, ext, pillow_format, image_type
):
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    data = _image_bytes(_diagram_on_white(), pillow_format, quality=95)
    path = _write(tmp_path, f"files/diagram{ext}", data)

    segments = asyncio.run(tool.extract_segments(path))

    assert len(segments) == 1
    text = " ".join(segments[0].page_content.lower().split())
    for label in _DIAGRAM_LABELS:
        assert label in text
    assert segments[0].metadata == {
        "filename": f"diagram{ext}",
        "page": 1,
        "type": image_type,
    }


@pytest.mark.skipif(_TESSERACT_MISSING, reason="needs pytesseract and tesseract")
def test_a_two_page_tiff_is_read_completely_one_segment_per_page(tmp_path):
    """Both pages are OCR'd, in order, each a segment numbered like a PDF page."""
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    diagram = _diagram_on_white()
    second = _text_page("SECOND PAGE FINDINGS", diagram.size)
    data = _image_bytes(diagram, "TIFF", save_all=True, append_images=[second])
    path = _write(tmp_path, "files/scan.tiff", data)

    segments = asyncio.run(tool.extract_segments(path))

    assert [s.metadata for s in segments] == [
        {"filename": "scan.tiff", "page": 1, "type": "tiff"},
        {"filename": "scan.tiff", "page": 2, "type": "tiff"},
    ]
    first_text = " ".join(segments[0].page_content.lower().split())
    for label in _DIAGRAM_LABELS:
        assert label in first_text
    assert "second page findings" not in first_text
    assert "SECOND PAGE FINDINGS" in segments[1].page_content


def test_every_frame_of_an_animated_gif_is_ocred(tmp_path, monkeypatch):
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    _ocr_by_frame(monkeypatch)
    frames = [_text_page(word, (400, 300)) for word in ("ONE", "TWO", "THREE")]
    data = _image_bytes(frames[0], "GIF", save_all=True, append_images=frames[1:])
    path = _write(tmp_path, "files/clip.gif", data)

    segments = asyncio.run(tool.extract_segments(path))

    assert [(s.page_content, s.metadata["page"]) for s in segments] == [
        ("frame 0", 1),
        ("frame 1", 2),
        ("frame 2", 3),
    ]


def test_a_frame_that_cannot_be_ocred_raises_naming_the_file_and_frame(
    tmp_path, monkeypatch
):
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)

    def fail_on_the_second_frame(img):
        if img.tell() == 1:
            raise OSError("tesseract crashed")
        return "first page words"

    monkeypatch.setattr(
        dp_mod,
        "pytesseract",
        types.SimpleNamespace(image_to_string=fail_on_the_second_frame),
    )
    pages = [_text_page(word, (400, 300)) for word in ("ONE", "TWO")]
    data = _image_bytes(pages[0], "TIFF", save_all=True, append_images=pages[1:])
    path = _write(tmp_path, "files/scan.tiff", data)

    with pytest.raises(
        DocumentProcessingError, match=r"page 2 of .*scan\.tiff.*tesseract crashed"
    ) as caught:
        asyncio.run(tool.extract_segments(path))
    assert type(caught.value.__cause__) is OSError


@pytest.mark.parametrize(("ext", "pillow_format", "image_type"), _IMAGE_FILE_FORMATS)
def test_each_raster_image_file_is_a_document_with_ocr_on(
    tmp_path, monkeypatch, ext, pillow_format, image_type
):
    """The segment type is the format the file's extension names."""
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    _ocr_by_frame(monkeypatch)
    data = _image_bytes(_text_page("WORDS", (400, 300)), pillow_format)
    path = _write(tmp_path, f"files/scan{ext}", data)

    segments = asyncio.run(tool.extract_segments(path))

    assert [(s.page_content, s.metadata) for s in segments] == [
        ("frame 0", {"filename": f"scan{ext}", "page": 1, "type": image_type}),
    ]


@pytest.mark.parametrize(
    "reader", ["extract_segments", "process_file", "read_file_text"]
)
@pytest.mark.parametrize(("ext", "pillow_format", "image_type"), _IMAGE_FILE_FORMATS)
def test_each_raster_image_file_is_refused_when_ocr_is_off(
    tmp_path, reader, ext, pillow_format, image_type
):
    tool = _mk_proc(tmp_path, exts=[".txt", ext])
    data = _image_bytes(_text_page("WORDS", (400, 300)), pillow_format)
    path = _write(tmp_path, f"files/scan{ext}", data)

    with pytest.raises(
        DocumentProcessingError, match=rf"scan\{ext}.*image.*OCR.*enable_ocr"
    ):
        asyncio.run(getattr(tool, reader)(path))


@pytest.mark.parametrize(
    "reader", ["load_documents_from_folder", "load_whole_documents"]
)
def test_a_folder_walk_passes_over_every_image_file_with_ocr_off(
    tmp_path, monkeypatch, reader
):
    folder = tmp_path / "files"
    _write(tmp_path, "files/notes.txt", b"plain notes")
    for ext, pillow_format, _ in _IMAGE_FILE_FORMATS:
        data = _image_bytes(_text_page("WORDS", (400, 300)), pillow_format)
        _write(tmp_path, f"files/scan{ext}", data)
    _ocr_by_frame(monkeypatch)

    def texts(enable_ocr):
        tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=enable_ocr)
        return [d.page_content for d in asyncio.run(getattr(tool, reader)(str(folder)))]

    assert texts(False) == ["plain notes"]
    assert sorted(texts(True)) == ["frame 0"] * len(_IMAGE_FILE_FORMATS) + [
        "plain notes"
    ]


def test_a_corrupt_jpg_file_raises_naming_it(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], enable_ocr=True)
    path = _write(tmp_path, "files/photo.jpg", b"these bytes are no image")

    with pytest.raises(DocumentProcessingError, match=r"photo\.jpg") as caught:
        asyncio.run(tool.read_file_text(path))
    assert caught.value.__cause__ is not None
