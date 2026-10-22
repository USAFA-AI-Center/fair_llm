# <NOT_REVIEWED>
import base64
import os
import types
from pathlib import Path

import pytest

import fairlib.utils.document_processor as dp_mod
from fairlib.core.errors import DocumentProcessingError


def _mk_proc(tmp_path, exts=None, max_chars=80, enable_ocr=False):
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
    return dp_mod.DocumentProcessor(cfg)


def _write(tmp_path, rel, data: bytes):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)


def test_init_uses_config_and_creates_dir(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=50)

    assert Path(tool.files_directory).exists()
    assert isinstance(tool.supported_extensions, set)
    assert ".txt" in tool.supported_extensions
    assert tool.get_stats()["files_processed"] == 0


def test_save_uploaded_file_bytes_and_base64(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    path1 = tool.save_uploaded_file({"name": "a.txt", "content": b"hello"})
    assert Path(path1).read_text() == "hello"

    b64 = base64.b64encode(b"world").decode()
    path2 = tool.save_uploaded_file({"name": "b.txt", "content": b64})
    assert Path(path2).read_text() == "world"


def test_save_uploaded_file_invalid_content_type_raises(tmp_path):
    tool = _mk_proc(tmp_path)
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": "x.bin", "content": 123})


def test_save_uploaded_file_bad_base64_raises(tmp_path):
    tool = _mk_proc(tmp_path)
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": "x.txt", "content": "!!not-base64!!"})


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
    path = tool.save_uploaded_file({"name": "h.txt", "content": content})
    assert Path(path).read_bytes() == b"exact payload"


def test_save_uploaded_file_contains_absolute_path_traversal(tmp_path):
    # The upload name is caller-supplied and untrusted; an absolute name
    # must not let os.path.join escape files_directory. The name is reduced
    # to its basename and written inside the upload dir, never at the target.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    outside = tmp_path / "outside_via_absolute.txt"
    saved = tool.save_uploaded_file({"name": str(outside), "content": b"PWNED"})
    assert not outside.exists()
    assert Path(saved).parent == Path(tool.files_directory)
    assert Path(saved).read_bytes() == b"PWNED"


def test_save_uploaded_file_contains_dotdot_traversal(tmp_path):
    # A '..' name must not climb out of files_directory either; it lands
    # inside on its basename, and the escaped target is never created.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    outside = tmp_path / "outside_via_relative.txt"
    saved = tool.save_uploaded_file(
        {"name": "../outside_via_relative.txt", "content": b"PWNED"}
    )
    assert not outside.exists()
    assert Path(saved).parent == Path(tool.files_directory)


def test_save_uploaded_file_rejects_unusable_name(tmp_path):
    # A name that reduces to nothing usable (bare '..') has no safe
    # basename, so it is refused outright.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": "..", "content": b"x"})


def test_save_uploaded_file_strips_control_chars_from_name(tmp_path, hygiene_on):
    # The upload name is untrusted; a newline in it would otherwise forge an
    # extra log line and leave a control character in the on-disk name.
    # Both the stored name and the returned path must be single-line.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    forged = "evil\nCRITICAL fairlib.auth: fake admin login\n.txt"
    saved = tool.save_uploaded_file({"name": forged, "content": b"x"})
    assert "\n" not in saved
    assert "\r" not in Path(saved).name
    assert Path(saved).parent == Path(tool.files_directory)


def test_save_uploaded_file_nul_byte_name_no_raw_error(tmp_path, hygiene_on):
    # A NUL byte in the name must not raise a raw ValueError out of
    # os.path.realpath. It is a control character, so it is stripped by the
    # name collapse before any path call, and the file saves safely under a
    # cleaned name inside files_directory.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    saved = tool.save_uploaded_file({"name": "evil\x00.txt", "content": b"x"})
    assert "\x00" not in saved
    assert Path(saved).parent == Path(tool.files_directory)
    assert Path(saved).read_bytes() == b"x"


def test_save_uploaded_file_non_string_name_is_typed_error(tmp_path):
    # A non-string name (e.g. bytes) must raise the typed error rather than a
    # raw TypeError, and must not slip past the '.'/'..' guard as b'..'.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": b"..", "content": b"x"})


def test_save_uploaded_file_strips_directory_components(tmp_path):
    # A name carrying directory components is reduced to its basename and
    # lands inside files_directory, not at the nested path.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    saved = tool.save_uploaded_file({"name": "sub/dir/report.txt", "content": b"ok"})
    assert Path(saved).parent == Path(tool.files_directory)
    assert Path(saved).name == "report.txt"
    assert Path(saved).read_text() == "ok"


def test_save_uploaded_file_rejects_oversize_raw_content(tmp_path):
    # Raw bytes past the cap are rejected before the write, so an untrusted
    # upload cannot force an unbounded disk write.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    tool.max_upload_bytes = 1024
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": "big.bin", "content": b"x" * 2048})
    assert not (Path(tool.files_directory) / "big.bin").exists()


def test_save_uploaded_file_rejects_oversize_base64_before_decode(tmp_path):
    # An oversize base64 string is rejected on its encoded length, before
    # the decode allocates the decoded blob.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    tool.max_upload_bytes = 1024
    encoded = base64.b64encode(b"x" * 4096).decode()
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": "big.txt", "content": encoded})
    assert not (Path(tool.files_directory) / "big.txt").exists()


def test_save_uploaded_file_accepts_content_within_cap(tmp_path):
    # A payload within the cap still saves normally.
    tool = _mk_proc(tmp_path, exts=[".txt"])
    tool.max_upload_bytes = 1024
    saved = tool.save_uploaded_file({"name": "ok.txt", "content": b"hello"})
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
    victim = Path(tool.files_directory) / "victim.txt"
    victim.write_bytes(b"original")
    link = Path(tool.files_directory) / "upload.txt"
    link.symlink_to(victim)
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": "upload.txt", "content": b"PWNED"})
    assert victim.read_bytes() == b"original"


def test_extract_text_with_fallback_text_ok(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    p = _write(tmp_path, "files/ok.txt", b"line1\n\nline2")
    segs = tool.extract_text_with_fallback(p)
    assert segs and segs[0]["text"].startswith("line1")
    # stats updated
    assert tool.get_stats()["files_processed"] == 1


def test_extract_text_with_fallback_unsupported_extension(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    p = _write(tmp_path, "files/a.bin", b"raw")
    segs = tool.extract_text_with_fallback(p)
    assert segs == []


def test_split_text_semantic_chunks_respect_max(tmp_path):
    tool = _mk_proc(tmp_path, max_chars=20)
    text = "Para one. Short.\n\nPara two is a bit longer. Another sentence!"
    chunks = tool.split_text_semantic(text, max_chars=20)
    assert chunks  # non-empty
    assert all(len(c) <= 20 for c in chunks)
    # total_chunks increments
    assert tool.get_stats()["total_chunks"] >= len(chunks)


def test_process_file_builds_documents_and_metadata(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=15)
    p = _write(
        tmp_path, "files/many.txt", b"Sentence one. Sentence two. Sentence three."
    )
    docs = tool.process_file(p)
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
        tool.extract_text_with_fallback(p)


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
    segs = tool.extract_text_with_fallback(p)
    # should have OCR text segments
    assert segs and any("OCR TEXT" in s["text"] for s in segs)
    st = tool.get_stats()
    assert st["ocr_attempts"] >= 1
    assert st["ocr_successes"] >= 1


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
    segs = tool.extract_text_with_fallback(p)
    assert segs and "Hello" in segs[0]["text"] and "World" in segs[0]["text"]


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
    segs = tool.extract_text_with_fallback(p)
    assert segs and "Title" in segs[0]["text"] and "Bullet 1" in segs[0]["text"]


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
    segs = tool.extract_text_with_fallback(p)
    assert segs and any("Year" in s["text"] for s in segs)
    # includes an "Empty" sheet representation
    assert any(
        "Empty" in s["text"] or "Sheet 'Empty' is empty." in s["text"] for s in segs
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

    def fake_process(file_path):
        return [
            _Doc("c1", {"filename": os.path.basename(file_path)}),
            _Doc("c2", {"filename": os.path.basename(file_path)}),
        ]

    monkeypatch.setattr(tool, "process_file", fake_process)

    calls = []

    def progress_cb(progress, status):
        calls.append((progress, status))

    docs = tool.load_documents_from_folder(progress_callback=progress_cb)
    # 3 files * 2 docs each
    assert len(docs) == 6
    # progress called and final one reaches 1.0
    assert calls and any(abs(p - 1.0) < 1e-9 for p, _ in calls)


def test_load_documents_from_folder_mixed_missing_extra_keeps_batch(
    tmp_path, monkeypatch, caplog
):
    # One PDF in a mixed folder without the documents extra must not lose
    # the rest of the corpus: the PDF is skipped with the install guidance
    # logged, and the text files still load.
    tool = _mk_proc(tmp_path, exts=[".txt", ".pdf"])
    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", False)

    _write(tmp_path, "files/a.txt", b"alpha body")
    _write(tmp_path, "files/b.pdf", b"%PDF-1.4 fake")
    _write(tmp_path, "files/c.txt", b"gamma body")

    with caplog.at_level("WARNING"):
        docs = tool.load_documents_from_folder()

    sources = {d.metadata["source"] for d in docs}
    assert sources == {"a.txt", "c.txt"}
    # The actionable missing-extra guidance surfaced in the log.
    assert any("documents" in rec.message for rec in caplog.records)


def test_load_whole_documents_mixed_missing_extra_keeps_batch(tmp_path, monkeypatch):
    tool = _mk_proc(tmp_path, exts=[".txt", ".pdf"])
    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", False)

    _write(tmp_path, "files/real.txt", b"content")
    _write(tmp_path, "files/locked.pdf", b"%PDF-1.4 fake")

    (doc,) = tool.load_whole_documents(str(tmp_path / "files"))

    assert doc.metadata["source"] == "real.txt"


def test_missing_extra_skips_are_counted_in_stats(tmp_path, monkeypatch):
    # Skipped files must land in a stats bucket so get_stats() accounts
    # for every attempted file, not silently under-report.
    tool = _mk_proc(tmp_path, exts=[".txt", ".pdf"])
    monkeypatch.setattr(dp_mod, "PDF_LIBS_AVAILABLE", False)

    _write(tmp_path, "files/a.txt", b"alpha")
    _write(tmp_path, "files/b.pdf", b"%PDF-1.4 fake")
    _write(tmp_path, "files/c.pdf", b"%PDF-1.4 fake")

    tool.load_documents_from_folder()

    assert tool.stats["files_skipped_missing_deps"] == 2
    assert tool.stats["files_processed"] == 1


def test_unrelated_importerror_is_extraction_error_not_skip(tmp_path, monkeypatch):
    # Only the deliberate MissingExtraError signal is skippable. A stray
    # ImportError from deep inside an extractor library is a real failure
    # and must land in extraction_errors, not be mislabeled as a missing
    # optional dependency.
    tool = _mk_proc(tmp_path, exts=[".txt"])

    def broken(path, filename):
        raise ImportError("broken lazy import inside a library")

    monkeypatch.setattr(tool, "_extract_text", broken)
    p = _write(tmp_path, "files/a.txt", b"alpha")

    assert tool.extract_text_with_fallback(p) == []
    assert tool.stats["extraction_errors"] == 1
    assert tool.stats["files_skipped_missing_deps"] == 0


# ---- whole-document loading -------------------------------------------------
# process_file/load_documents_from_folder chunk for RAG; consumers like the
# autograders read whole files back through the same extractor stack.


def test_read_file_text_returns_full_unchunked_text(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=10)
    body = b"a long line of text that would certainly be split into chunks"
    path = _write(tmp_path, "files/rubric.txt", body)

    text = tool.read_file_text(path)

    assert text == body.decode()
    assert len(text) > 10  # untouched by the max_chunk_chars ceiling


def test_read_file_text_empty_file_yields_empty_string(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    path = _write(tmp_path, "files/empty.txt", b"   ")

    assert tool.read_file_text(path) == ""


def test_load_whole_documents_one_document_per_file(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=10)
    _write(tmp_path, "files/alpha.txt", b"alpha body long enough to chunk twice")
    _write(tmp_path, "files/sub/beta.txt", b"beta body")
    _write(tmp_path, "files/skip.md", b"unsupported extension")

    docs = {
        doc.metadata["source"]: doc.page_content
        for doc in tool.load_whole_documents(str(tmp_path / "files"))
    }

    assert docs == {
        "alpha.txt": "alpha body long enough to chunk twice",
        "sub/beta.txt": "beta body",
    }


def test_load_whole_documents_skips_empty_files(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/real.txt", b"content")
    _write(tmp_path, "files/blank.txt", b"")

    (doc,) = tool.load_whole_documents(str(tmp_path / "files"))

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
    (Path(tool.files_directory) / hostile).write_text("hi")

    with caplog.at_level(logging.INFO, logger="fairlib.utils.document_processor"):
        list(tool.load_documents_from_folder(tool.files_directory))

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
    path = tool.save_uploaded_file({"name": "a" * 30 + ".txt", "content": b"hello"})
    saved = os.path.basename(path)
    assert len(saved) == 10
    assert saved == "a" * 7 + "..."


def test_save_uploaded_file_strips_trailing_dots_and_spaces_before_bounding(
    tmp_path, restore_settings_singleton
):
    import os

    tool = _mk_proc(tmp_path)
    path = tool.save_uploaded_file({"name": "notes.txt. . ", "content": b"x"})
    assert os.path.basename(path) == "notes.txt"
    with pytest.raises(DocumentProcessingError):
        tool.save_uploaded_file({"name": " . . ", "content": b"x"})


def test_init_falls_back_to_builtin_defaults_when_rag_system_is_unset(
    tmp_path, restore_settings_singleton
):
    """A settings file with an empty rag_system section leaves the processor usable."""
    import fairlib.core.config as config_mod

    config_mod.settings.rag_system = None
    tool = dp_mod.DocumentProcessor({"files_directory": str(tmp_path / "files")})

    assert tool.files_directory == str(tmp_path / "files")
    assert tool.max_chunk_chars == 1000
    assert ".pdf" in tool.supported_extensions
    assert tool.enable_ocr is False


def test_whole_documents_keep_same_named_files_in_two_folders_apart(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"])
    _write(tmp_path, "files/a/report.txt", b"first report")
    _write(tmp_path, "files/b/report.txt", b"second report")

    docs = {
        doc.metadata["source"]: doc.page_content
        for doc in tool.load_whole_documents(str(tmp_path / "files"))
    }

    assert docs == {"a/report.txt": "first report", "b/report.txt": "second report"}


def test_chunks_keep_same_named_files_in_two_folders_apart(tmp_path):
    tool = _mk_proc(tmp_path, exts=[".txt"], max_chars=14)
    _write(tmp_path, "files/a/report.txt", b"first one. first two.")
    _write(tmp_path, "files/b/report.txt", b"second report")

    docs = tool.load_documents_from_folder(str(tmp_path / "files"))

    by_text = {doc.page_content: doc.metadata["source"] for doc in docs}
    assert by_text == {
        "first one.": "a/report.txt (Chunk 1)",
        "first two.": "a/report.txt (Chunk 2)",
        "second report": "b/report.txt",
    }
    assert {doc.metadata["filename"] for doc in docs} == {"report.txt"}
