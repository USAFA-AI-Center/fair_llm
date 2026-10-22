# <NOT_REVIEWED>
"""Text extraction, optional OCR, and chunking for files fed into RAG ingestion."""

import base64
import errno
import io
import os
import traceback
import zipfile
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Protocol,
    TypeVar,
    runtime_checkable,
)

if TYPE_CHECKING:
    import pdfplumber
    import pytesseract
    from pdf2image import convert_from_path

    PDF_LIBS_AVAILABLE = True
else:
    try:
        import pdfplumber
        import pytesseract
        from pdf2image import convert_from_path

        PDF_LIBS_AVAILABLE = True
    except ImportError:
        PDF_LIBS_AVAILABLE = False
        pdfplumber, convert_from_path, pytesseract = None, None, None

from fairlib.core.errors import DocumentProcessingError
from fairlib.core.limits import (
    exact_bytes,
    exact_isinstance,
    exact_str,
    exception_text,
    limit,
    limit_float,
    type_name,
)
from fairlib.core.log import get_logger
from fairlib.core.optional_deps import MissingExtraError, missing_extra_error
from fairlib.core.text_hygiene import collapse_untrusted_text
from fairlib.core.types import Document
from fairlib.utils.chunking import ChunkingStrategy, resolve_chunking_strategy

# The documents extra: each library's guard names the distribution it misses.
try:
    from PIL import Image
except ImportError:
    missing_extra_error(
        extra="documents", purpose="DocumentProcessor", package="pillow"
    )
try:
    import docx
except ImportError:
    missing_extra_error(
        extra="documents", purpose="DocumentProcessor", package="python-docx"
    )
try:
    import pandas as pd
except ImportError:
    missing_extra_error(
        extra="documents", purpose="DocumentProcessor", package="pandas"
    )
try:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
except ImportError:
    missing_extra_error(
        extra="documents", purpose="DocumentProcessor", package="python-pptx"
    )

_T = TypeVar("_T")

logger = get_logger(__name__)

if TYPE_CHECKING:
    from fairlib import settings

    CONFIG_AVAILABLE = True
else:
    try:
        from fairlib import settings

        CONFIG_AVAILABLE = True
    except ImportError:
        CONFIG_AVAILABLE = False
        logger.warning("Could not import settings from fairlib!")


@runtime_checkable
class _HasText(Protocol):
    """A slide shape that exposes its text, as autoshapes and placeholders do."""

    @property
    def text(self) -> str: ...


class DocumentProcessor:
    """Extract text from supported file types and split it into Document chunks.

    Defaults come from the rag_system section of the global settings when
    that import succeeds; an explicit config dict overrides them key by key.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Set up paths, chunking, and OCR options.

        Args:
            config: Optional overrides for files_directory, supported_extensions,
                max_chunk_chars, chunking_strategy, enable_ocr, ocr_dpi, and
                ocr_grayscale.
        """
        self.config = config or {}

        # Defaults keep the processor usable in tests and lightweight
        # deployments where the global settings object is unavailable.
        self.files_directory: str = self.config.get("files_directory", "./files")
        self.supported_extensions = self.config.get(
            "supported_extensions",
            {".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".csv", ".sql"},
        )
        self.max_chunk_chars: int = self.config.get("max_chunk_chars", 1000)
        # Upload size cap in megabytes (limits.documents.max_upload_mb); kept
        # in bytes for the comparisons below. 0 means unlimited.
        max_upload_mb = self.config.get(
            "max_upload_mb", limit_float("limits", "documents", "max_upload_mb")
        )
        self.max_upload_bytes = int(float(max_upload_mb) * 1024 * 1024)
        self.enable_ocr = self.config.get("enable_ocr", False)
        self.ocr_dpi = self.config.get("ocr_dpi", 200)
        self.ocr_grayscale = self.config.get("ocr_grayscale", True)
        self.chunking_strategy: ChunkingStrategy = resolve_chunking_strategy(
            self.config.get(
                "chunking_strategy", self.config.get("chunking", "semantic")
            )
        )

        # rag_system is optional in the settings schema; an empty section
        # keeps the built-in defaults above.
        rag_config = (
            settings.rag_system
            if CONFIG_AVAILABLE and hasattr(settings, "rag_system")
            else None
        )
        if rag_config is not None:
            self.files_directory = self.config.get(
                "files_directory", rag_config.paths.files_directory
            )
            self.supported_extensions = self.config.get(
                "supported_extensions",
                set(rag_config.document_processing.supported_extensions),
            )
            self.max_chunk_chars = self.config.get(
                "max_chunk_chars", rag_config.document_processing.max_chunk_chars
            )
            self.chunking_strategy = resolve_chunking_strategy(
                self.config.get(
                    "chunking_strategy", self.config.get("chunking", "semantic")
                )
            )

            self.enable_ocr = self.config.get(
                "enable_ocr", rag_config.document_processing.enable_ocr
            )
            self.ocr_dpi = self.config.get(
                "ocr_dpi", rag_config.document_processing.ocr_dpi
            )
            self.ocr_grayscale = self.config.get("ocr_grayscale", True)

        # OCR requested without the extra must fail loudly here, not
        # silently disable itself and yield image-only DOCX/PPTX pages
        # with zero segments - the same quietly-unknowable-corpus defect
        # the PDF extractor guard exists to prevent.
        if self.enable_ocr and not PDF_LIBS_AVAILABLE:
            missing_extra_error(
                purpose="OCR text extraction (enable_ocr=True)",
                package="pdfplumber, pdf2image, pytesseract",
                extra="documents",
            )

        # Ensure supported_extensions is a set
        if isinstance(self.supported_extensions, list):
            self.supported_extensions = set(self.supported_extensions)

        self.stats = {
            "files_processed": 0,
            "extraction_errors": 0,
            "files_skipped_missing_deps": 0,
            "total_chunks": 0,
            "ocr_attempts": 0,
            "ocr_successes": 0,
        }

        self.ensure_files_directory()

        logger.info(
            f"DocumentProcessor initialized with directory: {self.files_directory}"
        )

    def ensure_files_directory(self) -> None:
        """Create the files directory if it is missing."""
        os.makedirs(self.files_directory, exist_ok=True)
        logger.info(f"Ensured files directory exists: {self.files_directory}")

    def save_uploaded_file(self, file_data: Dict[str, Any]) -> str:
        """Write an uploaded file into the files directory.

        Args:
            file_data: Mapping with a 'name' key and the payload under
                'content' or 'data', as raw bytes or a base64 string.

        Returns:
            Path to the saved file.

        Raises:
            DocumentProcessingError: If the payload is neither bytes nor
                valid base64.
        """
        filename = file_data.get("name", "unnamed_file")
        # The name is caller-supplied (an upload's original filename in a
        # downstream consumer), so it is untrusted on two axes. A non-string
        # or a name carrying NUL/newline bytes would otherwise raise a raw
        # ValueError/TypeError out of os.path below (untyped errors crossing
        # a fairlib boundary) and forge log records once the name reaches a
        # log line, so it is coerced to a string and collapsed to one bounded
        # visible line (control, format, and invisible characters removed)
        # before any use. Reducing to a basename then confirming the resolved
        # path stays under files_directory closes the traversal: os.path.join
        # silently discards the base directory for an absolute name and never
        # strips a leading '..'.
        if not isinstance(filename, str):
            raise DocumentProcessingError(
                f"Upload filename must be a string, got {type(filename).__name__}"
            )
        # Trailing dots and spaces come off the caller's name before it is
        # bounded, so a name the store cut still ends in the cut marker and
        # reads as cut. The store is last-write-wins: a second upload under
        # a name that resolves to the same file replaces the first.
        safe_name = collapse_untrusted_text(
            os.path.basename(filename).rstrip(". "),
            limit("limits", "documents", "max_upload_name_chars"),
        )
        if not safe_name or safe_name in (".", ".."):
            raise DocumentProcessingError(f"Unsafe upload filename: {filename!r}")
        try:
            base_dir = os.path.realpath(self.files_directory)
            file_path = os.path.join(base_dir, safe_name)
            contained = (
                os.path.commonpath((base_dir, os.path.realpath(file_path))) == base_dir
            )
        except (ValueError, OSError) as e:
            # realpath/commonpath reject some hostile names outright (embedded
            # NUL, mixed separators); surface the typed error, not the raw one.
            raise DocumentProcessingError(
                f"Unsafe upload filename: {filename!r}"
            ) from e
        if not contained:
            raise DocumentProcessingError(f"Unsafe upload filename: {filename!r}")

        # Get file content
        content = file_data.get("content") or file_data.get("data")

        if exact_isinstance(content, str):
            # The content is read as its exact text, so a str subclass's own
            # methods (its length, its encode) play no part in the decode.
            content = exact_str(content)
            # Content is untrusted and its size is caller-controlled, so it
            # is bounded on both sides of the base64 decode. The encoded
            # length is the cheap first guard: base64 expands the payload
            # ~4/3, so an encoded string past the cap cannot decode to a
            # within-cap blob, and rejecting here avoids paying the decode
            # (and its transient allocation) on an oversize payload.
            if (
                self.max_upload_bytes
                and len(content) > self.max_upload_bytes * 4 // 3 + 4
            ):
                raise DocumentProcessingError(
                    f"Upload content exceeds limits.documents.max_upload_mb "
                    f"({self.max_upload_bytes} bytes)."
                )
            try:
                content = base64.b64decode(content)
            except Exception as e:
                logger.error("Failed to decode base64 content: %s", exception_text(e))
                raise DocumentProcessingError(
                    f"Invalid base64 content: {exception_text(e)}"
                ) from e
        elif exact_isinstance(content, bytes):
            content = exact_bytes(content)
        else:
            raise DocumentProcessingError(
                f"Unsupported file content type: {type_name(content)}"
            )

        # Bound the decoded/raw byte length before the write, so neither the
        # base64 path (whose exact decoded size is only known now) nor the
        # already-bytes path can write an unbounded file to disk.
        if self.max_upload_bytes and len(content) > self.max_upload_bytes:
            raise DocumentProcessingError(
                f"Upload content exceeds limits.documents.max_upload_mb "
                f"({self.max_upload_bytes} bytes)."
            )

        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # O_NOFOLLOW makes the open itself refuse a symlink at the target,
        # closing the window between the realpath containment check above
        # and this write: a link planted in that window cannot redirect the
        # write outside files_directory, because refusal happens in the
        # open syscall rather than in a separate check that can go stale.
        # On platforms without the flag this degrades to a plain open, and
        # the containment check above remains the guard.
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        open_flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(file_path, open_flags, 0o644)
        except OSError as e:
            if e.errno == errno.ELOOP:
                # The symlink refusal is a hostile-name outcome, so it
                # surfaces as the typed boundary error; every other OSError
                # here is an ordinary filesystem condition callers already
                # catch by type.
                raise DocumentProcessingError(
                    f"Unsafe upload filename: {filename!r}"
                ) from e
            raise
        with os.fdopen(fd, "wb") as f:
            f.write(content)

        logger.info(f"Saved uploaded file to {file_path}")
        return file_path

    def extract_text_with_fallback(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract text segments from a file, dispatching on its extension.

        Args:
            file_path: Path to the file to process.

        Returns:
            Dicts with 'text' and 'metadata' keys, one per page, slide,
            sheet, or whole file. Unsupported extensions and extraction
            failures yield an empty list and are counted in stats.
        """
        logger.info(f"Extracting text from: {file_path}")

        filename = os.path.basename(file_path)
        ext = os.path.splitext(file_path)[1].lower()

        if ext not in self.supported_extensions:
            logger.warning(f"Unsupported file extension: {ext}")
            return []

        extraction_methods = {
            ".pdf": self._extract_pdf,
            ".docx": self._extract_docx,
            ".pptx": self._extract_pptx,
            ".xlsx": self._extract_xlsx,
            ".txt": self._extract_text,
            ".csv": self._extract_text,
            ".sql": self._extract_text,
        }

        method = extraction_methods.get(ext, self._extract_text)

        try:
            segments = method(file_path, filename)
            self.stats["files_processed"] += 1
            return segments
        except MissingExtraError:
            # Missing optional dependency: an install problem, not a bad file.
            # Silently returning [] here would make the corpus quietly
            # unknowable, so the missing-extra guidance must reach the caller.
            # Only the deliberate signal passes; an unrelated ImportError from
            # inside an extractor library falls through to the generic handler
            # below and is counted as an extraction error with its traceback.
            raise
        except Exception:
            logger.error(
                f"Error extracting text from {filename}: {traceback.format_exc()}"
            )
            self.stats["extraction_errors"] += 1
            return []

    def _extract_pdf(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Extract text per PDF page, using OCR on pages that have no text layer."""
        if not PDF_LIBS_AVAILABLE:
            missing_extra_error(
                extra="documents",
                purpose="PDF ingestion (DocumentProcessor)",
                package="pdfplumber, pdf2image, pytesseract",
            )

        segments = []

        try:
            with pdfplumber.open(file_path) as pdf:
                for page_index, page in enumerate(pdf.pages):
                    text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""

                    if not text.strip() and self.enable_ocr and pytesseract:
                        text = self._ocr_pdf_page(file_path, page_index)

                    if text.strip():
                        segments.append(
                            {
                                "text": text,
                                "metadata": {
                                    "filename": filename,
                                    "page": page_index + 1,
                                    "type": "pdf",
                                },
                            }
                        )
        except Exception as e:
            logger.error(f"PDF processing error for {filename}: {exception_text(e)}")
            raise

        return segments

    def _ocr_pdf_page(self, file_path: str, page_index: int) -> str:
        """Rasterize one PDF page and run tesseract on it; empty string on failure."""
        self.stats["ocr_attempts"] += 1
        try:
            imgs = convert_from_path(
                file_path,
                dpi=self.ocr_dpi,
                first_page=page_index + 1,
                last_page=page_index + 1,
                grayscale=self.ocr_grayscale,
            )
            if imgs:
                text = pytesseract.image_to_string(imgs[0])
                self.stats["ocr_successes"] += 1
                return text
        except Exception as ocr_e:
            logger.warning(
                f"OCR failed for page {page_index + 1}: {exception_text(ocr_e)}"
            )
        return ""

    def _extract_docx(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Extract paragraph text from a DOCX file, plus OCR text from its images when enabled."""
        segments = []

        try:
            doc = docx.Document(file_path)
            full_text_parts = [par.text for par in doc.paragraphs if par.text.strip()]

            if self.enable_ocr and pytesseract:
                ocr_texts = self._extract_docx_images(file_path)
                if ocr_texts:
                    full_text_parts.append(
                        "\n--- OCR Text from Images ---\n" + "\n".join(ocr_texts)
                    )

            if full_text_parts:
                segments.append(
                    {
                        "text": "\n".join(full_text_parts),
                        "metadata": {"filename": filename, "type": "docx"},
                    }
                )
        except Exception as e:
            logger.error(f"DOCX processing error for {filename}: {exception_text(e)}")
            raise

        return segments

    def _extract_docx_images(self, file_path: str) -> List[str]:
        """OCR every image under word/media/ in the DOCX archive."""
        ocr_texts = []

        try:
            with zipfile.ZipFile(file_path) as z_docx:
                for name in z_docx.namelist():
                    if name.startswith("word/media/"):
                        self.stats["ocr_attempts"] += 1
                        try:
                            img_bytes = z_docx.read(name)
                            img = Image.open(io.BytesIO(img_bytes))
                            text = pytesseract.image_to_string(img)
                            if text.strip():
                                ocr_texts.append(text)
                                self.stats["ocr_successes"] += 1
                        except Exception as img_e:
                            logger.warning(
                                f"Could not OCR image {name}: {exception_text(img_e)}"
                            )
        except Exception as zip_e:
            logger.warning(
                f"Could not process zip for docx images: {exception_text(zip_e)}"
            )

        return ocr_texts

    def _extract_pptx(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Extract text per slide from its shapes, plus OCR text from pictures when enabled."""
        segments = []

        try:
            prs = Presentation(file_path)
            for slide_index, slide in enumerate(prs.slides):
                slide_text_parts = []

                for shape in slide.shapes:
                    if isinstance(shape, _HasText) and shape.text:
                        slide_text_parts.append(shape.text.strip())

                if self.enable_ocr and pytesseract:
                    ocr_texts = self._extract_pptx_slide_images(slide)
                    if ocr_texts:
                        slide_text_parts.append(
                            "\n--- OCR Text from Images ---\n" + "\n".join(ocr_texts)
                        )

                if slide_text_parts:
                    segments.append(
                        {
                            "text": "\n".join(filter(None, slide_text_parts)),
                            "metadata": {
                                "filename": filename,
                                "slide": slide_index + 1,
                                "type": "pptx",
                            },
                        }
                    )
        except Exception as e:
            logger.error(f"PPTX processing error for {filename}: {exception_text(e)}")
            raise

        return segments

    def _extract_pptx_slide_images(self, slide) -> List[str]:
        """OCR the picture shapes on one slide."""
        ocr_texts = []

        for shape in slide.shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                self.stats["ocr_attempts"] += 1
                try:
                    image_bytes = shape.image.blob
                    img = Image.open(io.BytesIO(image_bytes))
                    text = pytesseract.image_to_string(img)
                    if text.strip():
                        ocr_texts.append(text)
                        self.stats["ocr_successes"] += 1
                except Exception as img_e:
                    logger.warning(f"Could not OCR image: {exception_text(img_e)}")

        return ocr_texts

    def _extract_xlsx(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Render each sheet of a workbook as a text table, one segment per sheet."""
        segments = []

        try:
            xls = pd.ExcelFile(file_path)
            for sheet_name in xls.sheet_names:
                try:
                    df = pd.read_excel(xls, sheet_name=sheet_name, engine="openpyxl")
                    if not df.empty:
                        sheet_text = df.to_string(index=False, na_rep="NaN")
                    else:
                        sheet_text = f"Sheet '{sheet_name}' is empty."

                    segments.append(
                        {
                            "text": sheet_text,
                            "metadata": {
                                "filename": filename,
                                "sheet": sheet_name,
                                "type": "xlsx",
                            },
                        }
                    )
                except Exception as sheet_e:
                    logger.warning(
                        f"Error reading sheet '{sheet_name}' from {filename}: {exception_text(sheet_e)}"
                    )
        except Exception as e:
            logger.error(f"XLSX processing error for {filename}: {exception_text(e)}")
            raise

        return segments

    def _extract_text(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Read a plain-text file (txt, csv, sql) as one segment."""
        segments = []

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception:
            try:
                with open(file_path, "rb") as f_bin:
                    text = f_bin.read().decode("latin-1", errors="replace")
            except Exception as e:
                logger.error(
                    f"Text file processing error for {filename}: {exception_text(e)}"
                )
                raise

        if text.strip():
            segments.append(
                {
                    "text": text,
                    "metadata": {
                        "filename": filename,
                        "type": os.path.splitext(filename)[1].lower(),
                    },
                }
            )

        return segments

    def split_text(
        self,
        text: str,
        max_chars: Optional[int] = None,
        *,
        strategy: Optional[str | ChunkingStrategy] = None,
    ) -> List[str]:
        """Split text with a named or custom chunking strategy."""

        max_chars = max_chars or self.max_chunk_chars
        chunker = (
            resolve_chunking_strategy(strategy)
            if strategy is not None
            else self.chunking_strategy
        )
        logger.debug(
            "Splitting text (length %d) with strategy=%s, max_chars=%d",
            len(text),
            getattr(chunker, "name", type(chunker).__name__),
            max_chars,
        )
        result = chunker.split_text(text, max_chars=max_chars)
        self.stats["total_chunks"] += len(result)
        logger.debug("Text split into %d chunks", len(result))
        return result

    def split_text_semantic(
        self, text: str, max_chars: Optional[int] = None
    ) -> List[str]:
        """Alias for split_text with the semantic strategy."""

        return self.split_text(text, max_chars=max_chars, strategy="semantic")

    def load_documents_from_folder(
        self,
        folder_path: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> List[Document]:
        """Process every supported file under a folder into chunk Documents.

        Each chunk's source label starts with the file's path relative to
        the folder, with forward slashes (sub/notes.pdf - Page 3 (Chunk 2)),
        so same-named files in different folders stay distinct; filename
        stays the plain file name. progress_callback, when given, receives
        (fraction_done, status_text) once per file and once at completion.
        """

        folder_path = folder_path or self.files_directory
        logger.info(f"Loading documents from folder: {folder_path}")

        all_docs: List[Document] = []
        total_size_bytes = 0

        paths = self._find_supported_files(folder_path)
        for p in paths:
            try:
                total_size_bytes += os.path.getsize(p)
            except OSError as e:
                logger.warning(f"Could not get size of {p}: {exception_text(e)}")

        if not paths:
            logger.warning("No supported files found in the document directory.")
            if progress_callback:
                progress_callback(1.0, "No files found")
            return []

        logger.info(
            f"Found {len(paths)} files to process, total size {total_size_bytes / 1e6:.2f} MB"
        )

        progressed = 0

        def load_one(p: str) -> List[Document]:
            nonlocal progressed
            progressed += 1
            i = progressed
            logger.info(f"Processing file {i}/{len(paths)}: {p}")
            if progress_callback:
                progress_callback(
                    i / len(paths), f"Processing {os.path.basename(p)}..."
                )
            return _labelled_from_folder(self.process_file(p), p, folder_path)

        for docs in self._map_files_guarding_missing_extras(paths, load_one):
            all_docs.extend(docs)

        logger.info(f"Loaded {len(all_docs)} chunks as Document objects")
        if progress_callback:
            progress_callback(1.0, f"Completed: {len(all_docs)} chunks loaded")
        return all_docs

    def process_file(self, file_path: str) -> List[Document]:
        """Extract and chunk one file into Document objects.

        Each Document holds one chunk as page_content, with metadata that
        traces it back to the file, page or slide or sheet, segment, and
        chunk it came from.
        """
        documents: List[Document] = []

        segments = self.extract_text_with_fallback(file_path)
        for seg_idx, seg in enumerate(segments):
            txt = seg["text"].strip()
            if not txt:
                continue

            seg_chunks = self.split_text(txt)
            for chunk_idx, chunk in enumerate(seg_chunks):
                meta = dict(seg.get("metadata", {}))
                meta["segment_index"] = seg_idx
                meta["chunk_index"] = chunk_idx
                # Human-readable source label for citations, such as
                # notes.pdf - Page 3 (Chunk 2).
                src_label = meta.get("filename", "unknown")
                for key in ["page", "slide", "sheet"]:
                    if key in meta:
                        src_label += f" - {key.title()} {meta[key]}"
                if len(segments) > 1:
                    src_label += f" (Segment {seg_idx + 1})"
                if len(seg_chunks) > 1:
                    src_label += f" (Chunk {chunk_idx + 1})"
                meta["source"] = src_label

                documents.append(Document(page_content=chunk, metadata=meta))

        self.stats["total_chunks"] += len(documents)
        return documents

    def read_file_text(self, file_path: str) -> str:
        """Read one file's full text without chunking.

        Extraction runs through the same extractor stack as process_file,
        but the segments are joined instead of split into RAG-sized
        chunks; prompt construction wants the file as one plain-text
        block. Returns an empty string when the file yields no content.
        Raises MissingExtraError when the file's extractor needs an optional
        extra that is not installed; callers walking a folder get the
        skip-and-continue treatment from load_whole_documents instead.
        """
        segments = self.extract_text_with_fallback(file_path)
        texts = (seg["text"].strip() for seg in segments)
        return "\n".join(text for text in texts if text)

    def load_whole_documents(self, folder_path: Optional[str] = None) -> List[Document]:
        """Load each supported file in a folder as one whole Document.

        The counterpart of load_documents_from_folder for consumers that
        judge a file whole and key their output by file, such as graders:
        one Document per file, full text as page_content, and the file's
        path relative to the folder, with forward slashes (sub/beta.txt), as
        the source, so same-named files in different folders stay distinct.
        Files that yield no content are skipped,
        as are files whose extractor needs an optional extra that is not
        installed; distinct install guidance is logged after the walk.
        """
        folder_path = folder_path or self.files_directory

        def read_one(path: str) -> Optional[Document]:
            text = self.read_file_text(path)
            if not text:
                return None
            return Document(
                page_content=text,
                metadata={"source": _folder_relative(path, folder_path)},
            )

        maybe_docs = self._map_files_guarding_missing_extras(
            self._find_supported_files(folder_path), read_one
        )
        return [doc for doc in maybe_docs if doc is not None]

    def _map_files_guarding_missing_extras(
        self, paths: List[str], per_file: Callable[[str], _T]
    ) -> Iterator[_T]:
        """Yield per_file(path) for each path, skipping files whose extractor
        raises the deliberate MissingExtraError signal.

        Yields incrementally so a caller can stream results into its own
        accumulator without a second full copy of the corpus held at once.
        One file needing a missing extra must not lose the corpus: each
        skipped file is logged and counted in stats under
        files_skipped_missing_deps, and every distinct install guidance
        is logged once after the walk. This is the single home of the
        skip policy for every folder-walking loader.
        """
        skipped = 0
        guidance: set[str] = set()
        for path in paths:
            try:
                result = per_file(path)
            except MissingExtraError as e:
                skipped += 1
                guidance.add(exception_text(e))
                self.stats["files_skipped_missing_deps"] += 1
                logger.warning(f"Skipping {path}: {exception_text(e)}")
                continue
            yield result
        if skipped:
            logger.warning(
                f"Skipped {skipped} file(s) because an optional dependency "
                f"is not installed:"
            )
            for message in sorted(guidance):
                logger.warning(message)

    def _find_supported_files(self, folder_path: str) -> List[str]:
        """Walk a folder and return paths with supported extensions."""
        paths: List[str] = []
        for root, _, files in os.walk(folder_path):
            for f_name in files:
                ext = os.path.splitext(f_name)[1].lower()
                if ext in self.supported_extensions:
                    paths.append(os.path.join(root, f_name))
        return paths

    def get_stats(self) -> Dict[str, Any]:
        """Return a copy of the processing counters."""
        return self.stats.copy()

    def reset_stats(self) -> None:
        """Reset processing statistics"""
        self.stats = {
            "files_processed": 0,
            "extraction_errors": 0,
            "files_skipped_missing_deps": 0,
            "total_chunks": 0,
            "ocr_attempts": 0,
            "ocr_successes": 0,
        }


def _folder_relative(path: str, folder_path: str) -> str:
    """The path of a file found under folder_path, relative to it, with forward slashes."""
    return os.path.relpath(path, folder_path).replace(os.sep, "/")


def _labelled_from_folder(
    documents: List[Document], path: str, folder_path: str
) -> List[Document]:
    """Start each chunk's source label with the file's folder-relative path.

    process_file starts the label with the file name its extractor
    recorded; a label that does is given the relative path in its place,
    and any other label is left as it is.
    """
    name = os.path.basename(path)
    relative = _folder_relative(path, folder_path)
    for doc in documents:
        label = doc.metadata.get("source")
        if (
            doc.metadata.get("filename") == name
            and type(label) is str
            and label.startswith(name)
        ):
            doc.metadata["source"] = relative + label[len(name) :]
    return documents
