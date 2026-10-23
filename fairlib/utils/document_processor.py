# <NOT_REVIEWED>
"""Text extraction, optional OCR, and chunking for files fed into RAG ingestion."""

import base64
import codecs
import errno
import io
import os
import zipfile
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Set,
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

from fairlib.core.config import settings
from fairlib.core.config_schemas import RAGSystemSettings
from fairlib.core.errors import DocumentProcessingError
from fairlib.core.limits import (
    exact_bytes,
    exact_isinstance,
    exact_str,
    exception_text,
    exception_type_name,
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

logger = get_logger(__name__)

# The raster image formats OCR reads: each file extension and the format it
# names. This rule decides which images are OCR candidates from the format
# their name carries, before anything opens them, the way a folder walk
# decides what is a document by extension. It serves both the images embedded
# in DOCX and PPTX files and the image files read as documents when enable_ocr
# is on. A vector image (EMF, WMF, SVG) or any other format is not an OCR
# candidate and is passed over.
_RASTER_IMAGE_FORMATS: Mapping[str, str] = {
    ".bmp": "bmp",
    ".dib": "bmp",
    ".gif": "gif",
    ".jfif": "jpeg",
    ".jpe": "jpeg",
    ".jpeg": "jpeg",
    ".jpg": "jpeg",
    ".png": "png",
    ".tif": "tiff",
    ".tiff": "tiff",
    ".webp": "webp",
}


@runtime_checkable
class _HasText(Protocol):
    """A slide shape that exposes its text, as autoshapes and placeholders do."""

    @property
    def text(self) -> str: ...


class DocumentProcessor:
    """Extract text from supported file types and split it into Document chunks.

    Defaults come from the rag_system section of the global settings; an
    explicit config dict overrides them key by key. Constructing a processor
    touches no files: files_directory is created by save_uploaded_file on its
    first write.

    The documents are the files whose extension is in supported_extensions.
    Plain-text files (txt, csv, sql, md, and any other extension without an
    extractor of its own) are read as strict UTF-8, a leading byte-order mark
    dropped; a file that is not UTF-8 raises.

    With enable_ocr on, OCR reads the text of images: a PDF page with no text
    layer, the images embedded in a DOCX or PPTX, and an image file, which is
    then a document whatever supported_extensions says (with OCR off it is
    not one), every frame of a multi-page TIFF or animated GIF read as its
    own page. An image is an OCR candidate when its name carries a raster
    format (PNG, JPEG, GIF, BMP, TIFF or WebP), decided before anything opens
    it; a vector image such as EMF, WMF or SVG is passed over, not an error.
    A candidate that cannot be opened or OCR'd raises, and one OCR reads no
    text from is an empty image, not a failure. get_stats counts each image
    handed to OCR (a PDF page, an embedded image, an image file) in
    ocr_attempts, and each of those OCR read without failing, text or none,
    in ocr_successes.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Set up paths, chunking, and OCR options.

        Args:
            config: Optional overrides for files_directory, supported_extensions,
                max_chunk_chars, chunking_strategy, enable_ocr, ocr_dpi, and
                ocr_grayscale.
        """
        self.config = config or {}

        # A settings file may set rag_system to null; that reads as the
        # schema's defaults, so the schema stays the one source of each one.
        rag_config = settings.rag_system or RAGSystemSettings()
        processing = rag_config.document_processing

        self.files_directory: str = self.config.get(
            "files_directory", rag_config.paths.files_directory
        )
        self.supported_extensions = self.config.get(
            "supported_extensions", set(processing.supported_extensions)
        )
        self.max_chunk_chars: int = self.config.get(
            "max_chunk_chars", processing.max_chunk_chars
        )
        # Upload size cap in megabytes (limits.documents.max_upload_mb); kept
        # in bytes for the comparisons below. 0 means unlimited.
        max_upload_mb = self.config.get(
            "max_upload_mb", limit_float("limits", "documents", "max_upload_mb")
        )
        self.max_upload_bytes = int(float(max_upload_mb) * 1024 * 1024)
        self.enable_ocr = self.config.get("enable_ocr", processing.enable_ocr)
        self.ocr_dpi = self.config.get("ocr_dpi", processing.ocr_dpi)
        self.ocr_grayscale = self.config.get("ocr_grayscale", True)
        self.chunking_strategy: ChunkingStrategy = resolve_chunking_strategy(
            self.config.get(
                "chunking_strategy", self.config.get("chunking", "semantic")
            )
        )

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
            "total_chunks": 0,
            "ocr_attempts": 0,
            "ocr_successes": 0,
        }

        logger.info(
            f"DocumentProcessor initialized with directory: {self.files_directory}"
        )

    def save_uploaded_file(self, file_data: Dict[str, Any]) -> str:
        """Write an uploaded file into the files directory, creating it if missing.

        Args:
            file_data: Mapping with a 'name' key and the payload under
                'content' or 'data', as raw bytes or a base64 string.

        Returns:
            Path to the saved file.

        Raises:
            DocumentProcessingError: If the name is unsafe, or the payload is
                neither bytes nor valid base64, or it exceeds the upload cap.
            OSError: A filesystem error such as PermissionError or
                NotADirectoryError when the files directory cannot be
                created or the file cannot be written.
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

        # The files directory is created here, on the first write, so a
        # processor built only to read files leaves the filesystem untouched.
        os.makedirs(base_dir, exist_ok=True)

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

    def extract_segments(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract a file's text segments, dispatching on its extension.

        A file is read completely or not at all: when any part of it fails,
        a page whose OCR fails, an embedded image that cannot be OCR'd, or a
        workbook sheet that cannot be read, the whole file raises and no
        shortened text is returned.

        Args:
            file_path: Path to the file to process.

        Returns:
            Dicts with 'text' and 'metadata' keys, one per page, slide,
            sheet, or whole file.

        Raises:
            FileNotFoundError: If the file does not exist.
            PermissionError: If the file cannot be opened for reading.
            IsADirectoryError: If the path names a folder.
            DocumentProcessingError: If the file's extension is not a document
                extension (one in supported_extensions, or an image file with
                enable_ocr on), or the file opens but it or one of its parts
                cannot be extracted, as on a corrupt file or a text file that
                is not UTF-8; it names the file, and the part when one failed,
                and chains the extractor's exception as its cause.
            MissingExtraError: If the file's extractor needs an optional
                extra that is not installed.
        """
        logger.info(f"Extracting text from: {file_path}")

        filename = os.path.basename(file_path)
        ext = os.path.splitext(file_path)[1].lower()

        # Opening the file first makes a missing, unreadable or folder path
        # raise its own filesystem error, whatever the extension; some
        # extractor libraries would report it in their own terms instead.
        with open(file_path, "rb"):
            pass

        # A file named explicitly is one the caller expects text from, so an
        # extension that is not a document is a refusal, not an empty document.
        document_extensions = self._document_extensions()
        if ext not in document_extensions:
            if ext in _RASTER_IMAGE_FORMATS:
                raise DocumentProcessingError(
                    f"Cannot read {file_path!r}: it is an image file, whose text "
                    f"is read only by OCR, and enable_ocr is off."
                )
            raise DocumentProcessingError(
                f"Cannot read {file_path!r}: the extension {ext!r} is not one of "
                f"the supported extensions {sorted(document_extensions)}."
            )

        extraction_methods = {
            ".pdf": self._extract_pdf,
            ".docx": self._extract_docx,
            ".pptx": self._extract_pptx,
            ".xlsx": self._extract_xlsx,
            ".txt": self._extract_text,
            ".csv": self._extract_text,
            ".sql": self._extract_text,
        }
        for image_ext in _RASTER_IMAGE_FORMATS:
            extraction_methods[image_ext] = self._extract_image

        method = extraction_methods.get(ext, self._extract_text)

        try:
            segments = method(file_path, filename)
        except (MissingExtraError, DocumentProcessingError):
            # A missing optional dependency is an install problem, not a bad
            # file, so the missing-extra guidance reaches the caller as it is;
            # a DocumentProcessingError already names the file and the part
            # that failed. Only the deliberate missing-extra signal passes; an
            # unrelated ImportError from inside an extractor library is an
            # extraction failure below.
            raise
        except Exception as e:
            # The file opened, so whatever the extractor library raised is a
            # failure to extract this file. Its text is rendered through the
            # bounded helpers, since a third-party message is not trusted.
            raise DocumentProcessingError(
                f"Could not extract text from {file_path!r}: "
                f"{exception_type_name(e)}: {exception_text(e)}"
            ) from e
        self.stats["files_processed"] += 1
        return segments

    def _document_extensions(self) -> Set[str]:
        """The extensions read as documents, decided here for every reader.

        They are supported_extensions, with the image files added when
        enable_ocr is on. An image file's text is read only by OCR, so with
        OCR off it is not a document even when supported_extensions lists it.
        """
        extensions = set(self.supported_extensions) - _RASTER_IMAGE_FORMATS.keys()
        if self.enable_ocr:
            extensions |= _RASTER_IMAGE_FORMATS.keys()
        return extensions

    def _extract_image(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Read the text of an image file by OCR, one segment per frame.

        Every frame is read, in order, so a multi-page TIFF or an animated GIF
        is read completely. Each frame is a page, numbered from 1 in the
        segment metadata as a PDF page is, and counts as one OCR attempt. The
        segment type is the format the file's extension names, such as jpeg
        for a .jpg file. A frame that cannot be read or OCR'd, including when
        the tesseract binary is not installed, raises DocumentProcessingError
        naming the page and the file; a frame OCR reads no text from gives no
        segment.
        """
        if not PDF_LIBS_AVAILABLE:
            missing_extra_error(
                extra="documents",
                purpose="image OCR (DocumentProcessor)",
                package="pdfplumber, pdf2image, pytesseract",
            )
        image_type = _RASTER_IMAGE_FORMATS[os.path.splitext(filename)[1].lower()]
        segments = []

        with Image.open(file_path) as img:
            # Pillow gives an image of several frames an n_frames count; a
            # format that holds one image has none.
            frame_count = getattr(img, "n_frames", 1)
            for frame_index in range(frame_count):
                self.stats["ocr_attempts"] += 1
                try:
                    img.seek(frame_index)
                    text = pytesseract.image_to_string(img)
                except Exception as e:
                    raise _part_error(
                        f"page {frame_index + 1} of {file_path!r}", e
                    ) from e
                self.stats["ocr_successes"] += 1

                if text.strip():
                    segments.append(
                        {
                            "text": text,
                            "metadata": {
                                "filename": filename,
                                "page": frame_index + 1,
                                "type": image_type,
                            },
                        }
                    )

        return segments

    def _extract_pdf(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Extract text per PDF page, using OCR on pages that have no text layer."""
        if not PDF_LIBS_AVAILABLE:
            missing_extra_error(
                extra="documents",
                purpose="PDF ingestion (DocumentProcessor)",
                package="pdfplumber, pdf2image, pytesseract",
            )

        segments = []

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

        return segments

    def _ocr_pdf_page(self, file_path: str, page_index: int) -> str:
        """Rasterize one PDF page and return the text tesseract reads from it.

        A page that cannot be rasterized or OCR'd, including when the poppler
        or tesseract binary is not installed, raises DocumentProcessingError
        naming the page and the file, with the failure as its cause.
        """
        self.stats["ocr_attempts"] += 1
        part = f"page {page_index + 1} of {file_path!r}"
        try:
            imgs = convert_from_path(
                file_path,
                dpi=self.ocr_dpi,
                first_page=page_index + 1,
                last_page=page_index + 1,
                grayscale=self.ocr_grayscale,
            )
        except Exception as e:
            raise _part_error(part, e) from e
        if not imgs:
            raise DocumentProcessingError(
                f"Could not read {part}: the page rasterized to no image."
            )
        try:
            text = pytesseract.image_to_string(imgs[0])
        except Exception as e:
            raise _part_error(part, e) from e
        self.stats["ocr_successes"] += 1
        return text

    def _extract_docx(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Extract paragraph text from a DOCX file, plus OCR text from its images when enabled."""
        segments = []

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

        return segments

    def _extract_docx_images(self, file_path: str) -> List[str]:
        """OCR the raster images under word/media/ in the DOCX archive.

        A member is an OCR candidate when its name carries a raster format,
        decided before it is opened; a vector image such as EMF, WMF or SVG
        is passed over. A candidate that cannot be opened or OCR'd raises
        DocumentProcessingError naming the member and the file, as does an
        archive that cannot be opened.
        """
        ocr_texts = []

        try:
            z_docx = zipfile.ZipFile(file_path)
        except Exception as e:
            raise _part_error(f"the images of {file_path!r}", e) from e
        with z_docx:
            for name in z_docx.namelist():
                if not name.startswith("word/media/"):
                    continue
                if not _is_raster_image(name):
                    continue
                self.stats["ocr_attempts"] += 1
                try:
                    img = Image.open(io.BytesIO(z_docx.read(name)))
                    text = pytesseract.image_to_string(img)
                except Exception as e:
                    raise _part_error(f"image {name!r} of {file_path!r}", e) from e
                self.stats["ocr_successes"] += 1
                if text.strip():
                    ocr_texts.append(text)

        return ocr_texts

    def _extract_pptx(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Extract text per slide from its shapes, plus OCR text from pictures when enabled."""
        segments = []

        prs = Presentation(file_path)
        for slide_index, slide in enumerate(prs.slides):
            slide_text_parts = []

            for shape in slide.shapes:
                if isinstance(shape, _HasText) and shape.text:
                    slide_text_parts.append(shape.text.strip())

            if self.enable_ocr and pytesseract:
                ocr_texts = self._extract_pptx_slide_images(
                    slide, f"slide {slide_index + 1} of {file_path!r}"
                )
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

        return segments

    def _extract_pptx_slide_images(self, slide, part: str) -> List[str]:
        """OCR the raster picture shapes on one slide.

        A picture is an OCR candidate when its name carries a raster format,
        decided before it is opened; a vector picture such as EMF or WMF is
        passed over. A candidate that cannot be opened or OCR'd raises
        DocumentProcessingError naming the slide, given as part.
        """
        ocr_texts = []

        for shape in slide.shapes:
            if shape.shape_type != MSO_SHAPE_TYPE.PICTURE:
                continue
            try:
                image = shape.image
            except Exception as e:
                raise _part_error(f"a picture on {part}", e) from e
            # A picture read from a presentation file is named after the
            # media part that stores it, such as image.emf, so its name
            # carries its format.
            if not _is_raster_image(image.filename or ""):
                continue
            self.stats["ocr_attempts"] += 1
            try:
                img = Image.open(io.BytesIO(image.blob))
                text = pytesseract.image_to_string(img)
            except Exception as e:
                raise _part_error(f"a picture on {part}", e) from e
            self.stats["ocr_successes"] += 1
            if text.strip():
                ocr_texts.append(text)

        return ocr_texts

    def _extract_xlsx(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Render each sheet of a workbook as a text table, one segment per sheet."""
        segments = []

        xls = pd.ExcelFile(file_path)
        for sheet_name in xls.sheet_names:
            try:
                df = pd.read_excel(xls, sheet_name=sheet_name, engine="openpyxl")
            except Exception as e:
                raise _part_error(f"sheet {sheet_name!r} of {file_path!r}", e) from e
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

        return segments

    def _extract_text(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Read a plain-text file (txt, csv, sql, md) as one segment of strict UTF-8.

        A leading byte-order mark, as Excel writes before a CSV, is dropped,
        and line endings read as newlines. A file that is not UTF-8 raises
        DocumentProcessingError naming the file and the byte offset of the
        first byte that does not decode, with the decode error as its cause.
        """
        segments = []

        with open(file_path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            # The codec counts from after a byte-order mark, so the offset in
            # the file adds the mark back.
            bom = len(codecs.BOM_UTF8) if raw.startswith(codecs.BOM_UTF8) else 0
            raise DocumentProcessingError(
                f"Could not read {file_path!r}: it is not UTF-8 text; the first "
                f"byte that does not decode is at offset {bom + e.start}. Save "
                f"the file as UTF-8 to read it. "
                f"{exception_type_name(e)}: {exception_text(e)}"
            ) from e
        text = text.replace("\r\n", "\n").replace("\r", "\n")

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
        folder_path defaults to files_directory; a folder that does not exist
        raises FileNotFoundError rather than reading as an empty corpus.

        The walk reads only files with a document extension (one in
        supported_extensions, or an image file with enable_ocr on); any
        other file in the folder is not a document and is passed over
        unread. A supported file that cannot be read, including one whose
        extractor needs an optional extra that is not installed, stops the
        load with the error process_file raises for it, so a partial corpus
        never reads as a whole one.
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

        for i, p in enumerate(paths, start=1):
            logger.info(f"Processing file {i}/{len(paths)}: {p}")
            if progress_callback:
                progress_callback(
                    i / len(paths), f"Processing {os.path.basename(p)}..."
                )
            all_docs.extend(_labelled_from_folder(self.process_file(p), p, folder_path))

        logger.info(f"Loaded {len(all_docs)} chunks as Document objects")
        if progress_callback:
            progress_callback(1.0, f"Completed: {len(all_docs)} chunks loaded")
        return all_docs

    def process_file(self, file_path: str) -> List[Document]:
        """Extract and chunk one file into Document objects.

        Each Document holds one chunk as page_content, with metadata that
        traces it back to the file, page or slide or sheet, segment, and
        chunk it came from. A file that yields no text gives an empty list.

        Raises:
            FileNotFoundError, PermissionError, IsADirectoryError,
                DocumentProcessingError, MissingExtraError: As
                extract_segments raises them.
        """
        documents: List[Document] = []

        segments = self.extract_segments(file_path)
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

        return documents

    def read_file_text(self, file_path: str) -> str:
        """Read one file's full text without chunking.

        Extraction runs through the same extractor stack as process_file,
        but the segments are joined instead of split into RAG-sized
        chunks; prompt construction wants the file as one plain-text
        block. Returns an empty string when the file yields no text.

        Raises:
            FileNotFoundError: If the file does not exist.
            PermissionError: If the file cannot be opened for reading.
            IsADirectoryError: If the path names a folder.
            DocumentProcessingError: If the file's extension is not a
                document extension, or the file or one of its parts cannot be
                extracted, as on a corrupt file or a text file that is not
                UTF-8.
            MissingExtraError: If the file's extractor needs an optional
                extra that is not installed.
        """
        segments = self.extract_segments(file_path)
        texts = (seg["text"].strip() for seg in segments)
        return "\n".join(text for text in texts if text)

    def load_whole_documents(self, folder_path: Optional[str] = None) -> List[Document]:
        """Load each supported file in a folder as one whole Document.

        The counterpart of load_documents_from_folder for consumers that
        judge a file whole and key their output by file, such as graders:
        one Document per file, full text as page_content, and the file's
        path relative to the folder, with forward slashes (sub/beta.txt), as
        the source, so same-named files in different folders stay distinct.
        A file that yields no text gives no Document. The walk reads only
        files with a document extension (one in supported_extensions, or an
        image file with enable_ocr on); any other file in the folder is not
        a document and is passed over unread. A supported
        file that cannot be read, including one whose extractor needs an
        optional extra that is not installed, stops the load with the error
        read_file_text raises for it, so a partial corpus never reads as a
        whole one. folder_path defaults to files_directory; a folder that
        does not exist raises FileNotFoundError rather than reading as an
        empty corpus.
        """
        folder_path = folder_path or self.files_directory

        documents: List[Document] = []
        for path in self._find_supported_files(folder_path):
            text = self.read_file_text(path)
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": _folder_relative(path, folder_path)},
                    )
                )
        return documents

    def _find_supported_files(self, folder_path: str) -> List[str]:
        """Walk a folder and return the paths with a document extension.

        The walk keeps the files whose extension _document_extensions
        returns; a file with any other extension is left out, unread. Raises
        FileNotFoundError when folder_path is not an existing folder,
        since os.walk would otherwise yield nothing and the missing folder
        would read as an empty one.
        """
        if not os.path.isdir(folder_path):
            raise FileNotFoundError(
                errno.ENOENT, "Document folder not found", folder_path
            )
        document_extensions = self._document_extensions()
        paths: List[str] = []
        for root, _, files in os.walk(folder_path):
            for f_name in files:
                ext = os.path.splitext(f_name)[1].lower()
                if ext in document_extensions:
                    paths.append(os.path.join(root, f_name))
        return paths

    def get_stats(self) -> Dict[str, Any]:
        """Return a copy of the processing counters."""
        return self.stats.copy()

    def reset_stats(self) -> None:
        """Reset processing statistics"""
        self.stats = {
            "files_processed": 0,
            "total_chunks": 0,
            "ocr_attempts": 0,
            "ocr_successes": 0,
        }


def _part_error(part: str, cause: BaseException) -> DocumentProcessingError:
    """The error for one part of a file, such as a page or a sheet, that could not be read.

    The cause's text is rendered through the bounded helpers, since a
    third-party message is not trusted.
    """
    return DocumentProcessingError(
        f"Could not read {part}: {exception_type_name(cause)}: {exception_text(cause)}"
    )


def _is_raster_image(name: str) -> bool:
    """Whether an image's name carries a raster format, which makes it an OCR candidate."""
    return os.path.splitext(name)[1].lower() in _RASTER_IMAGE_FORMATS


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
