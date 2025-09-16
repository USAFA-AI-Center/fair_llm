"""
Document Processor
"""

"""
Document Processor
"""

# TODO:: could live in utils for now, once vector store is integrated into framwork make sure no redundancies exist here

import os
import io
import zipfile
import re
from typing import List, Dict, Any
from PIL import Image
import traceback

# Fallback to latin-1

try:
    import streamlit as st

    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False

    # Create a mock st object for when streamlit is not available
    class MockStreamlit:
        def error(self, message):
            print(f"ERROR: {message}")

        def warning(self, message):
            print(f"WARNING: {message}")

        def info(self, message):
            print(f"INFO: {message}")

    st = MockStreamlit()

# Conditional import for PDF processing libraries
try:
    import pdfplumber
    from pdf2image import convert_from_path
    import pytesseract  # pytesseract is used if pdf2image is available

    PDF_LIBS_AVAILABLE = True
except ImportError:
    PDF_LIBS_AVAILABLE = False
    pdfplumber, convert_from_path, pytesseract = None, None, None

# Conditional import for DOCX processing
try:
    import docx

    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    docx = None

# Conditional import for PPTX processing
try:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False
    Presentation, MSO_SHAPE_TYPE = None, None

import pandas as pd
import openpyxl  # For .xlsx file handling with pandas

import logging
from fairlib.core.config import settings

# Set up logging
logger = logging.getLogger(__name__)


def log_message(message: str, level: str = "info"):
    """Log a message with the specified level."""
    if level == "error":
        logger.error(message)
    elif level == "warning":
        logger.warning(message)
    else:
        logger.info(message)

        # Ensure files directory exists


def ensure_files_directory_exists() -> None:
    """Ensure the files directory exists"""
    os.makedirs(settings.rag_system.paths.files_directory, exist_ok=True)


def save_uploaded_file(uploaded_file) -> str:
    # Ensure directory exists (might be redundant if called after ensure_files_directory_exists)
    os.makedirs(settings.rag_system.paths.files_directory, exist_ok=True)
    file_path = os.path.join(settings.rag_system.paths.files_directory, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    log_message(f"Saved uploaded file to {file_path}")
    return file_path


def extract_text_with_fallback(file_path: str) -> List[Dict[str, Any]]:
    """
    Extract text from various file formats

    Args:
        file_path: Path to the file to process

    Returns:
        List of segments with text and metadata
    """
    log_message(f"Extracting text from: {file_path}")

    """Extract text from DOCX files"""
    """Extract text from PPTX files"""
    """Extract text from XLSX files"""
    """Extract text from plain text files (txt, csv, sql, etc.)"""

    segments = []
    filename = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    ocr_available = PDF_LIBS_AVAILABLE  # Relies on pytesseract being available too

    if ext == ".pdf":
        if not PDF_LIBS_AVAILABLE:
            logger.warning(
                "PDF processing libraries (pdfplumber, pdf2image, pytesseract) not available. Skipping PDF."
            )
            return segments
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_index, page in enumerate(pdf.pages):
                    text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""

                    # Try OCR if no text found and OCR is enabled

                    if not text.strip() and ocr_available:
                        try:
                            # Mark OCR attempt
                            ocr_attempted = True
                            # Extract text from images if OCR is enabled

                            if pytesseract:
                                imgs = convert_from_path(
                                    file_path,
                                    dpi=200,
                                    first_page=page_index + 1,
                                    last_page=page_index + 1,
                                    grayscale=True,
                                )
                                if imgs:
                                    text = pytesseract.image_to_string(imgs[0])
                                    ocr_success = True
                            else:
                                logger.warning(
                                    f"Pytesseract not available for OCR on page {page_index+1} of {filename}"
                                )
                                ocr_success = False
                        except Exception as ocr_e:
                            logger.warning(
                                f"OCR failed for page {page_index+1} of {filename}: {ocr_e}"
                            )
                            ocr_success = False
                    else:
                        ocr_attempted = False
                        ocr_success = False
                    metadata = {"filename": filename, "page": page_index + 1}
                    if ocr_attempted:
                        metadata["ocr_attempt"] = True
                    if ocr_success:
                        metadata["ocr_success"] = True
                    
                    segments.append(
                        {
                            "text": text,
                            "metadata": metadata,
                        }
                    )
        except Exception as e:
            if STREAMLIT_AVAILABLE:
                st.error(f"Error processing PDF {filename}: {e}")
            logger.error(
                f"PDF processing error for {filename}: {traceback.format_exc()}"
            )

    elif ext == ".docx":
        if not DOCX_AVAILABLE:
            logger.warning(
                "DOCX processing library (python-docx) not available. Skipping DOCX."
            )
            return segments
        try:
            doc = docx.Document(file_path)
            full_text_parts = [par.text for par in doc.paragraphs if par.text.strip()]
            if ocr_available and pytesseract:  # Check for pytesseract here too
                ocr_img_texts = []
                try:
                    with zipfile.ZipFile(file_path) as z_docx:
                        for name in z_docx.namelist():
                            if name.startswith("word/media/"):
                                try:
                                    img_bytes = z_docx.read(name)
                                    img = Image.open(io.BytesIO(img_bytes))
                                    ocr_img_texts.append(
                                        pytesseract.image_to_string(img)
                                    )
                                except Exception as img_e:
                                    logger.warning(
                                        f"Could not OCR image {name} in {filename}: {img_e}"
                                    )
                except Exception as zip_e:
                    logger.warning(
                        f"Could not process zip for docx images {filename}: {zip_e}"
                    )
                if ocr_img_texts:
                    full_text_parts.append(
                        "\n--- OCR Text from Images ---\n"
                        + "\n".join(filter(None, ocr_img_texts))
                    )
            segments.append(
                {"text": "\n".join(full_text_parts), "metadata": {"filename": filename}}
            )
        except Exception as e:
            if STREAMLIT_AVAILABLE:
                st.error(f"Error processing DOCX {filename}: {e}")
            logger.error(
                f"DOCX processing error for {filename}: {traceback.format_exc()}"
            )

    elif ext == ".pptx":
        if not PPTX_AVAILABLE:
            logger.warning(
                "PPTX processing library (python-pptx) not available. Skipping PPTX."
            )
            return segments
        try:
            prs = Presentation(file_path)
            for slide_index, slide in enumerate(prs.slides):
                slide_text_parts = []

                # Extract text from shapes

                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        slide_text_parts.append(shape.text.strip())

                if ocr_available and pytesseract:  # Check for pytesseract
                    ocr_img_texts = []
                    for shape in slide.shapes:
                        # Check if shape has shape_type attribute and is a picture
                        if hasattr(shape, 'shape_type') and shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                            try:
                                image_bytes = shape.image.blob
                                img = Image.open(io.BytesIO(image_bytes))
                                ocr_img_texts.append(pytesseract.image_to_string(img))
                            except Exception as img_e:
                                logger.warning(
                                    f"Could not OCR image on slide {slide_index+1} in {filename}: {img_e}"
                                )
                    if ocr_img_texts:
                        slide_text_parts.append(
                            "\n--- OCR Text from Images ---\n"
                            + "\n".join(filter(None, ocr_img_texts))
                        )
                segments.append(
                    {
                        "text": "\n".join(filter(None, slide_text_parts)),
                        "metadata": {"filename": filename, "slide": slide_index + 1},
                    }
                )
        except Exception as e:
            if STREAMLIT_AVAILABLE:
                st.error(f"Error processing PPTX {filename}: {e}")
            logger.error(
                f"PPTX processing error for {filename}: {traceback.format_exc()}"
            )

    elif ext == ".xlsx":
        try:
            xls = pd.ExcelFile(file_path)
            for sheet_name in xls.sheet_names:
                try:
                    df = pd.read_excel(xls, sheet_name=sheet_name, engine="openpyxl")
                    sheet_text = (
                        df.to_string(index=False, na_rep="NaN")
                        if not df.empty
                        else f"Sheet '{sheet_name}' is empty."
                    )
                    segments.append(
                        {
                            "text": sheet_text,
                            "metadata": {"filename": filename, "sheet": sheet_name},
                        }
                    )
                except Exception as sheet_e:
                    if STREAMLIT_AVAILABLE:
                        st.warning(
                            f"Could not read sheet '{sheet_name}' from {filename}: {sheet_e}"
                        )
                    logger.warning(
                        f"Error reading sheet '{sheet_name}' from {filename}: {sheet_e}"
                    )
        except Exception as e:
            if STREAMLIT_AVAILABLE:
                st.error(f"Error processing XLSX {filename}: {e}")
            logger.error(
                f"XLSX processing error for {filename}: {traceback.format_exc()}"
            )

    else:  # Handles .txt, .csv, .sql and any other as plain text
        try:
            # Try UTF-8 first
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception:
            try:
                with open(file_path, "rb") as f_bin:
                    text = f_bin.read().decode("latin-1", errors="replace")
            except Exception as e_bin:
                if STREAMLIT_AVAILABLE:
                    st.error(f"Error processing text file {filename}: {e_bin}")
                logger.error(f"Text file processing error for {filename}: {e_bin}")
                text = ""
        segments.append({"text": text, "metadata": {"filename": filename}})

    return [s for s in segments if s["text"] and s["text"].strip()]


def split_text_semantic(
    text: str, max_chars: int = None
) -> List[str]:
    if max_chars is None:
        max_chars = settings.rag_system.document_processing.max_chunk_chars
    log_message(
        f"Splitting text (length {len(text)}) semantically, max_chars {max_chars}."
    )

    def _split_by_delimiters(text_block, delimiters_regex):
        parts = re.split(delimiters_regex, text_block)
        result = []
        for i in range(0, len(parts), 2):
            part_text = parts[i]
            delimiter = parts[i + 1] if (i + 1 < len(parts) and parts[i + 1]) else ""
            if part_text or delimiter:
                result.append(part_text + delimiter)
        return [p.strip() for p in result if p.strip()]

        # Split into initial chunks (paragraphs and sentences)

    initial_chunks = []
    paragraphs = re.split(r"\n\s*\n+", text.strip())

    for para_idx, para in enumerate(paragraphs):
        if not para.strip():
            continue
        sentences = _split_by_delimiters(para, r"([.!?])\s+")
        initial_chunks.extend(sentences)

        # Combine into final chunks respecting max_chars

    final_chunks = []
    current_chunk = ""
    for chunk_part_idx, chunk_part in enumerate(initial_chunks):
        if not chunk_part:
            continue
        if len(current_chunk) + len(chunk_part) + 1 <= max_chars:
            current_chunk = (
                chunk_part if not current_chunk else current_chunk + " " + chunk_part
            )
        else:
            if current_chunk:
                final_chunks.append(current_chunk.strip())
            if len(chunk_part) > max_chars:
                log_message(
                    f"Semantic split: Hard splitting oversized chunk part (len {len(chunk_part)})."
                )
                for i in range(0, len(chunk_part), max_chars):
                    final_chunks.append(chunk_part[i : i + max_chars].strip())
                current_chunk = ""
            else:
                current_chunk = chunk_part
    if current_chunk:
        final_chunks.append(current_chunk.strip())

    result = [c for c in final_chunks if c]
    log_message(f"Text split into {len(result)} chunks.")
    return result


def load_documents_from_folder(
    folder_path: str, progress_bar=None, status_text=None
) -> (List[str], List[str]):
    import time  # Local import for this function

    log_message(f"Loading documents from folder: {folder_path}")
    all_chunks, all_sources = [], []
    total_size_bytes, paths = 0, []

    # Find all supported files

    for root, _, files in os.walk(folder_path):
        for f_name in files:
            ext = os.path.splitext(f_name)[1].lower()
            if ext in settings.rag_system.document_processing.supported_extensions:
                p = os.path.join(root, f_name)
                paths.append(p)
                try:
                    total_size_bytes += os.path.getsize(p)
                except OSError as e:
                    logger.warning(f"Could not get size of {p}: {e}")

    if not paths:
        log_message("No supported files found in the document directory.")
        if STREAMLIT_AVAILABLE:
            st.info("No supported files found in the document directory.")
        return [], []

    log_message(
        f"Found {len(paths)} files to process, total size {total_size_bytes/1e6:.2f} MB."
    )
    processed_bytes = 0

    if progress_bar:
        progress_bar.progress(0)
    if status_text:
        status_text.text("Starting document indexing...")

    start_time = time.time()

    for i, p in enumerate(paths):
        log_message(f"Processing file {i+1}/{len(paths)}: {p}")
        if status_text:
            status_text.text(
                f"Processing file {i+1}/{len(paths)}: {os.path.basename(p)}..."
            )
        segments = []
        try:
            segments = extract_text_with_fallback(p)
        except Exception as e:
            if STREAMLIT_AVAILABLE:
                st.error(f"Critical error processing {p}: {e}")
            logger.error(
                f"Critical file processing error for {p}: {traceback.format_exc()}"
            )

        for seg_idx, seg in enumerate(segments):
            txt = seg["text"].strip()
            if not txt:
                continue
            for chunk_idx, chunk in enumerate(split_text_semantic(txt)):
                all_chunks.append(chunk)

                # Build source identifier and metadata

                meta = seg["metadata"]
                src_name = os.path.basename(p)
                chunk_id_suffix = f" (Segment {seg_idx+1}, Chunk {chunk_idx+1})"
                page_info = meta.get("page", meta.get("slide", meta.get("sheet", "")))
                src_identifier = f"{src_name}"
                if page_info:
                    src_identifier += f" - {page_info}"
                src_identifier += chunk_id_suffix
                all_sources.append(src_identifier)

        try:
            processed_bytes += os.path.getsize(p)
        except OSError:
            pass

        fraction_processed = (i + 1) / len(paths)
        elapsed_time = time.time() - start_time
        eta_seconds = (
            (elapsed_time / fraction_processed * (1 - fraction_processed))
            if fraction_processed > 0 and fraction_processed < 1
            else 0
        )
        eta_h, rem_eta = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(rem_eta, 60)

        if progress_bar:
            progress_bar.progress(min(fraction_processed, 1.0))
        if status_text:
            status_text.text(
                f"Indexing {i+1}/{len(paths)} ({os.path.basename(p)}): "
                f"{processed_bytes/1e6:.2f}/{total_size_bytes/1e6:.2f}MB processed. "
                f"ETA: {int(eta_h)}h{int(eta_m)}m{int(eta_s)}s"
            )

    if status_text:
        status_text.text("Document indexing complete.")
    if progress_bar:
        progress_bar.progress(1.0)

    log_message(
        f"Loaded {len(all_chunks)} chunks from {len(set(all_sources))} effective sources."
    )
    return all_chunks, all_sources


class DocumentProcessor:
    """
    A class to process documents from various formats and convert them into Document objects.
    This class wraps the standalone functions in this module for easier use.
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize the DocumentProcessor.
        
        Args:
            config: Configuration dictionary. Currently supports:
                - files_directory: Directory to process files from
                - supported_extensions: Set of supported file extensions
                - max_chunk_chars: Maximum characters per chunk
                - enable_ocr: Whether to enable OCR processing
                - ocr_dpi: DPI for OCR processing
        """
        self.config = config or {}
        self.files_directory = self.config.get("files_directory", settings.rag_system.paths.files_directory)
        self.supported_extensions = self.config.get("supported_extensions", settings.rag_system.document_processing.supported_extensions)
        self.max_chunk_chars = self.config.get("max_chunk_chars", settings.rag_system.document_processing.max_chunk_chars)
        self.enable_ocr = self.config.get("enable_ocr", False)
        self.ocr_dpi = self.config.get("ocr_dpi", 150)
        
        # Initialize statistics
        self.stats = {
            "files_processed": 0,
            "total_chunks": 0,
            "ocr_attempts": 0,
            "ocr_successes": 0
        }
        
        # Ensure files directory exists
        os.makedirs(self.files_directory, exist_ok=True)
    
    def extract_text_from_file(self, file_path: str):
        """
        Extract text from a single file.
        
        Args:
            file_path: Path to the file to process
            
        Returns:
            List[Dict]: List of text segments with metadata
        """
        return extract_text_with_fallback(file_path)
    
    def split_text_semantic(self, text: str, max_chars: int = None):
        """
        Split text into semantic chunks.
        
        Args:
            text: Text to split
            max_chars: Maximum characters per chunk (uses self.max_chunk_chars if None)
            
        Returns:
            List[str]: List of text chunks
        """
        if max_chars is None:
            max_chars = self.max_chunk_chars
        chunks = split_text_semantic(text, max_chars)
        self.stats["total_chunks"] += len(chunks)
        return chunks
    
    def save_uploaded_file(self, uploaded_file):
        """
        Save an uploaded file to the files directory.
        
        Args:
            uploaded_file: Dictionary with 'name' and 'content' keys
                          content can be bytes or base64 string
            
        Returns:
            str: Path to the saved file
            
        Raises:
            ValueError: If content type is invalid or base64 is malformed
        """
        import base64
        
        # Ensure directory exists
        os.makedirs(self.files_directory, exist_ok=True)
        
        file_path = os.path.join(self.files_directory, uploaded_file["name"])
        
        content = uploaded_file["content"]
        
        # Handle different content types
        if isinstance(content, bytes):
            # Direct bytes
            with open(file_path, "wb") as f:
                f.write(content)
        elif isinstance(content, str):
            # Try to decode as base64
            try:
                decoded_content = base64.b64decode(content)
                with open(file_path, "wb") as f:
                    f.write(decoded_content)
            except Exception:
                raise ValueError("Invalid base64 content")
        else:
            raise ValueError("Content must be bytes or base64 string")
        
        log_message(f"Saved uploaded file to {file_path}")
        return file_path
    
    def extract_text_with_fallback(self, file_path: str):
        """
        Extract text from a file with fallback handling.
        
        Args:
            file_path: Path to the file to process
            
        Returns:
            List[Dict]: List of text segments with metadata
        """
        # Check if file extension is supported
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.supported_extensions:
            return []
        
        # Use the global function but with OCR settings from config
        segments = extract_text_with_fallback(file_path)
        
        # Update statistics
        if segments:
            self.stats["files_processed"] += 1
        
        # Count OCR attempts and successes from the segments
        for segment in segments:
            if "ocr_attempt" in segment.get("metadata", {}):
                self.stats["ocr_attempts"] += 1
            if "ocr_success" in segment.get("metadata", {}):
                self.stats["ocr_successes"] += 1
        
        return segments
    
    def process_file(self, file_path: str):
        """
        Process a single file and return Document objects.
        
        Args:
            file_path: Path to the file to process
            
        Returns:
            List[Document]: List of Document objects
        """
        from fairlib.core.types import Document
        
        segments = self.extract_text_with_fallback(file_path)
        documents = []
        
        for seg_idx, segment in enumerate(segments):
            text = segment["text"].strip()
            if not text:
                continue
                
            # Split into chunks
            chunks = self.split_text_semantic(text)
            
            for chunk_idx, chunk in enumerate(chunks):
                # Build metadata
                metadata = segment["metadata"].copy()
                metadata.update({
                    "segment_index": seg_idx,
                    "chunk_index": chunk_idx,
                    "source": file_path
                })
                
                # Create Document object
                doc = Document(
                    page_content=chunk,
                    metadata=metadata
                )
                documents.append(doc)
        
        return documents
    
    def get_stats(self):
        """
        Get processing statistics.
        
        Returns:
            dict: Statistics dictionary
        """
        return self.stats.copy()
    
    def load_documents_from_folder(self, folder_path: str = None, progress_callback=None):
        """
        Load documents from a folder and return them as Document objects.
        
        Args:
            folder_path: Path to the folder containing documents. If None, uses self.files_directory
            progress_callback: Optional callback function for progress updates
            
        Returns:
            List[Document]: List of Document objects
        """
        from fairlib.core.types import Document
        
        if folder_path is None:
            folder_path = self.files_directory
            
        # Find all supported files
        file_paths = []
        for root, _, files in os.walk(folder_path):
            for f_name in files:
                ext = os.path.splitext(f_name)[1].lower()
                if ext in self.supported_extensions:
                    file_paths.append(os.path.join(root, f_name))
        
        if not file_paths:
            return []
        
        all_documents = []
        for i, file_path in enumerate(file_paths):
            # Process file
            documents = self.process_file(file_path)
            all_documents.extend(documents)
            
            # Call progress callback if provided
            if progress_callback:
                progress = (i + 1) / len(file_paths)
                status = f"Processing {os.path.basename(file_path)}"
                progress_callback(progress, status)
        
        return all_documents
