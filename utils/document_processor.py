"""
Document Processor for Pipeline Usage
Modified version of document_processor.py without Streamlit
"""

import os
import io
import zipfile
import re
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import traceback
import logging

# Conditional import for PDF processing libraries
try:
    import pdfplumber
    from pdf2image import convert_from_path
    import pytesseract
    PDF_LIBS_AVAILABLE = True
except ImportError:
    PDF_LIBS_AVAILABLE = False
    pdfplumber, convert_from_path, pytesseract = None, None, None

import docx
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
import pandas as pd
import openpyxl

# Set up logging
logger = logging.getLogger(__name__)

# Import from llm_config
try:
    from utils.llm_config import SUPPORTED_EXTENSIONS, MAX_SEMANTIC_CHUNK_CHARS, FILES_DIRECTORY
except ImportError:
    # Fallback defaults
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".xlsx", ".sql", ".pptx"}
    MAX_SEMANTIC_CHUNK_CHARS = 1500
    FILES_DIRECTORY = "docs/"


def log_message(message: str, level: str = "info"):
    """Simple logging wrapper"""
    if level == "error":
        logger.error(message)
    elif level == "warning":
        logger.warning(message)
    else:
        logger.info(message)


def ensure_files_directory_exists() -> None:
    """Ensure the files directory exists"""
    os.makedirs(FILES_DIRECTORY, exist_ok=True)


def save_uploaded_file(file_data: Dict[str, Any]) -> str:
    """
    Save an uploaded file from pipeline data
    
    Args:
        file_data: Dictionary containing file information
                  Expected keys: 'name', 'content' or 'data'
    """
    ensure_files_directory_exists()
    
    filename = file_data.get('name', 'unnamed_file')
    file_path = os.path.join(FILES_DIRECTORY, filename)
    
    # Get file content
    content = file_data.get('content') or file_data.get('data')
    
    if isinstance(content, str):
        # If content is base64 encoded
        import base64
        content = base64.b64decode(content)
    elif isinstance(content, bytes):
        # Already bytes
        pass
    else:
        raise ValueError(f"Unsupported file content type: {type(content)}")
    
    with open(file_path, "wb") as f:
        f.write(content)
    
    log_message(f"Saved uploaded file to {file_path}")
    return file_path


def extract_text_with_fallback(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from various file formats"""
    log_message(f"Extracting text from: {file_path}")
    segments = []
    filename = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    ocr_available = PDF_LIBS_AVAILABLE

    if ext == ".pdf":
        if not PDF_LIBS_AVAILABLE:
            logger.warning("PDF processing libraries not available. Skipping PDF.")
            return segments
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_index, page in enumerate(pdf.pages):
                    text = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
                    if not text.strip() and ocr_available and pytesseract:
                        try:
                            imgs = convert_from_path(
                                file_path, 
                                dpi=200, 
                                first_page=page_index + 1, 
                                last_page=page_index + 1, 
                                grayscale=True
                            )
                            if imgs:
                                text = pytesseract.image_to_string(imgs[0])
                        except Exception as ocr_e:
                            logger.warning(f"OCR failed for page {page_index+1}: {ocr_e}")
                    
                    segments.append({
                        "text": text, 
                        "metadata": {"filename": filename, "page": page_index + 1}
                    })
        except Exception as e:
            logger.error(f"PDF processing error for {filename}: {traceback.format_exc()}")

    elif ext == ".docx":
        try:
            doc = docx.Document(file_path)
            full_text_parts = [par.text for par in doc.paragraphs if par.text.strip()]
            
            if ocr_available and pytesseract:
                ocr_img_texts = []
                try:
                    with zipfile.ZipFile(file_path) as z_docx:
                        for name in z_docx.namelist():
                            if name.startswith("word/media/"):
                                try:
                                    img_bytes = z_docx.read(name)
                                    img = Image.open(io.BytesIO(img_bytes))
                                    ocr_img_texts.append(pytesseract.image_to_string(img))
                                except Exception as img_e:
                                    logger.warning(f"Could not OCR image {name}: {img_e}")
                except Exception as zip_e:
                    logger.warning(f"Could not process zip for docx images: {zip_e}")
                
                if ocr_img_texts:
                    full_text_parts.append("\n--- OCR Text from Images ---\n" + 
                                         "\n".join(filter(None, ocr_img_texts)))
            
            segments.append({
                "text": "\n".join(full_text_parts), 
                "metadata": {"filename": filename}
            })
        except Exception as e:
            logger.error(f"DOCX processing error for {filename}: {traceback.format_exc()}")

    elif ext == ".pptx":
        try:
            prs = Presentation(file_path)
            for slide_index, slide in enumerate(prs.slides):
                slide_text_parts = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        slide_text_parts.append(shape.text.strip())

                if ocr_available and pytesseract:
                    ocr_img_texts = []
                    for shape in slide.shapes:
                        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                            try:
                                image_bytes = shape.image.blob
                                img = Image.open(io.BytesIO(image_bytes))
                                ocr_img_texts.append(pytesseract.image_to_string(img))
                            except Exception as img_e:
                                logger.warning(f"Could not OCR image on slide {slide_index+1}: {img_e}")
                    
                    if ocr_img_texts:
                        slide_text_parts.append("\n--- OCR Text from Images ---\n" + 
                                              "\n".join(filter(None, ocr_img_texts)))
                
                segments.append({
                    "text": "\n".join(filter(None, slide_text_parts)), 
                    "metadata": {"filename": filename, "slide": slide_index + 1}
                })
        except Exception as e:
            logger.error(f"PPTX processing error for {filename}: {traceback.format_exc()}")

    elif ext == ".xlsx":
        try:
            xls = pd.ExcelFile(file_path)
            for sheet_name in xls.sheet_names:
                try:
                    df = pd.read_excel(xls, sheet_name=sheet_name, engine='openpyxl')
                    sheet_text = df.to_string(index=False, na_rep='NaN') if not df.empty else f"Sheet '{sheet_name}' is empty."
                    segments.append({
                        "text": sheet_text, 
                        "metadata": {"filename": filename, "sheet": sheet_name}
                    })
                except Exception as sheet_e:
                    logger.warning(f"Error reading sheet '{sheet_name}' from {filename}: {sheet_e}")
        except Exception as e:
            logger.error(f"XLSX processing error for {filename}: {traceback.format_exc()}")

    else:  # Handles .txt, .csv, .sql and any other as plain text
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception:
            try:
                with open(file_path, "rb") as f_bin:
                    text = f_bin.read().decode('latin-1', errors='replace')
            except Exception as e_bin:
                logger.error(f"Text file processing error for {filename}: {e_bin}")
                text = ""
        
        segments.append({
            "text": text, 
            "metadata": {"filename": filename}
        })

    return [s for s in segments if s["text"] and s["text"].strip()]


def split_text_semantic(text: str, max_chars: int = MAX_SEMANTIC_CHUNK_CHARS) -> List[str]:
    """Split text into semantic chunks"""
    log_message(f"Splitting text (length {len(text)}) semantically, max_chars {max_chars}.")
    
    def _split_by_delimiters(text_block, delimiters_regex):
        parts = re.split(delimiters_regex, text_block)
        result = []
        for i in range(0, len(parts), 2):
            part_text = parts[i]
            delimiter = parts[i+1] if (i+1 < len(parts) and parts[i+1]) else ''
            if part_text or delimiter:
                result.append(part_text + delimiter)
        return [p.strip() for p in result if p.strip()]

    initial_chunks = []
    paragraphs = re.split(r'\n\s*\n+', text.strip())

    for para in paragraphs:
        if not para.strip():
            continue
        sentences = _split_by_delimiters(para, r'([.!?])\s+')
        initial_chunks.extend(sentences)

    final_chunks = []
    current_chunk = ""
    
    for chunk_part in initial_chunks:
        if not chunk_part:
            continue
            
        if len(current_chunk) + len(chunk_part) + 1 <= max_chars:
            current_chunk = chunk_part if not current_chunk else current_chunk + " " + chunk_part
        else:
            if current_chunk:
                final_chunks.append(current_chunk.strip())
                
            if len(chunk_part) > max_chars:
                log_message(f"Hard splitting oversized chunk (len {len(chunk_part)}).")
                for i in range(0, len(chunk_part), max_chars):
                    final_chunks.append(chunk_part[i:i+max_chars].strip())
                current_chunk = ""
            else:
                current_chunk = chunk_part
    
    if current_chunk:
        final_chunks.append(current_chunk.strip())

    result = [c for c in final_chunks if c]
    log_message(f"Text split into {len(result)} chunks.")
    return result


def load_documents_from_folder_pipeline(
    folder_path: str, 
    progress_callback: Optional[callable] = None
) -> Tuple[List[str], List[str]]:
    """
    Load documents from folder without Streamlit dependencies
    
    Args:
        folder_path: Path to folder containing documents
        progress_callback: Optional callback function(progress: float, status: str)
    
    Returns:
        Tuple of (chunks, sources)
    """
    import time
    
    log_message(f"Loading documents from folder: {folder_path}")
    all_chunks, all_sources = [], []
    total_size_bytes, paths = 0, []
    
    # Find all supported files
    for root, _, files in os.walk(folder_path):
        for f_name in files:
            ext = os.path.splitext(f_name)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                p = os.path.join(root, f_name)
                paths.append(p)
                try:
                    total_size_bytes += os.path.getsize(p)
                except OSError as e:
                    logger.warning(f"Could not get size of {p}: {e}")

    if not paths:
        log_message("No supported files found in the document directory.")
        return [], []

    log_message(f"Found {len(paths)} files to process, total size {total_size_bytes/1e6:.2f} MB.")
    processed_bytes = 0
    start_time = time.time()

    for i, p in enumerate(paths):
        log_message(f"Processing file {i+1}/{len(paths)}: {p}")
        
        # Call progress callback if provided
        if progress_callback:
            progress = (i + 1) / len(paths)
            status = f"Processing {os.path.basename(p)}..."
            progress_callback(progress, status)
        
        segments = []
        try:
            segments = extract_text_with_fallback(p)
        except Exception as e:
            logger.error(f"Critical file processing error for {p}: {traceback.format_exc()}")

        for seg_idx, seg in enumerate(segments):
            txt = seg["text"].strip()
            if not txt:
                continue
                
            for chunk_idx, chunk in enumerate(split_text_semantic(txt)):
                all_chunks.append(chunk)
                meta = seg["metadata"]
                src_name = os.path.basename(p)
                chunk_id_suffix = f" (Segment {seg_idx+1}, Chunk {chunk_idx+1})"
                
                page_info = meta.get('page', meta.get('slide', meta.get('sheet', '')))
                src_identifier = f"{src_name}"
                if page_info:
                    src_identifier += f" - {page_info}"
                src_identifier += chunk_id_suffix
                all_sources.append(src_identifier)

        try:
            processed_bytes += os.path.getsize(p)
        except OSError:
            pass

    log_message(f"Loaded {len(all_chunks)} chunks from {len(set(all_sources))} effective sources.")
    return all_chunks, all_sources