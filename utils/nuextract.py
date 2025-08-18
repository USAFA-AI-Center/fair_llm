import argparse
import io
import json
import os
import zipfile
from typing import Iterable, List, Optional, Tuple, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Optional light-weight readers for common formats (kept minimal)
try:
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover - optional dependency is already in requirements but guard anyway
    PdfReader = None  # type: ignore

try:
    import pdfplumber  # type: ignore
except Exception:  # pragma: no cover
    pdfplumber = None  # type: ignore

try:
    from pdf2image import convert_from_path  # type: ignore
except Exception:  # pragma: no cover
    convert_from_path = None  # type: ignore

try:
    import docx  # python-docx
except Exception:  # pragma: no cover
    docx = None  # type: ignore

try:
    from pptx import Presentation  # type: ignore
    from pptx.enum.shapes import MSO_SHAPE_TYPE  # type: ignore
except Exception:  # pragma: no cover
    Presentation = None  # type: ignore
    MSO_SHAPE_TYPE = None  # type: ignore

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None  # type: ignore

try:
    import openpyxl  # noqa: F401
except Exception:  # pragma: no cover
    openpyxl = None  # type: ignore

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore

try:
    import pytesseract  # type: ignore
except Exception:  # pragma: no cover
    pytesseract = None  # type: ignore


_MODEL = None
_TOKENIZER = None


def _ensure_loaded(model_name: str = "numind/NuExtract-large") -> None:
    global _MODEL, _TOKENIZER
    if _MODEL is not None and _TOKENIZER is not None:
        return
    _TOKENIZER = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else None
    _MODEL = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch_dtype
    )
    _MODEL.eval()
    if torch.cuda.is_available():
        _MODEL.to("cuda")


def _build_prompt(
    text: str,
    schema: Union[str, dict],
    examples: Optional[Iterable[Union[str, dict]]] = None,
    user_context: Optional[str] = None,
) -> str:
    if isinstance(schema, dict):
        schema = json.dumps(schema, indent=4)
    prompt = "<|input|>\n### Template:\n" + json.dumps(json.loads(schema), indent=4) + "\n"
    if examples:
        for ex in examples:
            if isinstance(ex, dict):
                ex = json.dumps(ex, indent=4)
            if ex:
                prompt += "### Example:\n" + json.dumps(json.loads(ex), indent=4) + "\n"
    if user_context:
        prompt += "### UserContext:\n" + user_context.strip() + "\n"
    prompt += "### Text:\n" + text + "\n<|output|>\n"
    return prompt


def extract(
    text: str,
    schema: Union[str, dict],
    examples: Optional[Iterable[Union[str, dict]]] = None,
    *,
    model_name: str = "numind/NuExtract-large",
    max_input_tokens: int = 4000,
    max_new_tokens: int = 512,
    user_context: Optional[str] = None,
) -> Union[dict, str]:
    """
    Run NuExtract and return parsed JSON if possible, else the raw string.
    Keep dependencies minimal (transformers + torch).
    """
    _ensure_loaded(model_name)
    prompt = _build_prompt(text, schema, examples, user_context=user_context)
    inputs = _TOKENIZER(
        prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens
    )
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        out_ids = _MODEL.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=_TOKENIZER.eos_token_id,
            pad_token_id=_TOKENIZER.eos_token_id,
        )[0]

    decoded = _TOKENIZER.decode(out_ids, skip_special_tokens=True)
    # Extract the section between <|output|> and optional <|end-output|>
    if "<|output|>" in decoded:
        decoded = decoded.split("<|output|>", 1)[1]
    if "<|end-output|>" in decoded:
        decoded = decoded.split("<|end-output|>", 1)[0]
    decoded = decoded.strip()

    try:
        return json.loads(decoded)
    except Exception:
        return decoded


def _read_text_from_pdf(file_path: str) -> str:
    # Prefer pdfplumber if available for robust text extraction
    if pdfplumber is not None:
        parts: List[str] = []
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    try:
                        txt = page.extract_text(x_tolerance=1, y_tolerance=3) or ""
                    except Exception:
                        txt = ""
                    if txt:
                        parts.append(txt)
        except Exception:
            parts = []
        if parts:
            return "\n".join(parts).strip()

    if PdfReader is None:
        raise RuntimeError("No PDF text extractor available. Install pdfplumber or pypdf.")
    reader = PdfReader(file_path)
    parts2: List[str] = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        if page_text:
            parts2.append(page_text)
    return "\n".join(parts2).strip()


def _ocr_pdf_pages(file_path: str, dpi: int = 200, grayscale: bool = True) -> str:
    if convert_from_path is None or pytesseract is None or Image is None:
        return ""
    try:
        imgs = convert_from_path(file_path, dpi=dpi, grayscale=grayscale)
    except Exception:
        return ""
    ocr_texts: List[str] = []
    for img in imgs:
        try:
            ocr_texts.append(pytesseract.image_to_string(img))
        except Exception:
            continue
    return "\n".join([t.strip() for t in ocr_texts if t and t.strip()]).strip()


def _read_text_from_docx(file_path: str) -> str:
    if docx is None:
        raise RuntimeError("python-docx is not available to read DOCX files.")
    document = docx.Document(file_path)
    paragraphs: List[str] = [p.text for p in document.paragraphs if p.text and p.text.strip()]
    return "\n".join(paragraphs).strip()


def _ocr_images_from_docx(file_path: str) -> str:
    if Image is None or pytesseract is None:
        return ""
    ocr_texts: List[str] = []
    try:
        with zipfile.ZipFile(file_path) as z:
            for name in z.namelist():
                if name.startswith("word/media/"):
                    try:
                        img_bytes = z.read(name)
                        img = Image.open(io.BytesIO(img_bytes))
                        ocr_texts.append(pytesseract.image_to_string(img))
                    except Exception:
                        continue
    except Exception:
        return ""
    return "\n".join([t.strip() for t in ocr_texts if t and t.strip()]).strip()


def _read_text_from_xlsx(file_path: str) -> str:
    if pd is None:
        raise RuntimeError("pandas is not available to read XLSX files.")
    try:
        xls = pd.ExcelFile(file_path)
    except Exception:
        # Fallback: attempt to read first sheet directly
        df = pd.read_excel(file_path)
        return df.to_string(index=False, na_rep="NaN") if not df.empty else ""

    sheet_outputs: List[str] = []
    for sheet_name in xls.sheet_names:
        try:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            rendered = (
                df.to_string(index=False, na_rep="NaN") if not df.empty else f"Sheet '{sheet_name}' is empty."
            )
            sheet_outputs.append(f"# Sheet: {sheet_name}\n{rendered}")
        except Exception:
            continue
    return "\n\n".join(sheet_outputs).strip()


def _read_text_from_csv(file_path: str) -> str:
    if pd is None:
        # Fallback: simple text read
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception:
            return ""
    try:
        # For large CSVs, read as text if pandas chokes; otherwise format table-like
        df = pd.read_csv(file_path)
        if df.empty:
            return "(Empty CSV)"
        return df.to_string(index=False, na_rep="NaN")
    except Exception:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception:
            return ""


def _ocr_images_from_xlsx(file_path: str) -> str:
    if Image is None or pytesseract is None:
        return ""
    # Read embedded images from the xlsx zip container at xl/media/
    texts: List[str] = []
    try:
        with zipfile.ZipFile(file_path) as z:
            for name in z.namelist():
                if name.startswith("xl/media/"):
                    try:
                        img_bytes = z.read(name)
                        img = Image.open(io.BytesIO(img_bytes))
                        texts.append(pytesseract.image_to_string(img))
                    except Exception:
                        continue
    except Exception:
        return ""
    return "\n".join([t.strip() for t in texts if t and t.strip()]).strip()


def _read_text_from_pptx(file_path: str) -> str:
    slide_texts: List[str] = []
    if Presentation is not None:
        try:
            prs = Presentation(file_path)
            for slide in prs.slides:
                parts: List[str] = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        parts.append(shape.text.strip())
                slide_texts.append("\n".join([p for p in parts if p]))
        except Exception:
            slide_texts = []
    # Fallback to zip parse if python-pptx unavailable or returned nothing
    if not slide_texts:
        try:
            with zipfile.ZipFile(file_path) as z:
                # Text in XML can be complex; we skip and rely on OCR fallback for media
                pass
        except Exception:
            pass
    return "\n".join([t for t in slide_texts if t]).strip()


def _ocr_images_from_pptx(file_path: str) -> str:
    if Image is None or pytesseract is None:
        return ""
    texts: List[str] = []
    # If python-pptx is available, try shapes first
    if Presentation is not None and MSO_SHAPE_TYPE is not None:
        try:
            prs = Presentation(file_path)
            for slide in prs.slides:
                for shape in slide.shapes:
                    try:
                        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
                            image_bytes = shape.image.blob
                            img = Image.open(io.BytesIO(image_bytes))
                            texts.append(pytesseract.image_to_string(img))
                    except Exception:
                        continue
        except Exception:
            pass
    # Also parse embedded media from the zip directly
    try:
        with zipfile.ZipFile(file_path) as z:
            for name in z.namelist():
                if name.startswith("ppt/media/"):
                    try:
                        img_bytes = z.read(name)
                        img = Image.open(io.BytesIO(img_bytes))
                        texts.append(pytesseract.image_to_string(img))
                    except Exception:
                        continue
    except Exception:
        pass
    return "\n".join([t.strip() for t in texts if t and t.strip()]).strip()


def read_text_from_path(file_path: str) -> Tuple[str, str]:
    """
    Read the best-effort textual representation from a file.
    Returns (text, detected_type)
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        try:
            return _read_text_from_pdf(file_path), "pdf"
        except Exception:
            return "", "pdf"
    elif ext == ".docx":
        try:
            return _read_text_from_docx(file_path), "docx"
        except Exception:
            return "", "docx"
    elif ext == ".pptx":
        try:
            return _read_text_from_pptx(file_path), "pptx"
        except Exception:
            return "", "pptx"
    elif ext == ".xlsx":
        try:
            return _read_text_from_xlsx(file_path), "xlsx"
        except Exception:
            return "", "xlsx"
    elif ext in {".csv", ".tsv"}:
        try:
            return _read_text_from_csv(file_path), ext.lstrip(".")
        except Exception:
            return "", ext.lstrip(".")
    elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".webp"}:
        if Image is not None:
            try:
                with open(file_path, "rb") as f:
                    img = Image.open(io.BytesIO(f.read()))
                if pytesseract is not None:
                    return pytesseract.image_to_string(img), ext.lstrip(".")
            except Exception:
                pass
        return "", ext.lstrip(".")

    # Plain text fallback for anything else
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read(), ext.lstrip(".") or "text"
    except Exception:
        with open(file_path, "rb") as f:
            data = f.read()
        try:
            return data.decode("utf-8", errors="ignore"), ext.lstrip(".") or "binary"
        except Exception:
            # last ditch, latin-1
            return data.decode("latin-1", errors="ignore"), ext.lstrip(".") or "binary"


def extract_from_file(
    file_path: str,
    schema: Union[str, dict],
    examples: Optional[Iterable[Union[str, dict]]] = None,
    *,
    model_name: str = "numind/NuExtract-large",
    max_input_tokens: int = 4000,
    max_new_tokens: int = 512,
    user_context: Optional[str] = None,
    ocr_fallback: bool = True,
) -> Union[dict, str]:
    """
    Read a file, convert to text, and run NuExtract using the provided schema.
    Returns parsed JSON if possible, else the raw string output.
    """
    text, file_type = read_text_from_path(file_path)

    # OCR fallbacks for various formats to capture text inside images
    if ocr_fallback:
        ocr_collected: List[str] = []
        if file_type == "pdf":
            ocr_collected.append(_ocr_pdf_pages(file_path))
        elif file_type == "docx":
            ocr_collected.append(_ocr_images_from_docx(file_path))
        elif file_type == "pptx":
            ocr_collected.append(_ocr_images_from_pptx(file_path))
        elif file_type == "xlsx":
            ocr_collected.append(_ocr_images_from_xlsx(file_path))
        elif file_type in {"png", "jpg", "jpeg", "bmp", "gif", "tiff", "webp"}:
            # If it's an image, try OCR directly if not already captured
            if not text and Image is not None and pytesseract is not None:
                try:
                    with open(file_path, "rb") as f:
                        img = Image.open(io.BytesIO(f.read()))
                    ocr_collected.append(pytesseract.image_to_string(img))
                except Exception:
                    pass
        # Merge OCR text if any
        ocr_text = "\n".join([t for t in ocr_collected if t and t.strip()]).strip()
        if ocr_text:
            joiner = "\n\n--- OCR Text from Images ---\n\n"
            text = (text + joiner + ocr_text) if text else ocr_text

    return extract(
        text=text,
        schema=schema,
        examples=examples,
        model_name=model_name,
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        user_context=user_context,
    )


def _load_schema_arg(schema_arg: str) -> Union[str, dict]:
    # If it's a path to a file, read it; else treat as JSON string
    if os.path.exists(schema_arg):
        with open(schema_arg, "r", encoding="utf-8") as f:
            content = f.read()
    else:
        content = schema_arg
    try:
        return json.loads(content)
    except Exception:
        return content


def _load_examples_args(example_args: Optional[List[str]]) -> List[Union[str, dict]]:
    if not example_args:
        return []
    results: List[Union[str, dict]] = []
    for item in example_args:
        if os.path.exists(item):
            if item.lower().endswith(".jsonl"):
                with open(item, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            results.append(json.loads(line))
                        except Exception:
                            results.append(line)
            else:
                with open(item, "r", encoding="utf-8") as f:
                    content = f.read()
                try:
                    results.append(json.loads(content))
                except Exception:
                    results.append(content)
        else:
            try:
                results.append(json.loads(item))
            except Exception:
                results.append(item)
    return results


def _cli() -> None:
    parser = argparse.ArgumentParser(description="NuExtract: extract structured data from text or files using a schema")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--file", type=str, help="Path to input file")
    input_group.add_argument("--text", type=str, help="Raw input text")

    parser.add_argument("--schema", type=str, required=True, help="Schema as JSON string or path to JSON file")
    parser.add_argument("--example", action="append", default=[], help="Optional example(s) as JSON string or path (.json or .jsonl). Can be repeated")
    parser.add_argument("--model", type=str, default="numind/NuExtract-large", help="Model name on Hugging Face hub")
    parser.add_argument("--max-input-tokens", type=int, default=4000)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=str, default="", help="Optional path to write the extraction output")
    parser.add_argument("--user-context", type=str, default="", help="Additional user-provided context to include in the prompt")
    parser.add_argument("--user-context-file", type=str, default="", help="Path to a file containing user-provided context")
    parser.add_argument("--disable-ocr", action="store_true", help="Disable OCR fallbacks for embedded images")

    args = parser.parse_args()

    schema_obj = _load_schema_arg(args.schema)
    examples = _load_examples_args(args.example)

    user_context = args.user_context or ""
    if args.user_context_file:
        try:
            with open(args.user_context_file, "r", encoding="utf-8", errors="ignore") as f:
                user_context += ("\n" if user_context else "") + f.read()
        except Exception:
            pass

    if args.text is not None:
        input_text = args.text
    else:
        # Read from file with OCR fallbacks if not disabled
        result = extract_from_file(
            file_path=args.file,
            schema=schema_obj,
            examples=examples,
            model_name=args.model,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            user_context=user_context or None,
            ocr_fallback=not args.disable_ocr,
        )
        # Print or write output for file path flow and exit early
        if isinstance(result, dict):
            output_str = json.dumps(result, indent=2, ensure_ascii=False)
        else:
            output_str = str(result)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(output_str)
        else:
            try:
                print(output_str)
            except BrokenPipeError:  # pragma: no cover
                try:
                    os.close(1)
                except Exception:
                    pass
        return

    # Text pathway
    result = extract(
        text=input_text,
        schema=schema_obj,
        examples=examples,
        model_name=args.model,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        user_context=user_context or None,
    )

    # Print or write output
    if isinstance(result, dict):
        output_str = json.dumps(result, indent=2, ensure_ascii=False)
    else:
        output_str = str(result)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_str)
    else:
        try:
            # Prefer writing without adding extra trailing newline if content already ends with one
            print(output_str)
        except BrokenPipeError:  # pragma: no cover - for unix pipes
            try:
                os.close(1)
            except Exception:
                pass


if __name__ == "__main__":
    _cli()


