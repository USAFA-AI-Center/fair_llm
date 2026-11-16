# <REVIEWED_APPROVED>
# demos/rag/demo_document_upload.py
"""
Turn uploaded files into a knowledge base an agent answers from.

Overview:
    A lab's web form hands over four uploads the way any upload arrives: a
    file name and the file's bytes. The demo sets the upload rules for this
    deployment in the settings (where uploads land, which file types are
    documents, how large an upload may be, how long a chunk is, and OCR for
    scanned pages), then builds a DocumentProcessor under them. A markdown
    memo and a scanned PDF notice are saved and read; a CSV export is saved
    but refused as a document, then read by a reader the demo writes for that
    file type and checks against the contract, and a high-resolution scan is
    refused before it is written. The text of the two good uploads is chunked
    into a FAISS store, and an agent answers one question from each through
    RAGQueryTool.

Teaches:
    - settings_overlay: sets the upload settings for the block that builds
        the processors; each processor reads them when it is built
    - rag_system.paths.files_directory: the folder uploads are saved into
    - rag_system.document_processing.supported_extensions: the file types
        read as documents; any other upload is refused when it is read
    - rag_system.document_processing.max_chunk_chars: the longest chunk
        split_text makes
    - rag_system.document_processing.enable_ocr and ocr_dpi: OCR reads a
        PDF page that has no text layer, rasterized at ocr_dpi
    - limits.documents.max_upload_mb: the largest upload save_uploaded_file
        writes
    - DocumentProcessor(config): a config dict overrides the settings key
        by key, here to read the scan with OCR off and at a low resolution
    - DocumentProcessor.save_uploaded_file: writes an upload into
        files_directory and returns its path
    - DocumentProcessor.extract_segments: the text of a saved file, one
        segment per page or whole file
    - DocumentProcessor.split_text: splits a segment into chunks
    - DocumentProcessingError: the typed refusal of a bad upload
    - TextExtractor: the async function a reader of your own is, given a file's
        path and answering its Documents, here one per row of a CSV
    - DocumentProcessor(extractors=...): a reader per file extension, which
        makes that extension a document type
    - TextExtractorCase and check_conformance: make gives the reader, sample
        and corrupt are the bytes of a good file and a bad one, and the report
        says whether it keeps the contract
    - FaissVectorStore, SentenceTransformerEmbedder and SimpleRetriever:
        the store the chunks are indexed in
    - RAGQueryTool: the search the agent answers through

You will see:
    The upload settings, then each upload: the path it was saved to and its
    text, or the DocumentProcessingError that refused it. The scanned notice
    is read three times: with OCR off (no text), at 72 dpi (garbled text) and
    at the configured dpi. The refused CSV is read again, a segment per row,
    by the demo's own reader, with the suite's report on that reader. Then the
    folder's contents, the chunks indexed, and for each question the search
    the agent made, the passages that reached the model, and the answer.

Prerequisites:
    - Packages: pip install "fair-llm[documents,local,rag]", which brings
        Pillow to draw the scanned page, plus the poppler and tesseract
        system binaries that OCR runs
    - Hardware: a GPU with about 16 GB
    - Model: qwen25-7b; set FAIR_LLM_DEMO_MODEL to override

Run:
    python demos/rag/demo_document_upload.py
"""

import asyncio
import csv
import io
import os
import shutil
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from fairlib import (
    ChatModel,
    Document,
    DocumentProcessingError,
    DocumentProcessor,
    FaissVectorStore,
    HuggingFaceAdapter,
    RAGQueryTool,
    ReActPlanner,
    RoleDefinition,
    SentenceTransformerEmbedder,
    SimpleAgent,
    SimpleRetriever,
    TextExtractorCase,
    ToolCallPostEvent,
    ToolExecutor,
    ToolRegistry,
    check_conformance,
    settings_overlay,
)

MODEL_NAME = os.getenv("FAIR_LLM_DEMO_MODEL", "qwen25-7b")

# Everything this run writes lives here, under the gitignored outputs folder,
# and is cleared at the start of each run; look inside after the run.
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "document_upload"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
INDEX_DIR = OUTPUT_DIR / "index"

# The upload rules of this deployment. Markdown and PDF are its documents,
# so the CSV upload below is refused. An upload may be 0.1 MB (about 100
# KB). OCR is on because the lab scans its paper notices.
UPLOAD_SETTINGS = {
    "rag_system.paths.files_directory": str(UPLOAD_DIR),
    "rag_system.document_processing.supported_extensions": [".md", ".pdf"],
    "rag_system.document_processing.max_chunk_chars": 300,
    "rag_system.document_processing.enable_ocr": True,
    "rag_system.document_processing.ocr_dpi": 200,
    "limits.documents.max_upload_mb": 0.1,
}

CHECKOUT_MEMO = """# Equipment checkout policy

Anyone with a lab badge may check out equipment from the front desk. Sign the
checkout sheet with your name, the item, and the date you take it.

Oscilloscopes and signal generators may be kept for 5 working days. Soldering
stations stay in room 114 and are never checked out.

Return an item to the front desk, not to the shelf. An item returned late
suspends your checkout privileges for 10 days.
"""

NOTICE_LINES = [
    "NOTICE TO ALL LAB USERS",
    "",
    "The clean room in Building 2 closes for",
    "filter maintenance on November 14.",
    "Badge access resumes on November 17.",
]

CHECKOUT_LOG = """date,name,item
2026-10-01,Avery,oscilloscope
2026-10-03,Blake,signal generator
"""


def scanned_pdf(lines: list[str], pixels_per_inch: int) -> bytes:
    """Draw lines of text on a letter-size page and save it as an image-only PDF.

    The page is a picture with no text layer, as a scanner makes it, so its
    words can be read only by OCR. More pixels per inch makes a larger file.
    """
    width = int(8.5 * pixels_per_inch)
    height = 11 * pixels_per_inch
    page = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=pixels_per_inch // 7)
    y = pixels_per_inch
    for line in lines:
        draw.text((pixels_per_inch, y), line, fill=0, font=font)
        y += pixels_per_inch // 4
    pdf = io.BytesIO()
    page.save(pdf, format="PDF", resolution=pixels_per_inch)
    return pdf.getvalue()


async def read_csv_rows(path: str) -> Sequence[Document]:
    """A TextExtractor of the demo's own: one Document per row of a CSV file.

    The file is read on a thread, so the event loop keeps running. A file this
    reader cannot read whole is refused with a FairlibError, never answered
    with fewer rows.
    """
    raw = await asyncio.to_thread(Path(path).read_bytes)
    try:
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    except (UnicodeDecodeError, csv.Error) as error:
        raise DocumentProcessingError(f"{path} is not a UTF-8 CSV file.") from error
    return [
        Document(
            ", ".join(f"{column}: {value}" for column, value in row.items()),
            {"row": number},
        )
        for number, row in enumerate(rows, start=1)
    ]


def print_indented(text: str) -> None:
    """Print text behind a gutter, so it reads apart from the demo's own lines."""
    for line in text.strip().splitlines():
        print(f"    | {line}")


def on_search(event: ToolCallPostEvent) -> None:
    """Print each knowledge-base search and the passages that reached the model."""
    print(f"\n  search: {event.tool_input}")
    print_indented(event.observation or "")


def build_agent(rag_tool: RAGQueryTool) -> SimpleAgent:
    """A ReAct agent whose only tool is the search over the uploads."""
    llm = ChatModel(
        HuggingFaceAdapter(MODEL_NAME, do_sample=False), options={"max_tokens": 512}
    )
    registry = ToolRegistry()
    registry.register_tool(rag_tool)
    planner = ReActPlanner(llm, registry)
    planner.prompt_builder.role_definition = RoleDefinition(
        "You answer questions from the lab's uploaded documents. Search the "
        "knowledge base before you answer, and answer from what it returns."
    )
    agent = SimpleAgent(
        llm,
        planner,
        tool_executor=ToolExecutor(registry),
    )
    agent.events.subscribe(ToolCallPostEvent, on_search)
    return agent


async def main() -> None:
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)

    print("=== The upload settings ===")
    for key, value in UPLOAD_SETTINGS.items():
        print(f"  {key}: {value}")
    # Each processor reads the settings when it is built, so it keeps them
    # after the block ends. The two extra processors override one or two
    # keys through their config dict, to show what OCR does for the scan.
    with settings_overlay(UPLOAD_SETTINGS):
        processor = DocumentProcessor()
        no_ocr = DocumentProcessor({"enable_ocr": False})
        low_dpi = DocumentProcessor({"ocr_dpi": 72})

    print("\n=== A markdown memo ===")
    memo_path = await processor.save_uploaded_file(
        {"name": "checkout_policy.md", "content": CHECKOUT_MEMO.encode("utf-8")}
    )
    print(f"  saved to {memo_path}")
    memo_segments = await processor.extract_segments(memo_path)
    for segment in memo_segments:
        print(f"  segment {segment.metadata}:")
        print_indented(segment.page_content)

    print("\n=== A scanned notice (a PDF page with no text layer) ===")
    notice_path = await processor.save_uploaded_file(
        {"name": "clean_room_notice.pdf", "content": scanned_pdf(NOTICE_LINES, 150)}
    )
    print(f"  saved to {notice_path}")
    print(f"  read with OCR off: {await no_ocr.extract_segments(notice_path)}")
    print("  read with OCR at 72 dpi:")
    for segment in await low_dpi.extract_segments(notice_path):
        print_indented(segment.page_content)
    print(f"  read with OCR at {processor.ocr_dpi} dpi:")
    notice_segments = await processor.extract_segments(notice_path)
    for segment in notice_segments:
        print_indented(segment.page_content)

    print("\n=== A CSV export (not a document type here) ===")
    log_path = await processor.save_uploaded_file(
        {"name": "checkout_log.csv", "content": CHECKOUT_LOG.encode("utf-8")}
    )
    print(f"  saved to {log_path}")
    # The file is saved: the type rule applies when a file is read.
    try:
        await processor.extract_segments(log_path)
    except DocumentProcessingError as error:
        print(f"  DocumentProcessingError: {error}")
        print(
            "  The refusal lists every type this processor reads: the two in "
            "supported_extensions, plus the image types enable_ocr adds."
        )

    print("\n=== The same CSV, with a reader of your own ===")
    # The same upload rules, plus a reader that makes .csv a document type.
    with settings_overlay(UPLOAD_SETTINGS):
        csv_processor = DocumentProcessor(extractors={".csv": read_csv_rows})
    for segment in await csv_processor.extract_segments(log_path):
        print(f"  segment {segment.metadata}:")
        print_indented(segment.page_content)
    # The suite writes sample and corrupt to files of its own and runs the
    # reader on them. A byte that is not UTF-8 is this reader's corrupt file.
    report = await check_conformance(
        TextExtractorCase(
            make=lambda: read_csv_rows,
            sample=CHECKOUT_LOG.encode("utf-8"),
            suffix=".csv",
            corrupt=b"date,name,item\n2026-10-05,\xff\xfe,oscilloscope\n",
            name="read_csv_rows",
        )
    )
    print(report.render())

    print("\n=== The notice scanned at 600 pixels per inch ===")
    big_scan = scanned_pdf(NOTICE_LINES, 600)
    print(f"  {len(big_scan)} bytes; the cap is {processor.max_upload_bytes} bytes")
    try:
        await processor.save_uploaded_file(
            {"name": "clean_room_notice_600.pdf", "content": big_scan}
        )
    except DocumentProcessingError as error:
        print(f"  DocumentProcessingError: {error}")

    print(f"\n=== What landed in {processor.files_directory} ===")
    for path in sorted(UPLOAD_DIR.iterdir()):
        print(f"  {path.name} ({path.stat().st_size} bytes)")

    print(f"\n=== Chunks of at most {processor.max_chunk_chars} characters ===")
    chunks = []
    for segment in memo_segments + notice_segments:
        filename = segment.metadata["filename"]
        for text in await processor.split_text(segment.page_content):
            chunks.append(Document(text, {"source": filename}))
            preview = " ".join(text.split())[:60]
            print(f"  [{filename}, {len(text)} chars] {preview}...")
    store = FaissVectorStore(SentenceTransformerEmbedder(), index_dir=str(INDEX_DIR))
    await store.aadd_documents(chunks)

    agent = build_agent(RAGQueryTool(SimpleRetriever(store), top_k=2))
    questions = [
        "How many working days can I keep an oscilloscope?",
        "When can I get back into the clean room?",
    ]
    for question in questions:
        print(f"\n=== You: {question}")
        # The questions are unrelated, so a reset starts each run from an
        # empty session log.
        await agent.session_log.reset()
        answer = await agent.arun(question)
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
