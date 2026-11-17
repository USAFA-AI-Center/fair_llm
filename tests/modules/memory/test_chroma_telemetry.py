# tests/modules/memory/test_chroma_telemetry.py
"""A Chroma store with telemetry off logs no telemetry failure.

chromadb before 1.5 calls posthog with a signature posthog 6 removed, so
every client event logs "Failed to send telemetry event" even with
telemetry off; chromadb 1.5.3 and later carry no posthog at all. The row
drives ChromaDBVectorStore over a real in-memory client.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from fairlib.core.interfaces.embedder import AbstractEmbedder
from fairlib.core.types import Document
from fairlib.modules.memory.vector_chroma import ChromaDBVectorStore

chromadb = pytest.importorskip("chromadb")


class _Embedder(AbstractEmbedder):
    async def aembed_documents(self, texts):
        return [[float(i), 1.0] for i, _ in enumerate(texts)]

    async def aembed_query(self, text):
        return [0.0, 1.0]


def test_a_telemetry_off_chroma_store_logs_no_telemetry_failure(caplog) -> None:
    from chromadb.config import Settings

    caplog.set_level(logging.DEBUG)
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    store = ChromaDBVectorStore(_Embedder(), client, collection_name="telemetry")
    asyncio.run(
        store.aadd_documents(
            [Document(page_content="alpha"), Document(page_content="beta")]
        )
    )
    assert asyncio.run(store.asimilarity_search("alpha", k=1))
    failures = [
        record.getMessage()
        for record in caplog.records
        if "telemetry" in record.getMessage().lower()
        and "fail" in record.getMessage().lower()
    ]
    assert failures == []
