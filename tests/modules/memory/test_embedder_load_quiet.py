# tests/modules/memory/test_embedder_load_quiet.py
"""Loading an embedder or a cross-encoder prints no load report.

transformers 5.0 to 5.5 prints a LOAD REPORT banner listing unexpected keys
whenever a checkpoint carries a buffer the model class no longer has, such
as the legacy embeddings.position_ids of most published BERT checkpoints.
The rows build such a checkpoint offline (a one-layer BERT with that buffer
added), so no model is downloaded.
"""

from __future__ import annotations

import asyncio
import io
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import pytest

if TYPE_CHECKING:
    from transformers import BertConfig, PreTrainedModel

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sentence_transformers = pytest.importorskip("sentence_transformers")

_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"w{i}" for i in range(59)]


def _config() -> BertConfig:
    return transformers.BertConfig(
        vocab_size=len(_VOCAB),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        num_labels=1,
    )


def _save(model: PreTrainedModel, directory: Path) -> Path:
    """Save model with the legacy position_ids buffer, plus a local tokenizer."""
    state = model.state_dict()
    prefix = "bert." if hasattr(model, "bert") else ""
    state[f"{prefix}embeddings.position_ids"] = torch.arange(32).unsqueeze(0)
    model.save_pretrained(directory, state_dict=state, safe_serialization=True)
    (directory / "vocab.txt").write_text("\n".join(_VOCAB), encoding="utf-8")
    transformers.BertTokenizerFast(str(directory / "vocab.txt")).save_pretrained(
        directory
    )
    return directory


@pytest.fixture
def transformers_log() -> Iterator[io.StringIO]:
    """What transformers logs during the test.

    Its logger does not propagate and writes through a handler bound to the
    stderr of the moment transformers was imported, so neither caplog nor
    capfd sees it; a handler of the test's own does.
    """
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger("transformers")
    logger.addHandler(handler)
    yield stream
    logger.removeHandler(handler)


def _printed(capfd, caplog, transformers_log: io.StringIO) -> str:
    out, err = capfd.readouterr()
    return out + err + caplog.text + transformers_log.getvalue()


def test_loading_an_embedder_prints_no_load_report(
    tmp_path, capfd, caplog, transformers_log
) -> None:
    from fairlib.modules.memory.embedder import SentenceTransformerEmbedder

    checkpoint = _save(transformers.BertModel(_config()), tmp_path)
    caplog.set_level(logging.INFO)
    embedder = SentenceTransformerEmbedder(str(checkpoint))
    assert len(asyncio.run(embedder.aembed_query("w1 w2"))) == 16
    printed = _printed(capfd, caplog, transformers_log)
    assert "LOAD REPORT" not in printed
    assert "UNEXPECTED" not in printed


def test_loading_a_cross_encoder_prints_no_load_report(
    tmp_path, capfd, caplog, transformers_log
) -> None:
    checkpoint = _save(transformers.BertForSequenceClassification(_config()), tmp_path)
    caplog.set_level(logging.INFO)
    scorer = sentence_transformers.CrossEncoder(str(checkpoint), device="cpu")
    assert len(scorer.predict([("w1", "w2")])) == 1
    printed = _printed(capfd, caplog, transformers_log)
    assert "LOAD REPORT" not in printed
    assert "UNEXPECTED" not in printed
