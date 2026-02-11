"""
Robustness integration tests for HuggingFaceAdapter.

Downloads real (small) models from HuggingFace and verifies the adapter
can load them and run inference across a matrix of dtype / quantization
configurations.  Each test case:

  1. Instantiates HuggingFaceAdapter with the given config
  2. Calls adapter.invoke() with a trivial prompt
  3. Asserts we get a non-empty assistant Message back
  4. Cleans up GPU memory before the next test

Models are chosen to be small enough to load quickly on a single GPU.
"""

import gc
import traceback
import torch
from fairlib.core.message import Message
from fairlib.modules.mal.huggingface_adapter import HuggingFaceAdapter

# ---------------------------------------------------------------------------
# Test matrix
# ---------------------------------------------------------------------------
# Each entry: (description, model_name, adapter_kwargs, expect_skip)
#
# adapter_kwargs are passed directly to HuggingFaceAdapter.__init__ AFTER
# model_name.  expect_skip=True means the test is expected to SKIP with an
# ImportError (missing optional quantization library) — it becomes a FAIL
# only if it crashes with a different, unhelpful error.
# ---------------------------------------------------------------------------

TEST_CASES = [
    # ── Standard dtype variants (small chat model) ─────────────────────
    (
        "bf16 native (auto dtype)",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        {},
        False,
    ),
    (
        "fp16 explicit",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        {"torch_dtype": torch.float16},
        False,
    ),
    (
        "bf16 explicit",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        {"torch_dtype": torch.bfloat16},
        False,
    ),
    (
        "fp32 explicit",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        {"torch_dtype": torch.float32},
        False,
    ),

    # ── BitsAndBytes 4-bit quantization ────────────────────────────────
    (
        "BNB 4-bit (quantized=True, default compute dtype)",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        {"quantized": True},
        False,
    ),
    (
        "BNB 4-bit with bf16 compute",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        {"quantized": True, "torch_dtype": torch.bfloat16},
        False,
    ),

    # ── FP8 model on non-FP8 GPU (tests _reconcile_model_dtypes) ──────
    (
        "FP8 model auto-reconciled to bf16",
        "Qwen/Qwen3-30B-A3B-Thinking-2507-FP8",
        {},
        False,
    ),

    # ── Different model architectures ──────────────────────────────────
    (
        "Qwen2.5-0.5B (small Qwen, auto dtype)",
        "Qwen/Qwen2.5-0.5B-Instruct",
        {},
        False,
    ),
    (
        "GPT-2 (classic, fp32 native, no chat template)",
        "gpt2",
        {},
        False,
    ),

    # ── AWQ pre-quantized model ────────────────────────────────────────
    (
        "AWQ pre-quantized (autoawq)",
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ",
        {},
        False,
    ),

    # ── GPTQ pre-quantized model (library missing — tests error msg) ──
    (
        "GPTQ pre-quantized (expect clear ImportError)",
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ",
        {},
        True,  # Expected to skip: auto-gptq not installed
    ),
]


def cleanup_gpu():
    """Free GPU memory between test runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def run_single_test(description, model_name, adapter_kwargs, expect_skip):
    """
    Run one test case. Returns (status, detail) where status is one of:
      "PASS"   - loaded and inference succeeded
      "FAIL"   - unexpected crash
      "SKIP"   - missing optional library (expected)
    """
    print(f"\n{'='*70}")
    print(f"TEST: {description}")
    print(f"  model:  {model_name}")
    print(f"  kwargs: {adapter_kwargs}")
    print(f"{'='*70}")

    adapter = None
    try:
        adapter = HuggingFaceAdapter(model_name, **adapter_kwargs)

        test_messages = [Message(role="user", content="What is 2 + 2?")]
        response = adapter.invoke(test_messages)

        assert isinstance(response, Message), f"Expected Message, got {type(response)}"
        assert response.role == "assistant", f"Expected role 'assistant', got '{response.role}'"
        assert response.content and len(response.content.strip()) > 0, "Empty response"

        print(f"\n  RESPONSE (first 200 chars): {response.content[:200]!r}")
        return "PASS", "Inference succeeded"

    except ImportError as e:
        msg = str(e)
        # Verify the adapter's error wrapper gives a helpful message
        if expect_skip and "pip install" in msg:
            print(f"\n  SKIP (clear error message): {msg[:300]}")
            return "SKIP", f"Clear ImportError: {msg[:200]}"
        elif expect_skip:
            # Adapter raised ImportError but without helpful guidance
            print(f"\n  FAIL: ImportError but message is not helpful: {msg[:300]}")
            return "FAIL", f"Unhelpful ImportError: {msg[:200]}"
        else:
            print(f"\n  SKIP: {msg[:300]}")
            return "SKIP", msg[:200]

    except Exception as e:
        tb = traceback.format_exc()
        print(f"\n  FAIL: {e}")
        print(f"  Traceback:\n{tb}")
        return "FAIL", f"{type(e).__name__}: {str(e)[:300]}"

    finally:
        if adapter is not None:
            if hasattr(adapter, 'model'):
                del adapter.model
            if hasattr(adapter, 'generator'):
                del adapter.generator
            del adapter
        cleanup_gpu()


def main():
    print("=" * 70)
    print("HuggingFaceAdapter Robustness Test Suite")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU Memory: {free/1e9:.1f} GB free / {total/1e9:.1f} GB total")
        print(f"Compute Capability: {torch.cuda.get_device_capability()}")
    print("=" * 70)

    results = []
    for desc, model, kwargs, skip in TEST_CASES:
        status, detail = run_single_test(desc, model, kwargs, skip)
        results.append((desc, status, detail))

    # ── Summary ────────────────────────────────────────────────────────
    print("\n\n")
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    pass_count = sum(1 for _, s, _ in results if s == "PASS")
    fail_count = sum(1 for _, s, _ in results if s == "FAIL")
    skip_count = sum(1 for _, s, _ in results if s == "SKIP")

    for desc, status, detail in results:
        icon = {"PASS": "PASS", "FAIL": "FAIL", "SKIP": "SKIP"}[status]
        print(f"  [{icon}] {desc}")
        if status != "PASS":
            print(f"         {detail[:100]}")

    print(f"\nTotal: {len(results)} | Passed: {pass_count} | Failed: {fail_count} | Skipped: {skip_count}")

    if fail_count > 0:
        print("\n** FAILURES DETECTED — adapter is not robust to all configurations **")
        exit(1)
    else:
        print("\n** All tests passed or skipped (missing optional libraries) **")
        exit(0)


if __name__ == "__main__":
    main()
