# <NOT_REVIEWED>
# demos/models/demo_model_manager.py
"""
Ask for models by role; a settings file picks the provider and model.

Overview:
    One small tutoring app asks ModelManager for three roles (tutor, student,
    judge) and never names a provider. It runs unchanged on a laptop settings
    file (all Ollama), a lab file (the student moves to Hugging Face) and,
    when a Gemini key is set, a cloud file (the judge moves to Gemini), then
    a file with a typo in one row.

Teaches:
    - ModelManager: get_model(role) builds and caches the ChatModel around the
        adapter a settings row names
    - load_settings: reads a settings YAML file into AppSettings
    - llm.timeout: the settings key for the per-call deadline ModelManager
        hands to the ChatModel around every adapter it builds
    - models.<alias>.kwargs: adapter arguments a row passes beside its flat
        fields, here the Hugging Face do_sample that turns sampling off
    - api_keys.gemini_api_key: the key ModelManager passes to the Gemini
        adapter; only ModelManager reads api_keys
    - ConfigurationError: a bad row is refused by role name before any model is
        contacted

You will see:
    Each settings file (or its diff from the laptop file, with the key shown
    as a placeholder), the role table with the arguments each model was
    built with, and one student, tutor and judge reply. The typo file's judge
    prints the ConfigurationError while the other roles still resolve.

Prerequisites:
    - Packages: pip install "fair-llm[local]" (add gemini for the cloud file)
    - Hardware: a GPU with about 16 GB (for the Hugging Face model)
    - Services: Ollama on localhost:11434
    - Keys: GEMINI_API_KEY, optional; when set, the cloud file runs
    - Models: qwen3-vl-instruct-16k (Ollama), qwen25-7b (Hugging Face) and
        gemini-3.6-flash; set FAIR_LLM_DEMO_MODEL, FAIR_LLM_DEMO_HF_MODEL and
        FAIR_LLM_DEMO_GEMINI to override

Run:
    python demos/models/demo_model_manager.py
"""

from __future__ import annotations

import asyncio
import difflib
import os
import sys
import tempfile
from pathlib import Path

from fairlib import (
    ChatModel,
    ConfigurationError,
    Message,
    ModelManager,
    load_settings,
)

OLLAMA_MODEL = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen3-vl-instruct-16k")
HF_MODEL = os.environ.get("FAIR_LLM_DEMO_HF_MODEL", "qwen25-7b")
GEMINI_MODEL = os.environ.get("FAIR_LLM_DEMO_GEMINI", "gemini-3.6-flash")

ROLES = ("tutor", "student", "judge")
PROBLEM = "3x + 5 = 20"


# The rows the laptop file starts from; the other files change one of them.
# Every row decodes greedily, by temperature 0.0 or, on Hugging Face,
# do_sample: false, so a run repeats.
TUTOR_ROW = f"""  tutor:
    provider: ollama
    model_name: "{OLLAMA_MODEL}"
    temperature: 0.0
    max_tokens: 200
"""

OLLAMA_STUDENT_ROW = f"""  student:
    provider: ollama
    model_name: "{OLLAMA_MODEL}"
    temperature: 0.0
    max_tokens: 120
"""

# do_sample is not a flat field of a row, so it travels under kwargs.
HF_STUDENT_ROW = f"""  student:
    provider: huggingface
    model_name: "{HF_MODEL}"
    max_tokens: 120
    kwargs:
      do_sample: false
"""

OLLAMA_JUDGE_ROW = f"""  judge:
    provider: ollama
    model_name: "{OLLAMA_MODEL}"
    temperature: 0.0
    max_tokens: 120
"""

# A thinking model spends part of its output budget on its thoughts.
GEMINI_JUDGE_ROW = f"""  judge:
    provider: gemini
    model_name: "{GEMINI_MODEL}"
    temperature: 0.0
    max_tokens: 1024
"""

TYPO_JUDGE_ROW = (
    OLLAMA_JUDGE_ROW + '    kwargs:\n      hots: "http://localhost:11434"\n'
)


def _settings_yaml(
    *, student_row: str, judge_row: str, gemini_api_key: str | None = None
) -> str:
    """AppSettings YAML: api_keys, default_model, llm, and three role rows."""
    if gemini_api_key is None:
        api_keys = "api_keys: {}\n"
    else:
        api_keys = f'api_keys:\n  gemini_api_key: "{gemini_api_key}"\n'
    return (
        f"{api_keys}"
        "default_model: tutor\n"
        "llm:\n"
        "  timeout: 60\n"
        "models:\n"
        f"{TUTOR_ROW}{student_row}{judge_row}"
    )


def _write_settings(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text(body, encoding="utf-8")
    return path


def _print_diff(before: Path, after: Path, secret: str | None = None) -> None:
    """Print the diff, with secret (an API key the file holds) as a placeholder."""
    before_lines = before.read_text(encoding="utf-8").splitlines()
    after_lines = after.read_text(encoding="utf-8").splitlines()
    for line in difflib.unified_diff(
        before_lines,
        after_lines,
        fromfile=before.name,
        tofile=after.name,
        lineterm="",
    ):
        if secret:
            line = line.replace(secret, "<GEMINI_API_KEY>")
        print(line)


def _one_line(text: str) -> str:
    return " ".join(text.split())


async def ask(model: ChatModel, system: str, user: str) -> str:
    """One chat turn: system plus user, return the assistant text."""
    reply = await model.ainvoke([Message.system(system), Message.user(user)])
    return reply.text


def _print_role_table(manager: ModelManager) -> None:
    for role in ROLES:
        model = manager.get_model(role)
        desc = model.describe_config()
        print(
            f"  {role:8} -> {desc.adapter:20} "
            f"model_name={desc.model_name} provider={desc.provider}"
        )
        print(f"  {'':8}    built with {desc.adapter_kwargs}")


async def tutoring_review(manager: ModelManager, *, cache_role: str = "tutor") -> None:
    """The application. It names roles. It never names a provider, model, or adapter."""
    _print_role_table(manager)

    question = await ask(
        manager.get_model("student"),
        "You are a student learning algebra, stuck on a problem. Reply with one short question only.",
        f"Ask your tutor about the first step of solving {PROBLEM}.",
    )
    print(f"  student: {_one_line(question)}")

    # default_model is tutor in every settings file; get_model() is the common form.
    tutor = manager.get_model()
    hint = await ask(
        tutor,
        "You are a tutor. Answer the student's question with one hint in one sentence; never state the solution.",
        f"Problem: {PROBLEM}\nStudent: {question}",
    )
    print(f"  tutor  : {_one_line(hint)}")

    score = await ask(
        manager.get_model("judge"),
        "You grade a tutor's hint from 1 to 5: 5 when it helps the student take the next step and does not state the solution, x = 5. Reply with one sentence: the score and a short reason.",
        f"Problem: {PROBLEM}\nStudent: {question}\nHint: {hint}",
    )
    print(f"  judge  : {_one_line(score)}")

    first = manager.get_model(cache_role)
    again = manager.get_model(cache_role)
    print(
        f'  cache  : get_model("{cache_role}") returned {type(first).__name__} '
        f"model_name={first.describe_config().model_name} id={id(first)}"
    )
    print(
        f'           get_model("{cache_role}") again returned {type(again).__name__} '
        f"model_name={again.describe_config().model_name} id={id(again)}"
    )
    if cache_role == "student":
        print(
            "           the second request reused the first adapter, so one copy "
            "of the weights serves every agent that asks for the role"
        )
    else:
        print("           the second request reused the first adapter")


async def _run_named(
    path: Path,
    *,
    intro: str,
    diff_from: Path | None = None,
    cache_role: str = "tutor",
    secret: str | None = None,
) -> None:
    print(f"\n=== {path.name} ===")
    print(intro)
    if diff_from is None:
        print(path.read_text(encoding="utf-8").rstrip())
    else:
        _print_diff(diff_from, path, secret)
    manager = ModelManager(load_settings(path))
    print(f"  aliases: {manager.list_models()}")
    await tutoring_review(manager, cache_role=cache_role)


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="fairlib_model_manager_demo_") as tmp:
        directory = Path(tmp)

        laptop = _write_settings(
            directory,
            "laptop.yml",
            _settings_yaml(student_row=OLLAMA_STUDENT_ROW, judge_row=OLLAMA_JUDGE_ROW),
        )
        await _run_named(
            laptop,
            intro=(
                "One application names roles only (tutor, student, judge). "
                "This laptop settings file wires all three to Ollama, each "
                "call with a 60 second deadline."
            ),
        )

        lab = _write_settings(
            directory,
            "lab.yml",
            _settings_yaml(student_row=HF_STUDENT_ROW, judge_row=OLLAMA_JUDGE_ROW),
        )
        await _run_named(
            lab,
            intro=(
                "The deployment moves to the lab GPU box; the application is not "
                "edited, one settings row is:"
            ),
            diff_from=laptop,
            cache_role="student",
        )

        gemini_api_key = os.environ.get("GEMINI_API_KEY")
        if gemini_api_key:
            cloud = _write_settings(
                directory,
                "cloud.yml",
                _settings_yaml(
                    student_row=OLLAMA_STUDENT_ROW,
                    judge_row=GEMINI_JUDGE_ROW,
                    gemini_api_key=gemini_api_key,
                ),
            )
            await _run_named(
                cloud,
                intro=(
                    "The judge moves to a hosted model; its key goes under "
                    "api_keys, and the application is still not edited:"
                ),
                diff_from=laptop,
                secret=gemini_api_key,
            )
        else:
            print("\nGEMINI_API_KEY is not set; the cloud file is skipped.")

        typo = _write_settings(
            directory,
            "typo.yml",
            _settings_yaml(student_row=OLLAMA_STUDENT_ROW, judge_row=TYPO_JUDGE_ROW),
        )
        print("\n=== typo.yml ===")
        print(
            "A typo in one row is refused by role name before any model is contacted:"
        )
        _print_diff(laptop, typo)
        typo_manager = ModelManager(load_settings(typo))
        try:
            typo_manager.get_model("judge")
        except ConfigurationError as exc:
            print(f"  ConfigurationError: {exc}")
        student = typo_manager.get_model("student")
        tutor = typo_manager.get_model()
        print(
            f"  the other roles still resolve: "
            f"student={type(student).__name__}, tutor={type(tutor).__name__} "
            f"(only judge refuses)"
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ConfigurationError as exc:
        print(f"ConfigurationError: {exc}", file=sys.stderr)
        sys.exit(1)
