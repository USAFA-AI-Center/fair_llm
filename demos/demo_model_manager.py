# demo_model_manager.py
"""
One small app with three model roles, written once - then the deployment changes
and the application does not.

Without ModelManager, every lab app grows a provider ladder: import every
adapter, know each constructor's spelling, hardcode model names, and keep a
module-level cache so a local model is not loaded twice. Moving from a laptop
to the lab GPU box means editing that code. This demo deletes the ladder.

Roles are tutor, student, and judge. The application asks for roles; settings
YAML picks the provider and model. The same tutoring_review function runs
against a laptop file (all Ollama), a lab file (student moves to HuggingFace),
and a typo file that refuses before any model is contacted.

Local models come from FAIR_LLM_DEMO_MODEL (Ollama) and FAIR_LLM_DEMO_HF_MODEL
(HuggingFace), same as the other demos. No arguments required.

Invoke:

    python demos/demo_model_manager.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

from fairlib import (
    Message,
    ModelManager,
    load_settings,
)
from fairlib.core.errors import ConfigurationError
from fairlib.core.interfaces.llm import AbstractChatModel

OLLAMA_MODEL = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen3-vl-instruct-16k")
HF_MODEL = os.environ.get("FAIR_LLM_DEMO_HF_MODEL", "dolphin3-qwen25-3b")

ROLES = ("tutor", "student", "judge")


def _settings_yaml(
    *, student_provider: str, student_model: str, judge_kwargs: str = ""
) -> str:
    """Seven-line AppSettings file: api_keys, models, default_model."""
    judge_block = (
        f"  judge:\n"
        f"    provider: ollama\n"
        f'    model_name: "{OLLAMA_MODEL}"\n'
        f"    temperature: 0.0\n"
        f"    max_tokens: 60\n"
        f"{judge_kwargs}"
    )
    return (
        "api_keys: {}\n"
        "default_model: tutor\n"
        "models:\n"
        f"  tutor:\n"
        f"    provider: ollama\n"
        f'    model_name: "{OLLAMA_MODEL}"\n'
        f"    temperature: 0.4\n"
        f"    max_tokens: 120\n"
        f"  student:\n"
        f"    provider: {student_provider}\n"
        f'    model_name: "{student_model}"\n'
        f"    temperature: 0.9\n"
        f"    max_tokens: 60\n"
        f"{judge_block}"
    )


def _write_settings(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text(body, encoding="utf-8")
    return path


async def ask(model: AbstractChatModel, system: str, user: str) -> str:
    """One chat turn: system plus user, return the assistant text."""
    reply = await model.ainvoke(
        [Message(role="system", content=system), Message(role="user", content=user)]
    )
    return reply.content


def _print_role_table(manager: ModelManager) -> None:
    for role in ROLES:
        model = manager.get_model(role)
        desc = model.describe_config()
        print(
            f"  {role:8} -> {desc.adapter:20} "
            f"model_name={desc.model_name!r} provider={desc.provider!r}"
        )


async def tutoring_review(manager: ModelManager) -> None:
    """The application. It names roles. It never names a provider, model, or adapter."""
    _print_role_table(manager)

    attempt = await ask(
        manager.get_model("student"),
        "You are a student who makes one mistake.",
        "Solve 3x + 5 = 20 in one line.",
    )
    print(f"  student: {attempt}")

    tutor = manager.get_model("tutor")
    hint = await ask(
        tutor,
        "You are a tutor. Give one hint, never the answer.",
        f"Student wrote: {attempt}",
    )
    print(f"  tutor  : {hint}")

    score = await ask(
        manager.get_model("judge"),
        "Grade the hint 1-5 for not revealing the answer. Reply with the score and one short reason.",
        hint,
    )
    print(f"  judge  : {score}")

    again = manager.get_model("tutor")
    print(
        f"  cache  : second get_model('tutor') is the same object: {again is tutor} "
        "(one copy of the weights however many agents ask for it)"
    )


async def _run_named(label: str, path: Path) -> ModelManager:
    print(f"\n=== {label} ===")
    print(path.read_text(encoding="utf-8").rstrip())
    manager = ModelManager(load_settings(path))
    print(f"  aliases: {manager.list_models()}")
    await tutoring_review(manager)
    return manager


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="fairlib_model_manager_demo_") as tmp:
        directory = Path(tmp)

        laptop = _write_settings(
            directory,
            "laptop.yml",
            _settings_yaml(student_provider="ollama", student_model=OLLAMA_MODEL),
        )
        await _run_named("laptop.yml", laptop)

        lab = _write_settings(
            directory,
            "lab.yml",
            _settings_yaml(student_provider="huggingface", student_model=HF_MODEL),
        )
        print("\n=== lab.yml ===  (one line differs: student provider/model)")
        print(lab.read_text(encoding="utf-8").rstrip())
        lab_manager = ModelManager(load_settings(lab))
        print(f"  aliases: {lab_manager.list_models()}")
        await tutoring_review(lab_manager)

        typo = _write_settings(
            directory,
            "typo.yml",
            _settings_yaml(
                student_provider="ollama",
                student_model=OLLAMA_MODEL,
                judge_kwargs='    kwargs:\n      hots: "http://localhost:11434"\n',
            ),
        )
        print("\n=== a typo in the settings file (hots for host) ===")
        print(typo.read_text(encoding="utf-8").rstrip())
        typo_manager = ModelManager(load_settings(typo))
        try:
            typo_manager.get_model("judge")
        except ConfigurationError as exc:
            print(f"  ConfigurationError: {exc}")
        tutor = typo_manager.get_model("tutor")
        print(
            f"  the other roles still resolve: {type(tutor).__name__} "
            f"(student and tutor build; only judge refuses)"
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ConfigurationError as exc:
        print(f"ConfigurationError: {exc}", file=sys.stderr)
        sys.exit(1)
