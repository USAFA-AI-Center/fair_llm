# <NOT_REVIEWED>
"""
Branch on what a model declares it can do, without naming its provider.

Overview:
    Three chat models (an Ollama vision model, a Hugging Face text model and a
    Gemini model) answer the same questions. Each gets an image, a seed, the
    sampling and stop options and a response_schema only when it declares
    them, a schema only after the model says it can carry that schema, and a
    conversation carrying a tool turn.

Teaches:
    - ChatModel.get_model_capabilities: the ModelCapabilities record,
        with the same fields on every adapter
    - ModelCapabilities.generation_options: stop, top_p, top_k,
        frequency_penalty and presence_penalty are each sent only to a model
        that declares them
    - ChatModel.response_schema_refusal: asked before a schema is
        sent; None when the model can constrain its reply to the schema,
        otherwise the reason it cannot
    - ConfigurationError: the refusal for an input or option the model does
        not declare

You will see:
    Each model's record, then its replies or typed refusals: the options each
    model was sent and the ones left out, a count cut at the stop sequence,
    and each schema's reply or the model's reason for refusing it before
    anything is sent. tool_results reads None on the Ollama model before its
    first call, which reads it from the server, and True or False after that:
    read the record for each decision.

Prerequisites:
    - Packages: pip install "fair-llm[gemini,local]" (add grammar so the
        Hugging Face model declares response_schema)
    - Hardware: a GPU with about 16 GB (for the Hugging Face model)
    - Services: Ollama on localhost:11434
    - Keys: GEMINI_API_KEY (or GOOGLE_API_KEY)
    - Models: qwen3-vl-instruct-16k (Ollama), qwen25-7b (Hugging Face) and
        gemini-3.6-flash; set FAIR_LLM_DEMO_VLM, FAIR_LLM_DEMO_MODEL and
        FAIR_LLM_DEMO_GEMINI to override

Run:
    python demos/models/demo_model_capabilities.py
"""

import asyncio
import base64
import json
import os
import sys
from dataclasses import fields
from typing import List, Tuple

from fairlib import (
    ChatModel,
    ConfigurationError,
    FairlibError,
    GeminiAdapter,
    HuggingFaceAdapter,
    MediaBlock,
    Message,
    OllamaAdapter,
    TextBlock,
    ToolCallBlock,
)

VISION_MODEL = os.environ.get("FAIR_LLM_DEMO_VLM", "qwen3-vl-instruct-16k")
TEXT_MODEL = os.environ.get("FAIR_LLM_DEMO_MODEL", "qwen25-7b")
GEMINI_MODEL = os.environ.get("FAIR_LLM_DEMO_GEMINI", "gemini-3.6-flash")

# A thinking model (Gemini) spends output tokens on its thoughts before it
# writes the reply, so every call gets room for both; a local model stops at
# its end of turn well before this budget.
REPLY_BUDGET = 1024

# Sampling and stop options, sent only to a model that declares each one;
# the stop sequence cuts the count short of 9.
SAMPLING_OPTIONS = {
    "stop": ["6"],
    "top_p": 0.9,
    "top_k": 40,
    "frequency_penalty": 0.1,
    "presence_penalty": 0.1,
}

# A closed object schema: the reply must be exactly this object.
COLOR_SCHEMA = {
    "type": "object",
    "properties": {"color": {"type": "string"}},
    "required": ["color"],
    "additionalProperties": False,
}

# The same object with a fixed field. const is a JSON Schema keyword that
# not every provider can constrain a reply to, so a model may refuse it.
FIXED_KIND_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"const": "primary"}, "color": {"type": "string"}},
    "required": ["kind", "color"],
    "additionalProperties": False,
}

# A 96x96 JPEG: a red square with a blue circle, on white.
SAMPLE_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAoHBwgHBgoICAgLCgoLDhgQDg0NDh0VFhEYIx8l"
    "JCIfIiEmKzcvJik0KSEiMEExNDk7Pj4+JS5ESUM8SDc9Pjv/2wBDAQoLCw4NDhwQEBw7KCIo"
    "Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozs7Ozv/wAAR"
    "CABgAGADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAA"
    "AgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkK"
    "FhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWG"
    "h4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl"
    "5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREA"
    "AgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYk"
    "NOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOE"
    "hYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk"
    "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD2aiiigAooooAKKKKACiiigAooooAKKKKA"
    "CiiigD5zoooryD9ECiiigAooooAKKKKAPevDv/Is6X/15w/+gCtKs3w7/wAizpf/AF5w/wDo"
    "ArSr1Y7I/P6v8SXqwoooqjM+c6KKK8g/RAqtLfRocIN5/IUX0pSIIOr/AMqz6+nyjKKeIp+3"
    "r6roj53NM0qUKnsaO/Vl+O/Rjh1Ke/WrQIIyDkGsarthKTuiPbkVpm2TUqNJ1qGlt1v/AMEz"
    "yzNqlWqqVbW+zLlFFFfKH0x714d/5FnS/wDrzh/9AFaVZvh3/kWdL/684f8A0AVpV6sdkfn9"
    "X+JL1YUUUVRmfOdFFFeQfohVv4y0auP4Tz+NUK2SARgjINU5bDJzE2PZq+rybNqVGl7Cs7W2"
    "fr/wT5nNssq1antqSvfdFKrmnxnc0nbG2iPTzn944x/s1cVVRQqjAHQVrm+b0Z0XRou7e76J"
    "GeV5XVhVVasrJbIWiiivjz6o968O/wDIs6X/ANecP/oArSrN8O/8izpf/XnD/wCgCtKvVjsj"
    "8/q/xJerCiiiqMz5zoooryD9ECiiigAooooAKKKKAPevDv8AyLOl/wDXnD/6AK0qzfDv/Is6"
    "X/15w/8AoArSr1Y7I/P6v8SXqwoooqjMzf8AhHdD/wCgLp//AICp/hR/wjuh/wDQF0//AMBU"
    "/wAK0qKXKuxp7Wp/M/vM3/hHdD/6Aun/APgKn+FH/CO6H/0BdP8A/AVP8K0qKOVdg9rU/mf3"
    "mb/wjuh/9AXT/wDwFT/Cj/hHdD/6Aun/APgKn+FaVFHKuwe1qfzP7zN/4R3Q/wDoC6f/AOAq"
    "f4Uf8I7of/QF0/8A8BU/wrSoo5V2D2tT+Z/eMjjjhiSKJFjjRQqoowFA6ADsKfRRTMz/2Q=="
)


def build_models() -> List[Tuple[str, ChatModel]]:
    """The only place a provider is named; everything below is blind to it."""
    return [
        (
            "vision model via Ollama",
            ChatModel(
                OllamaAdapter(model_name=VISION_MODEL, vision=True),
                options={"temperature": 0.0},
            ),
        ),
        (
            "text model via transformers",
            ChatModel(
                HuggingFaceAdapter(model_name=TEXT_MODEL, do_sample=False),
                options={"max_tokens": 60},
            ),
        ),
        (
            "hosted model via Gemini",
            ChatModel(
                GeminiAdapter(model_name=GEMINI_MODEL),
                options={"temperature": 0.0},
                timeout=60,
            ),
        ),
    ]


def show_record(label: str, model: ChatModel) -> None:
    caps = model.get_model_capabilities()
    print(f"--- {label}")
    for field in fields(caps):
        value = getattr(caps, field.name)
        if isinstance(value, frozenset):
            value = ", ".join(sorted(value)) or "(none)"
        print(f"  {field.name}: {value}")


async def ask_about_the_image(model: ChatModel) -> None:
    question = "In one short sentence, what shapes and colors are in this image?"
    message = Message(
        role="user",
        content=(TextBlock(question), MediaBlock("image/jpeg", SAMPLE_JPEG)),
    )
    if "image/jpeg" in model.get_model_capabilities().input_media:
        reply = await model.ainvoke([message], max_tokens=REPLY_BUDGET)
        print(f"  image/jpeg declared, so the image was sent: {reply.text.strip()}")
        return
    try:
        await model.ainvoke([message], max_tokens=REPLY_BUDGET)
        print("  image/jpeg not declared, yet the image went through (unexpected)")
    except ConfigurationError as exc:
        print(f"  image/jpeg not declared, so the image is refused: {exc}")


async def ask_with_a_seed(model: ChatModel) -> None:
    prompt = "Name one primary color. Answer with the color only."
    message = Message.user(prompt)
    if "seed" in model.get_model_capabilities().generation_options:
        reply = await model.ainvoke([message], max_tokens=REPLY_BUDGET, seed=7)
        print(f"  seed carried, reply: {reply.text.strip()}")
        return
    try:
        await model.ainvoke([message], max_tokens=REPLY_BUDGET, seed=7)
        print("  seed not declared, yet it was accepted (unexpected)")
    except ConfigurationError as exc:
        print(f"  seed not declared, so the call is refused: {exc}")
    reply = await model.ainvoke([message], max_tokens=REPLY_BUDGET)
    print(f"  without the seed, reply: {reply.text.strip()}")


async def ask_with_sampling_options(model: ChatModel) -> None:
    prompt = "Count from 1 to 9 in digits, separated by commas."
    message = Message.user(prompt)
    declared = model.get_model_capabilities().generation_options
    sent = {}
    left_out = []
    for name, value in SAMPLING_OPTIONS.items():
        if name in declared:
            sent[name] = value
        else:
            left_out.append(name)
    reply = await model.ainvoke([message], max_tokens=REPLY_BUDGET, **sent)
    print(f"  options sent: {sent}")
    print(f"  options left out, not declared: {', '.join(left_out) or 'none'}")
    print(f"  reply: {reply.text.strip()}")


async def ask_with_a_schema(model: ChatModel, schema: dict) -> None:
    prompt = "Name one primary color."
    message = Message.user(prompt)
    reason = model.response_schema_refusal(schema)
    if reason is None:
        reply = await model.ainvoke(
            [message], max_tokens=REPLY_BUDGET, response_schema=schema
        )
        text = reply.text.strip()
        print(f"  the model can carry the schema, so it was sent; reply: {text}")
        try:
            print(f"  the reply reads as one JSON object: {json.loads(text)}")
        except json.JSONDecodeError:
            print("  the reply is not one JSON object")
        return
    print(f"  the model refuses the schema before it is sent: {reason}")
    try:
        await model.ainvoke([message], max_tokens=REPLY_BUDGET, response_schema=schema)
        print("  sent anyway, the schema was accepted (unexpected)")
    except ConfigurationError as exc:
        print(f"  sent anyway, the call is refused: {exc}")


async def send_a_tool_turn(model: ChatModel) -> None:
    history = [
        Message.user("What is 2 + 3? Use the add tool."),
        Message(
            role="assistant",
            content=(ToolCallBlock("call-1", "add", {"a": 2, "b": 3}),),
        ),
        Message.tool_result("call-1", "5"),
        Message.user("State the result in one short sentence."),
    ]
    try:
        reply = await model.ainvoke(history, max_tokens=REPLY_BUDGET)
        print(f"  the paired tool turn was carried: {reply.text.strip()}")
    except ConfigurationError as exc:
        print(f"  the paired tool turn is refused: {exc}")


async def main() -> int:
    try:
        models = build_models()
    except FairlibError as exc:
        print(f"A model could not be built: {type(exc).__name__}: {exc}")
        return 1
    print("One record per model; the loop never asks which provider it holds.\n")
    for label, model in models:
        show_record(label, model)
        before = model.get_model_capabilities().tool_results
        await ask_about_the_image(model)
        await ask_with_a_seed(model)
        await ask_with_sampling_options(model)
        await ask_with_a_schema(model, COLOR_SCHEMA)
        await ask_with_a_schema(model, FIXED_KIND_SCHEMA)
        plain = model.get_model_capabilities().tool_results
        await send_a_tool_turn(model)
        after = model.get_model_capabilities().tool_results
        print(
            f"  tool_results before any call: {before}; after the plain calls: "
            f"{plain}; after the tool-turn request: {after}"
        )
        print()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
