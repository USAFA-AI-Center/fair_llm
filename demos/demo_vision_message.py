# demo_vision_message.py
"""
Send an image to a local vision model through fairlib, then hold the
adapter to the conformance suite's vision check on the live wire.

A Message carries images first-class: a tuple of raw bytes riding beside
the content, which the Ollama adapter lifts into the provider payload as
base64. The caller never touches a provider payload shape - it sets
images on the message and reads the reply's content, and the vision flag
in get_model_capabilities is how code branches on what a model can do,
never on which adapter class it holds.

Images are never silently dropped. An adapter that does not declare the
vision capability refuses a message carrying images with a typed
ConfigurationError, so a pipeline misrouted onto a text-only model fails
loudly instead of captioning thin air.

The demo captions a small embedded JPEG (a red square with a blue circle
on white) with a real local VL model, then shows the typed refusal from
the same adapter constructed without the vision flag. It then records
the live transport payload and runs the full conformance suite twice:
with vision declared the image-handling check passes on the wire
evidence, and with vision undeclared it passes by observing the typed
refusal; the non-deterministic content comparisons report skipped,
which is honest.

Set FAIR_LLM_DEMO_VLM to pick the local vision model served by Ollama.
"""

import base64
import os

from fairlib import (
    ChatModelConformanceCase,
    ConfigurationError,
    Message,
    OllamaAdapter,
    check_chat_model_conformance,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_VLM", "qwen3-vl-instruct-16k")

# A 96x96 JPEG: a red square with a blue circle, on white. Embedded so the
# demo is self-contained; any JPEG or PNG bytes work the same way.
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


def build_recording_adapter(vision: bool) -> ChatModelConformanceCase:
    """One live adapter, hooked to record the payload each call builds."""
    adapter = OllamaAdapter(model_name=MODEL_NAME, vision=vision)
    recorded = {}
    original_prepare = adapter._prepare_payload

    def recording_prepare(messages, stream, **kwargs):
        payload = original_prepare(messages, stream, **kwargs)
        recorded["json"] = payload
        return payload

    adapter._prepare_payload = recording_prepare

    return ChatModelConformanceCase(
        model=adapter,
        recorded_request=lambda: recorded.get("json"),
        vision_sample=Message(
            role="user",
            content="What shapes and colors are in this image?",
            images=(SAMPLE_JPEG,),
        ),
        deterministic=False,
        label=f"{MODEL_NAME} (vision={vision})",
    )


def main() -> None:
    print(f"Model: {MODEL_NAME} via Ollama")

    print("\n--- A message that carries an image ---")
    adapter = OllamaAdapter(model_name=MODEL_NAME, vision=True)
    print(f"capabilities['vision'] = {adapter.get_model_capabilities()['vision']}")
    reply = adapter.invoke(
        [
            Message(
                role="user",
                content="Describe this image in one short sentence.",
                images=(SAMPLE_JPEG,),
            )
        ]
    )
    print(f"caption: {reply.content}")

    print("\n--- The same adapter without the vision flag refuses images ---")
    text_only = OllamaAdapter(model_name=MODEL_NAME, vision=False)
    try:
        text_only.invoke(
            [Message(role="user", content="Describe this.", images=(SAMPLE_JPEG,))]
        )
        print("no refusal (this line should never print)")
    except ConfigurationError as exc:
        print(f"typed refusal: {exc}")

    print("\n--- The conformance suite on the live wire, vision declared ---")
    report = check_chat_model_conformance(build_recording_adapter(vision=True))
    print(report.render())

    print("\n--- Vision undeclared: the suite expects the typed refusal ---")
    report = check_chat_model_conformance(build_recording_adapter(vision=False))
    print(report.render())
    print(
        "\n(images are carried or refused, never dropped; a capability the "
        "suite cannot observe is never reported passed)"
    )


if __name__ == "__main__":
    main()
