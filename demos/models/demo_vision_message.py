# <REVIEWED_APPROVED>
# demos/models/demo_vision_message.py
"""
Ask a local vision model about an image carried on a Message.

Overview:
    The demo puts a small embedded JPEG on a Message and asks an Ollama vision
    model two questions about it. It then sends the same image to an adapter
    built with vision=False, which refuses the image with a typed error.

Teaches:
    - Message media blocks: an image carried on the message as a MediaBlock
    - get_model_capabilities().input_media: the media types a model declares
    - ConfigurationError: raised when a message carries media input_media does not name

You will see:
    The path of the image the model is sent, then the model's two answers and
    the typed refusal from the text-only adapter. The image stays in
    demos/models/outputs/ to open after the run.

Prerequisites:
    - Packages: pip install fair-llm
    - Services: Ollama on localhost:11434
    - Model: qwen3-vl-instruct-16k; set FAIR_LLM_DEMO_VLM to override

Run:
    python demos/models/demo_vision_message.py
"""

import asyncio
import base64
import os
from pathlib import Path

from fairlib import (
    ChatModel,
    ConfigurationError,
    MediaBlock,
    Message,
    OllamaAdapter,
    TextBlock,
)

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_VLM", "qwen3-vl-instruct-16k")
OUTPUTS = Path(__file__).parent / "outputs"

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


async def ask(model: ChatModel, question: str) -> str:
    """Send the sample image with a question and return the reply text."""
    reply = await model.ainvoke(
        [
            Message(
                role="user",
                content=(TextBlock(question), MediaBlock("image/jpeg", SAMPLE_JPEG)),
            )
        ]
    )
    return reply.text


async def main() -> None:
    print(f"Model: {MODEL_NAME} via Ollama\n")

    OUTPUTS.mkdir(exist_ok=True)
    image_path = OUTPUTS / "vision_sample.jpg"
    image_path.write_bytes(SAMPLE_JPEG)
    print(f"The image we send (ctrl+click to view): {image_path}\n")

    vision = ChatModel(
        OllamaAdapter(model_name=MODEL_NAME, vision=True),
        options={"temperature": 0.0},
    )
    print("We hand the model a small image as raw bytes on the Message and")
    print("just ask about it. The calling code never builds a provider")
    print("payload, and get_model_capabilities() reports input_media =", end=" ")
    print(f"{sorted(vision.get_model_capabilities().input_media)}.\n")

    first = "In one short sentence, what shapes and colors are in this image?"
    print(f"  you   > {first}")
    print(f"  model > {await ask(vision, first)}\n")

    second = (
        "Answer in one short phrase: what single shape is in the center, "
        "and what color is it?"
    )
    print(f"  you   > {second}")
    print(f"  model > {await ask(vision, second)}\n")

    print("The same image through an adapter built with vision=False, whose")
    print("input_media declares no image, is refused with a typed error:\n")
    text_only = ChatModel(OllamaAdapter(model_name=MODEL_NAME, vision=False))
    try:
        await ask(text_only, "Describe this image.")
    except ConfigurationError as exc:
        print(f"  typed refusal: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
