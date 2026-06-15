# fairlib.modules.mal/nuextract_extractor.py

# NuExtract structured-extraction model wrapper. Lives in the MAL because it
# loads a HuggingFace causal LM directly (torch + transformers), which is only
# legal under modules/mal/.

import json
from typing import Iterable, Optional, Union

# Import framework components
from fairlib.core.prompts import PromptBuilder, RoleDefinition

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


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
    """
    Build a prompt using the framework's PromptBuilder for structured data extraction.
    """
    # Build the system prompt using PromptBuilder
    prompt_builder = PromptBuilder()

    # Add system instruction
    prompt_builder.role_definition = RoleDefinition(
        "You are a structured data extraction assistant. Extract data from text according to the provided schema."
    )

    # Build the system prompt
    system_prompt = prompt_builder.build_system_prompt_string()

    # Build the user message manually
    user_parts = []

    # Add template/schema
    if isinstance(schema, dict):
        schema_str = json.dumps(schema, indent=4)
    else:
        schema_str = json.dumps(json.loads(schema), indent=4)

    user_parts.append(f"### Template:\n{schema_str}\n")

    # Add examples if provided
    if examples:
        for ex in examples:
            if isinstance(ex, dict):
                ex_str = json.dumps(ex, indent=4)
            else:
                ex_str = json.dumps(json.loads(ex), indent=4)
            if ex_str:
                user_parts.append(f"### Example:\n{ex_str}\n")

    # Add user context if provided
    if user_context:
        user_parts.append(f"### UserContext:\n{user_context.strip()}\n")

    # Add the text to extract from
    user_parts.append(f"### Text:\n{text}\n<|output|>\n")

    user_message = "\n".join(user_parts)

    # Combine system prompt and user message
    return f"{system_prompt}\n\n{user_message}"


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
