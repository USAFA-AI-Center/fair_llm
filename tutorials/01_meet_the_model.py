# tutorials/01_meet_the_model.py
"""Tutorial 01 - Meet the Model.

You have been handed a capstone title and a framework you have never
seen. This first tutorial ignores the framework's agent machinery
entirely and introduces the one component everything else is built
around: a large language model, running locally on your machine,
behind fairlib's provider-agnostic adapter.

You will learn what a chat model actually is, how to talk to it with
typed Message objects, how the system role shapes its behavior, and
two hard limits every capstone must design around: the model
remembers nothing between calls, and it will state wrong answers with
total confidence. The rest of the tutorial series exists to fix those
two limits.

Requirements: a local HuggingFace model (torch plus transformers; a
GPU is recommended). The first run downloads the weights. Set
FAIR_LLM_DEMO_MODEL to override the default model.

Run as a script:              python tutorials/01_meet_the_model.py
Or step through the notebook: tutorials/01_meet_the_model.ipynb
"""

# %% [markdown]
# # Tutorial 01 - Meet the Model
#
# **The situation:** you just got your capstone assignment. Maybe it is
# *Neural Shields*, maybe the *Avatar Language Immersion System*, maybe
# *Falcon Telescope AI*. Every one of them boils down to the same first
# question: *how do I get useful, reliable work out of a language model?*
#
# This tutorial starts at the bottom of that stack. No agents, no tools,
# no memory - just you and the model. Everything fairlib gives you later
# is scaffolding around the component you are about to meet.
#
# **You will learn:**
#
# - what a chat model is (a next-token predictor with a conversation format)
# - `Message` - the typed unit of conversation in fairlib
# - `HuggingFaceAdapter` - one of several interchangeable model adapters
# - how the `system` role steers behavior
# - **limit 1:** the model is stateless - it remembers nothing between calls
# - **limit 2:** the model is confidently wrong - it predicts text, it does not compute
#
# Those two limits are not trivia. They are the *reason agent frameworks
# exist*, and every later tutorial fixes one piece of them.

# %%
import os
import sys

# Make fairlib importable when running from a repo checkout. If you
# pip-installed fairlib, this is harmless.
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()
sys.path.insert(0, os.path.dirname(HERE))

from fairlib import HuggingFaceAdapter, Message

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# %% [markdown]
# ## 1. Load the model
#
# `HuggingFaceAdapter` downloads (first run only) and loads a chat model
# onto your GPU. The important idea is not this class - it is the seam it
# implements. Every adapter in fairlib (`OllamaAdapter`, `OpenAIAdapter`,
# `AnthropicAdapter`, ...) satisfies the same `AbstractChatModel`
# interface, so **nothing you build in this series cares which model is
# underneath**. Your capstone can develop against a free local model and
# switch to a hosted one by changing one line.
#
# `max_new_tokens` caps how much text one call may generate.

# %%
print(f"Loading {MODEL_NAME} (first run downloads the weights)...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=256)
print("Capabilities:", llm.get_model_capabilities())

# %% [markdown]
# ## 2. First contact
#
# A conversation is a list of `Message` objects, each with a `role` and
# `content`. You send the list; the model returns one new assistant
# message. That is the entire physics of a chat model - everything else
# in this series is arranging what goes into that list.

# %%
reply = llm.invoke(
    [Message(role="user", content="In two sentences, why do aircraft take off into the wind?")]
)
print(reply.content)

# %% [markdown]
# ## 3. The system role sets the character
#
# A `system` message is instruction the model treats as coming from its
# operator rather than its user. Same question, two different system
# prompts - watch the register change. In fairlib you will rarely write
# these by hand: tutorial 02 introduces the prompt engineering system
# that composes them for you, and keeps them consistent.

# %%
question = Message(role="user", content="Why do aircraft take off into the wind?")

formal = llm.invoke(
    [
        Message(
            role="system",
            content=(
                "You are a terse military briefing officer. Answer in at most "
                "two short sentences, no pleasantries."
            ),
        ),
        question,
    ]
)
print("BRIEFING OFFICER:", formal.content)

friendly = llm.invoke(
    [
        Message(
            role="system",
            content=(
                "You are a patient flight instructor explaining things to a "
                "brand new student pilot, with a simple analogy."
            ),
        ),
        question,
    ]
)
print("\nFLIGHT INSTRUCTOR:", friendly.content)

# %% [markdown]
# ## 4. Limit 1: the model has no memory
#
# The model is a pure function: messages in, one message out. It keeps
# no state between calls. Tell it your callsign, then ask for it in a
# *separate* call, and it has no idea - unless you resend the earlier
# exchange yourself.
#
# Keeping, trimming, and protecting that resent history is a real
# engineering problem (what survives when the conversation grows past
# the context window?). fairlib's memory system owns it, and tutorial 05
# is devoted to it.

# %%
intro = Message(role="user", content="My callsign is Viper-2. Acknowledge in three words.")
ack = llm.invoke([intro])
print("ACK:", ack.content)

# A fresh call. The model never saw the exchange above.
amnesia = llm.invoke([Message(role="user", content="What is my callsign?")])
print("\nWITHOUT HISTORY:", amnesia.content)

# Same question, but we replay the conversation so far - now it knows.
recall = llm.invoke(
    [
        intro,
        Message(role="assistant", content=ack.content),
        Message(role="user", content="What is my callsign?"),
    ]
)
print("\nWITH HISTORY:", recall.content)

# %% [markdown]
# ## 5. Limit 2: confidently wrong
#
# The model predicts plausible text; it does not compute. Ask it for
# arithmetic that never appeared in its training data and it will
# produce a number-shaped answer with the same confident tone it uses
# when it is right. Run this cell a few times - the answer may even
# change between runs.
#
# This is the single most important thing to internalize before your
# capstone: **fluency is not accuracy.** A security capstone cannot act
# on a hallucinated CVE number; a telescope capstone cannot log a
# hallucinated magnitude.

# %%
a, b = 48193, 90271
guess = llm.invoke(
    [Message(role="user", content=f"What is {a} * {b}? Reply with the number only.")]
)
print("MODEL SAYS: ", guess.content.strip())
print("PYTHON SAYS:", a * b)

# %% [markdown]
# ## 6. Debrief: what this means for your capstone
#
# Two limits, demonstrated live on your own hardware:
#
# 1. **Stateless.** Anything the model should "know" must be assembled
#    and sent on every call. Done by hand this is drudgery; done wrong
#    it silently loses information. -> fairlib memory (tutorial 05).
# 2. **Confidently wrong.** For anything that must be *correct* - math,
#    file contents, live data, running code - the model must be given
#    the ability to *act* and *observe* instead of guess. That
#    action-observation loop is what turns a model into an **agent**
#    -> tutorials 03 and 04.
#
# And one design win to carry forward: because you talked to the model
# through an adapter interface, nothing above the model binds to a
# provider. That seam is the backbone of the whole framework.
#
# **Capstone connection.** Every capstone template in
# `2026-fall-capstone-templates` builds against this same adapter seam,
# and the `_example-new-provider` template shows how to bring a provider
# fairlib does not ship. Whatever model your project ends up needing,
# what you build in the next tutorials will not have to change.
#
# **Next:** [Tutorial 02 - Prompts That Hold](02_prompts_that_hold.py):
# the prompt engineering system, and how to make a model's output
# structured enough for real code to consume.
