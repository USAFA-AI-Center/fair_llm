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
# Tutorial 01 - Meet the Model.
#
# You just got your capstone assignment. Maybe it is Neural Shields,
# maybe the Avatar Language Immersion System, maybe Falcon Telescope AI.
# Every one of them reduces to the same first question: how do you get
# useful, reliable work out of a language model?
#
# This tutorial starts at the bottom of that stack. No agents, no tools,
# no memory, just you and the model. Everything fairlib gives you later
# is scaffolding around the component you are about to meet.
#
# By the end you will know what a chat model is (a next-token predictor
# wrapped in a conversation format), how a Message carries one turn of
# that conversation, how the HuggingFaceAdapter is one of several
# interchangeable model adapters, and how the system role steers the
# model's behavior. You will also see the two limits that the rest of
# the series exists to fix: the model is stateless, so it remembers
# nothing between calls, and it is confidently wrong, because it
# predicts text rather than computing answers. Those two limits are the
# reason agent frameworks exist.

# %%
import os
import sys

try:
    # A script lives at tutorials/python/NN.py, so its parent's parent is
    # the tutorials directory.
    TUTORIALS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    # A notebook has no __file__; resolve tutorials/ from the working
    # directory, whether that is the notebooks folder, tutorials/ itself,
    # or the repo root.
    _cwd = os.getcwd()
    if os.path.basename(_cwd) == "notebooks":
        TUTORIALS_DIR = os.path.dirname(_cwd)
    elif os.path.isdir(os.path.join(_cwd, "tutorials")):
        TUTORIALS_DIR = os.path.join(_cwd, "tutorials")
    else:
        TUTORIALS_DIR = _cwd
# Add the repo root above tutorials/ so 'import fairlib' works from a
# checkout. TUTORIALS_DIR also anchors the shared _scratch folder the
# same way whether this runs as a script or a notebook.
sys.path.insert(0, os.path.dirname(TUTORIALS_DIR))

# %%
from fairlib import HuggingFaceAdapter, Message

MODEL_NAME = os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# %% [markdown]
# Step 1: load the model.
#
# The HuggingFaceAdapter downloads the weights on the first run and
# loads a chat model onto your GPU. The class itself is not the point;
# the seam it implements is. Every adapter in fairlib, OllamaAdapter and
# OpenAIAdapter and AnthropicAdapter among them, satisfies the same
# AbstractChatModel interface, so nothing you build in this series
# depends on which model sits underneath. That is what lets a capstone
# develop against a free local model today and move to a hosted one by
# changing a single line. The max_new_tokens argument caps how much text
# one call may generate.

# %%
print(f"Loading {MODEL_NAME} (first run downloads the weights)...")
llm = HuggingFaceAdapter(MODEL_NAME, max_new_tokens=256)
print("Capabilities:", llm.get_model_capabilities())

# %% [markdown]
# Step 2: first contact.
#
# A conversation is a list of Message objects, each with a role and
# content. You send the list; the model returns one new assistant
# message. That is the entire physics of a chat model. Everything else
# in this series is a way of arranging what goes into that list.

# %%
reply = llm.invoke(
    [Message(role="user", content="In two sentences, why do aircraft take off into the wind?")]
)
print(reply.content)

# %% [markdown]
# Step 3: the system role sets the character.
#
# A system message is instruction the model treats as coming from its
# operator rather than its user. The next cell sends the same question
# twice under two different system prompts, and the register of the
# answer changes with it. In fairlib you will rarely write these prompts
# by hand: tutorial 02 introduces the prompt engineering system that
# composes them for you and keeps them consistent as your project grows.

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
# Step 4: the first limit, the model has no memory.
#
# The model is a pure function: messages in, one message out. It keeps
# no state between calls. Tell it your callsign, then ask for it in a
# separate call, and it has no idea, unless you resend the earlier
# exchange yourself. The next cell shows all three cases: the
# acknowledgement, the blank stare when history is withheld, and the
# recall once the earlier turns are replayed.
#
# Keeping, trimming, and protecting that resent history is a real
# engineering problem. What survives when the conversation grows past
# the context window? The fairlib memory system owns that question, and
# tutorial 05 is devoted to it.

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
# Step 5: the second limit, confidently wrong.
#
# The model predicts plausible text; it does not compute. Ask it for
# arithmetic that never appeared in its training data and it will
# produce a number-shaped answer in the same confident tone it uses when
# it is right. Run the next cell a few times and the answer may even
# change between runs.
#
# This is the single most important thing to internalize before your
# capstone: fluency is not accuracy. A security capstone cannot act on a
# hallucinated CVE number, and a telescope capstone cannot log a
# hallucinated magnitude.

# %%
a, b = 48193, 90271
guess = llm.invoke(
    [Message(role="user", content=f"What is {a} * {b}? Reply with the number only.")]
)
print("MODEL SAYS: ", guess.content.strip())
print("PYTHON SAYS:", a * b)

# %% [markdown]
# Debrief: what this means for your capstone.
#
# You have seen two limits, live, on your own hardware. The first is
# that the model is stateless: anything it should know must be assembled
# and sent on every call. Done by hand that is drudgery, and done wrong
# it silently loses information, which is why fairlib gives you a memory
# system in tutorial 05. The second is that the model is confidently
# wrong: for anything that must be correct, such as math, file contents,
# live data, or running code, the model must be given the ability to act
# and observe instead of guess. That action and observation loop is what
# turns a model into an agent, and it is the subject of tutorials 03 and
# 04.
#
# Carry one design win forward as well. Because you talked to the model
# through an adapter interface, nothing above the model is bound to a
# provider. That seam is the backbone of the whole framework.
#
# Capstone connection. Every capstone template in the
# 2026-fall-capstone-templates repository builds against this same
# adapter seam, and the _example-new-provider template shows how to
# bring a provider fairlib does not ship. Whatever model your project
# ends up needing, what you build in the next tutorials will not have to
# change.
#
# Next: tutorial 02, 02_prompts_that_hold.py, covers the prompt
# engineering system and how to make a model's output structured enough
# for real code to consume.
