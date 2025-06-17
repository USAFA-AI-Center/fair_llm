"""
Stub summarization utility for long context compression.
"""


def summarize(history):
    if len(history) > 3:
        return history[:1] + ["... (summary)"] + history[-1:]
    return history
