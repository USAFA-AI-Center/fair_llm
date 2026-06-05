"""History sanitation utilities.

sanitize_history is the belt-and-suspenders companion to
AbstractPlanner.format_turn_for_memory. The planner contract (v0.3.1)
guarantees that what a concrete planner writes to memory round-trips
through its own parser - but partial-commit code paths during
exception propagation, manually constructed histories, and resume
flows from a persisted checkpoint can all yield message sequences
that violate the action / observation pairing invariant.

A sanitized history is the input shape every planner can rely on:
every 'Observation:' system message is immediately preceded by an
assistant message. Orphaned observations are dropped. Everything
else flows through untouched.

This closes the bug class recorded in the project memory
project_react_history_asymmetry (the 281 -> 0 parse-error cascade in
the tutor's adversarial-persona regime).
"""

from typing import List

from fairlib.core.message import Message

__all__ = ["sanitize_history", "OBSERVATION_PREFIX"]


# The exact prefix fairlib writes when it builds an observation message
# in SimpleAgent._arun_loop: the literal "Observation: " with its
# trailing space (content is f"Observation: {observation_str}").
# Sanitation matches the same prefix including the space so a system
# message such as "Observation:nospace" is not misidentified as a
# framework observation - the framework owns the marker.
OBSERVATION_PREFIX = "Observation: "


def sanitize_history(messages: List[Message]) -> List[Message]:
    """Return a sanitized copy of messages with orphaned observations dropped.

    An 'Observation:' system message is orphaned when it does not
    immediately follow an assistant message (the planner's tool-call
    turn). Orphans are removed; the rest of the sequence is preserved
    in order, unchanged.

    Pure function - does not mutate the input list and does not share
    its result with the input. Safe to call on any List[Message],
    including empty lists.
    """
    cleaned: List[Message] = []
    for msg in messages:
        is_observation = (
            msg.role == "system"
            and msg.content.startswith(OBSERVATION_PREFIX)
        )
        if is_observation and (not cleaned or cleaned[-1].role != "assistant"):
            # Orphaned observation - no preceding assistant tool-call
            # message. Dropping it prevents the next planner from
            # parsing a malformed history shape.
            continue
        cleaned.append(msg)
    return cleaned
