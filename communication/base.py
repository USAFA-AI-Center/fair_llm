"""
Abstract communication interface for message passing in multi-agent setups.
"""
from abc import ABC, abstractmethod

from core.message import Message


class AbstractCommunicator(ABC):
    @abstractmethod
    def send(self, sender_id: str, recipient_id: str, message: Message):
        pass

    @abstractmethod
    def receive(self, agent_id: str):
        pass

# MODULE GOAL: manages all aspects of inter-agent communication in multi-agent configs

# TODO::DESIGN::
#   Support various communication patterns: eg. direct point-to-point, broadcast, pub-sub, request-reply
#   Pluggable protocol handlers: integrate different communication proto/standards
#       internal or external protocols

# TODO::COMPONENTS::
#   Message Bus/Routing sys: internal dispatching messages between agents
#   Agent Directory/Discovery Service: agents can find and address each other
#   Serialization/deserialization: conversion of message to and from transmittable format
#   Standardized Message Format: common structure for messages w/ headers
#   Protocols for negotiation, agreement, task handoff: high-level interaction protocols built on top of basic messaging
