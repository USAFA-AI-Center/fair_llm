"""
Abstract class for validating and sandboxing input/tool execution.
"""
from abc import ABC, abstractmethod


class AbstractSecurityManager(ABC):
    @abstractmethod
    def validate_input(self, input_data: str) -> bool:
        pass

# MODULE GOAL: Ensure the secure and ethical operation of the agentic system.

# TODO::DESIGN::
#   Pluggable sandboxing solutions: interface for integrating different code execution sandboxing technologies
#   Modular Access Control Policies: defining and enforcing permissions for tool usage, data access, and inter-agent comms
#   In/Out validation/sanitization: filters and validators to mitigate risks like prompt injections
#       or malicious data payloads

# TODO::COMPONENTS::
#   SandboxEnvManager: integrates with Docker for ex to provide isolated execution envs
#   Prompt analysis and injection detection: analyze incoming prompts for potential injection attacks
#   Data Access Control and Encryption: enforce policies on data access and ensure sensitive data is encrypted at rest and in transit
#   Audit Logging: securely logging all critical actions, decisions, and data accesses for security reviews and incident response
