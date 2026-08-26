"""Top-level fairlib re-exports for tool extension primitives and agent config."""

from fairlib import (
    AgentFactory,
    ModelDescription,
    PromptsReloadedEvent,
    deterministic_view,
    extract_config,
    extract_multi_agent_config,
    load_agent,
    load_prompts_into_agent,
    load_multi_agent,
    save_agent_config,
    save_multi_agent_config,
    NetworkEgressDeniedError,
    SideEffect,
    StringInput,
    TextResult,
    ToolInvocationError,
    ToolOutput,
    configure_settings,
    load_settings,
)


def test_tool_primitives_importable_from_fairlib() -> None:
    assert SideEffect.READ_ONLY.value == "read_only"
    assert SideEffect.EXTERNAL_READ.value == "external_read"
    assert issubclass(TextResult, ToolOutput)
    assert StringInput.__name__ == "StringInput"
    assert issubclass(NetworkEgressDeniedError, ToolInvocationError)
    assert callable(configure_settings)
    assert callable(load_settings)


def test_version_importable_from_fairlib() -> None:
    import importlib.metadata

    import fairlib

    assert isinstance(fairlib.__version__, str)
    assert fairlib.__version__
    assert "__version__" in fairlib.__all__
    assert fairlib.__version__ == importlib.metadata.version("fair-llm")


def test_grounding_types_importable_from_fairlib() -> None:
    from fairlib import (
        CitationCheckStatus,
        CitationVerifier,
        CitationVerificationError,
        GroundedContextBuilder,
        extract_citations,
    )

    assert CitationCheckStatus.VERIFIED.value == "verified"
    assert callable(extract_citations)
    assert GroundedContextBuilder is not None
    assert CitationVerifier is not None
    assert issubclass(CitationVerificationError, Exception)


def test_all_public_names_resolve_via_getattr() -> None:
    import fairlib

    for name in fairlib.__all__:
        assert getattr(fairlib, name) is not None


def test_agent_config_verbs_importable_from_fairlib() -> None:
    assert callable(save_agent_config)
    assert callable(load_agent)
    assert callable(load_prompts_into_agent)
    assert callable(save_multi_agent_config)
    assert callable(load_multi_agent)
    assert callable(extract_config)
    assert callable(extract_multi_agent_config)
    assert callable(deterministic_view)
    assert AgentFactory is not None
    assert ModelDescription is not None
    assert PromptsReloadedEvent is not None
