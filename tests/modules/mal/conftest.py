# <NOT_REVIEWED>
# tests/modules/mal/conftest.py
import ssl

import pytest

from fairlib.modules.mal import client_per_loop


@pytest.fixture
def breaker_settings(monkeypatch):
    """A function that sets the breaker settings each Resilience built afterwards reads.

    Its keywords are BreakerSettings fields; the settings come back after
    the test. A Resilience builds its own breaker registry, so no breaker
    state outlives the adapter or guard that owns it.
    """
    import fairlib.core.config as config_mod
    from fairlib.core.config_schemas import BreakerSettings

    def configure(**fields) -> None:
        unknown = sorted(set(fields) - set(BreakerSettings.model_fields))
        if unknown:
            pytest.fail(f"breaker_settings got keys BreakerSettings lacks: {unknown}")
        monkeypatch.setattr(config_mod.settings, "breaker", BreakerSettings(**fields))

    return configure


@pytest.fixture(params=["unreadable-pem", "missing-file"])
def break_tls_context(request, monkeypatch, tmp_path):
    """A function that makes the next shared TLS context build fail; it returns the raw error type.

    It points SSL_CERT_FILE at a file with no certificate in it (ssl.SSLError)
    or at a file that does not exist (FileNotFoundError) and drops the built
    context, so the next client an adapter builds fails building it: called
    before construction it fails the constructor's client, called after it
    fails the next call's or read's client. The built context comes back
    after the test.
    """

    def apply() -> type:
        if request.param == "unreadable-pem":
            bundle = tmp_path / "bundle.pem"
            bundle.write_text("not a certificate\n")
            expected: type = ssl.SSLError
        else:
            bundle = tmp_path / "missing.pem"
            expected = FileNotFoundError
        monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
        monkeypatch.setattr(client_per_loop, "_tls_context", None)
        return expected

    return apply
