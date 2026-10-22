# <NOT_REVIEWED>
import ssl

import pytest

from fairlib.modules.mal import _sync_bridge
from fairlib.modules.mal.circuit_breaker import CircuitBreakerRegistry


@pytest.fixture(autouse=True)
def _reset_circuit_breaker_registries():
    """Prevent cross-test and subset-run poisoning from shared breaker state."""
    yield
    CircuitBreakerRegistry.reset_all()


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
        monkeypatch.setattr(_sync_bridge, "_tls_context", None)
        return expected

    return apply
