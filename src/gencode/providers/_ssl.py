from __future__ import annotations

import ssl


def ssl_context() -> ssl.SSLContext:
    # Python 3.13+ turns on VERIFY_X509_STRICT, which rejects the CA certs used by many corporate
    # proxies / antivirus HTTPS inspection ("Basic Constraints of CA cert not marked critical").
    # Drop only that strictness flag; the certificate chain and hostname are still verified.
    ctx = ssl.create_default_context()
    strict = getattr(ssl, "VERIFY_X509_STRICT", 0)
    ctx.verify_flags &= ~strict
    return ctx
