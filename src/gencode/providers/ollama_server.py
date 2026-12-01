"""Reaching an Ollama server: on this computer, on another machine on the LAN or VPN, or at a URL."""

from __future__ import annotations

import http.client
import ipaddress
import json
import re
import socket
import ssl
import urllib.error
import urllib.request
from typing import Any, Union
from urllib.parse import urlsplit

from ._ssl import ssl_context

DEFAULT_PORT = 11434
DEFAULT_BASE_URL = f"http://localhost:{DEFAULT_PORT}"
CHECK_TIMEOUT_S = 5
MAX_MODEL_LIST_BYTES = 5 * 1024 * 1024

_HOST_NAME = re.compile(r"[a-z0-9_]([a-z0-9_.-]*[a-z0-9_])?\.?")

# this computer, private networks, link-local, and the 100.64/10 range used by VPNs such as Tailscale
_LOCAL_NETWORKS = [
    ipaddress.ip_network(n)
    for n in (
        "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10",
        "::1/128", "fc00::/7", "fe80::/10",
    )
]  # fmt: skip

_IP = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


class OllamaConnectionError(RuntimeError):
    """The Ollama server can't be reached, isn't Ollama, or dropped the connection."""


# ---- addresses ----


def normalize_address(text: str) -> str:
    """Turn what the user typed into a base URL; raises ValueError with a readable reason.

    '192.168.1.50', 'gpu-pc' and 'gpu-pc:8080' get http:// and, if there's no port, Ollama's port 11434.
    A full http(s):// URL is used as given, so without a port it uses the normal one (80 or 443).
    """
    text = text.strip().strip("\"'").strip()
    if not text:
        raise ValueError("enter an IP address, a computer name or a URL")
    if not text.isascii() or not text.isprintable() or " " in text:
        raise ValueError("an address can't contain spaces or special characters")

    has_scheme = "://" in text
    if not has_scheme:
        try:
            if ipaddress.ip_address(text).version == 6:
                text = f"[{text}]"  # a bare IPv6 address needs brackets in a URL
        except ValueError:
            pass
        text = "http://" + text

    try:
        parts = urlsplit(text)
        host = parts.hostname or ""
    except ValueError:
        raise ValueError("that is not a valid address") from None
    if parts.scheme not in ("http", "https"):
        raise ValueError("the URL must start with http:// or https://")
    if "@" in parts.netloc:
        raise ValueError("gencode can't send a username or password to Ollama; enter the address without them")
    if parts.query or parts.fragment:
        raise ValueError("enter only the server's address, without ? or #")
    try:
        port = parts.port
    except ValueError:
        port = 0
    if port == 0:
        raise ValueError("the port must be a number from 1 to 65535")

    ip: _IP | None = None
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if re.fullmatch(r"[\d.]+", host):
            raise ValueError(f"{host} is not a valid IP address; it should look like 192.168.1.50") from None
    if ip is None and (not _HOST_NAME.fullmatch(host) or ".." in host):
        raise ValueError("that is not a valid IP address or computer name")
    if "%" in host:
        raise ValueError("IPv6 addresses with a % zone are not supported")
    if ip is not None and ip.is_unspecified:
        raise ValueError(
            f"{host} is only for the OLLAMA_HOST setting on the Ollama machine; enter that machine's real IP address"
        )

    if port is None and not has_scheme:
        port = DEFAULT_PORT
    netloc = f"[{host}]" if ip is not None and ip.version == 6 else host
    if port is not None:
        netloc += f":{port}"
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):  # an OpenAI-style URL; the native API lives at the root
        path = path[: -len("/v1")]
    return f"{parts.scheme}://{netloc}{path}"


def _resolve(host: str) -> list[_IP]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        found = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    return [ipaddress.ip_address(str(entry[4][0]).split("%")[0]) for entry in found]


def _is_local_ip(ip: _IP) -> bool:
    ip = getattr(ip, "ipv4_mapped", None) or ip  # ::ffff:192.168.1.50
    return any(ip in network for network in _LOCAL_NETWORKS)


def is_this_computer(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_local_network(url: str) -> bool:
    """True for this computer and for private LAN/VPN addresses, including names that resolve to them."""
    if is_this_computer(url):
        return True
    host = urlsplit(url).hostname or ""
    ips = _resolve(host)
    if not ips:
        return "." not in host  # a bare computer name can only be on the local network
    return all(_is_local_ip(ip) for ip in ips)


def is_unencrypted_public(url: str) -> bool:
    return urlsplit(url).scheme == "http" and not is_local_network(url)


# ---- requests ----


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Fail on redirects instead of following them: urllib would turn the chat POST into a GET, and the
    conversation must only go to the server the user chose."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def open_ollama(request: urllib.request.Request, timeout: float | None = None) -> Any:
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.HTTPSHandler(context=ssl_context()),
        _NoRedirect(),
    ]
    if is_local_network(request.full_url):
        # urllib uses the system proxy (on Windows, also the one in Windows settings), and a company
        # proxy usually can't reach machines on the LAN
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open(request, timeout=timeout)


def _port_hint(base_url: str) -> str:
    parts = urlsplit(base_url)
    if parts.scheme == "http" and parts.port is None:
        return f" This URL has no port, so port 80 was used; Ollama normally uses {DEFAULT_PORT}."
    return ""


def explain_connection_error(base_url: str, error: Exception) -> str:
    """A readable reason, and what to check, for a failed connection."""
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    parts = urlsplit(base_url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    here = is_this_computer(base_url)

    if isinstance(reason, socket.gaierror):
        text = f"Can't find a computer named '{parts.hostname}'. Check the spelling, or use its IP address."
    elif isinstance(reason, TimeoutError):
        text = f"No answer from {base_url}. "
        if here:
            text += "Check that Ollama is running properly on this computer."
        else:
            text += (
                "Check the address, that the machine is on and on the same network or VPN, and that its "
                f"firewall allows incoming TCP port {port}."
            )
    elif isinstance(reason, ConnectionRefusedError):
        text = f"{base_url} refused the connection. "
        if here:
            text += "Start Ollama on this computer, then try again."
        else:
            text += (
                "Ollama may not be running there, or may only accept connections from its own machine: "
                "set OLLAMA_HOST=0.0.0.0 on that machine and restart Ollama. Also check the port."
            )
    elif isinstance(reason, ssl.SSLCertVerificationError):
        text = f"The HTTPS certificate of {base_url} isn't trusted: {getattr(reason, 'verify_message', '') or reason}"
    elif isinstance(reason, ssl.SSLError):
        text = f"Couldn't set up HTTPS with {base_url}. Ollama itself only uses http://, so try that if there's no HTTPS proxy."
    else:
        text = f"Can't connect to {base_url}: {reason or type(reason).__name__}"
    return text + _port_hint(base_url)


def _explain_status(base_url: str, error: urllib.error.HTTPError) -> str:
    if 300 <= error.code < 400:
        target = str(error.headers.get("Location") or "another address")
        shown = "".join(c for c in target if c.isprintable())[:200]
        return f"{base_url} redirects to {shown}. Enter the final server address instead."
    if error.code in (401, 407):
        return f"{base_url} asks for a login (HTTP {error.code}), and gencode can't send Ollama credentials."
    if error.code == 403:
        return (
            f"{base_url} refused access (HTTP 403). It may need a login, which gencode can't send, "
            "or Ollama may not accept requests for this host name."
        )
    return f"{base_url} answered with HTTP {error.code}, so it may not be an Ollama server.{_port_hint(base_url)}"


def list_models(base_url: str, timeout: float = CHECK_TIMEOUT_S) -> list[str]:
    """Names of the models on the server. Also the connection check: raises OllamaConnectionError with a
    readable reason if the server can't be reached or isn't Ollama. Sends nothing from the conversation."""
    try:
        with open_ollama(urllib.request.Request(f"{base_url}/api/tags"), timeout) as resp:
            data = json.loads(resp.read(MAX_MODEL_LIST_BYTES))
    except urllib.error.HTTPError as e:
        with e:
            raise OllamaConnectionError(_explain_status(base_url, e)) from None
    except (OSError, http.client.HTTPException) as e:
        raise OllamaConnectionError(explain_connection_error(base_url, e)) from None
    except ValueError:  # not JSON
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("models", ""), (list, type(None))):
        raise OllamaConnectionError(f"{base_url} answered, but it isn't an Ollama server.{_port_hint(base_url)}")
    names = [m.get("name") for m in data["models"] or [] if isinstance(m, dict)]
    # printable only: these names come from another machine and are shown in the terminal
    return [n for n in names if isinstance(n, str) and n and n.isprintable()]
