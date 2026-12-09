"""Safe, size-capped page fetching.

Search results are untrusted input, so the fetcher refuses non-http(s) URLs,
private/loopback/link-local addresses (SSRF), re-checks every redirect hop,
and stops reading after `max_bytes`.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from collections import Counter
from urllib.parse import urljoin, urlparse

import httpx

logger = logging.getLogger(__name__)

# Wikipedia (and other sites following the Wikimedia robot policy) answer 403 unless the
# user agent carries a contact URL or email. To use your own contact, pass a client:
#   Fetcher(httpx.AsyncClient(headers={"User-Agent": "my-app/1.0 (+https://my.site)"}))
USER_AGENT = "ideagent_search/0.1 (+https://pypi.org/project/ideagent-search/)"
_OK_TYPES = ("text/html", "application/xhtml", "text/plain", "text/markdown")


async def public_addresses(url: str) -> list[str]:
    """The IP addresses `url` resolves to, or [] unless it is http(s) and every address is public."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return []
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, p.hostname, None)
    except OSError:
        return []
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    if not addresses or not all(ipaddress.ip_address(a).is_global for a in addresses):
        return []
    return addresses


async def is_public_url(url: str) -> bool:
    return bool(await public_addresses(url))


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _pin_to_address(url: str, address: str | None) -> tuple[str, dict, dict]:
    """Request target that connects to `address` but still speaks for the original host.

    The address was checked by `public_addresses`; connecting to it directly stops a DNS
    answer that changes between the check and the connection (DNS rebinding). The Host header
    and the TLS server name keep the original hostname, so virtual hosts and certificates work.
    """
    p = urlparse(url)
    if address is None or p.hostname is None or _is_ip_literal(p.hostname):
        return url, {}, {}
    ip = f"[{address}]" if ":" in address else address
    host = p.hostname
    if p.port:
        ip, host = f"{ip}:{p.port}", f"{host}:{p.port}"
    extensions = {"sni_hostname": p.hostname} if p.scheme == "https" else {}
    return p._replace(netloc=ip).geturl(), {"Host": host}, extensions


class Fetcher:
    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        timeout: float = 8.0,
        max_bytes: int = 1_500_000,
        concurrency: int = 4,
        allow_private: bool = False,
        max_redirects: int = 3,
    ):
        self._own = client is None
        self.client = client or httpx.AsyncClient(
            timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=False
        )
        self.max_bytes = max_bytes
        self.allow_private = allow_private
        self.max_redirects = max_redirects
        self._sem = asyncio.Semaphore(concurrency)
        #: why fetches returned None, e.g. {"http 403": 2, "not public": 1}
        self.failures: Counter[str] = Counter()

    async def aclose(self) -> None:
        if self._own:
            await self.client.aclose()

    def _fail(self, url: str, reason: str) -> None:
        self.failures[reason] += 1
        logger.debug("fetch failed (%s): %s", reason, url)

    async def _get(
        self, url: str, address: str | None
    ) -> tuple[str | None, str | None]:
        """One GET. Returns (redirect_url, body); both are None when the fetch failed."""
        target, headers, extensions = _pin_to_address(url, address)
        async with self.client.stream(
            "GET", target, headers=headers, extensions=extensions
        ) as r:
            if r.is_redirect:
                loc = r.headers.get("location")
                if not loc:
                    self._fail(url, "redirect without location")
                    return None, None
                return urljoin(url, loc), None
            if r.status_code != 200:
                self._fail(url, f"http {r.status_code}")
                return None, None
            ctype = r.headers.get("content-type", "").lower()
            if not any(t in ctype for t in _OK_TYPES):
                self._fail(url, "content type")
                return None, None
            buf = bytearray()
            async for part in r.aiter_bytes():
                buf.extend(part)
                if len(buf) >= self.max_bytes:
                    break
            return None, bytes(buf).decode(r.encoding or "utf-8", errors="replace")

    async def fetch_one(self, url: str) -> str | None:
        async with self._sem:
            try:
                for _ in range(self.max_redirects + 1):
                    addresses = (
                        [None] if self.allow_private else await public_addresses(url)
                    )
                    if not addresses:
                        return self._fail(url, "not public")
                    # A host may list addresses we cannot reach (IPv6 on an IPv4-only network).
                    for address in addresses:
                        try:
                            redirect, body = await self._get(url, address)
                        except (httpx.ConnectError, httpx.ConnectTimeout):
                            continue
                        break
                    else:
                        return self._fail(url, "connect failed")
                    if redirect is None:
                        return body
                    url = redirect
                return self._fail(url, "too many redirects")
            except (httpx.HTTPError, asyncio.TimeoutError) as exc:
                return self._fail(url, type(exc).__name__)

    async def fetch_many(self, urls: list[str]) -> dict[str, str | None]:
        results = await asyncio.gather(*(self.fetch_one(u) for u in urls))
        return dict(zip(urls, results))
