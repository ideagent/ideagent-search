import socket

import httpx

from ideagent_search import Fetcher
from ideagent_search import fetch as fetch_module

PUBLIC_IP = "93.184.216.34"
PRIVATE_IP = "10.0.0.5"


def addrinfo(*ips):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ips]


def html_response(req):
    return httpx.Response(200, headers={"content-type": "text/html"}, text="hello")


def fetcher_for(handler):
    return Fetcher(httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_connects_to_the_checked_address_and_keeps_host_and_sni(monkeypatch):
    monkeypatch.setattr(
        fetch_module.socket, "getaddrinfo", lambda *a: addrinfo(PUBLIC_IP)
    )
    seen = []

    def handler(req):
        seen.append(req)
        return html_response(req)

    got = await fetcher_for(handler).fetch_many(["https://example.com:8443/a?q=1"])
    assert got == {"https://example.com:8443/a?q=1": "hello"}
    req = seen[0]
    assert req.url.host == PUBLIC_IP and req.url.port == 8443
    assert req.url.path == "/a" and req.url.query == b"q=1"
    assert req.headers["host"] == "example.com:8443"
    assert req.extensions["sni_hostname"] == "example.com"


async def test_dns_answer_changing_after_the_check_cannot_reach_a_private_host(
    monkeypatch,
):
    answers = iter([addrinfo(PUBLIC_IP), addrinfo(PRIVATE_IP)])
    monkeypatch.setattr(fetch_module.socket, "getaddrinfo", lambda *a: next(answers))
    seen = []

    def handler(req):
        seen.append(req.url.host)
        return html_response(req)

    await fetcher_for(handler).fetch_one("http://rebind.example/")
    assert seen == [PUBLIC_IP]  # the request never resolved the name again


async def test_host_with_any_private_address_is_refused(monkeypatch):
    monkeypatch.setattr(
        fetch_module.socket, "getaddrinfo", lambda *a: addrinfo(PUBLIC_IP, PRIVATE_IP)
    )
    fetcher = fetcher_for(html_response)
    assert await fetcher.fetch_one("http://mixed.example/") is None
    assert fetcher.failures == {"not public": 1}


async def test_next_address_is_tried_when_one_cannot_be_reached(monkeypatch):
    monkeypatch.setattr(
        fetch_module.socket,
        "getaddrinfo",
        lambda *a: addrinfo("93.184.216.35", PUBLIC_IP),
    )

    def handler(req):
        if req.url.host == "93.184.216.35":
            raise httpx.ConnectError("unreachable")
        return html_response(req)

    assert await fetcher_for(handler).fetch_one("http://dual.example/") == "hello"


async def test_redirect_hops_are_pinned_and_checked_separately(monkeypatch):
    hosts = {"a.example": PUBLIC_IP, "b.example": "93.184.216.40"}
    monkeypatch.setattr(
        fetch_module.socket, "getaddrinfo", lambda host, *a: addrinfo(hosts[host])
    )
    seen = []

    def handler(req):
        seen.append((req.url.host, req.headers["host"]))
        if req.headers["host"] == "a.example":
            return httpx.Response(302, headers={"location": "http://b.example/x"})
        return html_response(req)

    assert await fetcher_for(handler).fetch_one("http://a.example/") == "hello"
    assert seen == [(PUBLIC_IP, "a.example"), ("93.184.216.40", "b.example")]


async def test_unreachable_host_is_counted_not_raised(monkeypatch):
    monkeypatch.setattr(
        fetch_module.socket, "getaddrinfo", lambda *a: addrinfo(PUBLIC_IP)
    )

    def handler(req):
        raise httpx.ConnectError("down")

    fetcher = fetcher_for(handler)
    assert await fetcher.fetch_one("http://down.example/") is None
    assert fetcher.failures == {"connect failed": 1}
