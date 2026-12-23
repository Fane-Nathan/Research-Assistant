"""Fetching web pages, against a server on this machine."""

import asyncio

import fitz
import pytest
from aiohttp import web

from hybrid_search_rag.data_handling import resource_fetcher as fetcher

PAGE = """<html><head><title>Sensor faults</title></head><body><nav>Menu</nav><article>
<h1>Sensor faults</h1>
<p>A delayed sensor reports where the robot was a few steps ago, not where it is now.</p>
<p>A controller that remembers recent steps can make up for part of that delay.</p>
</article></body></html>"""


def pdf_bytes():
    document = fitz.open()
    document.new_page().insert_text((72, 72), "A paper about delayed sensors.")
    return document.tobytes()


async def fetch_from_test_server(paths, host="127.0.0.1"):
    app = web.Application()
    app.router.add_get("/page", lambda r: web.Response(text=PAGE, content_type="text/html"))
    app.router.add_get("/file", lambda r: web.Response(body=pdf_bytes(), content_type="application/octet-stream"))
    app.router.add_get("/moved", lambda r: web.Response(status=302, headers={"Location": "/page"}))
    app.router.add_get("/loop", lambda r: web.Response(status=302, headers={"Location": "/loop"}))
    app.router.add_get("/inside", lambda r: web.Response(status=302, headers={"Location": "http://10.0.0.1/"}))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    base = f"http://{host}:{site._server.sockets[0].getsockname()[1]}"
    try:
        return await fetcher.crawl_and_fetch_web_articles([base + path for path in paths])
    finally:
        await runner.cleanup()


@pytest.fixture
def allow_test_server(monkeypatch):
    def allow(url):
        return url.startswith("http://127.0.0.1:")

    monkeypatch.setattr(fetcher, "_is_public_url", allow)


def test_a_page_gives_its_title_and_main_text(allow_test_server):
    [article] = asyncio.run(fetch_from_test_server(["/page"]))
    assert article["title"] == "Sensor faults"
    assert "delayed sensor" in article["content"]
    assert "Menu" not in article["content"]


def test_redirects_are_followed_and_failures_are_skipped(allow_test_server):
    articles = asyncio.run(fetch_from_test_server(["/moved", "/missing", "/loop"]))
    assert len(articles) == 1


def test_a_redirect_into_a_private_network_is_refused(allow_test_server, caplog):
    assert asyncio.run(fetch_from_test_server(["/inside"])) == []
    # Refused before connecting, not because nothing answered there.
    assert "isn't public: http://10.0.0.1/" in caplog.text


def test_a_pdf_is_read_whatever_type_the_server_gives_it(allow_test_server):
    [article] = asyncio.run(fetch_from_test_server(["/file"]))
    assert "delayed sensors" in article["content"]


def test_the_same_address_twice_is_fetched_once(allow_test_server):
    assert len(asyncio.run(fetch_from_test_server(["/page", "/page"]))) == 1


@pytest.mark.parametrize("host", ["localhost", "0x7f.1"])
def test_names_that_lead_to_this_machine_are_refused(host):
    # The server there would answer, so only the check can stop this.
    assert asyncio.run(fetch_from_test_server(["/page"], host=host)) == []


def test_the_resolver_says_why():
    async def resolve():
        await fetcher.PublicResolver().resolve("localhost")

    with pytest.raises(OSError, match="not a public address"):
        asyncio.run(resolve())


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.1.2.3/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "file:///etc/passwd",
        "ftp://93.184.216.34/",
    ],
)
def test_private_addresses_are_not_public(url):
    assert fetcher._is_public_url(url) is False


def test_a_public_address_is_allowed():
    assert fetcher._is_public_url("https://93.184.216.34/") is True
