from __future__ import annotations

import re

from bs4 import BeautifulSoup

from modellens.utils.text import normalize_text

_DROP_TAGS = ("script", "style", "nav", "footer", "header", "noscript", "svg", "form", "aside")


def html_to_text(html: str) -> tuple[str, str | None]:
    """Return (main text, title). Keeps paragraph / list / table text, drops navigation chrome."""
    soup = BeautifulSoup(html or "", "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else None
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    blocks = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "pre", "blockquote"]):
        txt = el.get_text(" ", strip=True)
        if txt:
            blocks.append(txt)
    full = main.get_text(" ", strip=True)
    text = "\n".join(blocks) if blocks else full
    # div-built pages (spec cards, JS-hydrated docs) lose most text to block extraction: fall back to
    # the whole main region when blocks capture less than half of it
    if len(text) < 0.5 * len(full):
        text = full
    return clean_text(text), title


_URL = re.compile(r"https?://\S+")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_USER = re.compile(r"(?<!\w)u/[A-Za-z0-9_-]+|(?<!\w)@[A-Za-z0-9_]{2,}")


def clean_text(text: str, strip_personal: bool = False) -> str:
    text = _MD_LINK.sub(r"\1", text or "")
    if strip_personal:  # public posts: drop e-mails and @handles (we do not store usernames)
        text = _EMAIL.sub("[email]", text)
        text = _USER.sub("[user]", text)
    return normalize_text(text)


def strip_urls(text: str) -> str:
    return normalize_text(_URL.sub("", text))
