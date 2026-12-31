"""The site header fits narrow phones (2026-12-31: the "GitHub" button pushed methodology.html 11 px sideways on an iPhone
13). Both page tools add the same idempotent rule: render (methodology.html) and fixup (index.html)."""
import pytest

from scripts import space_index_v03 as index
from scripts import space_methodology_v03 as meth

HEAD = '<html><head><style>.hf-brand{}</style></head><body><header class="hf-header"><a class="hf-cta">GitHub</a></header>'


def test_fit_header_adds_rule_once():
    out = meth.fit_header(HEAD + "</body></html>")
    assert out.count(meth.HEADER_FIT_MARK) == 1
    assert out.index(meth.HEADER_FIT_MARK) < out.index("</head>")
    assert "@media (max-width: 420px)" in out and ".hf-nav { flex: none; }" in out
    assert "text-overflow: ellipsis" in out and "white-space: nowrap" in out
    assert meth.fit_header(out) == out   # idempotent


def test_fit_header_refuses_unknown_page():
    with pytest.raises(SystemExit):
        meth.fit_header('<html><body><header class="hf-header"></header></body></html>')
    assert meth.fit_header("<p>no site header</p>") == "<p>no site header</p>"


def test_render_and_fixup_carry_the_rule():
    page = HEAD + '<main class="hf-main">old</main><footer></footer></body></html>'
    out = meth.render(page)
    assert meth.HEADER_FIT_MARK in out and meth.render(out) == out
    assert "no narrow-phone header rule (fit_header)" in meth.problems(page)
    old = index.LIVE_FIXES[0][0]
    idx = index.fixup_html(HEAD.replace("</head>", f"</head>{index.MARK}<script>{old}</script>"))
    assert meth.HEADER_FIT_MARK in idx and index.fixup_html(idx) == idx
