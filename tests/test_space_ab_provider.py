"""The index page names every AutomationBench provider (2026-12-31: "mistral" showed in lower case), and `fixup` brings an
already-patched page up to date."""
import pytest

from scripts import space_index_v03 as page

OLD = page.LIVE_FIXES[0][0]


def test_patch_names_mistral():
    assert any(page.AB_PROVIDER_JS in new for _, new in page.INDEX_EDITS)
    assert "mistral: 'Mistral'" in page.AB_PROVIDER_JS


def test_fixup_live_page():
    html = f"{page.MARK}<script>{OLD}</script>"
    out = page.fixup_html(html)
    assert page.AB_PROVIDER_JS in out and OLD not in out
    assert page.fixup_html(out) == out   # idempotent


def test_fixup_refuses_unpatched_or_moved():
    with pytest.raises(SystemExit):
        page.fixup_html(f"<script>{OLD}</script>")
    with pytest.raises(SystemExit):
        page.fixup_html(f"{page.MARK}<script>window.dsAbProvider = () => 1;</script>")
