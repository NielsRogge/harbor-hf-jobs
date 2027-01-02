#!/usr/bin/env python3
"""A "Benchmarks" link in the top bar and a "Benchmarks" section on the Local LLM Leaderboard Space's index.html.

User, 2027-01-02: 'Can you add a new "Benchmarks" button to the top bar so that we have "Methodology", "Benchmarks", "Table" and
"Request"? Clicking on it should auto-scroll to the "Benchmarks" section, which lists DeepSWE, TB 2.1 and 4.1, AutomationBench
and OmniScience.' The five boards were already next to each other; they get a heading with a link to each. The top bar's links
scroll smoothly (at once with reduced motion) and correct themselves if charts that load on the way move the section.

A patch at anchors of the current page; a page that already has it is left unchanged.

    python3 scripts/space_benchmarks_nav.py IN.html OUT.html
"""
import sys

MARK = "benchmarks-nav-0102"
BOARDS = (("deepswe-leaderboard", "DeepSWE"), ("tb21-leaderboard", "Terminal-Bench 2.1"), ("tb41-leaderboard", "Terminal-Bench 4.1"),
          ("automationbench-leaderboard", "AutomationBench"), ("omniscience-leaderboard", "AA-Omniscience"))
SECTION = f"""  <!-- {MARK} -->
  <section class="ds-bench" id="benchmarks" aria-labelledby="benchmarks-h">
    <h2 id="benchmarks-h">Benchmarks</h2>
    <p>One leaderboard per benchmark, with each run's own score.</p>
    <ul class="ds-legend ds-legend-orgs" aria-label="Benchmarks">
{chr(10).join(f'      <li class="ds-olink"><a href="#{i}">{t}</a></li>' for i, t in BOARDS)}
    </ul>
  </section>

"""
CSS = """  .ds-bench { margin-top: 16px; scroll-margin-top: 16px; }   /* benchmarks-nav-0102 */
  .ds-bench h2 { font-family: var(--font-sans); font-size: 26px; font-weight: 700; letter-spacing: -.015em; line-height: 1.2; margin: 0; }
  .ds-bench p { margin: 4px 0 12px; font-size: 15px; color: var(--color-fg-muted); }
  .ds-card[id] { scroll-margin-top: 16px; }
  @media (min-width: 721px) and (max-width: 800px) { .hf-brand { font-size: 22px; } .hf-nav { gap: 14px; } }   /* four links and GitHub fit */
"""
JS = """<script>
// benchmarks-nav-0102: links to a section of this page scroll to it, and again if charts loading on the way moved it.
document.querySelectorAll('.hf-nav a[href^="#"], .ds-bench a[href^="#"]').forEach((a) => a.addEventListener('click', (e) => {
  const to = document.getElementById(a.hash.slice(1));
  if (!to || e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  history.pushState(null, '', a.hash);
  const go = (behavior) => to.scrollIntoView({behavior, block: 'start'});
  let last = null, n = 0, stop = false;
  const end = () => { stop = true; };
  ['wheel', 'touchstart', 'keydown', 'mousedown'].forEach((t) => addEventListener(t, end, {once: true, passive: true}));
  go(matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth');
  const check = () => {   // once the scroll has settled, for up to 4 s, unless the reader scrolls
    if (stop || ++n > 20) return;
    const y = scrollY;
    if (y === last) go('instant');
    last = y;
    setTimeout(check, 200);
  };
  setTimeout(check, 200);
}));
</script>
"""
EDITS = (
    ('    <a href="#table">Table</a>\n    <a href="methodology.html">Methodology</a>\n',
     '    <a href="methodology.html">Methodology</a>\n    <a href="#benchmarks">Benchmarks</a>\n    <a href="#table">Table</a>\n'),
    ('  <section class="ds-card ds-lb" id="deepswe-leaderboard"', SECTION + '  <section class="ds-card ds-lb" id="deepswe-leaderboard"'),
    ("  .ds-card h2 { font-size:", CSS + "  .ds-card h2 { font-size:"),
    ("</body>", JS + "</body>"),
)


def patch(html: str) -> str:
    if MARK in html:
        return html
    missing = [i for i, _ in BOARDS if f'id="{i}"' not in html]
    if missing:
        raise SystemExit("no board on the page for: " + ", ".join(missing))
    for old, new in EDITS:
        if html.count(old) != 1:
            raise SystemExit(f"anchor found {html.count(old)} times, not once: {old[:90]}")
        html = html.replace(old, new)
    return html


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        page = f.read()
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        f.write(patch(page))
