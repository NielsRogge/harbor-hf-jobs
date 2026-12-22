# One-off patch applied to the Space index.html on 2026-12-22 (Space commit cf8f7862). Run from the repo root.
# Logos, names and colours for AtomicChat and magnitudedev (their Hub avatars, 48x48 PNG).
import base64, sys
p = sys.argv[1]; s = open(p).read()
L = "viz/logos/"
b64 = {o: "data:image/png;base64," + base64.b64encode(open(L + f, "rb").read()).decode() for o, f in (("AtomicChat", "AtomicChat.png"), ("magnitudedev", "magnitudedev.png"))}
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
if '"AtomicChat"' not in s.split("window.dsLogos = {", 1)[1][:200000].split("};", 1)[0]:
    rep("window.dsLogos = {", "window.dsLogos = {" + "".join(f'"{o}": "{u}", ' for o, u in b64.items()))
rep("'harness-hub': 'harness-hub'};", "'harness-hub': 'harness-hub', AtomicChat: 'Atomic Chat', magnitudedev: 'Magnitude'};")
rep("      'harness-hub': ['#D97706', '#F59E0B'],    // yellow face\n",
    "      'harness-hub': ['#D97706', '#F59E0B'],    // yellow face\n"
    "      AtomicChat: ['#0F766E', '#2DD4BF'],       // black asterisk (black is bottlecapai's): teal, free in the palette\n"
    "      magnitudedev: ['#1E3A8A', '#818CF8'],     // navy monitor face\n")
open(p, "w").write(s); print("ok")
