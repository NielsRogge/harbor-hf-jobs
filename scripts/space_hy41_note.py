"""Say on the Hy4.1-flash llama.cpp rows why they take so long per task: how llama.cpp serves the architecture, not the model.

The Uncensored GGUF takes about 139 minutes per DeepSWE task, the INT4 checkpoint on vLLM about 26, with the same output
tokens per task. llama.cpp (b13681) forces a unified KV cache for hy_v4_flash and rebuilds the sparse-attention index from
its cells for every batch, so a request slows down with the context of all 4 slots. Row notes show in the hover cards and
the table. The GSQ-RCO note covers all its quants and gives no numbers of its own: those runs have not finished.

A patch at an anchor of the current index.html (several sessions edit the page):
    python3 scripts/space_hy41_note.py IN.html OUT.html
"""
import json
import sys

from space_bar_logos import apply

MARK = r"[/^Hy4\.1-flash Uncensored\b"

CAUSE = ("Slow because of the serving setup, not the model: llama.cpp keeps the context of all 4 parallel tasks in one shared "
         "cache for this architecture, so each request slows down as the others' contexts grow.")
UNCENSORED = (CAUSE + " DeepSWE takes about 139 minutes per task here and about 26 for Hy4.1-flash INT4 on vLLM, with about "
              "the same output tokens per task. Agent time limit hit: 11 of 113 DeepSWE trials (INT4: 3 of 110) and 26 of 87 "
              "on TB 2.1 (INT4: 8 of 87).")

ANCHOR = "  const DS_ROW_NOTES = ["
EDITS = [(ANCHOR, ANCHOR + "".join(f"[{regex}, {json.dumps(text, ensure_ascii=False)}], " for regex, text in (
    (r"/^Hy4\.1-flash Uncensored\b.*\(llama\.cpp\b/", UNCENSORED),
    (r"/^Hy4\.1-flash GSQ-RCO\b.*\(llama\.cpp\b/", CAUSE),
)))]


def patch(s):
    if MARK in s:
        raise SystemExit("already patched")
    return apply(s, EDITS)


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
