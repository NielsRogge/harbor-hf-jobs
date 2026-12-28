"""Add the DRAFT "estimated MacBook speed" cards to a copy of the live index.html.  usage: apply_mac.py SRC_HTML DST_HTML
Every insertion is anchored on exact text of the live page; the script stops if an anchor is missing or not unique."""
import sys

src, dst = sys.argv[1], sys.argv[2]
h = open(src, encoding="utf-8").read()

def put(anchor, new, before=False):
    global h
    n = h.count(anchor)
    if n != 1:
        sys.exit(f"anchor found {n} times: {anchor[:80]!r}")
    h = h.replace(anchor, new + anchor if before else anchor + new)

FOOT = ("Local LLM Leaderboard · Local AI Intelligence Index v0.2 (DeepSWE + Terminal-Bench 2.1) · ESTIMATED, not measured: from active "
        "parameters, quant size and Apple's memory bandwidth, calibrated on published llama.cpp benchmarks · {what} · "
        "huggingface.co/spaces/OpenEvals/local-llm-leaderboard")
TIERS = [("m6-32", "M6, 32 GB"), ("m5pro-48", "M5 Pro, 48 GB"), ("m5max-64", "M5 Max, 64 GB"), ("m5max-128", "M5 Max, 128 GB")]
def seg(label):
    b = "".join(f'<button type="button" data-v="{v}" aria-pressed="{str(v == "m5max-64").lower()}">{t}</button>' for v, t in TIERS)
    return (f'    <div class="ds-memctl" role="group" aria-label="{label}">\n      <span class="ds-memlab">MacBook Pro</span>\n'
            f'      <div class="ds-seg" data-mac="tier">\n        {b}\n      </div>\n'
            '      <span class="ds-memnote" data-mac-note></span>\n    </div>\n')
EST = ('    <p class="ds-estnote"><b>Estimated, not measured:</b> from active parameters, quant size and Apple\'s memory bandwidth, calibrated on '
       'published llama.cpp benchmarks (<a href="#mac-method">sources</a>). Every score on this page was measured on H200 and RTX PRO 6000 GPUs.</p>\n')

CARDS = f'''
  <!-- mac-estimate-1228 (DRAFT): estimated MacBook speed, from mac.json (estimate_mac.py). Not measured. -->
  <section class="ds-card" id="frontier-mac" data-embeddable data-foot="{FOOT.format(what='minutes per DeepSWE task on a MacBook Pro M5 Max, 64 GB')}">
    <div class="ds-cardhead"><h2>Intelligence index vs. time per task on a MacBook (estimated)</h2><div class="ds-pick" data-for="frontierMac"></div></div>
{EST}    <p class="ds-sub">The time chart above is a datacenter figure. This one estimates the same runs on a MacBook Pro with llama.cpp, one agent at a time. Generating a token reads every weight the model uses from memory, so speed follows the bytes read per token: a mixture-of-experts model reads only its active experts (Qwen4-35B-A3B at Q4: about 3 GB per token), a dense model reads all of its weights (Muse Glimmer 1.5 30B at Q4: about 15 GB). Minutes per task: our measured tokens per DeepSWE task for each run (new input tokens, with the prompt cache reusing each earlier turn, plus output tokens) at the estimated prefill and decode speed of that run on the chosen Mac, at the run's mean context; tool time is not included. A model that writes more tokens per task loses some of its speed advantage, so both matter. One dot per GGUF run with an index v0.2 score that fits the chosen Mac: its minimum memory at the 262k-token context (tables read from SSD) within the ~75% of RAM macOS lets the GPU use. Runs that don't fit are left out, as are API, vLLM and EXL3 runs, which don't run on a Mac this way. Dotted: the Pareto frontier. Four equal quadrants, as on the time chart.</p>
{seg("MacBook Pro for the estimated speed charts")}    <ul class="ds-legend ds-legend-plain" aria-label="Chart key">
      <li><span class="ds-sw ds-sw-quad"></span>Most attractive quadrant</li>
      <li><span class="ds-line-pareto"></span>Pareto frontier (runs that fit)</li>
      <li><span class="ds-sw" style="background:none;box-shadow:inset 0 0 0 2px currentColor"></span>Broken quant (solid ring, not on the frontier)</li>
    </ul>
    <ul class="ds-legend ds-legend-plain ds-basekey" aria-label="Weights publishers (colour) and base-model lines"></ul>
    <div class="ds-chart" data-draw="frontierMac" data-source="index"></div>
    <details class="ds-notes ds-macnotes" id="mac-method">
      <summary>How the MacBook speed is estimated (methodology and sources)</summary>
      <ul>
        <li><b>Bytes per token.</b> From each run's own GGUF: the non-expert tensors plus the routed-expert tensors times k/E (experts used per token of experts per layer, from the model's config.json). Token-embedding and n-gram tables are lookups and are not counted (LFM3 ties its output layer to its embeddings, so its table is). Looped models count their repeated layers again: Inkling 2 Mini 5.4/3.4 (its card's effective active parameters), Nanbeige4.3-3B and Sabi-Noema-1.5 from their loop counts. Dense models read every weight.</li>
        <li><b>Decode.</b> Time per token = bytes per token / (η × memory bandwidth) + KV-cache bytes at the context × β / bandwidth. η is 0.76 for dense models and 0.45 for mixture-of-experts models (llama.cpp's Metal kernels get less of the bandwidth out of many small expert matrices); β is 3.3 for full attention and 1.0 for sparse attention (Qwen4, Qwen3.8-Flash-Next, NemoChonk, DeepSeek).</li>
        <li><b>Prefill.</b> Compute-bound: time per token = 2 × active parameters / (chip compute × η<sub>p</sub>) plus a smaller KV term. Apple publishes no GPU FLOP/s figure, so chip compute is llama.cpp's own Llama-2-7B pp512 result for that chip × 2 × 6.74 billion; η<sub>p</sub> is 0.78 (dense) and 0.26 (mixture of experts).</li>
        <li><b>Per task.</b> Our measured DeepSWE tokens per task for that run: new input tokens (each turn reuses the previous turn's prompt cache, so only the new part is prefilled: the run's own uncached count where llama.cpp cached at least 97% of its input, else 1.2% of its input tokens; Inkling 2 Mini and Flint cached less on our servers because of their sliding-window layers, so this flatters them a little) and output tokens, at the run's mean context (input tokens per model call). One agent at a time, no speculative decoding (MTP, DFlash), tool time not included.</li>
        <li><b>Calibration</b> on published llama.cpp runs on Apple silicon: <a href="https://github.com/ggml-org/llama.cpp/discussions/4167" target="_blank" rel="noopener">llama.cpp's Apple-silicon benchmark</a> (Llama-2-7B on M5 Max, M5 Pro, M6), <a href="https://github.com/bluehawana/qwen4-35b-a3b-m5max-eval" target="_blank" rel="noopener">Qwen4-35B-A3B UD-Q4_K_XL and Qwen3.8-27B Q4_K_M on an M5 Max</a> (0.5k to 131k tokens of context) and <a href="https://lilting.ch/en/articles/qwen4-35b-a3b-evo-x2-m1max-test" target="_blank" rel="noopener">Qwen4-35B-A3B on an M1 Max</a> (held out). Decode: within 3% on average on the points used to fit (8% at most), 11% on average on the held-out points (18% at most). Prefill is less certain (within 6% on the context sweeps, but off by up to 50% on an older llama.cpp build); it is under 15% of the estimated time for most runs.</li>
        <li><b>Macs.</b> MacBook Pro memory bandwidth from <a href="https://www.apple.com/macbook-pro/specs/" target="_blank" rel="noopener">Apple's tech specs</a>: M6 170 GB/s (32 GB), M5 Pro 20-core GPU 307 GB/s (48 GB), M5 Max 40-core GPU 614 GB/s (64 and 128 GB). A run fits when its minimum memory is at most 75% of the RAM, the GPU share macOS allows by default (it can be raised with <code>sysctl iogpu.wired_limit_mb</code>). Not measured on any of these Macs: NVFP4 GGUFs, NemoChonk (our runs used a custom llama.cpp build) and Sabi-Noema-1.5 (a patched build) may not run on Metal at all.</li>
        <li>Data: <a href="mac.json" target="_blank" rel="noopener">mac.json</a> (per-run inputs, the estimates for each Mac and the validation table).</li>
      </ul>
    </details>
  </section>

  <section class="ds-card" id="mac-speed" data-embeddable data-foot="{FOOT.format(what='decode speed on a MacBook Pro M5 Max, 64 GB')}">
    <div class="ds-cardhead"><h2>Decode speed on a MacBook (estimated)</h2><div class="ds-pick" data-for="macSpeed"></div></div>
{EST}    <p class="ds-sub">Estimated tokens per second while generating, at each run's mean DeepSWE context, on the chosen MacBook Pro with llama.cpp, one request at a time; hover a bar for its speed at a short prompt, its prefill speed and its minutes per task. By default the 30 runs with the highest index that fit the chosen Mac.</p>
{seg("MacBook Pro for the estimated speed charts")}    <div class="ds-chart" data-draw="macSpeed" data-source="index"></div>
  </section>
'''
put('    <div class="ds-chart" data-draw="frontierTime" data-source="index"></div>\n  </section>\n', CARDS)

CSS = '''  /* mac-estimate-1228 (DRAFT) */
  .ds-estnote { font-size: var(--cds-font-size-caption); margin: 0 0 4px; padding: 6px 10px; border-radius: 8px; background: #FEF3C7; color: #78350F; }
  .ds-estnote a { color: inherit; }
  @media (prefers-color-scheme: dark) { .ds-estnote { background: #422006; color: #FDE68A; } }
  .ds-macnotes { margin-top: 10px; }
  .ds-tip .ds-macest .ds-mem-head span { color: #B45309; font-size: 12px; font-weight: 600; }
  @media (prefers-color-scheme: dark) { .ds-tip .ds-macest .ds-mem-head span { color: #FCD34D; } }
'''
put('  .ds-notes li { margin: 4px 0; }\n', CSS)

put('  const defaultOff = (n, all) => {\n',
    "    if (window.dsMacDefaultOff && (n === 'frontierMac' || n === 'macSpeed')) return window.dsMacDefaultOff(n, all);   // mac-estimate-1228\n")

JS = r'''
  // mac-estimate-1228 (DRAFT): estimated MacBook speed, from mac.json (estimate_mac.py, not measured). Index v0.2 runs that fit the
  // chosen Mac; the tier buttons switch both cards. Default runs: the Mac frontier + each base model's best + its own frontier (cap 30);
  // the decode bars: the top 30 by index that fit.
  (() => {
    const MAC = {data: null, failed: false, tier: 'm5max-64'};
    window.dsMac = MAC;
    DS_SRC.frontierMac = 'index'; DS_SRC.macSpeed = 'index';
    BYBASE.add('frontierMac'); FAMBARS.add('macSpeed');
    const NAMES = ['frontierMac', 'macSpeed'];
    const tierOf = () => MAC.data && MAC.data.meta.tiers.find((t) => t.id === MAC.tier);
    const est = (r) => { const m = MAC.data && MAC.data.rows[r.key]; return m ? m.tiers[MAC.tier] : null; };
    const macMin = (r) => { const e = est(r); return e && e.fits ? e.min : NaN; };
    const macTg = (r) => { const e = est(r); return e && e.fits ? e.tg : NaN; };
    window.dsMacDefaultOff = (n, all) => {
      const fit = all.filter((r) => macMin(r) > 0 && !dsBroken(r)), keep = new Set();
      if (n === 'macSpeed') [...fit].sort((a, b) => b.pass_rate - a.pass_rate).slice(0, TOP_N).forEach((r) => keep.add(r.model));
      else {
        const pts = (rs) => rs.map((r) => ({r, x: macMin(r), y: +r.pass_rate}));
        stairOf(pts(fit)).forEach((p) => keep.add(p.r.model));
        const byBase = d3.groups(fit, (r) => r.base_model);
        byBase.forEach(([, v]) => keep.add(v.reduce((a, b) => (+b.pass_rate > +a.pass_rate ? b : a)).model));
        byBase.forEach(([, v]) => stairOf(pts(v)).forEach((p) => { if (keep.size < DEFAULT_CAP) keep.add(p.r.model); }));
      }
      return new Set(all.filter((r) => !keep.has(r.model)).map((r) => r.model));
    };
    const setRows = () => { const d = dash.data('index'); if (d.status === 'ok') d.data.forEach((r) => { r.mac_min = macMin(r); r.mac_tg = macTg(r); }); return d.status; };
    // On load and on each tier: the default runs again, and the runs menu rebuilt with only the runs that fit the tier.
    const resetDefaults = () => {
      const d = dash.data('index'); if (d.status !== 'ok') return;
      NAMES.forEach((n) => {
        const st = pickState(n); st.off = dsMacDefaultOff(n, d.data); st.init = true;
        document.querySelectorAll(`.ds-pick[data-for="${n}"]`).forEach((host) => buildPicker(host, d.data.filter((r) => macMin(r) > 0)));
      });
    };
    const wait = (el) => { const p = document.createElement('p'); if (MAC.failed) p.className = 'ds-fail'; p.textContent = MAC.failed ? 'The estimate file (mac.json) could not load.' : '—'; el.replaceChildren(p); };
    const labels = () => {
      const t = tierOf(); if (!t) return;
      const d = dash.data('index'), all = d.status === 'ok' ? d.data.filter((r) => MAC.data.rows[r.key]) : [], fit = all.filter((r) => macMin(r) > 0).length;
      document.querySelectorAll('[data-mac-note]').forEach((e) => { e.textContent = `${t.chip}, ${t.bw} GB/s; the GPU can use ${t.usable_gb} of its ${t.ram_gib} GB. ${fit} of ${all.length} GGUF runs on the index fit.`; });
      const f = document.getElementById('frontier-mac'), s = document.getElementById('mac-speed');
      const sub = (c, what) => { if (c) c.dataset.foot = c.dataset.foot.replace(/ · [^·]* on a MacBook Pro [^·]* · /, ` · ${what} on a MacBook Pro ${t.label} · `); };
      sub(f, 'minutes per DeepSWE task'); sub(s, 'decode speed');
    };
    const redrawMac = () => document.querySelectorAll(NAMES.map((n) => `[data-draw="${n}"]`).join(',')).forEach((el) => dsFns[el.dataset.draw] && dsFns[el.dataset.draw](el));
    let inited = false;
    const ready = (el) => {
      if (!MAC.data) { wait(el); return false; }
      if (setRows() !== 'ok') return true;   // dsFrontier / dsBars show the loading state
      if (!inited) { inited = true; resetDefaults(); labels(); setTimeout(resetDefaults); }   // again after the page has built its run menus
      return true;
    };
    dsDraw('frontierMac', (el) => {
      if (!ready(el)) return;
      const t = tierOf();
      return dsFrontier(el, {val: macMin, what: `estimated minutes per DeepSWE task on a MacBook Pro ${t.label}`, axis: `Estimated minutes per DeepSWE task, ${t.label} (log scale)`,
        ticks: [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720], fmt: (v) => v + ' min'});
    });
    dsDraw('macSpeed', (el) => {
      if (!ready(el)) return;
      const t = tierOf();
      return dsBars(el, {field: 'mac_tg', desc: true, fmt: (v, tick) => d3.format('.0f')(v) + (tick ? '' : ' tok/s'), label: `Estimated decode tokens per second on a MacBook Pro ${t.label}, fastest first`});
    });
    document.querySelectorAll('[data-mac="tier"] button').forEach((b) => b.addEventListener('click', () => {
      MAC.tier = b.dataset.v;
      document.querySelectorAll('[data-mac="tier"] button').forEach((o) => o.setAttribute('aria-pressed', String(o.dataset.v === MAC.tier)));
      if (MAC.data) { setRows(); resetDefaults(); labels(); }
      redrawMac();
    }));
    // Hover card: the estimate for the chosen Mac, under the run's measured figures.
    const tipPrev = window.dsTip;
    window.dsTip = (el) => {
      const t = tipPrev(el), n = el.dataset && el.dataset.draw;
      if (!NAMES.includes(n)) return t;
      return {...t, show(ev, d) {
        t.show(ev, d);
        const tip = [...el.children].find((c) => c.classList.contains('ds-tip')), m = MAC.data && MAC.data.rows[d.key], e = m && m.tiers[MAC.tier], tr = tierOf();
        if (!tip || !e) return;
        const mk = (tag, cls, text) => { const x = document.createElement(tag); if (cls) x.className = cls; if (text != null) x.textContent = text; return x; };
        const box = mk('div', 'ds-mem ds-macest'), head = mk('div', 'ds-mem-head'), k = (v) => d3.format('.0f')(v / 1000) + 'k', f1 = d3.format('.1f');
        head.append(mk('b', '', `On a MacBook Pro ${tr.label}`), mk('span', '', 'estimated, not measured'));
        box.appendChild(head);
        const line = (s) => box.appendChild(mk('div')).appendChild(mk('span', '', s));
        if (e.fits) {
          line(`${f1(e.tg)} tok/s decode at its mean ${k(m.ctx)}-token context (${f1(e.tg0)} at a short prompt)`);
          line(`${d3.format(',.0f')(e.pp)} tok/s prefill`);
          line(`${f1(e.min)} min per DeepSWE task: ${f1(e.pre_min)} prefill (${k(m.new_in_tok)} new input tokens) + ${f1(e.dec_min)} decode (${k(m.out_tok)} output tokens)`);
          line(`${f1(m.A_gb)} GB of weights read per token${m.cls === 'moe' ? ' (active experts only)' : ' (dense: all of them)'}`);
        } else line(`Doesn't fit: needs ${f1(m.mem_gb)} GB, the GPU can use ${tr.usable_gb} GB of ${tr.ram_gib} GB`);
        if (m.metal_note) box.appendChild(mk('div', 'ds-mem-note', m.metal_note));
        tip.insertBefore(box, tip.querySelector('.ds-tip-link'));
        dsTipPlace(el, tip, ev);
      }};
    };
    fetch('mac.json').then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status)))).then((d) => { MAC.data = d; }).catch(() => { MAC.failed = true; }).finally(redrawMac);
  })();
'''
put("    ticks: [10e3, 20e3, 50e3, 100e3, 200e3, 500e3, 1e6, 2e6], fmt: (v) => v >= 1e6 ? (v / 1e6) + 'M' : d3.format('~')(v / 1000) + 'k'}));\n", JS)
open(dst, "w", encoding="utf-8").write(h)
print("ok", len(h))
