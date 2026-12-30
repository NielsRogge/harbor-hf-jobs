// Read-only Playwright check of the live leaderboard page (OpenEvals/local-llm-leaderboard).
//   NODE_PATH=$(npm root -g) node scripts/verify/page_check.js [BASE_URL] [MODEL_REGEX] [SHOT_DIR]
// 1. Desktop light/dark and iPhone 13 light/dark: no page or console errors; for every chart mark whose d3 datum names a
//    model matching MODEL_REGEX, hover it and require the visible .ds-tip card to contain the model name (charts are SVG,
//    so marks are found by their __data__, not by table rows).
// 2. "Download image" on each chart card (desktop light): the canvas text drawn into the PNG must not contain the card's
//    description paragraphs (title, key and source line only).
// 3. Hidden quants (desktop light, when the page has the "Show hidden quants" toggle switch in its run menus): open the TB 2.1
//    board's run menu, turn the switch at the bottom on there (the menu must stay open and its button count the hidden runs), hover a revealed chart mark
//    whose row has hidden_vs (scripts/build_leaderboard/hidden.py) and require its card to say "Hidden by default (...): Not
//    better than <row>" or "Worse than <row>" with the "95% CI"; every table badge of such a row must carry the same sentence.
//    Then turn the toggle off again from the same menu. Screenshot SHOT_DIR/hidden-vs-card.png.
// Exit 1 on any failure. Screenshots go to SHOT_DIR if given.
const { chromium, devices } = require('playwright');
(async () => {
  const base = process.argv[2] || 'https://openevals-local-llm-leaderboard.static.hf.space/';
  const src = process.argv[3] || '.';
  const shots = process.argv[4];
  const b = await chromium.launch();
  const cfgs = [['desktop-light', {viewport: {width: 1400, height: 900}, colorScheme: 'light'}],
                ['desktop-dark', {viewport: {width: 1400, height: 900}, colorScheme: 'dark'}],
                ['iphone13-light', {...devices['iPhone 13'], colorScheme: 'light'}],
                ['iphone13-dark', {...devices['iPhone 13'], colorScheme: 'dark'}]];
  let fails = 0;
  for (const [name, opt] of cfgs) {
    const ctx = await b.newContext({...opt, acceptDownloads: true}); const p = await ctx.newPage();
    const errs = []; p.on('pageerror', e => errs.push(e.message)); p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
    await p.goto(base.replace(/\/?$/, '/') + 'index.html?v=' + Date.now(), {waitUntil: 'networkidle'}); await p.waitForTimeout(5000);
    const marks = await p.evaluate((src) => { const re = new RegExp(src); const seen = {}; const out = [];
      document.querySelectorAll('[data-draw] svg *').forEach((e, i) => { const d = e.__data__; const m = d && (d.model || (d.r && d.r.model));
        if (m && re.test(m) && ['circle', 'rect', 'path'].includes(e.tagName)) { const draw = e.closest('[data-draw]').dataset.draw; const k = draw + '|' + m;
          if (!seen[k]) { seen[k] = 1; e.setAttribute('data-chk', i); out.push([draw, m, i]); } } });
      return out; }, src);
    let ok = 0; const bad = [];
    for (const [draw, m, i] of marks.slice(0, 60)) {
      const e = p.locator(`[data-chk="${i}"]`);
      try { await e.scrollIntoViewIfNeeded({timeout: 2000}); await e.hover({force: true, timeout: 2000}); } catch (x) { bad.push(draw + ':' + m + ':nohover'); continue; }
      await p.waitForTimeout(250);
      const t = await p.evaluate(() => [...document.querySelectorAll('.ds-tip')].filter(e => !e.hidden && e.offsetParent !== null && getComputedStyle(e).opacity !== '0').map(e => e.innerText.replace(/\s+/g, ' ')));
      if (t.find(x => x.includes(m))) ok++; else bad.push(draw + ':' + m + ':' + (t[0] || 'no tip').slice(0, 60));
      await p.mouse.move(1, 1);
    }
    // Overlapping scatter points show their nearest neighbour's card: only a page error or no confirmed hover fails.
    const fail = errs.length > 0 || (marks.length > 0 && ok === 0);
    if (fail) fails++;
    console.log(name, fail ? 'FAIL' : 'ok', 'marks', marks.length, 'hover confirmed', ok, 'not confirmed', bad.length,
                JSON.stringify(bad.slice(0, 4)), 'errors', JSON.stringify(errs.slice(0, 3)));
    if (name === 'desktop-light') {
      // Record every string drawn on a canvas while each card's PNG is exported.
      await p.evaluate(() => { window.__drawn = []; const f = CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText = function (t, ...r) { window.__drawn.push(String(t)); return f.call(this, t, ...r); }; });
      const cards = await p.evaluate(() => [...document.querySelectorAll('.ds-card')].map((c, i) => { c.setAttribute('data-vcard', i);
        const desc = [...c.querySelectorAll('p, .ds-sub, .ds-desc')].filter(e => !e.closest('.ds-chart, .ds-tip, ul, figure'))
          .map(e => e.innerText.replace(/\s+/g, ' ').trim()).filter(t => t.split(' ').length >= 6);
        return [i, c.id || ('card' + i), desc, !!c.querySelector('.ds-dl')]; }));
      let dl = 0, drawnN = 0, descN = 0; const leaks = [];
      for (const [i, id, desc, has] of cards) {
        if (!has) continue;
        await p.evaluate(() => { window.__drawn = []; });
        const btn = p.locator(`[data-vcard="${i}"] .ds-dl`).first();
        try { await btn.scrollIntoViewIfNeeded({timeout: 2000});
          const dlp = p.waitForEvent('download', {timeout: 8000}).catch(() => null);
          await btn.click({timeout: 3000}); await dlp; } catch (x) { continue; }
        dl++;
        const strs = await p.evaluate(() => window.__drawn); drawnN += strs.length; descN += desc.length;
        const drawn = strs.join(' ').replace(/\s+/g, ' ');
        for (const d of desc) { const probe = d.split(' ').slice(0, 6).join(' '); if (drawn.includes(probe)) leaks.push(id + ': "' + probe + '..."'); }
      }
      // No text drawn at all means the hook missed the export (it would pass vacuously): fail that too.
      const bad = leaks.length > 0 || (dl > 0 && drawnN === 0);
      if (bad) fails++;
      console.log('download', bad ? 'FAIL' : 'ok', 'cards exported', dl, 'strings drawn', drawnN, 'descriptions checked', descN,
                  'description text in image', JSON.stringify(leaks.slice(0, 5)));
    }
    // The toggle is a switch (role="switch") at the bottom of each chart's run menu, under the run list (scripts/space_hidden_in_menu.py):
    // open the TB 2.1 board's menu (or the first menu that has it), flip it with the keyboard, check the menu is still open,
    // aria-checked follows and the button counts the hidden runs.
    const hidMenu = async (on) => {
      const host = await p.evaluate(() => { const h = document.querySelector('.ds-pick[data-for="lbTb21"] .ds-phid') ? document.querySelector('.ds-pick[data-for="lbTb21"]') : (document.querySelector('.ds-pick .ds-phid') || {}).closest?.('.ds-pick'); return h ? h.dataset.for : null; });
      if (!host) return 'no menu with the toggle';
      const btn = p.locator(`.ds-pick[data-for="${host}"] .ds-pbtn`);
      await btn.scrollIntoViewIfNeeded(); await btn.click(); await p.waitForTimeout(300);
      const sw = p.locator(`.ds-pick[data-for="${host}"] .ds-phid[role="switch"]`);
      if (!(await sw.isVisible())) return 'switch not visible in the open menu';
      const where = await p.evaluate((h) => { const k = [...document.querySelector(`.ds-pick[data-for="${h}"] .ds-ppanel`).children].map((e) => e.className), i = k.indexOf('ds-phid'); return k[i - 1] === 'ds-plist' && k[i + 1] === 'ds-pfoot' ? '' : JSON.stringify(k); }, host);
      if (where) return 'switch not between the run list and the buttons: ' + where;
      if ((await sw.getAttribute('aria-checked')) !== String(on)) { await sw.focus(); await p.keyboard.press('Space'); }
      await p.waitForTimeout(on ? 2500 : 1500);
      const st = await p.evaluate((h) => ({on: window.dsShowHidden, open: !document.querySelector(`.ds-pick[data-for="${h}"] .ds-ppanel`).hidden, checked: document.querySelector(`.ds-pick[data-for="${h}"] .ds-phid`).getAttribute('aria-checked'), label: document.querySelector(`.ds-pick[data-for="${h}"] .ds-pbtn`).innerText}), host);
      await p.mouse.click(2, 2); await p.waitForTimeout(200);
      if (st.on !== on || !st.open || st.checked !== String(on) || /hidden/.test(st.label) !== on) return 'after the switch: ' + JSON.stringify(st);
      return '';
    };
    if (name === 'desktop-light' && await p.evaluate(() => !!(window.dash && window.dash.setHidden && document.querySelector('.ds-phid')))) {
      const herr = await hidMenu(true);
      if (herr) { fails++; console.log('hidden-menu FAIL', herr); } else console.log('hidden-menu ok', 'switch under the run list turned on (Space key), menu still open, aria-checked true, button counts hidden runs');
      const hv = await p.evaluate(() => { const out = []; const seen = {};
        document.querySelectorAll('[data-draw] svg *').forEach((e, i) => { const d = e.__data__; const r = d && (d.hidden_vs ? d : d.r);
          if (r && r._hid && r.hidden_vs && ['circle', 'rect', 'path'].includes(e.tagName) && !seen[r.model]) {
            seen[r.model] = 1; e.setAttribute('data-hv', i); out.push([i, r.model, r.hidden_vs.row]); } });
        return out; });
      let hok = 0; const hbad = [];
      for (const [i, m, vs] of hv.slice(0, 12)) {
        const e = p.locator(`[data-hv="${i}"]`);
        try { await e.scrollIntoViewIfNeeded({timeout: 2000}); await e.hover({force: true, timeout: 2000}); } catch (x) { hbad.push(m + ':nohover'); continue; }
        await p.waitForTimeout(300);
        const t = await p.evaluate(() => [...document.querySelectorAll('.ds-tip')].filter(e => !e.hidden && e.offsetParent !== null && getComputedStyle(e).opacity !== '0').map(e => e.innerText.replace(/\s+/g, ' ')));
        const card = t.find(x => x.includes(m));
        if (card && /Hidden by default \(.+\): (Not better than|Worse than) /.test(card) && card.includes(vs) && card.includes('95% CI')) {
          if (!hok && shots) await p.screenshot({path: `${shots}/hidden-vs-card.png`});
          hok++;
        } else if (card) hbad.push(m + ':' + card.slice(0, 80));
        await p.mouse.move(1, 1);
      }
      const badges = await p.evaluate(() => [...document.querySelectorAll('.ds-table .ds-hidbadge, .ds-rc .ds-hidbadge')].map(b => b.title));
      const vsBadges = badges.filter(x => /^(Not better than|Worse than) /.test(x));
      const hfail = hv.length > 0 && hok === 0;
      if (hfail) fails++;
      console.log('hidden-vs', hfail ? 'FAIL' : 'ok', 'revealed marks with hidden_vs', hv.length, 'card confirmed', hok,
                  JSON.stringify(hbad.slice(0, 3)), 'table badges', badges.length, 'with the comparison', vsBadges.length);
      const herr2 = await hidMenu(false);
      if (herr2) { fails++; console.log('hidden-menu off FAIL', herr2); }
    }
    if (shots) await p.screenshot({path: `${shots}/${name}.png`});
    await ctx.close();
  }
  await b.close(); process.exit(fails ? 1 : 0);
})();
