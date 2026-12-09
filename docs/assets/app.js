/* Gradient Descent Survey - results site.
   Reads results.json (window.RESULTS or data/results.json) and draws every chart as plain SVG. */
(function () {
  'use strict';

  const G = window.GD;
  const { h, s, linear, logScale, fmtInt, fmtCost, fmtPct, roundedBarPath, pathFrom, showTip, hideTip } = G;

  // One fixed colour per optimizer (palette slot), in the order used throughout the project.
  const OPT = [
    { key: 'NoMomentum', name: 'Gradient descent', short: 'Grad. descent', slot: 4 },
    { key: 'Momentum', name: 'Momentum', short: 'Momentum', slot: 6 },
    { key: 'RMSProp', name: 'RMSProp', short: 'RMSProp', slot: 2 },
    { key: 'Adam', name: 'Adam', short: 'Adam', slot: 1 },
    { key: 'AdaGrad', name: 'AdaGrad', short: 'AdaGrad', slot: 3 },
    { key: 'AdaDelta', name: 'AdaDelta', short: 'AdaDelta', slot: 5 }
  ];
  const BY_KEY = {};
  OPT.forEach(function (o) { o.color = 'var(--s' + o.slot + ')'; BY_KEY[o.key] = o; });

  const state = {
    selected: new Set(OPT.map(function (o) { return o.key; })),
    split: 'train',
    scale: 'log',
    thr: 0.5
  };
  const cards = [];
  let SETTINGS = null;
  let N_ITER = 1000;
  const BIN = 10;
  const COST_LOG_DOMAIN = [0.025, 70];

  function selectedOpts() { return OPT.filter(function (o) { return state.selected.has(o.key); }); }
  function argmin(a) { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] < a[b]) b = i; return b; }
  function argmax(a) { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; }
  function firstBelow(a, thr) { for (let i = 0; i < a.length; i++) if (a[i] < thr) return i + 1; return null; }
  function sgn(v) { return (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2); }
  function seOf(accPct, n) { const p = accPct / 100; return Math.sqrt(p * (1 - p) / n) * 100; }
  function txt(text, attrs) { return s('text', Object.assign({ text: text }, attrs)); }

  // ---------- data preparation ----------
  function prep(R) {
    SETTINGS = R.settings;
    N_ITER = SETTINGS.num_iterations;
    OPT.forEach(function (o) {
      const d = R.optimizers[o.key];
      o.train = d.train_costs;
      o.val = d.validation_costs;
      o.acc = d.accuracy;
      o.bestIdx = argmin(o.val);
      o.rise = o.train.map(function (c, t) { return t === 0 ? 0 : Math.max(0, c / o.train[t - 1] - 1); });
      o.bins = [];
      for (let b = 0; b < N_ITER / BIN; b++) {
        let m = 0;
        for (let t = b * BIN; t < (b + 1) * BIN; t++) m = Math.max(m, o.rise[t]);
        o.bins.push(m);
      }
      o.maxRiseIdx = argmax(o.rise);
    });
  }
  function riseClass(v) { return v < 0.01 ? 0 : v < 0.05 ? 1 : v < 0.2 ? 2 : v < 1 ? 3 : 4; }
  const RISE_LABELS = ['under 1%', '1–5%', '5–20%', '20–100%', 'over 100%'];
  function binsAtLeast(o, v) { return o.bins.filter(function (b) { return b >= v; }).length; }

  // ---------- narrative numbers ----------
  function tokens() {
    const T = {};
    const S = SETTINGS;
    T.n_train = fmtInt(S.num_train);
    T.n_validation = fmtInt(S.num_validation);
    T.n_test = fmtInt(S.num_test);
    T.layers = S.layer_sizes.join(' → ');
    let params = 0;
    for (let i = 0; i < S.layer_sizes.length - 1; i++) params += S.layer_sizes[i] * S.layer_sizes[i + 1] + S.layer_sizes[i + 1];
    T.n_params = fmtInt(params);
    T.iterations = fmtInt(S.num_iterations);
    T.lr = String(S.learning_rate);
    const best = Math.max.apply(null, OPT.map(function (o) { return o.acc.test; }));
    T.se = seOf(best, S.num_test).toFixed(1);
    const top3 = ['RMSProp', 'AdaGrad', 'AdaDelta'].map(function (k) { return BY_KEY[k].acc.test; });
    T.top3spread = (Math.max.apply(null, top3) - Math.min.apply(null, top3)).toFixed(1);
    T.mom_gap = (best - BY_KEY.Momentum.acc.test).toFixed(1);
    T.adam_gap = (best - BY_KEY.Adam.acc.test).toFixed(1);
    OPT.forEach(function (o) {
      T['acc_test_' + o.key] = fmtPct(o.acc.test);
      T['cost_train_' + o.key] = fmtCost(o.train[o.train.length - 1]);
      T['best_it_' + o.key] = String(o.bestIdx + 1);
      T['it1_' + o.key] = String(firstBelow(o.train, 1));
    });
    const adam = BY_KEY.Adam;
    T.peak_Adam = fmtCost(Math.max.apply(null, adam.train));
    const burst = [];
    adam.train.forEach(function (c, t) { if (t > 100 && c > 5) burst.push(t + 1); });
    T.adam_burst_start = burst.length ? String(burst[0]) : 'n/a';
    T.adam_burst_end = burst.length ? String(burst[burst.length - 1]) : 'n/a';
    const trio = [BY_KEY.RMSProp, BY_KEY.AdaGrad, BY_KEY.AdaDelta];
    T.trainmin = Math.min.apply(null, trio.map(function (o) { return o.acc.train; })).toFixed(1);
    T.trainmax = Math.max.apply(null, trio.map(function (o) { return o.acc.train; })).toFixed(1);
    T.valmin = Math.min.apply(null, trio.map(function (o) { return o.acc.validation; })).toFixed(1);
    T.valmax = Math.max.apply(null, trio.map(function (o) { return o.acc.validation; })).toFixed(1);
    T.rms_bins20 = String(binsAtLeast(BY_KEY.RMSProp, 0.2));
    T.ada_bins20 = String(binsAtLeast(BY_KEY.AdaDelta, 0.2));
    T.adam_bins20 = String(binsAtLeast(BY_KEY.Adam, 0.2));
    // plain gradient descent: lr <- lr / (1 + decay * t) applied to the already-decayed rate
    let lr = S.learning_rate;
    const decay = S.decay_rates.NoMomentum;
    for (let t = 0; t < S.num_iterations; t++) lr = lr * (1 / (1 + decay * t));
    T.lr_end_gd = lr.toPrecision(2);
    return T;
  }
  function fillTokens(root, T) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) if (walker.currentNode.nodeValue.indexOf('{{') !== -1) nodes.push(walker.currentNode);
    nodes.forEach(function (n) {
      n.nodeValue = n.nodeValue.replace(/\{\{(\w+)\}\}/g, function (m, k) {
        if (T[k] === undefined) { console.warn('Unknown token', k); return m; }
        return T[k];
      });
    });
  }

  // ---------- shared chart bits ----------
  function labelWidth(w) { return w < 480 ? 100 : 136; }
  function optLabel(o, w, cy) {
    return [
      s('circle', { cx: 6, cy: cy, r: 5, style: 'fill:' + o.color }),
      txt(w < 480 ? o.short : o.name, { x: 18, y: cy + 4, class: 't-ink' })
    ];
  }
  function rowHover(g, hit, cx, rowTop, rowH, info) {
    g.addEventListener('pointermove', function (e) { hit.style.fill = 'var(--grid)'; hit.style.fillOpacity = '0.45'; showTip(e.clientX, e.clientY, info()); });
    g.addEventListener('pointerleave', function () { hit.style.fill = ''; hit.style.fillOpacity = ''; hideTip(); });
    g.addEventListener('focus', function () {
      const r = g.getBoundingClientRect();
      hit.style.stroke = 'var(--accent)'; hit.style.strokeWidth = '2';
      showTip(r.left + cx, r.top + rowH / 2, info());
    });
    g.addEventListener('blur', function () { hit.style.stroke = ''; hideTip(); });
  }

  // ---------- 1. accuracy ----------
  function renderAccuracy(body, legend, w) {
    const rows = selectedOpts().slice().sort(function (a, b) { return b.acc.test - a.acc.test; });
    const narrow = w < 480, lw = labelWidth(w), rowH = 46, top = 24, right = narrow ? 58 : 66;
    const H = top + rows.length * rowH + 26;
    const x = linear(0, 100, lw, w - right);
    const colX = w - right + 14;
    const svg = s('svg', { width: w, height: H, viewBox: '0 0 ' + w + ' ' + H, role: 'group', 'aria-label': 'Accuracy by optimizer' });
    svg.append(txt('Test', { x: colX, y: 14, class: 't' }));
    [0, 25, 50, 75, 100].forEach(function (t) {
      svg.append(s('line', { x1: x(t), x2: x(t), y1: top, y2: top + rows.length * rowH, class: t === 0 ? 'axisline' : 'gridline' }));
      svg.append(txt(t + '%', { x: x(t), y: H - 6, 'text-anchor': 'middle', class: 't' }));
    });
    const nTest = SETTINGS.num_test;
    rows.forEach(function (o, i) {
      const y0 = top + i * rowH, cy = y0 + rowH / 2;
      const se = seOf(o.acc.test, nTest);
      const label = o.name + ': test ' + fmtPct(o.acc.test) + ', validation ' + fmtPct(o.acc.validation) + ', training ' + fmtPct(o.acc.train);
      const g = s('g', { class: 'focusable', tabindex: 0, role: 'img', 'aria-label': label });
      const hit = s('rect', { x: 0, y: y0, width: w, height: rowH, rx: 6, class: 'hit', style: 'fill:transparent' });
      g.append(hit);
      g.append.apply(g, optLabel(o, w, cy));
      g.append(s('path', { d: roundedBarPath(x(0), cy - 9, x(o.acc.test) - x(0), 18, 4), style: 'fill:' + o.color }));
      const wl = x(Math.max(0, o.acc.test - se)), wr = x(Math.min(100, o.acc.test + se));
      g.append(s('path', { d: 'M' + wl + ',' + (cy - 5) + 'V' + (cy + 5) + 'M' + wl + ',' + cy + 'H' + wr + 'M' + wr + ',' + (cy - 5) + 'V' + (cy + 5), style: 'fill:none;stroke:var(--ink);stroke-width:1.5' }));
      g.append(s('circle', { cx: x(o.acc.train), cy: cy, r: 4.5, style: 'fill:var(--surface);stroke:var(--ink);stroke-width:2' }));
      g.append(txt(fmtPct(o.acc.test), { x: colX, y: cy + 4.5, class: 't-strong' }));
      rowHover(g, hit, lw + 40, y0, rowH, function () {
        return {
          title: o.name,
          rows: [
            { name: 'Test', value: fmtPct(o.acc.test) },
            { name: 'Validation', value: fmtPct(o.acc.validation) },
            { name: 'Training', value: fmtPct(o.acc.train) }
          ],
          foot: 'Test standard error ±' + se.toFixed(1) + ' points (n = ' + fmtInt(nTest) + ')'
        };
      });
      svg.append(g);
    });
    body.append(svg);
    legend.append(
      h('span', null, h('i', { class: 'k-box', style: 'background:var(--ink2)' }), 'Bar: test accuracy'),
      h('span', null, h('i', { class: 'k-hollow' }), 'Training accuracy'),
      h('span', null, h('i', { class: 'k-whisk' }), 'Whisker: ±1 standard error of the test figure')
    );
  }
  function tableAccuracy() {
    const rows = selectedOpts().slice().sort(function (a, b) { return b.acc.test - a.acc.test; }).map(function (o) {
      return [o.name, fmtPct(o.acc.train), fmtPct(o.acc.validation), fmtPct(o.acc.test), '±' + seOf(o.acc.test, SETTINGS.num_test).toFixed(1)];
    });
    return G.dataTable('Accuracy by optimizer, sorted by test accuracy', ['Optimizer', 'Training', 'Validation', 'Test', 'Test std. error (points)'], rows);
  }

  // ---------- 2a. cost curves ----------
  function yConfig() {
    if (state.scale === 'log') return { log: true, d0: COST_LOG_DOMAIN[0], d1: COST_LOG_DOMAIN[1], ticks: [0.03, 0.1, 0.3, 1, 3, 10, 30] };
    if (state.scale === 'zoom') return { log: false, d0: 0, d1: 3, ticks: [0, 0.5, 1, 1.5, 2, 2.5, 3] };
    return { log: false, d0: 0, d1: 65, ticks: [0, 10, 20, 30, 40, 50, 60] };
  }
  function renderCurves(body, legend, w) {
    const key = state.split === 'train' ? 'train' : 'val';
    const narrow = w < 520;
    const H = narrow ? 300 : 380;
    const m = { t: 14, r: 18, b: 34, l: narrow ? 40 : 46 };
    const plot = { x0: m.l, y0: m.t, w: w - m.l - m.r, h: H - m.t - m.b };
    const cfg = yConfig();
    const xS = linear(1, N_ITER, plot.x0, plot.x0 + plot.w);
    const yS = cfg.log ? logScale(cfg.d0, cfg.d1, plot.y0 + plot.h, plot.y0) : linear(cfg.d0, cfg.d1, plot.y0 + plot.h, plot.y0);
    const svg = s('svg', { width: w, height: H, viewBox: '0 0 ' + w + ' ' + H, role: 'group', 'aria-label': 'Cost per iteration for each selected optimizer. Use the left and right arrow keys to read values.' });
    const clipId = 'clip-curves';
    svg.append(s('defs', null, s('clipPath', { id: clipId }, s('rect', { x: plot.x0, y: plot.y0 - 1, width: plot.w, height: plot.h + 2 }))));
    cfg.ticks.forEach(function (t) {
      svg.append(s('line', { x1: plot.x0, x2: plot.x0 + plot.w, y1: yS(t), y2: yS(t), class: t === cfg.d0 ? 'axisline' : 'gridline' }));
      svg.append(txt(String(t), { x: plot.x0 - 8, y: yS(t) + 4, 'text-anchor': 'end', class: 't' }));
    });
    svg.append(s('line', { x1: plot.x0, x2: plot.x0 + plot.w, y1: plot.y0 + plot.h, y2: plot.y0 + plot.h, class: 'axisline' }));
    [1, 200, 400, 600, 800, 1000].forEach(function (t) {
      if (t > N_ITER) return;
      svg.append(txt(String(t), { x: xS(t), y: H - 12, 'text-anchor': t === 1 ? 'start' : t === N_ITER ? 'end' : 'middle', class: 't' }));
    });
    const sel = selectedOpts();
    const lines = s('g', { 'clip-path': 'url(#' + clipId + ')' });
    sel.forEach(function (o) {
      const pts = o[key].map(function (v, i) { return [xS(i + 1), yS(v)]; });
      lines.append(s('path', { d: pathFrom(pts), style: 'fill:none;stroke:' + o.color + ';stroke-width:2;stroke-linejoin:round;stroke-linecap:round' }));
    });
    svg.append(lines);
    sel.forEach(function (o) {
      const v = o[key][N_ITER - 1], cy = yS(v);
      if (cy >= plot.y0 && cy <= plot.y0 + plot.h) svg.append(s('circle', { cx: xS(N_ITER), cy: cy, r: 4.5, style: 'fill:' + o.color + ';stroke:var(--surface);stroke-width:2' }));
    });
    // selective direct labels
    if (state.selected.has('Adam') && state.scale !== 'zoom') {
      const a = BY_KEY.Adam, pi = argmax(a[key]), pv = a[key][pi];
      if (yS(pv) >= plot.y0) {
        svg.append(s('circle', { cx: xS(pi + 1), cy: yS(pv), r: 4.5, style: 'fill:' + a.color + ';stroke:var(--surface);stroke-width:2' }));
        svg.append(txt('Adam peaks at ' + fmtCost(pv) + ' (iteration ' + (pi + 1) + ')', { x: xS(pi + 1) + 12, y: yS(pv) + 15, class: 't-ink halo' }));
      }
    }
    if (state.selected.has('NoMomentum')) {
      const gd = BY_KEY.NoMomentum, v = gd[key][N_ITER - 1], cy = yS(v);
      if (cy > plot.y0 + 14 && cy < plot.y0 + plot.h) svg.append(txt('Gradient descent ' + fmtCost(v), { x: xS(N_ITER) - 12, y: cy - 10, 'text-anchor': 'end', class: 't-ink halo' }));
    }
    G.lineHover(svg, plot, N_ITER, function (i) {
      const vis = sel.map(function (o) { return { o: o, v: o[key][i] }; });
      const sorted = vis.slice().sort(function (a, b) { return a.v - b.v; });
      return {
        title: 'Iteration ' + (i + 1),
        rows: sorted.map(function (r) { return { color: r.o.color, name: r.o.name, value: fmtCost(r.v) }; }),
        dots: vis.map(function (r) { return { y: yS(r.v), color: r.o.color }; }).filter(function (d) { return d.y >= plot.y0 && d.y <= plot.y0 + plot.h; })
      };
    });
    body.append(svg);
    legend.append(h('span', null, 'Colours match the optimizer buttons above. Hover or press ← → to read every value at one iteration.'));
  }
  function tableCurves() {
    const key = state.split === 'train' ? 'train' : 'val';
    const its = [1, 10, 25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000].filter(function (t) { return t <= N_ITER; });
    const sel = selectedOpts();
    const rows = its.map(function (t) { return [String(t)].concat(sel.map(function (o) { return fmtCost(o[key][t - 1]); })); });
    return G.dataTable((state.split === 'train' ? 'Training' : 'Validation') + ' cost at selected iterations', ['Iteration'].concat(sel.map(function (o) { return o.name; })), rows);
  }

  // ---------- 2b. iterations to reach a cost ----------
  function renderMilestones(body, legend, w) {
    const thr = state.thr;
    const narrow = w < 480, lw = labelWidth(w), rowH = 42, top = 6, right = narrow ? 70 : 84;
    const rows = selectedOpts().map(function (o) { return { o: o, it: firstBelow(o.train, thr) }; });
    rows.sort(function (a, b) { return (a.it === null) - (b.it === null) || (a.it || 0) - (b.it || 0); });
    const H = top + rows.length * rowH + 26;
    const x = linear(0, N_ITER, lw, w - right);
    const svg = s('svg', { width: w, height: H, viewBox: '0 0 ' + w + ' ' + H, role: 'group', 'aria-label': 'Iterations until training cost first falls below ' + thr });
    [0, 250, 500, 750, 1000].forEach(function (t) {
      svg.append(s('line', { x1: x(t), x2: x(t), y1: top, y2: top + rows.length * rowH, class: t === 0 ? 'axisline' : 'gridline' }));
      svg.append(txt(String(t), { x: x(t), y: H - 6, 'text-anchor': 'middle', class: 't' }));
    });
    rows.forEach(function (r, i) {
      const o = r.o, y0 = top + i * rowH, cy = y0 + rowH / 2;
      const label = o.name + (r.it ? ': cost below ' + thr + ' at iteration ' + r.it : ': never gets below ' + thr + ' in ' + N_ITER + ' iterations');
      const g = s('g', { class: 'focusable', tabindex: 0, role: 'img', 'aria-label': label });
      const hit = s('rect', { x: 0, y: y0, width: w, height: rowH, rx: 6, class: 'hit', style: 'fill:transparent' });
      g.append(hit);
      g.append.apply(g, optLabel(o, w, cy));
      if (r.it) {
        g.append(s('path', { d: roundedBarPath(x(0), cy - 8, x(r.it) - x(0), 16, 4), style: 'fill:' + o.color }));
        g.append(txt(fmtInt(r.it), { x: x(r.it) + 8, y: cy + 4.5, class: 't-strong' }));
      } else {
        g.append(txt('not reached', { x: x(0) + 8, y: cy + 4.5, class: 't' }));
      }
      rowHover(g, hit, lw + 40, y0, rowH, function () {
        return {
          title: o.name,
          rows: [
            { name: 'First below ' + thr, value: r.it ? 'iteration ' + fmtInt(r.it) : 'not reached' },
            { name: 'Lowest cost', value: fmtCost(Math.min.apply(null, o.train)) }
          ]
        };
      });
      svg.append(g);
    });
    body.append(svg);
    legend.append(h('span', null, 'Bar length: iterations, not seconds. Sorted fastest first.'));
  }
  function tableMilestones() {
    const thrs = [1, 0.5, 0.25, 0.1];
    const rows = selectedOpts().map(function (o) {
      return [o.name].concat(thrs.map(function (t) { const v = firstBelow(o.train, t); return v ? String(v) : '—'; }));
    });
    return G.dataTable('Iteration at which training cost first falls below each level (— means never)', ['Optimizer'].concat(thrs.map(function (t) { return '< ' + t; })), rows);
  }

  // ---------- 3. train vs validation (small multiples) ----------
  function renderOverfit(body, legend) {
    const grid = h('div', { class: 'panels' });
    body.append(grid);
    const sel = selectedOpts();
    const panels = sel.map(function (o) {
      const gapEnd = o.val[N_ITER - 1] - o.train[N_ITER - 1];
      const head = h('div', { class: 'panel-head' },
        h('b', { style: '--c:' + o.color }, h('span', { class: 'sw' }), o.name),
        h('span', { class: 'gap', title: 'Validation minus training cost at the last iteration', text: 'gap ' + sgn(gapEnd) }));
      const holder = h('div');
      const p = h('div', { class: 'panel' }, head, holder);
      grid.append(p);
      return { o: o, holder: holder };
    });
    panels.forEach(function (pn) {
      const o = pn.o;
      const w = Math.floor(pn.holder.clientWidth) || 300, H = 190;
      const m = { t: 8, r: 10, b: 24, l: 34 };
      const plot = { x0: m.l, y0: m.t, w: w - m.l - m.r, h: H - m.t - m.b };
      const xS = linear(1, N_ITER, plot.x0, plot.x0 + plot.w);
      const yS = logScale(COST_LOG_DOMAIN[0], COST_LOG_DOMAIN[1], plot.y0 + plot.h, plot.y0);
      const svg = s('svg', { width: w, height: H, viewBox: '0 0 ' + w + ' ' + H, role: 'group', 'aria-label': o.name + ': training and validation cost per iteration' });
      [0.1, 1, 10].forEach(function (t) {
        svg.append(s('line', { x1: plot.x0, x2: plot.x0 + plot.w, y1: yS(t), y2: yS(t), class: 'gridline' }));
        svg.append(txt(String(t), { x: plot.x0 - 6, y: yS(t) + 4, 'text-anchor': 'end', class: 't' }));
      });
      svg.append(s('line', { x1: plot.x0, x2: plot.x0 + plot.w, y1: plot.y0 + plot.h, y2: plot.y0 + plot.h, class: 'axisline' }));
      [250, 500, 750, 1000].forEach(function (t) {
        svg.append(txt(String(t), { x: xS(t), y: H - 6, 'text-anchor': t === 1000 ? 'end' : 'middle', class: 't' }));
      });
      const clipId = 'clip-' + o.key;
      svg.append(s('defs', null, s('clipPath', { id: clipId }, s('rect', { x: plot.x0, y: plot.y0 - 1, width: plot.w, height: plot.h + 2 }))));
      const lines = s('g', { 'clip-path': 'url(#' + clipId + ')' });
      lines.append(s('path', { d: pathFrom(o.train.map(function (v, i) { return [xS(i + 1), yS(v)]; })), style: 'fill:none;stroke:' + o.color + ';stroke-width:2.5;stroke-linejoin:round' }));
      lines.append(s('path', { d: pathFrom(o.val.map(function (v, i) { return [xS(i + 1), yS(v)]; })), style: 'fill:none;stroke:var(--ink2);stroke-width:1.5;stroke-linejoin:round' }));
      svg.append(lines);
      const bx = xS(o.bestIdx + 1), by = yS(o.val[o.bestIdx]);
      svg.append(s('circle', { cx: bx, cy: by, r: 4.5, style: 'fill:var(--ink);stroke:var(--surface);stroke-width:2' }));
      const late = o.bestIdx > N_ITER * 0.55;
      svg.append(txt(fmtCost(o.val[o.bestIdx]) + ' at ' + (o.bestIdx + 1), { x: late ? bx - 9 : bx + 9, y: by - 9, 'text-anchor': late ? 'end' : 'start', class: 't-ink halo', style: 'font-size:11.5px' }));
      G.lineHover(svg, plot, N_ITER, function (i) {
        return {
          title: o.name + ' · iteration ' + (i + 1),
          rows: [
            { color: o.color, name: 'Training', value: fmtCost(o.train[i]) },
            { color: 'var(--ink2)', name: 'Validation', value: fmtCost(o.val[i]) }
          ],
          foot: 'Gap ' + sgn(o.val[i] - o.train[i]),
          dots: [{ y: yS(o.train[i]), color: o.color }, { y: yS(o.val[i]), color: 'var(--ink2)' }]
        };
      });
      pn.holder.append(svg);
    });
    legend.append(
      h('span', null, h('i', { class: 'k-line', style: 'border-top-width:3px;border-top-color:var(--ink)' }), 'Training cost (optimizer colour)'),
      h('span', null, h('i', { class: 'k-line' }), 'Validation cost'),
      h('span', null, h('i', { class: 'k-dot', style: 'background:var(--ink);box-shadow:0 0 0 1px var(--ink)' }), 'Lowest validation cost, with its iteration'),
      h('span', null, 'Same log scale in every panel')
    );
  }
  function tableOverfit() {
    const rows = selectedOpts().map(function (o) {
      const t = o.train[N_ITER - 1], v = o.val[N_ITER - 1];
      return [o.name, fmtCost(t), fmtCost(v), sgn(v - t), fmtCost(o.val[o.bestIdx]), String(o.bestIdx + 1), fmtPct(o.acc.train), fmtPct(o.acc.validation)];
    });
    return G.dataTable('Training and validation cost at the last iteration, and the lowest validation cost', ['Optimizer', 'Train cost', 'Validation cost', 'Gap', 'Lowest val. cost', 'at iteration', 'Train acc.', 'Val. acc.'], rows);
  }

  // ---------- 4. stability heatmap ----------
  function renderStability(body, legend, w) {
    const sel = selectedOpts();
    const narrow = w < 480, lw = labelWidth(w), cellH = 22, gap = 5, top = 6;
    const nb = N_ITER / BIN;
    const x0 = lw, x1 = w - 6, cw = (x1 - x0) / nb;
    const H = top + sel.length * (cellH + gap) + 24;
    const svg = s('svg', { width: w, height: H, viewBox: '0 0 ' + w + ' ' + H, role: 'group', 'aria-label': 'Largest one-step rise in training cost per window of ten iterations' });
    const outline = s('rect', { width: 0, height: cellH, style: 'fill:none;stroke:var(--ink);stroke-width:1.5;pointer-events:none', visibility: 'hidden' });
    sel.forEach(function (o, r) {
      const y = top + r * (cellH + gap);
      const g = s('g', { class: 'focusable', tabindex: 0, role: 'img', 'aria-label': o.name + ': ' + binsAtLeast(o, 0.2) + ' of ' + nb + ' windows with a one-step rise of 20% or more' });
      g.append.apply(g, optLabel(o, w, y + cellH / 2));
      o.bins.forEach(function (v, b) {
        g.append(s('rect', { x: x0 + b * cw, y: y, width: Math.max(1, cw - (cw > 4 ? 1 : 0)), height: cellH, style: 'fill:var(--h' + riseClass(v) + ')' }));
      });
      let kb = 0;
      function showBin(b, cx, cy) {
        outline.setAttribute('x', x0 + b * cw); outline.setAttribute('y', y); outline.setAttribute('width', Math.max(1, cw - (cw > 4 ? 1 : 0))); outline.setAttribute('visibility', 'visible');
        const v = o.bins[b];
        showTip(cx, cy, {
          title: o.name + ' · iterations ' + (b * BIN + 1) + '–' + ((b + 1) * BIN),
          rows: [{ name: 'Biggest one-step rise', value: v < 0.005 ? 'none' : '+' + (v * 100).toFixed(v < 0.1 ? 1 : 0) + '%' }]
        });
      }
      const hit = s('rect', { x: x0, y: y - gap / 2, width: x1 - x0, height: cellH + gap, class: 'hit', style: 'touch-action:pan-y' });
      hit.addEventListener('pointermove', function (e) {
        const rct = svg.getBoundingClientRect();
        kb = Math.max(0, Math.min(nb - 1, Math.floor((e.clientX - rct.left - x0) / cw)));
        showBin(kb, e.clientX, e.clientY);
      });
      hit.addEventListener('pointerleave', function () { outline.setAttribute('visibility', 'hidden'); hideTip(); });
      g.addEventListener('keydown', function (e) {
        if (e.key === 'ArrowRight') kb = Math.min(nb - 1, kb + 1);
        else if (e.key === 'ArrowLeft') kb = Math.max(0, kb - 1);
        else return;
        e.preventDefault();
        const rct = svg.getBoundingClientRect();
        showBin(kb, rct.left + x0 + kb * cw, rct.top + y + cellH);
      });
      g.addEventListener('blur', function () { outline.setAttribute('visibility', 'hidden'); hideTip(); });
      g.append(hit);
      svg.append(g);
    });
    svg.append(outline);
    const ay = top + sel.length * (cellH + gap) + 12;
    [1, 200, 400, 600, 800, 1000].forEach(function (t) {
      const px = t === 1 ? x0 : x0 + (t / N_ITER) * (x1 - x0);
      svg.append(txt(String(t), { x: px, y: ay + 6, 'text-anchor': t === 1 ? 'start' : t === N_ITER ? 'end' : 'middle', class: 't' }));
    });
    body.append(svg);
    legend.append(h('span', { style: 'color:var(--ink)' }, 'Biggest one-step rise in cost:'));
    RISE_LABELS.forEach(function (l, i) {
      legend.append(h('span', null, h('i', { class: 'k-box', style: 'background:var(--h' + i + ')' }), l));
    });
  }
  function tableStability() {
    const rows = selectedOpts().map(function (o) {
      return [o.name, String(binsAtLeast(o, 0.05)), String(binsAtLeast(o, 0.2)), String(binsAtLeast(o, 1)), o.rise[o.maxRiseIdx] > 0 ? '+' + (o.rise[o.maxRiseIdx] * 100).toFixed(0) + '% at iteration ' + (o.maxRiseIdx + 1) : 'none'];
    });
    return G.dataTable('Windows of 10 iterations (out of 100) containing a one-step rise in training cost of at least the given size', ['Optimizer', '≥ 5%', '≥ 20%', '≥ 100%', 'Largest single rise'], rows);
  }

  // ---------- 5. toy surface ----------
  const TOY = {
    A: 0.15, B: 3, start: [-8, 2], steps: 200,
    lr: { NoMomentum: 0.3, Momentum: 0.05, RMSProp: 0.2, Adam: 0.4, AdaGrad: 1.0, AdaDelta: 0.2 },
    view: { x0: -9.5, x1: 3.5, y0: -3.2, y1: 3.2 },
    floor: 1e-5, top: 20
  };
  const toyState = { step: TOY.steps, mult: 1, timer: null };
  function toyLoss(x, y) { return 0.5 * (TOY.A * x * x + TOY.B * y * y); }
  function toySim(key, lr) {
    let x = TOY.start[0], y = TOY.start[1];
    const pts = [[x, y]], loss = [toyLoss(x, y)];
    let diverged = null;
    const st = { vx: 0, vy: 0, sx: 0, sy: 0, mx: 0, my: 0, t: 0 };
    for (let t = 0; t < TOY.steps; t++) {
      const gx = TOY.A * x, gy = TOY.B * y;
      if (key === 'NoMomentum') { x -= lr * gx; y -= lr * gy; }
      else if (key === 'Momentum') { st.vx = 0.9 * st.vx + lr * gx; st.vy = 0.9 * st.vy + lr * gy; x -= st.vx; y -= st.vy; }
      else if (key === 'RMSProp') {
        st.sx = 0.9 * st.sx + 0.1 * gx * gx; st.sy = 0.9 * st.sy + 0.1 * gy * gy;
        x -= lr * gx / Math.sqrt(st.sx + 1e-7); y -= lr * gy / Math.sqrt(st.sy + 1e-7);
      } else if (key === 'AdaDelta') {
        st.sx = 0.9 * st.sx + 0.1 * gx * gx; st.sy = 0.9 * st.sy + 0.1 * gy * gy;
        x -= lr * gx / (Math.sqrt(st.sx) + 1e-7); y -= lr * gy / (Math.sqrt(st.sy) + 1e-7);
      } else if (key === 'AdaGrad') {
        st.sx += gx * gx; st.sy += gy * gy;
        x -= lr * gx / (Math.sqrt(st.sx) + 1e-7); y -= lr * gy / (Math.sqrt(st.sy) + 1e-7);
      } else if (key === 'Adam') {
        st.t++;
        st.mx = 0.9 * st.mx + 0.1 * gx; st.my = 0.9 * st.my + 0.1 * gy;
        st.sx = 0.999 * st.sx + 0.001 * gx * gx; st.sy = 0.999 * st.sy + 0.001 * gy * gy;
        const c1 = 1 - Math.pow(0.9, st.t), c2 = 1 - Math.pow(0.999, st.t);
        x -= lr * (st.mx / c1) / (Math.sqrt(st.sx / c2) + 1e-8); y -= lr * (st.my / c1) / (Math.sqrt(st.sy / c2) + 1e-8);
      }
      if (!isFinite(x) || !isFinite(y) || Math.abs(x) > 1e3 || Math.abs(y) > 1e3) { diverged = t + 1; break; }
      pts.push([x, y]); loss.push(toyLoss(x, y));
    }
    let crossings = 0;
    for (let i = 1; i < pts.length; i++) if (pts[i][1] * pts[i - 1][1] < 0) crossings++;
    return { pts: pts, loss: loss, diverged: diverged, crossings: crossings, reach: firstBelow(loss, 0.01) };
  }
  function toySims() {
    const out = {};
    OPT.forEach(function (o) { out[o.key] = toySim(o.key, TOY.lr[o.key] * toyState.mult); });
    return out;
  }
  function stopToy() { if (toyState.timer) { clearInterval(toyState.timer); toyState.timer = null; } }

  function renderToy(body, legend, w) {
    stopToy();
    const sims = toySims();
    const sel = selectedOpts();
    const left = h('div'), right = h('div');
    body.append(h('div', { class: 'toy' }, left, right));
    const lw = Math.floor(left.clientWidth) || w, rw = Math.floor(right.clientWidth) || w;

    // surface
    const V = TOY.view, sh = Math.round(lw * (V.y1 - V.y0) / (V.x1 - V.x0));
    const px = linear(V.x0, V.x1, 0, lw), py = linear(V.y1, V.y0, 0, sh);
    const surf = s('svg', { width: lw, height: sh, viewBox: '0 0 ' + lw + ' ' + sh, role: 'img', 'aria-label': 'Paths of each optimizer across a two-parameter valley, from the start at the left to the minimum at the origin' });
    surf.append(s('defs', null, s('clipPath', { id: 'clip-toy' }, s('rect', { x: 0, y: 0, width: lw, height: sh }))));
    surf.append(s('rect', { x: 0, y: 0, width: lw, height: sh, style: 'fill:none;stroke:var(--grid)' }));
    const contours = s('g', { 'clip-path': 'url(#clip-toy)' });
    [0.1, 0.4, 1, 2.2, 4.4, 7.5, 10.8].forEach(function (c) {
      contours.append(s('ellipse', { cx: px(0), cy: py(0), rx: Math.sqrt(2 * c / TOY.A) * (lw / (V.x1 - V.x0)), ry: Math.sqrt(2 * c / TOY.B) * (sh / (V.y1 - V.y0)), style: 'fill:none;stroke:var(--axis);stroke-width:1;opacity:0.7' }));
    });
    surf.append(contours);
    surf.append(s('circle', { cx: px(TOY.start[0]), cy: py(TOY.start[1]), r: 5, style: 'fill:var(--surface);stroke:var(--ink);stroke-width:2' }));
    surf.append(txt('start', { x: px(TOY.start[0]) + 10, y: py(TOY.start[1]) - 8, class: 't-ink halo' }));
    surf.append(s('path', { d: 'M' + (px(0) - 5) + ',' + py(0) + 'H' + (px(0) + 5) + 'M' + px(0) + ',' + (py(0) - 5) + 'V' + (py(0) + 5), style: 'stroke:var(--ink);stroke-width:2;fill:none' }));
    surf.append(txt('minimum', { x: px(0) + 9, y: py(0) - 9, class: 't-ink halo' }));
    const trails = {}, heads = {};
    const dyn = s('g', { 'clip-path': 'url(#clip-toy)' });
    sel.forEach(function (o) {
      trails[o.key] = s('path', { style: 'fill:none;stroke:' + o.color + ';stroke-width:2;stroke-linejoin:round;stroke-linecap:round' });
      dyn.append(trails[o.key]);
    });
    surf.append(dyn);
    sel.forEach(function (o) {
      heads[o.key] = s('circle', { r: 4.5, style: 'fill:' + o.color + ';stroke:var(--surface);stroke-width:2' });
      surf.append(heads[o.key]);
    });
    left.append(surf);

    // loss-vs-step chart
    const mh = Math.max(190, Math.round(sh * 0.9));
    const mm = { t: 8, r: 10, b: 24, l: 40 };
    const mplot = { x0: mm.l, y0: mm.t, w: rw - mm.l - mm.r, h: mh - mm.t - mm.b };
    const mx = linear(0, TOY.steps, mplot.x0, mplot.x0 + mplot.w);
    const my = logScale(TOY.floor, TOY.top, mplot.y0 + mplot.h, mplot.y0);
    const mini = s('svg', { width: rw, height: mh, viewBox: '0 0 ' + rw + ' ' + mh, role: 'group', 'aria-label': 'Loss at each step on a log scale' });
    [[1e-4, '0.0001'], [1e-2, '0.01'], [1, '1']].forEach(function (t) {
      mini.append(s('line', { x1: mplot.x0, x2: mplot.x0 + mplot.w, y1: my(t[0]), y2: my(t[0]), class: 'gridline' }));
      mini.append(txt(t[1], { x: mplot.x0 - 6, y: my(t[0]) + 4, 'text-anchor': 'end', class: 't' }));
    });
    mini.append(s('line', { x1: mplot.x0, x2: mplot.x0 + mplot.w, y1: mplot.y0 + mplot.h, y2: mplot.y0 + mplot.h, class: 'axisline' }));
    [0, 50, 100, 150, 200].forEach(function (t) {
      mini.append(txt(String(t), { x: mx(t), y: mh - 6, 'text-anchor': t === 0 ? 'start' : t === TOY.steps ? 'end' : 'middle', class: 't' }));
    });
    const mlines = {};
    const mclip = s('clipPath', { id: 'clip-mini' }, s('rect', { x: mplot.x0, y: mplot.y0 - 1, width: mplot.w, height: mplot.h + 2 }));
    mini.append(s('defs', null, mclip));
    const mg = s('g', { 'clip-path': 'url(#clip-mini)' });
    sel.forEach(function (o) {
      mlines[o.key] = s('path', { style: 'fill:none;stroke:' + o.color + ';stroke-width:2;stroke-linejoin:round' });
      mg.append(mlines[o.key]);
    });
    mini.append(mg);
    const mmark = s('line', { y1: mplot.y0, y2: mplot.y0 + mplot.h, style: 'stroke:var(--ink2);stroke-width:1;pointer-events:none' });
    mini.append(mmark);
    G.lineHover(mini, mplot, TOY.steps + 1, function (i) {
      return {
        title: 'Step ' + i,
        rows: sel.map(function (o) { const l = sims[o.key].loss; return { o: o, v: i < l.length ? l[i] : NaN }; })
          .sort(function (a, b) { return (isNaN(a.v) - isNaN(b.v)) || a.v - b.v; })
          .map(function (r) { return { color: r.o.color, name: r.o.name, value: isNaN(r.v) ? 'diverged' : (r.v < TOY.floor ? '< 0.00001' : r.v.toPrecision(2)) }; }),
        dots: sel.map(function (o) { const l = sims[o.key].loss; return i < l.length ? { y: my(Math.max(l[i], TOY.floor)), color: o.color } : null; }).filter(Boolean)
      };
    });
    right.append(h('p', { class: 'mini-title', text: 'Loss at each step, log scale (below 0.00001 sits on the bottom edge)' }), mini);

    // controls
    const stepLabel = h('span', { class: 'small', style: 'min-width:5.5em;font-variant-numeric:tabular-nums' });
    const range = h('input', { type: 'range', min: 0, max: TOY.steps, step: 1, value: toyState.step, id: 'toy-step', 'aria-label': 'Step' });
    const playBtn = h('button', { type: 'button', class: 'btn' });
    const mult = G.segmented('Learning-rate multiplier', [0.5, 1, 2, 3].map(function (m) { return { value: m, label: '×' + m }; }), toyState.mult, function (v) {
      toyState.mult = v; toyState.step = TOY.steps;
      cards.forEach(function (c) { if (c.id === 'toy') c.draw(); });
    });
    const notes = h('p', { class: 'small', style: 'margin:10px 0 0' });
    left.append(h('div', { class: 'toy-controls' }, playBtn, h('label', null, 'Step', range, stepLabel), h('span', { class: 'toy-lr' }, h('span', { class: 'small', text: 'Learning rate' }), mult)), notes);
    const bad = sel.filter(function (o) { return sims[o.key].diverged; }).map(function (o) { return o.name + ' diverges at step ' + sims[o.key].diverged; });
    notes.textContent = bad.length ? bad.join('; ') + ': this learning rate is too high for it.' : '';

    function update() {
      const st = toyState.step;
      stepLabel.textContent = st + ' / ' + TOY.steps;
      range.value = st;
      sel.forEach(function (o) {
        const sim = sims[o.key];
        const k = Math.min(st, sim.pts.length - 1);
        trails[o.key].setAttribute('d', pathFrom(sim.pts.slice(0, k + 1).map(function (p) { return [px(p[0]), py(p[1])]; })));
        heads[o.key].setAttribute('cx', px(sim.pts[k][0])); heads[o.key].setAttribute('cy', py(sim.pts[k][1]));
        mlines[o.key].setAttribute('d', pathFrom(sim.loss.slice(0, k + 1).map(function (l, i) { return [mx(i), my(Math.max(l, TOY.floor))]; })));
      });
      mmark.setAttribute('x1', mx(st)); mmark.setAttribute('x2', mx(st));
      playBtn.textContent = toyState.timer ? 'Pause' : (st >= TOY.steps ? 'Replay' : 'Play');
    }
    playBtn.addEventListener('click', function () {
      if (toyState.timer) { stopToy(); update(); return; }
      if (toyState.step >= TOY.steps) toyState.step = 0;
      toyState.timer = setInterval(function () {
        toyState.step++;
        if (toyState.step >= TOY.steps) stopToy();
        update();
      }, 45);
      update();
    });
    range.addEventListener('input', function () { stopToy(); toyState.step = +range.value; update(); });
    update();
    legend.append(h('span', null, 'Contours are lines of equal loss. Colours match the optimizer buttons above.'));
  }
  function tableToy() {
    const sims = toySims();
    const rows = selectedOpts().map(function (o) {
      const sim = sims[o.key];
      const last = sim.loss[sim.loss.length - 1];
      return [o.name, (TOY.lr[o.key] * toyState.mult).toPrecision(2), sim.diverged ? 'diverged at step ' + sim.diverged : (last < TOY.floor ? '< 0.00001' : last.toPrecision(2)), sim.reach ? String(sim.reach - 1) : '—', String(sim.crossings)];
    });
    return G.dataTable('Toy valley, learning rate ×' + toyState.mult, ['Optimizer', 'Learning rate', 'Loss at step ' + TOY.steps, 'First step with loss < 0.01', 'Times across the valley floor'], rows);
  }

  // ---------- update-rules table ----------
  function buildRules(root, T) {
    const D = SETTINGS.decay_rates;
    const rules = [
      { k: 'NoMomentum', idea: 'Step against the gradient.', eq: ['θ ← θ − η·g'], note: 'The learning rate also shrinks every iteration (decay factor ' + D.NoMomentum + '), and the shrinking compounds (issue 3).' },
      { k: 'Momentum', idea: 'Keep a velocity so steps in a consistent direction add up and zig-zags cancel.', eq: ['v ← 0.9·v + η·g', 'θ ← θ − v'], note: 'Starts with RMSProp’s leftover state in this run (issue 2).' },
      { k: 'RMSProp', idea: 'Divide each step by a running RMS of recent gradients, so every parameter gets its own step size.', eq: ['s ← 0.9·s + 0.1·g²', 'θ ← θ − η·g / √(s + 10⁻⁷)'], note: 'Steps do not shrink as the gradient does, so it keeps jittering near a minimum.' },
      { k: 'Adam', idea: 'Momentum plus RMSProp-style scaling, with a correction for the empty history at the start.', eq: ['m ← 0.9·m + 0.1·g', 'v ← 0.999·v + 0.001·g²', 'θ ← θ − η·m̂ / (√v̂ + 10⁻⁸)'], note: 'The bias second moment is not updated after step one (issue 1).' },
      { k: 'AdaGrad', idea: 'Per-parameter step sizes that only ever shrink, because squared gradients are summed forever.', eq: ['s ← s + g²', 'θ ← θ − η·g / (√s + 10⁻⁷)'], note: 'Very fast early, then slows. Its validation cost rises least of the three that overfit here.' },
      { k: 'AdaDelta', idea: 'Meant to fix AdaGrad’s shrinking steps with a moving window of squared gradients.', eq: ['s ← 0.9·s + 0.1·g²', 'θ ← θ − η·g / (√s + 10⁻⁷)'], note: 'As implemented this is RMSProp with epsilon outside the square root; real AdaDelta also tracks squared updates (issue 4).' }
    ];
    const tbl = h('table', { class: 'rules' },
      h('thead', null, h('tr', null, ['Optimizer', 'Idea', 'Update', 'In this project'].map(function (t) { return h('th', { scope: 'col', text: t }); }))),
      h('tbody', null, rules.map(function (r) {
        const o = BY_KEY[r.k];
        return h('tr', null,
          h('td', { style: '--c:' + o.color }, h('span', { class: 'sw' }), o.name),
          h('td', { text: r.idea, style: 'min-width:14rem' }),
          h('td', null, h('div', { class: 'eq' }, r.eq.map(function (e) { return h('code', { text: e }); }))),
          h('td', { class: 'note', text: r.note, style: 'min-width:14rem' }));
      })));
    root.append(tbl);
  }

  // ---------- page wiring ----------
  function redrawAll() { cards.forEach(function (c) { c.draw(); }); }

  function buildChips() {
    const wrap = document.getElementById('chips');
    const allBtn = document.getElementById('chips-all');
    const buttons = {};
    function sync() {
      OPT.forEach(function (o) { buttons[o.key].setAttribute('aria-pressed', String(state.selected.has(o.key))); });
      allBtn.hidden = state.selected.size === OPT.length;
    }
    OPT.forEach(function (o) {
      const b = h('button', { type: 'button', class: 'chip', 'aria-pressed': 'true', style: '--c:' + o.color }, h('span', { class: 'sw' }), o.name);
      b.addEventListener('click', function () {
        if (state.selected.has(o.key)) { if (state.selected.size === 1) return; state.selected.delete(o.key); } else state.selected.add(o.key);
        sync(); redrawAll();
      });
      buttons[o.key] = b;
      wrap.append(b);
    });
    allBtn.addEventListener('click', function () { OPT.forEach(function (o) { state.selected.add(o.key); }); sync(); redrawAll(); });
    sync();
  }

  function mount(name) { return document.querySelector('[data-card="' + name + '"]'); }
  function buildCards() {
    cards.push(G.makeCard(mount('accuracy'), {
      title: 'Accuracy on training, validation and test images',
      sub: 'Sorted by test accuracy. The gap between the ring and the bar is how much each optimizer overfits.',
      render: renderAccuracy, table: tableAccuracy
    }));
    cards.push(G.makeCard(mount('curves'), {
      title: 'Cost per iteration',
      sub: function () {
        const sc = state.scale === 'log' ? 'log scale' : state.scale === 'zoom' ? 'linear, zoomed to 0–3' : 'linear, full range';
        return 'Cross-entropy on the ' + (state.split === 'train' ? 'training' : 'validation') + ' set, ' + sc + '.';
      },
      controls: [
        G.segmented('Data split', [{ value: 'train', label: 'Training' }, { value: 'val', label: 'Validation' }], state.split, function (v) { state.split = v; cards.forEach(function (c) { if (c.id === 'curves') c.draw(); }); }),
        G.segmented('Vertical scale', [{ value: 'log', label: 'Log' }, { value: 'zoom', label: 'Linear 0–3' }, { value: 'full', label: 'Linear full' }], state.scale, function (v) { state.scale = v; cards.forEach(function (c) { if (c.id === 'curves') c.draw(); }); })
      ],
      render: renderCurves, table: tableCurves
    }));
    cards[cards.length - 1].id = 'curves';
    cards.push(G.makeCard(mount('milestones'), {
      title: 'Iterations to reach a given training cost',
      sub: function () { return 'First iteration at which training cost falls below ' + state.thr + '.'; },
      controls: [G.segmented('Cost level', [1, 0.5, 0.25, 0.1].map(function (t) { return { value: t, label: '< ' + t }; }), state.thr, function (v) { state.thr = v; cards.forEach(function (c) { if (c.id === 'milestones') c.draw(); }); })],
      render: renderMilestones, table: tableMilestones
    }));
    cards[cards.length - 1].id = 'milestones';
    cards.push(G.makeCard(mount('overfit'), {
      title: 'Training vs validation cost, one panel per optimizer',
      sub: 'When the grey validation line climbs away from the coloured training line, the model is memorising rather than learning.',
      render: renderOverfit, table: tableOverfit
    }));
    cards.push(G.makeCard(mount('stability'), {
      title: 'Where did training lurch?',
      sub: 'One row per optimizer, one cell per 10 iterations, darker means a bigger single-step jump up in training cost.',
      render: renderStability, table: tableStability
    }));
    cards.push(G.makeCard(mount('toy'), {
      title: 'Six optimizers on a two-parameter valley',
      sub: 'Illustration with the project’s update rules, not the Fashion-MNIST loss.',
      render: renderToy, table: tableToy
    }));
    cards[cards.length - 1].id = 'toy';
  }

  function setupTheme() {
    const btn = document.getElementById('theme-btn');
    const root = document.documentElement;
    try { const saved = localStorage.getItem('gd-theme'); if (saved === 'light' || saved === 'dark') root.setAttribute('data-theme', saved); } catch (e) { /* storage unavailable */ }
    function isDark() {
      const t = root.getAttribute('data-theme');
      return t ? t === 'dark' : window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    }
    function label() { btn.textContent = isDark() ? 'Light mode' : 'Dark mode'; }
    btn.addEventListener('click', function () {
      const next = isDark() ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('gd-theme', next); } catch (e) { /* ignore */ }
      label();
    });
    label();
  }

  function load() {
    if (window.RESULTS) return Promise.resolve(window.RESULTS);
    return fetch('data/results.json').then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); });
  }

  function boot() {
    setupTheme();
    load().then(function (R) {
      prep(R);
      fillTokens(document.getElementById('app'), tokens());
      buildChips();
      buildCards();
      buildRules(document.getElementById('rules-table'), tokens());
      redrawAll();
      document.documentElement.setAttribute('data-ready', '1');
      document.addEventListener('visibilitychange', function () { if (document.hidden) { stopToy(); } });
    }).catch(function (err) {
      const main = document.getElementById('main');
      if (main) main.prepend(h('p', { class: 'error wrap', text: 'Could not load the results data (' + err.message + '). If you opened this file straight from disk, serve the folder with a local web server, for example python -m http.server.' }));
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
