/* Small helpers for the results site: DOM/SVG builders, scales, tooltip, chart cards, crosshair.
   No dependencies. All text from data goes in through textContent. */
(function (global) {
  'use strict';

  var SVG_NS = 'http://www.w3.org/2000/svg';

  // ---------- DOM builders ----------
  function setAttrs(el, attrs) {
    if (!attrs) return;
    Object.keys(attrs).forEach(function (k) {
      var v = attrs[k];
      if (v === null || v === undefined || v === false) return;
      if (k === 'text') el.textContent = v;
      else if (k.slice(0, 2) === 'on' && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : String(v));
    });
  }
  function append(el, kids) {
    kids.forEach(function (k) {
      if (Array.isArray(k)) return append(el, k);
      if (k === null || k === undefined || k === false) return;
      el.appendChild(k.nodeType ? k : document.createTextNode(String(k)));
    });
  }
  function h(tag, attrs) {
    var el = document.createElement(tag);
    setAttrs(el, attrs);
    append(el, Array.prototype.slice.call(arguments, 2));
    return el;
  }
  function s(tag, attrs) {
    var el = document.createElementNS(SVG_NS, tag);
    setAttrs(el, attrs);
    append(el, Array.prototype.slice.call(arguments, 2));
    return el;
  }

  // ---------- scales and formats ----------
  function linear(d0, d1, r0, r1) {
    var f = function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); };
    f.invert = function (p) { return d0 + (p - r0) / (r1 - r0) * (d1 - d0); };
    return f;
  }
  function logScale(d0, d1, r0, r1) {
    var a = Math.log10(d0), b = Math.log10(d1);
    return function (v) { return r0 + (Math.log10(Math.max(v, 1e-300)) - a) / (b - a) * (r1 - r0); };
  }
  function fmtInt(n) { return Math.round(n).toLocaleString('en-US'); }
  function fmtCost(v) {
    if (!isFinite(v)) return 'diverged';
    if (v >= 100) return v.toFixed(0);
    if (v >= 10) return v.toFixed(1);
    return v.toFixed(3);
  }
  function fmtPct(v, d) { return v.toFixed(d === undefined ? 1 : d) + '%'; }
  function roundedBarPath(x, y, w, hgt, r) {
    // square at the baseline (left), rounded at the data end (right)
    if (w <= 0) return '';
    r = Math.min(r, w, hgt / 2);
    return 'M' + x + ',' + y + 'H' + (x + w - r) + 'Q' + (x + w) + ',' + y + ' ' + (x + w) + ',' + (y + r) +
      'V' + (y + hgt - r) + 'Q' + (x + w) + ',' + (y + hgt) + ' ' + (x + w - r) + ',' + (y + hgt) + 'H' + x + 'Z';
  }
  function pathFrom(points) {
    var d = '';
    for (var i = 0; i < points.length; i++) {
      d += (i ? 'L' : 'M') + points[i][0].toFixed(1) + ',' + points[i][1].toFixed(1);
    }
    return d;
  }

  // ---------- tooltip ----------
  var tipEl = null;
  function tip() { return tipEl || (tipEl = document.getElementById('tip')); }
  // info: { title, rows: [{color, name, value}], foot }
  function showTip(clientX, clientY, info) {
    var el = tip();
    if (!el) return;
    el.replaceChildren();
    if (info.title) el.appendChild(h('div', { class: 'th', text: info.title }));
    (info.rows || []).forEach(function (r) {
      var key = h('i');
      if (r.color) key.style.setProperty('--c', r.color); else key.style.visibility = 'hidden';
      if (!r.color) key.style.display = 'none';
      el.appendChild(h('div', { class: 'tr' }, key, h('span', { class: 'n', text: r.name }), h('span', { class: 'v', text: r.value })));
    });
    if (info.foot) el.appendChild(h('div', { class: 'tf', text: info.foot }));
    el.hidden = false;
    var w = el.offsetWidth, hh = el.offsetHeight, pad = 8;
    var x = clientX + 16, y = clientY + 14;
    if (x + w > window.innerWidth - pad) x = clientX - w - 16;
    if (x < pad) x = pad;
    if (y + hh > window.innerHeight - pad) y = clientY - hh - 14;
    if (y < pad) y = pad;
    el.style.left = x + 'px';
    el.style.top = y + 'px';
  }
  function hideTip() { var el = tip(); if (el) el.hidden = true; }

  // ---------- controls ----------
  function segmented(label, options, value, onChange) {
    var wrap = h('div', { class: 'seg', role: 'group', 'aria-label': label });
    var buttons = options.map(function (o) {
      var b = h('button', { type: 'button', 'aria-pressed': String(o.value === value), text: o.label });
      b.addEventListener('click', function () {
        buttons.forEach(function (x, i) { x.setAttribute('aria-pressed', String(options[i].value === o.value)); });
        onChange(o.value);
      });
      return b;
    });
    append(wrap, buttons);
    return wrap;
  }

  function dataTable(caption, headers, rows) {
    var thead = h('thead', null, h('tr', null, headers.map(function (t) { return h('th', { scope: 'col', text: t }); })));
    var tbody = h('tbody', null, rows.map(function (r) {
      return h('tr', null, r.map(function (c, i) { return i === 0 ? h('th', { scope: 'row', text: c, style: 'font-weight:500;text-align:left' }) : h('td', { text: c }); }));
    }));
    return h('table', { class: 'data' }, h('caption', { text: caption }), thead, tbody);
  }

  // ---------- chart card ----------
  // spec: { title, sub (string|fn), controls: [el], render(body, legend, width), table() -> element, hasTable }
  function makeCard(mount, spec) {
    var view = 'chart';
    var subEl = h('p', { class: 'sub' });
    var head = h('div', { class: 'card-head' }, h('div', null, h('h3', { text: spec.title }), subEl));
    var ctrls = h('div', { class: 'ctrls' });
    (spec.controls || []).forEach(function (c) { ctrls.appendChild(c); });
    var viewSeg = segmented('View', [{ value: 'chart', label: 'Chart' }, { value: 'table', label: 'Table' }], 'chart', function (v) { view = v; draw(); });
    ctrls.appendChild(viewSeg);
    head.appendChild(ctrls);
    var body = h('div', { class: 'card-body' });
    var legend = h('div', { class: 'legend' });
    var card = h('div', { class: 'card' }, head, body, legend);
    mount.replaceWith(card);

    var lastW = 0;
    function draw() {
      subEl.textContent = typeof spec.sub === 'function' ? spec.sub() : (spec.sub || '');
      hideTip();
      body.replaceChildren();
      legend.replaceChildren();
      if (view === 'table') {
        legend.hidden = true;
        body.appendChild(h('div', { class: 'table-wrap' }, spec.table()));
        return;
      }
      legend.hidden = false;
      var w = Math.floor(body.clientWidth);
      lastW = w;
      if (w > 0) spec.render(body, legend, w);
    }
    if (typeof ResizeObserver !== 'undefined') {
      var raf = 0;
      new ResizeObserver(function () {
        if (view !== 'chart') return;
        var w = Math.floor(body.clientWidth);
        if (w === lastW || w === 0) return;
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(draw);
      }).observe(body);
    }
    return { draw: draw, el: card, body: body };
  }

  // ---------- crosshair for line charts ----------
  // plot: {x0,y0,w,h}; n points; getInfo(i) -> {title, rows, foot, dots:[{y,color}]}
  function lineHover(svg, plot, n, getInfo) {
    var g = s('g', { style: 'pointer-events:none' });
    var vline = s('line', { y1: plot.y0, y2: plot.y0 + plot.h, style: 'stroke:var(--ink2);stroke-width:1', visibility: 'hidden' });
    var dots = s('g');
    g.append(vline, dots);
    var rect = s('rect', { x: plot.x0, y: plot.y0, width: plot.w, height: plot.h, class: 'hit', style: 'touch-action:pan-y' });
    svg.append(g, rect);
    var kb = 0;

    function xAt(i) { return plot.x0 + i / (n - 1) * plot.w; }
    function show(i, cx, cy) {
      var info = getInfo(i);
      var x = xAt(i);
      vline.setAttribute('x1', x); vline.setAttribute('x2', x); vline.setAttribute('visibility', 'visible');
      dots.replaceChildren();
      (info.dots || []).forEach(function (d) {
        dots.appendChild(s('circle', { cx: x, cy: d.y, r: 4.5, style: 'fill:' + d.color + ';stroke:var(--surface);stroke-width:2' }));
      });
      showTip(cx, cy, info);
    }
    function hide() { vline.setAttribute('visibility', 'hidden'); dots.replaceChildren(); hideTip(); }
    function fromPointer(e) {
      var r = svg.getBoundingClientRect();
      var i = Math.round((e.clientX - r.left - plot.x0) / plot.w * (n - 1));
      i = Math.max(0, Math.min(n - 1, i));
      kb = i;
      show(i, e.clientX, e.clientY);
    }
    rect.addEventListener('pointermove', fromPointer);
    rect.addEventListener('pointerdown', fromPointer);
    rect.addEventListener('pointerleave', hide);
    svg.setAttribute('tabindex', '0');
    svg.addEventListener('keydown', function (e) {
      var step = e.shiftKey ? 25 : 5;
      if (e.key === 'ArrowRight') kb = Math.min(n - 1, kb + step);
      else if (e.key === 'ArrowLeft') kb = Math.max(0, kb - step);
      else if (e.key === 'Home') kb = 0;
      else if (e.key === 'End') kb = n - 1;
      else if (e.key === 'Escape') return hide();
      else return;
      e.preventDefault();
      var r = svg.getBoundingClientRect();
      show(kb, r.left + xAt(kb), r.top + plot.y0 + 24);
    });
    svg.addEventListener('blur', hide);
  }

  global.GD = {
    h: h, s: s, linear: linear, logScale: logScale, fmtInt: fmtInt, fmtCost: fmtCost, fmtPct: fmtPct,
    roundedBarPath: roundedBarPath, pathFrom: pathFrom, showTip: showTip, hideTip: hideTip,
    segmented: segmented, dataTable: dataTable, makeCard: makeCard, lineHover: lineHover
  };
})(window);
