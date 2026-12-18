'use strict';
const hot = '#ff7a3d',
  pale = '#ffbb72',
  blue = '#78bfff',
  off = '#f8f6ee',
  dim = '#a6abb7',
  grid = '#ffffff1b',
  red = '#ff495e';
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const buffer = (s, type = Float32Array) => new type(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const models = STUDY.models,
  modelNames = ['Proximity U-Net', 'Four-model ensemble'];
const choice = (label, key, values, v) =>
  '<label><span class="key">' +
  label +
  '</span><select data-change="' +
  key +
  '">' +
  values
    .map((n, i) => '<option value="' + i + '" ' + (i === v ? 'selected' : '') + '>' + n + '</option>')
    .join('') +
  '</select></label>';
const seg = (label, key, values, v) =>
  '<div><span class="key">' +
  label +
  '</span><div class="seg" role="group" aria-label="' +
  label +
  '">' +
  values
    .map(
      (n, i) =>
        '<button class="' +
        (i === v ? 'active' : '') +
        '" aria-pressed="' +
        (i === v) +
        '" data-set="' +
        key +
        '" data-value="' +
        i +
        '">' +
        n +
        '</button>',
    )
    .join('') +
  '</div></div>';
const rows = (items) =>
  '<div class="rows">' +
  items.map(([k, v]) => '<div class="row"><span>' + k + '</span><b>' + v + '</b></div>').join('') +
  '</div>';
const figs = (items) =>
  '<div class="figs">' +
  items
    .map(([k, v, c]) => '<div><span>' + k + '</span><b class="' + (c || '') + '">' + v + '</b></div>')
    .join('') +
  '</div>';
const lineBtn = (name, text, ico, active = false) =>
  '<button data-action="' +
  name +
  '" class="line ' +
  (active ? 'active' : '') +
  '">' +
  (ico ? icon(ico) : '') +
  text +
  '</button>';
const info = (title, p) => '<div><h3>' + title + '</h3>' + (p ? '<p>' + p + '</p>' : '') + '</div>';
const legend = (items) => items.map(([k, c]) => '<span style="--c:' + c + '">' + k + '</span>').join('');
const tickText = (n) => String(Math.round(n * 1000) / 1000);
const rgba = (hex, a) => hex + '0123456789abcdef'[Math.floor(a * 15)] + '0123456789abcdef'[Math.floor(a * 15)];
function range(label, key, min, max, step, val, out, extra = '') {
  return (
    '<div class="tune"><div class="space"><label class="key" for="' +
    key +
    '">' +
    label +
    '</label><output for="' +
    key +
    '">' +
    out +
    '</output>' +
    extra +
    '</div><input id="' +
    key +
    '" data-input="' +
    key +
    '" type="range" min="' +
    min +
    '" max="' +
    max +
    '" step="' +
    step +
    '" value="' +
    val +
    '"></div>'
  );
}
function chartColor(hex, f) {
  const n = parseInt(hex.slice(1), 16);
  return 'rgb(' + [n >> 16, (n >> 8) & 255, n & 255].map((v) => Math.round(v * f)).join(',') + ')';
}
function getPoint(e, el) {
  const b = el.getBoundingClientRect();
  return [e.clientX - b.left, e.clientY - b.top];
}
function clean(v) {
  return String(v).replace(/[^a-zA-Z0-9_-]+/g, '-');
}

// Coordinates are projected orthographically. Mouse, touch and keyboard use the same camera.
class Plot {
  constructor(id, tabs, build, draw) {
    this.id = id;
    this.el = $('#' + id);
    this.tabs = tabs;
    this.build = build;
    this.draw = draw;
    this.tab = 0;
    this.flat = false;
    this.zoom = 1;
    this.spin = false;
    this.dx = this.dy = 0;
    this.marks = [];
    this.visible = false;
    this.el.innerHTML =
      '<div class="toolbar"><div class="tablist" role="group" aria-label="Views">' +
      tabs.map((t, i) => '<button data-tab="' + i + '">' + t + '</button>').join('') +
      '</div><div class="rightBar">' +
      btn('info', 'Data and controls') +
      btn('download', 'Save chart as PNG') +
      btn('expand', 'Expand view') +
      '</div></div>' +
      '<div class="workbench"><div class="stage"><canvas class="plot" tabindex="0"></canvas><div class="tag"></div><div class="legend"></div><div class="tooltip" role="status"></div><div class="viewTools">' +
      btn('rotate', 'Auto-rotate') +
      '<button class="icon toggle" data-tool="flat" title="Switch projection">2D</button>' +
      btn('minus', 'Zoom out') +
      btn('plus', 'Zoom in') +
      btn('reset', 'Reset view') +
      '</div></div><div class="panel"></div></div>';
    this.panel = $('.panel', this.el);
    this.stage = $('.stage', this.el);
    this.c = $('canvas', this.el);
    this.tip = $('.tooltip', this.el);
    $('.rightBar', this.el).insertAdjacentHTML(
      'afterbegin',
      '<span class="dragHint">' + icon('rotate') + ' Drag to rotate</span>',
    );
    this.ctx = this.c.getContext('2d');
    this.pts = new Map();
    this.el.addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      const d = b.dataset;
      if (d.tab !== undefined) {
        this.tab = +d.tab;
        this.flat = false;
        this.spin = false;
        this.render(true);
        b.scrollIntoView({ inline: 'nearest', block: 'nearest', behavior: 'instant' });
      } else if (d.tool) this.tool(d.tool, b);
      else if (d.set) this.change(d.set, +d.value);
      else if (d.action) this.change(d.action, null);
    });
    this.el.addEventListener('change', (e) => {
      if (e.target.dataset.change) {
        const k = e.target.dataset.change;
        this.change(k, +e.target.value);
        $('[data-change="' + k + '"]', this.el)?.focus({ preventScroll: true });
      }
    });
    this.el.addEventListener('input', (e) => {
      if (e.target.dataset.input) this.input(e.target.dataset.input, +e.target.value, e.target);
    });
    this.bind();
    new ResizeObserver(() => this.resize()).observe(this.stage);
    new IntersectionObserver(
      ([v]) => {
        this.visible = v.isIntersecting;
        if (this.visible) this.paint();
      },
      { rootMargin: '120px' },
    ).observe(this.stage);
  }
  render(reset = false) {
    this.hide();
    this.hit = null;
    this.onpick = null;
    this.animate = false;
    $$('[data-tab]', this.el).forEach((b, i) => {
      b.classList.toggle('active', i === this.tab);
      b.setAttribute('aria-pressed', i === this.tab);
    });
    this.build(this);
    this.c.setAttribute(
      'aria-label',
      this.tabs[this.tab] + '. Drag to rotate. Use arrow keys to turn, plus and minus to zoom.',
    );
    if (reset) this.reset();
    this.resize();
  }
  setPanel(tag, labels, html, explain) {
    $('.tag', this.stage).textContent = tag;
    $('.legend', this.stage).innerHTML = legend(labels);
    this.panel.innerHTML = html;
    this.explain = explain;
  }
  reset() {
    const camera = this.start || [-0.43, 0.34];
    this.yaw = camera[0];
    this.pitch = camera[1];
    this.zoom = 1;
    this.dx = this.dy = 0;
    this.spin = false;
  }
  resize() {
    this.w = this.stage.clientWidth;
    this.h = this.stage.clientHeight;
    this.dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(this.w * this.dpr),
      h = Math.round(this.h * this.dpr);
    if (this.c.width !== w || this.c.height !== h) {
      this.c.width = w;
      this.c.height = h;
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    }
    this.paint();
  }
  tool(t, b) {
    this.hide();
    if (t === 'info') {
      dialog(
        this.tabs[this.tab],
        '<p>' +
          this.explain +
          '</p><p>Drag to rotate 360°. Shift + drag to pan. Pinch or use + and − to zoom. Hover or tap for values. Select 2D to view the chart without perspective.</p>',
      );
      return;
    }
    if (t === 'download') {
      this.png();
      return;
    }
    if (t === 'expand') {
      const full = this.el.classList.toggle('full');
      b.innerHTML = icon(full ? 'shrink' : 'expand');
      b.title = full ? 'Close expanded view' : 'Expand view';
      b.setAttribute('aria-label', b.title);
      return;
    }
    if (t === 'reset') {
      this.flat = false;
      this.reset();
    }
    if (t === 'rotate') {
      this.spin = !this.spin;
      this.flat = false;
    }
    if (t === 'flat') {
      this.flat = !this.flat;
      this.reset();
    }
    if (t === 'flat' || t === 'rotate' || t === 'reset')
      $('.dragHint', this.el).innerHTML = icon('rotate') + (this.flat ? ' Drag to pan' : ' Drag to rotate');
    if (t === 'minus' || t === 'plus') this.zoom = clamp(this.zoom * (t === 'plus' ? 1.22 : 1 / 1.22), 0.52, 4);
    this.paint();
  }
  png() {
    this.paint(true);
    const c = document.createElement('canvas'),
      g = c.getContext('2d');
    c.width = this.c.width;
    c.height = this.c.height + Math.ceil(72 * this.dpr);
    g.fillStyle = '#14161b';
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(this.c, 0, 0);
    g.scale(this.dpr, this.dpr);
    g.fillStyle = off;
    g.font = '500 15px Inter';
    g.fillText('Wildfire  /  ' + $('.tag', this.el).textContent, 16, 24, this.w - 30);
    const handle = $('.compareHandle', this.el);
    if (handle) {
      const split = (this.w * parseFloat(handle.style.left)) / 100;
      g.strokeStyle = '#ffffffbf';
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(split, 40);
      g.lineTo(split, this.h);
      g.stroke();
      const labels = $$('.sideInfo span', this.el);
      g.font = '12px Inter';
      g.fillText(labels[0].textContent, 16, 47);
      g.textAlign = 'right';
      g.fillText(labels[1].textContent, this.w - 16, 47);
      g.textAlign = 'left';
    }
    g.fillStyle = dim;
    g.font = '12px Inter';
    g.fillText(this.exportLabel || this.tabs[this.tab], 16, this.h + 19, this.w - 32);
    let x = 16;
    for (const el of $$('.legend span', this.el)) {
      g.fillStyle = el.style.getPropertyValue('--c');
      g.fillRect(x, this.h + 34, 8, 8);
      g.fillStyle = off;
      g.fillText(el.textContent, x + 13, this.h + 42);
      x += g.measureText(el.textContent).width + 28;
    }
    g.fillStyle = dim;
    g.fillText('NDWS  /  Internal validation study  ·  AI Academy 2026', 16, this.h + 62, this.w - 32);
    const a = document.createElement('a');
    a.download = 'Wildfire-' + clean(this.tabs[this.tab]) + '.png';
    a.href = c.toDataURL('image/png');
    a.click();
  }
  hide() {
    this.tip.style.display = 'none';
  }
  tooltip(x, y, html) {
    if (!html) {
      this.hide();
      return;
    }
    const t = this.tip;
    t.innerHTML = html;
    t.style.display = 'block';
    t.style.left = clamp(x + 16, 6, this.w - t.offsetWidth - 6) + 'px';
    t.style.top = clamp(y - t.offsetHeight - 5, 6, this.h - t.offsetHeight - 6) + 'px';
  }
  find(x, y) {
    if (this.hit) return this.hit(x, y);
    let best = null,
      dist = Infinity;
    for (const m of this.marks) {
      const d = Math.hypot(m.p[0] - x, m.p[1] - y);
      if (d <= m.r && d < dist) {
        best = m;
        dist = d;
      }
    }
    return best;
  }
  bind() {
    const c = this.c;
    c.onpointerdown = (e) => {
      if (e.button !== 0) return;
      c.setPointerCapture(e.pointerId);
      const p = getPoint(e, c);
      this.pts.set(e.pointerId, p);
      this.spin = false;
      this.hide();
      if (this.pts.size === 1) {
        this.drag = { p, yaw: this.yaw, pitch: this.pitch, dx: this.dx, dy: this.dy, moved: false };
      } else if (this.pts.size === 2) {
        const [a, b] = this.pts.values();
        this.drag.moved = true;
        this.pinch = { z: this.zoom, d: Math.hypot(a[0] - b[0], a[1] - b[1]) };
      }
    };
    c.onpointermove = (e) => {
      const [x, y] = getPoint(e, c),
        d = this.drag;
      if (!d || !this.pts.has(e.pointerId)) {
        if (e.pointerType === 'mouse') this.tooltip(x, y, this.find(x, y)?.html);
        return;
      }
      this.pts.set(e.pointerId, [x, y]);
      if (this.pts.size > 1) {
        const [a, b] = this.pts.values();
        this.zoom = clamp(
          (this.pinch.z * Math.hypot(a[0] - b[0], a[1] - b[1])) / Math.max(1, this.pinch.d),
          0.52,
          4,
        );
      } else {
        const u = x - d.p[0],
          v = y - d.p[1];
        if (Math.hypot(u, v) > 3) d.moved = true;
        if (e.shiftKey || this.flat) {
          this.dx = d.dx + u;
          this.dy = d.dy + v;
        } else {
          this.yaw = d.yaw + u * 0.011;
          this.pitch = clamp(d.pitch + v * 0.008, this.minPitch ?? -0.82, 1.54);
        }
      }
      this.paint();
    };
    c.onpointerup = (e) => {
      const [x, y] = getPoint(e, c);
      if (this.drag && !this.drag.moved) {
        let m = this.find(x, y);
        if (this.onpick) this.onpick(m);
        if (m) this.tooltip(x, y, m.html);
      }
      this.pts.delete(e.pointerId);
      if (this.pts.size === 1)
        this.drag = {
          p: [...this.pts.values()][0],
          yaw: this.yaw,
          pitch: this.pitch,
          dx: this.dx,
          dy: this.dy,
          moved: true,
        };
      else this.drag = null;
    };
    c.onpointercancel = () => {
      this.pts.clear();
      this.drag = null;
    };
    c.onpointerleave = () => this.hide();
    c.onkeydown = (e) => {
      if (['+', '=', '-', '0'].includes(e.key)) {
        this.tool(e.key === '0' ? 'reset' : e.key === '-' ? 'minus' : 'plus');
        return;
      }
      if (!e.key.startsWith('Arrow')) return;
      e.preventDefault();
      this.spin = false;
      this.flat = false;
      this.yaw += e.key === 'ArrowLeft' ? -0.13 : e.key === 'ArrowRight' ? 0.13 : 0;
      this.pitch = clamp(
        this.pitch + (e.key === 'ArrowUp' ? 0.1 : e.key === 'ArrowDown' ? -0.1 : 0),
        this.minPitch ?? -0.82,
        1.54,
      );
      this.paint();
    };
    c.addEventListener(
      'wheel',
      (e) => {
        if (!e.shiftKey && !e.ctrlKey) return;
        e.preventDefault();
        this.zoom = clamp(this.zoom * Math.exp(-e.deltaY * 0.0014), 0.52, 4);
        this.paint();
      },
      { passive: false },
    );
  }
  paint(now = false) {
    if (!now) {
      if (this.queued || !this.visible) return;
      this.queued = requestAnimationFrame((t) => {
        this.queued = 0;
        if (!this.visible) return;
        if ((this.spin || this.animate) && t - this.last < (this.id === 'terrain' ? 40 : 33)) {
          this.paint();
          return;
        }
        this.paint(true);
      });
      return;
    }
    const t = performance.now();
    if (this.spin) this.yaw += Math.min(100, t - (this.last || t)) * 0.0003;
    this.last = t;
    if (!this.w || !this.h) return;
    const g = this.ctx;
    g.clearRect(0, 0, this.w, this.h);
    this.marks = [];
    this.hit = null;
    this.narrow = this.w < 490;
    this.cx = this.w / 2 + this.dx;
    this.cy = this.h / 2 + this.dy;
    g.save();
    g.lineJoin = 'round';
    g.lineCap = 'round';
    this.draw(this, t);
    g.restore();
    const label = this.flat ? '3D' : '2D';
    if ($('.toggle', this.stage).textContent !== label) {
      $('.toggle', this.stage).textContent = label;
      $('.dragHint', this.el).innerHTML = icon('rotate') + (this.flat ? ' Drag to pan' : ' Drag to rotate');
    }
    $('[data-tool="rotate"]', this.stage).classList.toggle('on', this.spin);
    if (this.spin || this.animate) this.paint();
  }
  project(span = 1, ay = this.flat ? 0 : this.yaw, ap = this.flat ? 0 : this.pitch) {
    const sy = Math.sin(ay),
      cy = Math.cos(ay),
      sp = Math.sin(ap),
      cp = Math.cos(ap);
    const s = this.zoom * span;
    return (x, y, z = 0) => {
      const d = z * cy - x * sy;
      return [this.cx + s * (x * cy + z * sy), this.cy + s * (d * sp - y * cp), d * cp + y * sp];
    };
  }
  mark(p, html, i, r = 14) {
    this.marks.push({ p, html, i, r });
  }
  path(points, color, width = 1, fill = null, dash = []) {
    const g = this.ctx;
    g.beginPath();
    for (const p of points) g.lineTo(p[0], p[1]);
    if (fill) {
      g.closePath();
      g.fillStyle = fill;
      g.fill();
    }
    if (color) {
      g.strokeStyle = color;
      g.lineWidth = width;
      g.setLineDash(dash);
      g.stroke();
      g.setLineDash([]);
    }
  }
  label(p, text, color = dim, size = 11, align = 'center', dy = 0, mono = false) {
    const g = this.ctx;
    g.font = mono ? '500 ' + size + 'px "IBM Plex Mono"' : '500 ' + size + 'px Inter';
    g.textAlign = align;
    g.textBaseline = 'middle';
    g.fillStyle = color;
    g.fillText(text, p[0], p[1] + dy);
  }
  dot(p, c, r = 4, glow = 0) {
    const g = this.ctx;
    g.save();
    g.beginPath();
    g.arc(p[0], p[1], r, 0, Math.PI * 2);
    if (glow) {
      g.shadowBlur = glow;
      g.shadowColor = c;
    }
    g.fillStyle = c;
    g.fill();
    g.restore();
  }
  box(P, x, y, z, w, h, d, c, edge = null, alpha = 1) {
    const corners = [];
    for (let i = 0; i < 8; i++)
      corners.push(P(x + (i & 1 ? w : -w) * 0.5, y + (i & 2 ? h : -h) * 0.5, z + (i & 4 ? d : -d) * 0.5));
    const faces = [
      [0, 1, 3, 2],
      [4, 5, 7, 6],
      [0, 4, 6, 2],
      [1, 5, 7, 3],
      [0, 1, 5, 4],
      [2, 3, 7, 6],
    ].map((f, i) => ({ i, p: f.map((j) => corners[j]), av: mean(f.map((j) => corners[j][2])) }));
    this.ctx.globalAlpha = alpha;
    for (const f of faces.sort((u, v) => u.av - v.av)) {
      if (alpha === 1 && f.av < P(x, y, z)[2]) continue;
      const tone = chartColor(c, [0.82, 0.93, 0.65, 0.65, 0.52, 1.1][f.i]);
      this.path(f.p, edge || tone, 0.65, tone);
    }
    this.ctx.globalAlpha = 1;
  }
}
function chartFrame(
  v,
  {
    width = 1.42,
    height = 0.84,
    depth = 0.42,
    yMin = 0,
    yMax = 1,
    xMin = 0,
    xMax = 1,
    yTicks = 4,
    xTicks = 4,
    xAxis = '',
    yAxis = '',
    xLabel = tickText,
    yLabel = tickText,
  } = {},
) {
  const d = v.flat ? 0 : depth;
  const s = Math.min(v.w / (width + (v.narrow ? 0.54 : 0.42)), (v.h - 146) / (height + (v.flat ? 0.08 : 0.39)));
  v.cx += v.narrow ? 8 : 3;
  v.cy += v.narrow ? 1 : -4;
  const P = v.project(s),
    p = (x, y, z = 0) =>
      P(((x - xMin) / (xMax - xMin) - 0.5) * width, ((y - yMin) / (yMax - yMin) - 0.5) * height, (z * d) / 2);
  const left = Math.cos(v.flat ? 0 : v.yaw) >= 0 ? xMin : xMax;
  const back = v.flat || Math.cos(v.yaw) >= 0 ? -1 : 1;
  for (let i = 0; i <= yTicks; i++) {
    const y = yMin + ((yMax - yMin) * i) / yTicks;
    v.path([p(xMin, y, back), p(xMax, y, back)], grid);
    if (d) v.path([p(left, y, back), p(left, y, -back)], grid);
    const at = p(left, y, -back);
    v.label([at[0] - 7, at[1]], yLabel(y), dim, v.narrow ? 9 : 10, 'right', 0, true);
  }
  for (let i = 0; xTicks > 0 && i <= xTicks; i++) {
    const x = xMin + ((xMax - xMin) * i) / xTicks;
    v.path([p(x, yMax, back), p(x, yMin, back), p(x, yMin, -back)], grid);
    v.label(p(x, yMin, -back), xLabel(x), dim, v.narrow ? 9 : 10, 'center', 15, true);
  }
  v.path([p(xMin, yMin, -back), p(xMax, yMin, -back)], '#ffffff65');
  if (xAxis) v.label([v.w / 2, v.h - (v.narrow ? 58 : 61)], xAxis, dim, 11);
  if (yAxis) v.label([v.w - 17, v.narrow ? 18 : 27], yAxis, dim, 11, 'right');
  return { P, p, s, d, width, height, back };
}
