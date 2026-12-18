'use strict';
const channels = [
  'Elevation',
  'Wind direction',
  'Wind speed',
  'Low temperature',
  'High temperature',
  'Specific humidity',
  'Precipitation',
  'Drought index',
  'Vegetation · NDVI',
  'Population density',
  'Energy release',
  'Today’s fire',
];
const layerUnit = [' m', '°', ' m/s', ' °C', ' °C', ' g/kg', ' mm', ' PDSI', '', '', '', ''];
function measure(c, v) {
  if ([1, 2, 3, 4, 5, 10].includes(c) && terrainData.x[4 * 4096 + v] < 200) return NaN;
  const n = terrainData.x[c * 4096 + v];
  return c === 3 || c === 4 ? n - 273.15 : c === 5 ? n * 1000 : c === 8 ? n / 10000 : n;
}
const fireLabel = (n) => (n < 0 ? 'Unknown' : n ? 'Fire' : 'Clear');
const layerValue = (c, i) =>
  c === 11
    ? fireLabel(measure(11, i))
    : !Number.isFinite(measure(c, i))
      ? 'Missing'
      : fixed(measure(c, i), c === 0 ? 0 : c === 8 ? 4 : 2) + layerUnit[c];
let terrainData;
const mapState = {
  tile: 0,
  model: 0,
  mode: 1,
  field: 0,
  split: 50,
  versus: 0,
  guess: false,
  picked: -1,
  threshold: models[0].assessment.threshold,
};
const fitted = (m) => (m === 2 ? STUDY.galleryThreshold : models[m].assessment.threshold);
function calibratedScore(score, m) {
  const p = clamp(score, 1e-6, 1 - 1e-6),
    a = models[m].assessment;
  return 1 / (1 + Math.exp(-(a.slope * Math.log(p / (1 - p)) + a.intercept)));
}
function scoreColour(score) {
  const colors = [
    [33, 41, 54],
    [72, 65, 90],
    [163, 65, 62],
    [239, 88, 30],
    [255, 167, 61],
    [255, 246, 172],
  ];
  const val = clamp(score, 0, 0.999999) * 5,
    i = Math.floor(val);
  return (
    '#' +
    colors[i]
      .map((a, k) =>
        Math.round(a + (colors[i + 1][k] - a) * (val - i))
          .toString(16)
          .padStart(2, '0'),
      )
      .join('')
  );
}
const mapModels = [...modelNames, 'U-Net · seed 42'];
const mapModes = ['Today', 'Forecast', 'Tomorrow'];
function loadTerrain() {
  const i = mapState.tile,
    t = TILES[i];
  if (terrainData?.id === t.id) return;
  const x = buffer(t.x),
    z = x.slice(0, 4096),
    y = buffer(t.y, Int8Array),
    q = t.q.map((s) => buffer(s));
  const low = Math.min(...z),
    high = Math.max(...z);
  const exaggeration = Math.min(20, 12500 / (high - low || 1));
  const height = (row, col) =>
    ((z[clamp(row, 0, 63) * 64 + clamp(col, 0, 63)] - (low + high) / 2) * exaggeration) / 1000;
  const h = [],
    shade = [],
    center = [];
  for (let j = 0; j < 65; j++)
    for (let k = 0; k < 65; k++) {
      h.push((height(j, k) + height(j - 1, k) + height(j, k - 1) + height(j - 1, k - 1)) * 0.25);
    }
  for (let j = 0; j < 64; j++)
    for (let k = 0; k < 64; k++) {
      const p = j * 65 + k;
      let a = h[p],
        b = h[p + 1],
        c = h[p + 65],
        d = h[p + 66];
      const dx = (b + d - a - c) * 0.5,
        dz = (c + d - a - b) * 0.5;
      shade.push(0.46 + 0.64 * Math.max(0, (0.66 + dx * 0.56 + dz * 0.5) / Math.sqrt(1 + dx * dx + dz * dz)));
      center.push([k - 31.5, (a + b + c + d) * 0.25, j - 31.5]);
    }
  terrainData = { x, y, q, h, center, shade, low, high, id: t.id, exaggeration };
}
function outcome(i, m = mapState.model) {
  const t = terrainData,
    hit = t.q[m][i] >= (m === mapState.model ? mapState.threshold : fitted(m));
  return t.y[i] < 0 ? 'Unknown' : hit ? (t.y[i] ? 'Hit' : 'False alarm') : t.y[i] ? 'Miss' : 'Clear';
}
function tileStats() {
  let tp = 0,
    fp = 0,
    fn = 0,
    tn = 0;
  for (let i = 0; i < 4096; i++) {
    const v = outcome(i);
    if (v === 'Hit') tp++;
    if (v === 'False alarm') fp++;
    if (v === 'Miss') fn++;
    if (v === 'Clear') tn++;
  }
  return { tp, fp, fn, tn };
}
const errors = { Hit: hot, Miss: red, 'False alarm': blue, Unknown: '#9894ab' };
function terrainStats() {
  const { tp, fp, fn, tn } = tileStats(),
    s = mapState;
  if (s.guess && s.picked === -1)
    return '<p>Click a location where you expect fire tomorrow. Then compare your choice with the observed map.</p>';
  if (s.guess) {
    const i = s.picked;
    return (
      info(
        fireLabel(terrainData.y[i]) + ' tomorrow',
        'Your cell is at row ' +
          (i >> 6) +
          ', column ' +
          (i % 64) +
          '. The model score was ' +
          fixed(terrainData.q[s.model][i], 4) +
          '.',
      ) +
      rows([
        ['Model decision', outcome(i)],
        ['Elevation', layerValue(0, i)],
      ])
    );
  }
  return figs([
    ['Hits', num(tp), 'orange'],
    ['Missed fires', num(fn)],
    ['False alarms', num(fp), 'blue'],
    ['F1', fixed((2 * tp) / (2 * tp + fp + fn || 1), 3)],
  ]);
}
function terrainField() {
  const c = mapState.field,
    all = Array.from({ length: 4096 }, (_, i) => measure(c, i)).filter(Number.isFinite);
  terrainData.range = all.length ? [Math.min(...all), Math.max(...all)] : [0, 0];
  let [a, b] = terrainData.range;
  const show = (n) => fixed(n, c === 0 ? 0 : c === 8 ? 4 : 2) + layerUnit[c];
  return (
    (c === 11
      ? rows([
          ['Burning today', all.filter((n) => n === 1).length],
          ['Unknown', all.filter((n) => n < 0).length],
        ])
      : '<div><div class="key">' +
        channels[c] +
        '</div><div style="height:6px;border-radius:4px;background:linear-gradient(90deg,#23426b,#85c3e0,#f5d4a1,#ff6c28)"></div><div class="space cap" style="margin-top:8px"><span>' +
        show(a) +
        '</span><span>' +
        show(b) +
        '</span></div></div>') +
    '<small>' +
    (c === 1 || c === 2
      ? 'Lines show the recorded wind bearing. Length follows speed. '
      : c === 0
        ? 'Elevation sets the shape of the surface. '
        : 'Colour spans the selected tile’s range. ') +
    'Hover or tap a pixel to read its value.</small>'
  );
}
function makeMap(v) {
  const s = mapState;
  loadTerrain();
  const t = terrainData;
  v.minPitch = 0.15;
  v.start = [-0.51, 0.73];
  v.version = (v.version || 0) + 1;
  const tile =
    '<div><div class="key">Validation tile · 64 × 64</div><div class="inline">' +
    btn('left', 'Previous tile') +
    '<select aria-label="Validation tile" data-change="tile">' +
    TILES.map(
      (a, i) =>
        '<option value="' +
        i +
        '" ' +
        (i === s.tile ? 'selected' : '') +
        '>#' +
        a.id +
        ' · ' +
        (i < 6 ? 'High' : 'Low') +
        ' F1</option>',
    ).join('') +
    '</select>' +
    btn('right', 'Next tile') +
    '</div></div>';
  const sel = choice('Prediction model', 'model', mapModels, s.model);
  const controls = range(
    'Threshold',
    'tileCut',
    0,
    1,
    0.001,
    s.threshold,
    fixed(s.threshold, 5),
    '<button data-action="default">Fitted</button>',
  );
  const foot =
    '<small class="footnote">Height ×' +
    fixed(t.exaggeration, 1) +
    ' · 1 km² per cell. ' +
    (v.tab === 1
      ? 'The surface shows NDWS measurements.'
      : v.tab === 2
        ? 'Both maps use the same tile.'
        : 'Tile counts only. U-Net seed 42 sets the gallery ranks.') +
    '</small>';
  let panel = tile,
    lab = [],
    title = 'Tile ' + t.id + '  /  ';
  const help =
    'These 12 tiles are the six highest and six lowest F1 examples among 431 eligible tiles with at least ten fire pixels, selected using U-Net seed 42. The two final ensembles can perform differently. The terrain uses measured elevation with vertical exaggeration. Thresholds apply to raw scores. Unknown next-day labels are excluded from the metrics. The split view moves across the same location in both maps.';
  $('.compareHandle', v.stage)?.remove();
  $('.sideInfo', v.stage)?.remove();
  if (v.tab === 1) {
    title += channels[s.field];
    lab = [['1 km grid', dim]];
    panel +=
      choice('Input layer', 'field', channels, s.field) +
      terrainField() +
      rows([
        ['Lowest point', num(t.low) + ' m'],
        ['Highest point', num(t.high) + ' m'],
      ]);
  } else if (v.tab === 2) {
    const prob = s.versus === 2;
    if (prob && s.model === 2) {
      s.model = 0;
      s.threshold = fitted(0);
    }
    title += prob ? 'Probability' : 'Swipe to compare';
    lab = prob
      ? [[mapModels[s.model], hot]]
      : s.versus
        ? [['Predicted fire', hot]]
        : [
            ['Positive pixel', hot],
            ['Unknown', dim],
          ];
    panel += seg('Compare', 'versus', ['Observed', 'Models', 'Calibration'], s.versus);
    if (prob) {
      const a = models[s.model].assessment;
      panel +=
        choice('Ensemble', 'model', modelNames, s.model) +
        '<div><span class="key">Model score</span><div style="height:7px;border-radius:4px;background:linear-gradient(90deg,' +
        [0, 0.2, 0.4, 0.6, 0.8, 1].map(scoreColour).join(',') +
        ')"></div><div class="space cap"><span>0</span><span>0.5</span><span>1</span></div></div>' +
        info(
          'Same map, revised scores',
          'Slide the divider to compare raw scores with calibrated probabilities. Inspect any point to see both values.',
        ) +
        rows([
          ['Raw Brier · 625 tiles', fixed(a.raw_brier, 6)],
          ['After calibration', fixed(a.scaled_brier, 6)],
        ]);
    } else
      panel +=
        (s.versus
          ? rows([
              ['Proximity U-Net', fixed(fitted(0), 5)],
              ['Four-model', fixed(fitted(1), 5)],
            ])
          : sel + controls) +
        info(
          'Same place, two views',
          'Move the vertical line to reveal either side. Both views share the same rotation and scale.' +
            (s.versus ? ' Each model uses its own fitted threshold.' : ''),
        );
    v.stage.insertAdjacentHTML(
      'beforeend',
      '<div class="sideInfo"><span>' +
        ['Forecast', 'Proximity U-Net', 'Raw score'][s.versus] +
        '</span><span>' +
        ['Observed', 'Four-model', 'Calibrated'][s.versus] +
        '</span></div><div class="compareHandle" tabindex="0" role="slider" aria-label="Comparison split" aria-valuemin="0" aria-valuemax="100"><b>↔</b></div>',
    );
    const h = $('.compareHandle', v.stage);
    function cut(pos) {
      s.split = clamp(pos, 0, 100);
      h.style.left = s.split + '%';
      h.setAttribute('aria-valuenow', Math.round(s.split));
      v.paint();
    }
    cut(s.split);
    h.onpointerdown = (e) => h.setPointerCapture(e.pointerId);
    h.onpointermove = (e) => {
      if (h.hasPointerCapture(e.pointerId)) cut((getPoint(e, v.stage)[0] / v.w) * 100);
    };
    h.onkeydown = (e) => {
      if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
        e.preventDefault();
        cut(s.split + (e.key === 'ArrowLeft' ? -3 : 3));
      }
    };
  } else if (v.tab === 3) {
    title += 'Errors';
    lab = [
      ['Hit', hot],
      ['Miss', red],
      ['False alarm', blue],
      ['Unknown', dim],
    ];
    panel += sel + controls + '<div id="tileMetrics">' + terrainStats() + '</div>';
  } else {
    title += s.guess ? (s.picked < 0 ? 'Choose a cell' : 'Observed fire') : mapModes[s.mode];
    lab = [
      [s.mode === 1 && !s.guess ? 'Predicted fire' : 'Fire', hot],
      ['Unknown', dim],
    ];
    if (s.guess)
      panel +=
        '<div id="tileMetrics">' +
        terrainStats() +
        '</div>' +
        (s.picked >= 0 ? lineBtn('again', 'Try another cell', 'reset') : '');
    else {
      panel += seg('Time and forecast', 'mode', mapModes, s.mode);
      if (s.mode === 1) panel += sel + controls + '<div id="tileMetrics">' + terrainStats() + '</div>';
      else {
        const values = s.mode === 0 ? t.x.slice(11 * 4096) : t.y;
        panel +=
          figs([
            ['Fire pixels', num(values.filter((n) => n === 1).length), 'orange'],
            ['Unknown', num(values.filter((n) => n === -1).length)],
          ]) +
          info(
            s.mode === 0 ? 'Today’s fire mask' : 'Observed next day',
            s.mode === 0
              ? 'The model sees this map alongside 11 environmental layers.'
              : 'Use Compare to reveal the difference between the model prediction and this observation.',
          );
      }
    }
    panel += lineBtn('challenge', s.guess ? 'End challenge' : 'Try a blind prediction', 'eye', s.guess);
  }
  v.exportLabel =
    title +
    '  |  ' +
    (v.tab === 1
      ? 'NDWS inputs'
      : v.tab === 2 && s.versus
        ? s.versus === 2
          ? mapModels[s.model] + ' · raw / calibrated'
          : 'Proximity U-Net / Four-model at fitted thresholds'
        : mapModels[s.model] + ' · cutoff ' + fixed(s.threshold, 5));
  v.setPanel(title, lab, panel + foot, help);
  v.onpick = (m) => {
    if (m && s.guess && s.picked < 0) {
      s.picked = m.i;
      v.render();
    }
  };
  v.change = (key, value) => {
    if (key === 'tile') {
      s.tile = value;
      s.picked = -1;
    }
    if (key === 'mode' || key === 'field' || key === 'versus') s[key] = value;
    if (key === 'model') {
      s.model = value;
      s.threshold = fitted(value);
    }
    if (key === 'default') s.threshold = fitted(s.model);
    if (key === 'challenge') {
      s.guess = !s.guess;
      s.picked = -1;
    }
    if (key === 'again' || (key === 'challenge' && s.guess)) {
      s.picked = -1;
      s.tile = (s.tile + 1 + Math.floor(Math.random() * (TILES.length - 1))) % TILES.length;
    }
    v.render();
  };
  v.input = (key, n, el) => {
    s.threshold = n;
    el.parentElement.querySelector('output').value = fixed(n, 3);
    v.version++;
    const at = $('#tileMetrics', v.panel);
    if (at) at.innerHTML = terrainStats();
    v.exportLabel = title + '  |  ' + mapModels[s.model] + ' · cutoff ' + fixed(s.threshold, 3);
    v.paint();
  };
}
// Derive one style per input pixel. The two views use exactly the same height field.
function mapPixel(v, i, side) {
  const s = mapState,
    t = terrainData;
  let c = null;
  if (v.tab === 2 && s.versus === 2) {
    const q = t.q[s.model][i];
    return { c: scoreColour(side ? calibratedScore(q, s.model) : q) };
  }
  if (v.tab === 1 && s.field !== 11) {
    const n = measure(s.field, i),
      [min, max] = t.range;
    let gradient = [
      [35, 66, 107],
      [133, 195, 224],
      [245, 212, 161],
      [255, 108, 40],
    ];
    if (!Number.isFinite(n)) return { c: '#817e90' };
    const f = clamp((n - min) / (max - min || 1), 0, 0.999999) * 3,
      j = Math.floor(f);
    const rgb = gradient[j].map((a, k) =>
      Math.round((a + (gradient[j + 1][k] - a) * (f - j)) * (0.6 + 0.4 * t.shade[i])),
    );
    return { c: '#' + rgb.map((n) => n.toString(16).padStart(2, '0')).join('') };
  }
  if (v.tab === 3) c = errors[outcome(i)];
  else {
    let n;
    if (v.tab === 1 || (v.tab === 0 && (s.guess ? s.picked < 0 : s.mode === 0))) n = t.x[i + 4096 * 11];
    else if ((v.tab === 0 && (s.guess || s.mode === 2)) || (v.tab === 2 && side === 1 && !s.versus)) n = t.y[i];
    else if (v.tab === 2 && s.versus) n = Number(t.q[side][i] >= fitted(side));
    else n = Number(t.q[s.model][i] >= s.threshold);
    c = n < 0 ? errors.Unknown : n ? hot : null;
  }
  if (c) return { c, h: c === errors.Unknown ? 0 : 1.48 };
  let z = (t.x[i] - t.low) / (t.high - t.low || 1),
    l = t.shade[i] * (62 + z * 114);
  let rgb = [l * (0.82 + 0.17 * z), l * 0.95, l * (1.08 - 0.15 * z)];
  return { c: '#' + rgb.map((k) => clamp(Math.round(k), 0, 255).toString(16).padStart(2, '0')).join('') };
}
function mapScene(v) {
  if (v.gl !== undefined) return;
  try {
    const canvas = document.createElement('canvas'),
      gl = canvas.getContext('webgl2', { antialias: true, alpha: true, preserveDrawingBuffer: true });
    if (!gl || !window.THREE) {
      v.gl = null;
      return;
    }
    v.gl = new THREE.WebGLRenderer({ canvas, context: gl, alpha: true, antialias: true });
    v.gl.setClearColor(0, 0);
    v.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 600);
    v.ray = new THREE.Raycaster();
    canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      v.gl = null;
      v.paint();
    });
  } catch {
    v.gl = null;
  }
}
function geometry(v, side) {
  const t = terrainData,
    s = new THREE.Scene(),
    a = [],
    colors = [],
    ids = [],
    lines = [];
  const palette = new Map();
  function color(c) {
    if (!palette.has(c)) palette.set(c, new THREE.Color(c));
    return palette.get(c);
  }
  function quad(u, b, c, d, col, i) {
    const rgb = color(col);
    for (const pt of [u, b, c, u, c, d]) {
      a.push(...pt);
      colors.push(rgb.r, rgb.g, rgb.b);
    }
    ids.push(i, i);
  }
  const h = (r, c) => t.h[r * 65 + c],
    point = (r, c) => [c - 32, h(r, c), r - 32];
  for (let r = 0; r < 64; r++)
    for (let k = 0; k < 64; k++) {
      const i = r * 64 + k,
        style = mapPixel(v, i, side),
        p = [point(r, k), point(r, k + 1), point(r + 1, k + 1), point(r + 1, k)];
      quad(...p, style.c, i);
      if (style.h) {
        const top = p.map(([x, y, z]) => [x, Math.max(...p.map((pt) => pt[1])) + style.h, z]);
        quad(...top, style.c === hot ? '#ffad55' : style.c, i);
        p.forEach((u, j) => {
          const l = (j + 1) % 4;
          quad(u, p[l], top[l], top[j], style.c === hot ? '#ff500e' : style.c, i);
        });
      }
      if (r === 0 || k === 63 || r === 63 || k === 0) {
        for (const j of [0, 1, 2, 3])
          if ([r === 0, k === 63, r === 63, k === 0][j]) {
            const b = p[j],
              c = p[(j + 1) % 4],
              bottom = (u) => [u[0], -8, u[2]];
            quad(b, c, bottom(c), bottom(b), j % 2 ? '#34383f' : '#414750', i);
            lines.push(...b, ...c, ...bottom(b), ...bottom(c));
          }
      }
    }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(a, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
  s.add(mesh);
  const edge = new THREE.BufferGeometry();
  edge.setAttribute('position', new THREE.Float32BufferAttribute(lines, 3));
  s.add(
    new THREE.LineSegments(
      edge,
      new THREE.LineBasicMaterial({ color: 0xafb6c1, transparent: true, opacity: 0.6 }),
    ),
  );
  return { scene: s, mesh, ids };
}
function drawTerrain(v, time) {
  mapScene(v);
  const t = terrainData,
    s = mapState,
    ang = v.flat ? 0 : v.yaw,
    el = v.flat ? Math.PI * 0.5 : v.pitch;
  const scale = v.flat
    ? Math.min((v.h - 118) / 64, (v.w - 45) / 64)
    : Math.min((v.w - 30) / 91, (v.h - 81) / (91 * Math.sin(el) + 16 * Math.cos(el)));
  const P = v.project(scale, ang, el),
    px = scale * v.zoom,
    g = v.ctx;
  const cut = v.tab === 2 ? (v.w * s.split) / 100 : v.w;
  if (v.gl) {
    if (v.cached !== v.version) {
      v.scenes?.forEach((sc) =>
        sc.scene.children.forEach((m) => {
          m.geometry.dispose();
          m.material.dispose();
        }),
      );
      v.scenes = [geometry(v, 0)];
      if (v.tab === 2) v.scenes.push(geometry(v, 1));
      v.cached = v.version;
    }
    const cam = v.camera,
      gl = v.gl;
    if (gl.domElement.width !== v.c.width || gl.domElement.height !== v.c.height)
      gl.setSize(v.c.width, v.c.height, false);
    Object.assign(cam, {
      left: -v.cx / px,
      right: (v.w - v.cx) / px,
      top: v.cy / px,
      bottom: (v.cy - v.h) / px,
    });
    cam.position.set(
      -Math.sin(ang) * Math.cos(el) * 160,
      Math.sin(el) * 160,
      Math.cos(ang) * Math.cos(el) * 160,
    );
    cam.up.set(Math.sin(ang) * Math.sin(el), Math.cos(el), -Math.cos(ang) * Math.sin(el));
    cam.lookAt(0, 0, 0);
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld();
    const mid = Math.round(cut * v.dpr);
    const frame = [v.version, v.c.width, v.c.height, v.cx, v.cy, ang, el, v.zoom, mid].join('/');
    if (v.frame !== frame) {
      gl.setScissorTest(false);
      gl.clear();
      gl.setScissorTest(true);
      v.scenes.forEach(({ scene }, i) => {
        gl.setScissor(i ? mid : 0, 0, i ? v.c.width - mid : mid, v.c.height);
        gl.render(scene, cam);
      });
      gl.setScissorTest(false);
      v.frame = frame;
    }
    g.drawImage(gl.domElement, 0, 0, v.w, v.h);
  } else {
    const order = t.center.map((p, i) => [P(...p), i]).sort((a, b) => a[0][2] - b[0][2]);
    for (const [p, i] of order) {
      const r = i >> 6,
        k = i % 64,
        pt = (a, b) => P(b - 32, t.h[a * 65 + b], a - 32);
      const { c, h } = mapPixel(v, i, p[0] < cut ? 0 : 1);
      v.path([pt(r, k), pt(r, k + 1), pt(r + 1, k + 1), pt(r + 1, k)], c, 0.72, c);
      if (h) v.dot(p, c, Math.max(1, px * 0.63), 6);
    }
  }
  for (let k = 0; k <= 64; k += 8) {
    const border = k === 0 || k === 64;
    const a = [],
      b = [];
    for (let i = 0; i <= 64; i++) {
      a.push(P(i - 32, t.h[k * 65 + i] + 0.06, k - 32));
      b.push(P(k - 32, t.h[i * 65 + k] + 0.06, i - 32));
    }
    for (const l of [a, b]) v.path(l, border ? '#ffffff48' : '#ffffff1a', border ? 0.9 : 0.65);
  }
  if (v.tab === 1 && [1, 2].includes(s.field)) {
    v.animate = !reduce.matches;
    for (let i = 130; i < 4096; i += 4) {
      if ((i >> 6) % 4 !== 2) continue;
      const radians = (measure(1, i) * Math.PI) / 180,
        speed = measure(2, i);
      if (!Number.isFinite(radians) || !speed) continue;
      const [x, y, z] = t.center[i],
        len = Math.min(3.55, 0.44 * speed);
      const pos = (u) => P(x + Math.sin(radians) * u, y + 1, z - Math.cos(radians) * u);
      v.path([pos(-len * 0.5), pos(len * 0.5)], '#ffffff94', 1.3);
      v.dot(pos(((v.animate ? (time * 0.0005 + i / 109) % 1 : 1) - 0.5) * len), '#fff', 1.65);
    }
  }
  if (s.guess && s.picked >= 0) {
    const p = P(...t.center[s.picked]);
    v.dot(p, off, 7, 10);
    v.dot(p, '#13161b', 4);
  }
  v.hit = (x, y) => {
    let i = -1,
      side = x < cut ? 0 : 1;
    if (v.gl) {
      v.ray.setFromCamera({ x: (2 * x) / v.w - 1, y: 1 - (2 * y) / v.h }, v.camera);
      const sc = v.scenes[side],
        h = v.ray.intersectObject(sc.mesh)[0];
      if (h) i = sc.ids[h.faceIndex];
    } else {
      let best = px * 1.45;
      t.center.forEach((a, j) => {
        let p = P(...a),
          r = Math.hypot(p[0] - x, p[1] - y);
        if (r < best) {
          i = j;
          best = r;
        }
      });
    }
    if (i < 0) return;
    const header =
      '<strong>Row ' +
      (i >> 6) +
      ' · Column ' +
      (i % 64) +
      '</strong><br>Elevation <b>' +
      layerValue(0, i) +
      '</b>';
    let tail = '<br>Today <b>' + layerValue(11, i) + '</b>';
    if (v.tab === 1) {
      if (s.field !== 0 && s.field !== 11)
        tail += '<br>' + channels[s.field] + ' <b>' + layerValue(s.field, i) + '</b>';
      if ([1, 2].includes(s.field))
        tail += '<br>' + channels[3 - s.field] + ' <b>' + layerValue(3 - s.field, i) + '</b>';
    } else if (v.tab === 2 && s.versus === 2) {
      const q = t.q[s.model][i];
      tail +=
        '<br>Raw score <b>' +
        fixed(q, 5) +
        '</b><br>Calibrated <b>' +
        pct(calibratedScore(q, s.model), 3) +
        '</b><br>Tomorrow <b>' +
        fireLabel(t.y[i]) +
        '</b>';
    } else if (!s.guess || s.picked >= 0) {
      const m = v.tab === 2 && s.versus ? side : s.model;
      tail +=
        '<br>' +
        mapModels[m] +
        ' <b>' +
        fixed(t.q[m][i], 5) +
        '</b><br>Tomorrow <b>' +
        fireLabel(t.y[i]) +
        '</b><br>Decision <b>' +
        (v.tab === 2 && s.versus
          ? t.y[i] < 0
            ? 'Unknown'
            : t.q[m][i] >= fitted(m)
              ? 'Fire'
              : 'Clear'
          : outcome(i)) +
        '</b>';
    }
    return { i, html: header + tail };
  };
}
const explorer = new Plot('terrain', ['Prediction', 'Map layers', 'Compare', 'Errors'], makeMap, drawTerrain);
const mapTool = explorer.tool.bind(explorer);
explorer.tool = function (k, b) {
  if (k === 'left' || k === 'right') {
    this.change('tile', (mapState.tile + (k === 'left' ? -1 : 1) + TILES.length) % TILES.length);
    return;
  }
  mapTool(k, b);
};
const mapRender = explorer.render.bind(explorer);
explorer.render = function (reset = false) {
  if (this.tab !== 0) {
    mapState.guess = false;
    mapState.picked = -1;
  }
  mapRender(reset);
};
explorer.render(true);
