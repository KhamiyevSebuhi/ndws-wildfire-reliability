'use strict';
const ns = { layer: 1, metric: 0, family: 10, seed: 0, cost: 6 };
const metricKeys = ['ap', 'precision', 'recall', 'f1', 'iou'];
const metricTitle = ['Average precision', 'Precision', 'Recall', 'F1', 'IoU'];
const layers = [
  ['Input', 64, 13, '12 NDWS layers and one derived proximity map enter the network.'],
  ['Encoder 1', 64, 32, 'Two convolutions extract local patterns from the full tile.'],
  ['Encoder 2', 32, 64, 'Max pooling halves the width and height. The network learns 64 channels.'],
  ['Encoder 3', 16, 128, 'Each feature now combines information from a wider area.'],
  ['Encoder 4', 8, 256, 'The last encoder block sends its features to the first decoder stage.'],
  [
    'Bottleneck',
    4,
    512,
    'The smallest grid carries 512 features per cell. A separate linear head learns the log fire count during training.',
  ],
  ['Decoder 1', 8, 256, 'A transposed convolution upsamples the grid. The decoder joins it with encoder 4.'],
  ['Decoder 2', 16, 128, 'The decoder restores spatial detail using the features from encoder 3.'],
  ['Decoder 3', 32, 64, 'Features from encoder 2 help the model localize each prediction.'],
  ['Decoder 4', 64, 32, 'The final skip connection restores full tile resolution.'],
  [
    'Output',
    64,
    1,
    'A 1 × 1 convolution produces one logit per pixel. A sigmoid maps each logit to a score between zero and one.',
  ],
];
function params(i) {
  const a = layers[i - 1]?.[2],
    b = layers[i][2];
  return i === 0
    ? 0
    : i === 10
      ? a + 1
      : 9 * (i > 5 ? 2 * b : a) * b + 9 * b * b + 4 * b + (i > 5 ? a * b * 4 + b : 0) + (i === 5 ? b + 1 : 0);
}
function networkPanel(v) {
  const s = ns,
    k = metricKeys[s.metric],
    name = metricTitle[s.metric];
  v.start = [
    [-0.38, 0.37],
    [-0.36, 0.31],
    [-0.44, 0.32],
    [-0.46, 0.3],
  ][v.tab];
  v.minPitch = -0.36;
  v.change = (key, value) => {
    ns[key] = value;
    v.render();
  };
  v.onpick = (m) => {
    if (m && m.i != null) v.change(['layer', 'family', 'seed', 'cost'][v.tab], m.i);
  };
  if (v.tab === 0) {
    const i = s.layer,
      [n, h, c, txt] = layers[i];
    v.animate = !reduce.matches;
    v.setPanel(
      'Proximity U-Net · one member',
      [
        ['Encoder', blue],
        ['Decoder', hot],
        ['Skip link', off],
      ],
      choice(
        'Inspect a stage',
        'layer',
        layers.map((l) => l[0]),
        i,
      ) +
        info(n, txt) +
        rows([
          ['Output shape', h + ' × ' + h + ' × ' + c],
          ['Parameters', num(params(i))],
          ['Operation', i === 0 ? 'Stack' : i === 10 ? '1 × 1 conv' : i > 5 ? 'Up + 2 conv' : '2 × 3 × 3 conv'],
          ['Activation', i === 0 ? '—' : i === 10 ? 'Sigmoid' : 'ReLU'],
        ]) +
        '<p class="footnote">The final model averages three U-Nets trained with seeds 43, 44 and 45. Each has ' +
        num(layers.reduce((a, _, j) => a + params(j), 0)) +
        ' parameters.</p>',
      'This diagram shows the architecture of one released U-Net. Click a block to inspect its output. Each double convolution includes batch normalization and ReLU. Counts include the auxiliary count layer at the bottleneck. Moving dots illustrate the forward path. Block thickness is schematic.',
    );
  } else if (v.tab === 1) {
    const r = STUDY.results[s.family];
    v.setPanel(
      '625 assessment tiles',
      [
        ['Baselines', dim],
        ['Networks', blue],
        ['Ensembles', hot],
      ],
      choice('Metric', 'metric', metricTitle, s.metric) +
        choice(
          'Model',
          'family',
          STUDY.results.map((x) => x.name),
          s.family,
        ) +
        '<div><span class="key">' +
        name +
        '</span><div class="big orange">' +
        fixed(mean(r[k]), 5) +
        '</div></div>' +
        rows(
          r[k].length === 1
            ? metricKeys
                .filter((m) => m !== k)
                .map((m) => [metricTitle[metricKeys.indexOf(m)], fixed(r[m][0], 5)])
            : r[k].map((val, i) => ['Seed ' + (42 + i), fixed(val, 5)]),
        ) +
        '<p class="footnote">Each blue bar is the mean of three seeds. The grey bars show baselines and the orange bars show final ensembles. Select a bar to see its values.</p>',
      'We used the same 625 held-out validation tiles and excluded unknown targets. Each run has its own fitted decision threshold. Average precision (AP) uses the score ranking and needs no threshold. LR stands for learning rate.',
    );
  } else if (v.tab === 2) {
    const a = STUDY.transfer[0][k],
      b = STUDY.transfer[1][k],
      i = s.seed;
    const delta = mean(b) - mean(a);
    v.setPanel(
      'FireComp · 1,877 validation tiles',
      [
        ['NDWS only', blue],
        ['Pretraining', hot],
      ],
      choice('Metric', 'metric', metricTitle, s.metric) +
        choice('Matched seed', 'seed', STUDY.seeds.map(String), i) +
        figs([
          ['NDWS only', fixed(a[i], 5), 'blue'],
          ['Pretrained', fixed(b[i], 5), 'orange'],
        ]) +
        rows([
          ['Mean change', (delta >= 0 ? '+' : '') + fixed(delta, 5)],
          ['Improved runs', b.filter((n, i) => n > a[i]).length + ' / 6'],
        ]) +
        '<p class="footnote">Average precision rose from <strong>0.29866 to 0.30946</strong> across six seeds. The same treatment did not improve mean F1 on the 625-tile assessment at the fitted thresholds.</p>',
      'For each seed, both U-Nets had 6,552 optimizer updates. T0 used NDWS alone. T2 used FireComp pretraining followed by NDWS fine-tuning. These are terminal results on all 1,877 validation tiles. Precision, recall, F1 and IoU here use 0.5. Click either endpoint to select a seed.',
    );
  } else {
    const r = STUDY.cost[s.cost];
    v.setPanel(
      'Compute · 7 ensembles',
      [
        ['Model family', blue],
        ['Selected', hot],
      ],
      choice(
        'Ensemble ID',
        'cost',
        STUDY.cost.map((x) => x.name),
        s.cost,
      ) +
        info(
          'Speed and ranking',
          'The highest AP here comes from the slowest ensemble. Each extra model adds work at inference.',
        ) +
        rows([
          ['GPU latency', fixed(r.ms, 2) + ' ms'],
          ['Average precision', fixed(r.ap, 5)],
          ['Parameters', num(r.params)],
          ['Forward passes', r.passes],
        ]) +
        '<p class="footnote">Horizontal position shows latency and height shows AP. Depth shows parameter count. All times use one tile per batch on the same hardware.</p>',
      'The Phase 10 logs record resident GPU inference time at batch size one. Timing excludes loading data and can change on other hardware. AP is measured on all 1,877 validation tiles. In 2D, use the selected point’s details to read the parameter count.',
    );
  }
  v.exportLabel = [
    'U-Net · ' + layers[s.layer][0],
    name + ' · bars ordered by model ID',
    name + ' by training seed',
    'Full validation AP vs GPU latency in ms · depth = parameters',
  ][v.tab];
}
function drawNetwork(v, t) {
  const s = ns,
    k = metricKeys[s.metric],
    label = metricTitle[s.metric];
  if (v.tab === 0) {
    const scale = Math.min(v.w / 2.5, (v.h - 123) / 1.58);
    v.cy += v.narrow ? 1 : 7;
    const P = v.project(scale);
    const blocks = layers.map(([name, h, c], i) => {
      const level = Math.min(i, 10 - i),
        y = 0.47 - Math.max(0, level - 1) * 0.204 - (level ? 0.105 : 0);
      const cx = (i - 5) * 0.207,
        r = level <= 1 ? 0.31 : 0.31 * Math.pow(0.78, level - 1),
        p = P(cx, y, 0);
      return {
        i,
        cx,
        y,
        r,
        p,
        name,
        h,
        c,
        color: i === 0 || i === 10 ? '#e8ecf3' : i < 5 ? blue : i === 5 ? pale : hot,
      };
    });
    for (let i = 1; i < 5; i++) {
      const a = blocks[i],
        b = blocks[10 - i];
      const u = P(a.cx, a.y, -0.02),
        w = P(b.cx, b.y, -0.02);
      v.path([u, w], s.layer === i || s.layer === 10 - i ? '#fff9' : '#ffffff4b', 1.1, null, [4, 5]);
      const f = v.animate ? (t / 4200 + i * 0.23) % 1 : 0.5;
      v.dot(P(a.cx + (b.cx - a.cx) * f, a.y, -0.02), off, 2.2, 9);
    }
    for (let i = 0; i < 10; i++) {
      const a = blocks[i],
        b = blocks[i + 1];
      v.path([a.p, b.p], a.color, 1.4);
      const f = v.animate ? (t / 1450) % 1 : 0.5;
      v.dot(P(a.cx + (b.cx - a.cx) * f, a.y + (b.y - a.y) * f, 0), off, 2.2, 9);
    }
    for (const b of blocks.sort((x, y) => x.p[2] - y.p[2])) {
      const { i, cx, y, r, p, name, h, c, color } = b,
        sel = s.layer === i;
      const slices = i === 10 ? 1 : 3;
      for (let j = 0; j < slices; j++) {
        const x = cx + (j - Math.floor(slices / 2)) * 0.036;
        v.box(P, x, y, 0, 0.022, r, r, color, sel ? '#ffffff' : color, sel ? 0.96 : 0.68);
      }
      const pt = P(cx, y + (i === 5 ? -1 : 1) * (r / 2 + 0.116), 0);
      v.label(pt, c + '', sel ? off : color, v.narrow ? 10 : 12, 'center', 0, true);
      if (!v.narrow && (i === 0 || i === 10)) v.label(P(cx, y - (r / 2 + 0.145), 0), name, dim, 11);
      v.mark(
        p,
        '<strong>' +
          name +
          '</strong><br>' +
          h +
          ' × ' +
          h +
          ' × ' +
          c +
          '<br>Parameters <b>' +
          num(params(i)) +
          '</b>',
        i,
        Math.max(18, r * scale * 0.52),
      );
      for (let dy of [-0.29, 0.29])
        v.mark(
          P(cx, y + r * dy),
          ' <strong>' + name + '</strong><br>' + h + ' × ' + h + ' × ' + c,
          i,
          Math.max(12, scale * 0.055),
        );
    }
    if (!v.narrow) v.label([v.w - 18, 28], 'Channels per stage', dim, 11, 'right');
  } else if (v.tab === 1) {
    const data = STUDY.results,
      top = Math.ceil(Math.max(...data.map((r) => mean(r[k]))) * 5 + 0.05) / 5;
    const { p, P, width, height } = chartFrame(v, {
      xMin: 0,
      xMax: data.length,
      yMax: top,
      yTicks: 4,
      xTicks: 0,
      xLabel: () => '',
      yAxis: label,
    });
    const bars = data.map((r, i) => {
      const n = mean(r[k]);
      return { i, r, n, pt: p(i + 0.5, n, 0) };
    });
    for (const { i, r, n, pt } of bars.sort((a, b) => a.pt[2] - b.pt[2])) {
      const color = i < 3 ? '#939dac' : i < 9 ? blue : hot,
        sel = i === s.family;
      const x = ((i + 0.5) / data.length) * width - width / 2,
        h = (n / top) * height;
      v.box(
        P,
        x,
        -height / 2 + h / 2,
        0,
        (width / data.length) * 0.68,
        h,
        v.flat ? 0.001 : 0.17,
        color,
        sel ? '#fff' : null,
      );
      v.label(
        p(i + 0.5, 0, 0.48),
        String(i + 1).padStart(2, '0'),
        sel ? off : dim,
        v.narrow ? 9 : 11,
        'center',
        16,
        true,
      );
      if (sel || !v.narrow) v.label(pt, fixed(n, 3), sel ? off : dim, v.narrow ? 10 : 11, 'center', -18, true);
      const html = '<strong>' + r.name + '</strong><br>' + label + ' <b>' + fixed(n, 5) + '</b>';
      for (let n = 0; n <= 10; n++)
        v.mark(
          p(i + 0.5, ((r[k].reduce((a, b) => a + b, 0) / r[k].length) * n) / 10, 0.12),
          html,
          i,
          Math.min(25, v.w / 24),
        );
    }
    v.label([v.w / 2, v.h - 67], String(s.family + 1).padStart(2, '0') + '   ' + data[s.family].name, off, 12);
  } else if (v.tab === 2) {
    const [a, b] = STUDY.transfer.map((r) => r[k]),
      lo = Math.floor(Math.min(...a, ...b) * 100 - 1) / 100,
      hi = Math.ceil(Math.max(...a, ...b) * 100 + 1) / 100;
    const { p } = chartFrame(v, {
      yMin: lo,
      yMax: hi,
      xMin: 0,
      xMax: 5,
      xTicks: 5,
      yAxis: label,
      xLabel: (i) => STUDY.seeds[i],
      xAxis: 'Training seed',
      yLabel: (y) => fixed(y, 3),
    });
    for (const [arr, z, c] of [
      [a, 0.33, blue],
      [b, -0.33, hot],
    ]) {
      const pts = arr.map((y, i) => p(i, y, z));
      v.path(pts, c, 1.9);
      pts.forEach((pt, i) => {
        v.path([p(i, lo, z), pt], rgba(c, 0.32), 1);
        if (z > 0) v.path([pt, p(i, b[i], -0.33)], '#fff6', 1, null, [3, 4]);
        v.dot(pt, c, s.seed === i ? 6 : 4, 8);
        if (i === s.seed) v.dot(pt, off, 2.4);
        v.mark(
          pt,
          '<strong>Seed ' +
            STUDY.seeds[i] +
            '</strong><br>NDWS <b>' +
            fixed(a[i], 5) +
            '</b><br>Pretraining <b>' +
            fixed(b[i], 5) +
            '</b>',
          i,
          18,
        );
      });
    }
  } else {
    const { p } = chartFrame(v, {
      xMin: 5,
      xMax: 25,
      yMin: 0.32,
      yMax: 0.336,
      yAxis: 'AP',
      xAxis: 'GPU latency (ms)',
      yLabel: (y) => fixed(y, 3),
      depth: 0.58,
    });
    STUDY.cost.forEach((r, i) => {
      const z = (r.params / 1e6 - 23) / 9,
        pt = p(r.ms, r.ap, z),
        sel = i === s.cost;
      v.path([p(r.ms, 0.32, z), pt], sel ? hot : '#8ac7ff90', 1.4, null, [3, 3]);
      v.dot(pt, sel ? hot : blue, sel ? 7 : 5, 14);
      if (sel) v.label(pt, r.name, off, 12, 'center', -18);
      v.mark(
        pt,
        '<strong>' +
          r.name +
          '</strong><br>AP <b>' +
          fixed(r.ap, 5) +
          '</b><br>' +
          fixed(r.ms, 2) +
          ' ms · ' +
          fixed(r.params / 1e6, 2) +
          'M',
        i,
        16,
      );
    });
  }
}
const network = new Plot('network', ['U-Net', 'Performance', 'FireComp', 'Speed'], networkPanel, drawNetwork);
network.render(true);
