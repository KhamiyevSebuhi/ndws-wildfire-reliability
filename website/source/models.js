'use strict';
const ns = { layer: 1, metric: 0, family: 8, seed: 0, cost: 6 };
const metricKeys = ['ap', 'precision', 'recall', 'f1', 'iou'];
const metricTitle = ['Average precision', 'Precision', 'Recall', 'F1', 'IoU'];
const layers = [
  ['Input', 64, 13, '11 environmental layers, the fire mask and a map of proximity to fire enter one encoder.'],
  ['Encoder 1', 64, 32, 'Two 3 × 3 convolutions each use batch normalization and ReLU. A direct skip sends these features to decoder 4.'],
  ['Encoder 2', 32, 64, 'Max pooling halves the width and height. The network learns 64 channels.'],
  ['Encoder 3', 16, 128, 'Each feature now combines information from a wider area.'],
  ['Encoder 4', 8, 256, 'The last encoder block sends its features to the first decoder stage.'],
  [
    'Bottleneck',
    4,
    512,
    'During training, a linear head uses the 512 channel means to predict log(1 + new fire pixel count).',
  ],
  ['Decoder 1', 8, 256, 'A 2 × 2 transposed convolution doubles the grid. We join it with encoder 4 before two 3 × 3 convolutions.'],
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
function explainAttention() {
  dialog('How we tested attention', `<div class="h1gate">
<p>We tested two encoders in H1. At four resolutions, a gate learned how much weight to give each stream at each location. The final U-Net uses one encoder and direct skip connections.</p>
<div class="h1streams">
  <div>Fire encoder<small>Mask + proximity</small><output id="h1Fire" for="h1g">1.00×</output></div>
  <div>Environment encoder<small>11 input layers</small><output id="h1Env" for="h1g">1.00×</output></div>
</div>
<label for="h1g">Try one location <span>g = <output id="h1Value" for="h1g">0.50</output></span></label>
<input type="range" id="h1g" min="0" max="1" step="0.01" value="0.5">
<small>Illustration only. H1 multiplies the two feature maps by 2g and 2(1 − g), then joins them for the skip connection.</small>
<table>
<caption>Model selection · 1,252 validation tiles</caption>
<thead><tr><th scope="col">Model</th><th scope="col">New-fire AP</th><th scope="col">Distant new-fire AP</th></tr></thead>
<tbody><tr><th scope="row">Final U-Net</th><td>0.28552</td><td>0.23016</td></tr>
<tr><th scope="row">H1 attention</th><td>0.28505</td><td>0.21765</td></tr></tbody>
</table>
<p>H1 had to match the original model on new-fire AP. It fell short by 0.00047. H1 led on new-fire AP on the other 625 tiles, but we kept the original selection rule.</p>
<details><summary>How the gate learns its weights</summary>
<p>At each scale, H1 joins the two feature maps and applies a 3 × 3 convolution, ReLU, a 1 × 1 convolution and a sigmoid. At the start of training, g equals 0.5, so both streams keep their original values.</p>
<small>NDWS H1 · revision f3de413 · Model selection, section VI</small></details>
</div>`);
  document.getElementById('h1g').oninput = (event) => {
    const g = Number(event.target.value);
    document.getElementById('h1Value').textContent = g.toFixed(2);
    document.getElementById('h1Fire').textContent = (2 * g).toFixed(2) + '×';
    document.getElementById('h1Env').textContent = (2 * (1 - g)).toFixed(2) + '×';
  };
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
        '<button type="button" id="attentionHelp" aria-haspopup="dialog">Attention experiment</button><p class="footnote">We average three single-encoder U-Nets without attention (seeds 43, 44 and 45). Each has ' +
        num(layers.reduce((a, _, j) => a + params(j), 0)) +
        ' parameters.</p>',
      'This diagram shows the architecture of one released U-Net. Click a block to inspect its output. Each double convolution includes batch normalization and ReLU. Counts include the auxiliary count layer at the bottleneck. Moving dots illustrate the forward path. Block thickness is schematic.',
    );
    $('#attentionHelp', v.panel).onclick = explainAttention;
  } else if (v.tab === 1) {
    const r = STUDY.results[s.family];
    v.setPanel(
      '1,689 official test tiles',
      [
        ['Baseline', dim],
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
            : r[k].map((val, i) => ['Seed ' + STUDY.seeds[i], fixed(val, 5)]),
        ) +
        '<p class="footnote">NDWS only and FireComp first show six-seed means. Orange bars show the two final ensembles. Select a bar to inspect the values.</p>',
      'All models use the same 1,689 official test tiles. We exclude unknown targets. AP uses the full ranking. Other metrics use validation-fitted cutoffs or binary persistence. The 16 individual checks followed the ensemble evaluation.',
    );
  } else if (v.tab === 2) {
    const a = STUDY.transfer[0][k],
      b = STUDY.transfer[1][k],
      i = s.seed;
    const delta = mean(b) - mean(a);
    v.setPanel(
      'FireComp · 1,689 test tiles',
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
        '<p class="footnote">Mean AP rose from <strong>0.36471 to 0.36982</strong>. The gain was smaller on test (+0.00512) than on validation (+0.01080).</p>',
      'For each seed, both U-Nets had 6,552 optimizer updates. T0 used NDWS alone. T2 used FireComp pretraining followed by NDWS fine-tuning. These paired runs use all 1,689 test tiles. Precision, recall, F1 and IoU here use 0.5. Click either endpoint to select a seed.',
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
          'Inference cost',
          'The four-model ensemble (trio_A1) needs four forward passes for each tile.',
        ) +
        rows([
          ['GPU latency', fixed(r.ms, 2) + ' ms'],
          ['Parameters', num(r.params)],
          ['Forward passes', r.passes],
        ]) +
        '<p class="footnote">Horizontal position shows latency and height shows parameters. Depth shows forward passes. All times use one tile per batch on the same hardware.</p>',
      'The Phase 10 logs record resident GPU inference time at batch size one. Timing excludes loading data and can change on other hardware. These are archived hardware measurements. Select a model by name to inspect closely spaced points.',
    );
  }
  v.exportLabel = [
    'U-Net · ' + layers[s.layer][0],
    name + ' · bars ordered by model ID',
    name + ' by training seed',
    'GPU latency vs parameters · depth = forward passes',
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
      const color = i === 0 ? '#939dac' : i < 7 ? blue : hot,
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
      yLabel: (y) => fixed(y, 4),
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
      xMax: 28,
      yMin: 14,
      yMax: 34,
      yAxis: 'Parameters (M)',
      xAxis: 'GPU latency (ms)',
      yLabel: (y) => fixed(y, 0),
      depth: 0.58,
    });
    STUDY.cost.forEach((r, i) => {
      const z = (r.passes - 3) * 0.8,
        pt = p(r.ms, r.params / 1e6, z),
        sel = i === s.cost;
      v.path([p(r.ms, 14, z), pt], sel ? hot : '#8ac7ff90', 1.4, null, [3, 3]);
      v.dot(pt, sel ? hot : blue, sel ? 7 : 5, 14);
      if (sel) v.label(pt, r.name, off, 12, 'center', -18);
      v.mark(
        pt,
        '<strong>' +
          r.name +
          '</strong><br>Forward passes <b>' +
          r.passes +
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
