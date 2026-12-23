'use strict';
const rs = { rm: 1, bins: 0, cut: fitted(1), curves: 0, stratum: 0, sm: 0, place: 0 };
const strataNames = ['Wind speed', 'Elevation', 'Vegetation (NDVI)', 'Distance to fire', 'Tile position'];
const strataKeys = ['wind', 'elevation', 'ndvi', 'distance', 'location'];
const groups = [
  ['low', 'middle', 'high'],
  ['low', 'middle', 'high'],
  ['low', 'middle', 'high'],
  ['adjacent', 'to_5px', 'over_5px'],
  ['center', 'outside'],
];
const groupLabel = (k) =>
  ({
    low: 'Low',
    middle: 'Middle',
    high: 'High',
    adjacent: 'Adjacent',
    to_5px: 'Up to 5',
    over_5px: 'Over 5',
    center: 'Centre',
    outside: 'Outer',
  })[k];
function countAt(m, cut) {
  const [tp, fp] =
    cut === m.assessment.threshold ? [m.strata.all.tp, m.strata.all.fp] : m.curve[Math.round(cut * 1000)];
  const fn = STUDY.test.fires - tp,
    tn = STUDY.test.known - STUDY.test.fires - fp;
  return {
    tp,
    fp,
    fn,
    tn,
    precision: tp / (tp + fp || 1),
    recall: tp / STUDY.test.fires,
    f1: (2 * tp) / (2 * tp + fp + fn || 1),
  };
}
function countsHtml(m) {
  const a = countAt(m, rs.cut);
  return (
    figs([
      ['Precision', a.tp + a.fp ? pct(a.precision) : '—', 'orange'],
      ['Recall', pct(a.recall), 'blue'],
      ['F1', fixed(a.f1, 5)],
      ['Missed fires', num(a.fn)],
    ]) +
    rows([
      ['True positives', num(a.tp)],
      ['False positives', num(a.fp)],
      ['True negatives', num(a.tn)],
    ])
  );
}
const tagModel = (i) => (i ? 'Four-model' : 'Proximity U-Net');
const pair = STUDY.pair;
const overlapFrames = [pair.a, pair.b].map((a) => ({
  id: a[0],
  r: a[1],
  c: a[2],
  e: buffer(a[3]),
  y: buffer(a[4], Int8Array),
  scores: [buffer(a[5]), buffer(a[6])],
}));
const overlapMask = buffer(pair.mask, Uint8Array);
function reliabilityPanel(v) {
  const s = rs,
    m = models[s.rm],
    a = m.assessment,
    sel = choice('Ensemble', 'rm', modelNames, s.rm);
  v.start = [
    [-0.32, 0.22],
    [-0.32, 0.25],
    [-0.29, 0.31],
    [-0.27, 0.88],
  ][v.tab];
  v.minPitch = v.tab === 3 ? 0.1 : -0.48;
  v.change = (k, n) => {
    if (k === 'fit') s.cut = fitted(s.rm);
    else s[k] = n;
    if (k === 'rm') s.cut = fitted(n);
    v.render();
  };
  v.input = (k, n, el) => {
    s.cut = n;
    $('output', el.parentElement).value = fixed(n, 3);
    $('#population', v.panel).innerHTML = countsHtml(m);
    v.paint();
  };
  if (v.tab === 0) {
    const diff = 1 - a.scaled_brier / a.raw_brier;
    v.setPanel(
      'Calibration · ' + tagModel(s.rm),
      [
        ['Raw', hot],
        ['Calibrated', blue],
        ['Ideal', off],
      ],
      sel +
        seg('Show curves', 'bins', ['Both', 'Raw', 'Calibrated'], s.bins) +
        '<div><span class="key">Drop in Brier score</span><div class="big blue">' +
        pct(diff) +
        '</div><p>Lower scores mean smaller probability errors.</p></div>' +
        rows([
          ['Raw Brier', fixed(a.raw_brier, 6)],
          ['Calibrated Brier', fixed(a.scaled_brier, 6)],
          ['Raw ECE', fixed(a.raw_ece, 5)],
          ['Calibrated ECE', fixed(a.scaled_ece, 5)],
        ]) +
        '<p class="footnote">A point on the diagonal means the score matches the observed fire rate. Larger circles contain more pixels. Inspect a point for its sample size.</p>',
      'Each series uses 15 equal-width bins. Empty bins are omitted. Height is the observed fire rate, horizontal position is the mean model score. Points and their reference diagonals sit on separate planes in 3D. Marker size grows with the logarithm of the pixel count. The Brier score is mean squared probability error. ECE averages the absolute calibration gap by bin size. The 95% paired interval for the difference in calibrated Brier spans zero.',
    );
  } else if (v.tab === 1) {
    v.setPanel(
      'Threshold · ' + tagModel(s.rm),
      s.curves
        ? [
            ['Precision–recall', blue],
            ['Chosen cutoff', hot],
          ]
        : [
            ['Precision', hot],
            ['Recall', blue],
            ['F1', off],
          ],
      sel +
        seg('Curve', 'curves', ['Score vs cutoff', 'Precision–recall'], s.curves) +
        range(
          'Cutoff',
          'populationCut',
          0,
          1,
          0.001,
          s.cut,
          fixed(s.cut, 5),
          '<button data-action="fit">Fitted</button>',
        ) +
        '<div id="population">' +
        countsHtml(m) +
        '</div><small class="footnote">6,727,699 observed pixels across 1,689 test tiles. Move the slider to see which detections change. The report uses the fitted cutoff.</small>',
      'We selected the cutoff on the 789 fitting tiles for overall F1. The slider samples 1,001 raw-score cutoffs on the test tiles. Fitted restores the exact recorded value. Precision is undefined if there are no alerts. The sampled precision–recall curve is for exploration. AP in the paper uses all score ranks.',
    );
  } else if (v.tab === 2) {
    const key = strataKeys[s.stratum],
      group = groups[s.stratum],
      metric = ['recall', 'f1'][s.sm],
      bounds = STUDY.terciles[key];
    const note = bounds
      ? 'Groups use training-set cut points of ' +
        fixed(bounds.lower, 2) +
        ' and ' +
        fixed(bounds.upper, 2) +
        ' ' +
        bounds.unit +
        '.'
      : 'Only new fire locations enter these comparisons. ' +
        (key === 'distance'
          ? 'Adjacent includes diagonals. Distances use pixels and exclude tiles with no current fire.'
          : 'The centre is the middle 32 × 32 cells.');
    v.setPanel(
      'Spatial errors · ' + tagModel(s.rm),
      [
        ['Estimate', s.rm ? hot : blue],
        ['95% interval', off],
      ],
      sel +
        choice('Group pixels by', 'stratum', strataNames, s.stratum) +
        seg('Metric', 'sm', ['Recall', 'F1'], s.sm) +
        rows(group.map((g) => [groupLabel(g), pct(m.strata[key + '/' + g][metric])])) +
        '<p class="footnote">' +
        note +
        '</p>',
      'The intervals come from 10,000 resamples of linked tile groups. Wind, elevation and vegetation groups use tile summaries and training-set cut points. Inspect each bar for its pixel count and uncertainty. The threshold was fitted for all pixels together.',
    );
  } else {
    v.setPanel(
      'Overlapping views · ' + tagModel(s.rm),
      [
        ['Same location', pale],
        ['Centre', blue],
      ],
      sel +
        range('Slide maps together', 'place', 0, 100, 1, s.place, s.place + '%') +
        info(
          'The same place, seen twice',
          'The two tiles show the same ground in different positions. The gap stays when both views hold the same information, so the tile border causes it. The lines connect a sample of matching fire pixels.',
        ) +
        figs([
          ['Centre recall', pct(a.matched_center_recall), 'blue'],
          ['Outer recall', pct(a.matched_outside_recall), 'orange'],
        ]) +
        '<p class="footnote">Of 292 test pairs, 98 contributed the 2,691 matched new-fire pixels used here. Tiles #' +
        pair.a[0] +
        ' and #' +
        pair.b[0] +
        ' illustrate one pair with many matching fires.</p>',
      'We aligned translated tiles by checking equality of all 12 input layers across the overlap. Both views had to show clear ground today and an observed target tomorrow. Each retained location changes from inside to outside the central 32 × 32 square. Colours show model scores. The slider aligns the two windows, without inventing intermediate observations.',
    );
    v.input = (k, n, el) => {
      s.place = n;
      $('output', el.parentElement).value = n + '%';
      v.paint();
    };
  }
  v.exportLabel = modelNames[s.rm] + ' · ' + v.tabs[v.tab];
}
function drawReliability(v) {
  const s = rs,
    m = models[s.rm];
  if (v.tab === 0) {
    const { p } = chartFrame(v, {
      xAxis: 'Mean forecast score',
      yAxis: 'Fire rate',
      xLabel: (x) => pct(x, 0),
      yLabel: (x) => pct(x, 0),
    });
    for (const [bins, color, z, name] of [
      [m.raw_bins, hot, -0.67, 'Raw'],
      [m.scaled_bins, blue, 0.67, 'Calibrated'],
    ]) {
      if ((s.bins === 1 && z > 0) || (s.bins === 2 && z < 0)) continue;
      const depth = s.bins ? 0 : z,
        nonempty = bins.filter((b) => b.pixels);
      v.path([p(0, 0, depth), p(1, 1, depth)], '#ffffff75', 1.2, null, [4, 5]);
      v.path(
        nonempty.map((b) => p(b.mean_score, b.fire_rate, depth)),
        color,
        2,
      );
      for (const b of nonempty) {
        const pt = p(b.mean_score, b.fire_rate, depth),
          r = 2 + Math.log10(b.pixels) * 0.82;
        v.dot(pt, color, r, 9);
        v.dot(pt, '#191c20', r * 0.46);
        v.mark(
          pt,
          '<strong>' +
            name +
            ' · ' +
            fixed(b.lower, 3) +
            ' – ' +
            fixed(b.upper, 3) +
            '</strong><br>Mean score <b>' +
            pct(b.mean_score) +
            '</b><br>Observed fire <b>' +
            pct(b.fire_rate) +
            '</b><br>' +
            num(b.fires) +
            ' / ' +
            num(b.pixels) +
            ' pixels',
          null,
          14,
        );
      }
    }
  } else if (v.tab === 1) {
    const { p } = chartFrame(v, {
      xAxis: s.curves ? 'Recall' : 'Raw score threshold',
      yAxis: s.curves ? 'Precision' : 'Score',
    });
    const selected = countAt(m, s.cut);
    const points = Array.from({ length: 1001 }, (_, i) => countAt(m, i / 1000));
    v.exportLabel =
      modelNames[s.rm] +
      ' · cutoff ' +
      fixed(s.cut, 5) +
      ' · ' +
      (s.curves ? 'Precision–recall' : 'Score vs cutoff');
    if (s.curves) {
      const ok = points.filter((a) => a.tp + a.fp);
      v.path(
        ok.map((a, i) => p(a.recall, a.precision, (2 * i) / 1000 - 1)),
        blue,
        2.1,
      );
      if (selected.tp + selected.fp) v.dot(p(selected.recall, selected.precision, s.cut * 2 - 1), hot, 6, 14);
      ok.forEach((a, i) =>
        v.mark(
          p(a.recall, a.precision, i * 0.002 - 1),
          '<strong>Cutoff ' +
            fixed(i / 1000, 3) +
            '</strong><br>Recall <b>' +
            pct(a.recall) +
            '</b><br>Precision <b>' +
            pct(a.precision) +
            '</b>',
          i,
          10,
        ),
      );
    } else {
      for (const [metric, z, color] of [
        ['precision', -0.72, hot],
        ['recall', 0, blue],
        ['f1', 0.72, off],
      ]) {
        const data = points.map((a, i) => ({ a, i })).filter(({ a }) => metric !== 'precision' || a.tp + a.fp);
        const line = data.map(({ a, i }) => p(i / 1000, a[metric], z));
        const end = data[data.length - 1].i / 1000;
        v.path([...line, p(end, 0, z), p(0, 0, z)], null, 0, rgba(color, 0.1));
        v.path(line, color, 2);
        if (metric !== 'precision' || selected.tp + selected.fp) {
          const pt = p(s.cut, selected[metric], z);
          v.path([pt, p(s.cut, 0, z)], color, 1, null, [3, 4]);
          v.dot(pt, color, 5, 11);
        }
        data.forEach(({ a, i }, k) => {
          if (k % 3 === 0)
            v.mark(
              line[k],
              '<strong>Cutoff ' +
                fixed(i / 1000, 3) +
                '</strong><br>Precision <b>' +
                (a.tp + a.fp ? pct(a.precision) : '—') +
                '</b><br>Recall <b>' +
                pct(a.recall) +
                '</b><br>F1 <b>' +
                fixed(a.f1, 4) +
                '</b>',
              i,
              10,
            );
        });
      }
      v.path([p(s.cut, 0, -1), p(s.cut, 0, 1)], '#ffffff95', 1.5);
    }
  } else if (v.tab === 2) {
    const key = strataKeys[s.stratum],
      group = groups[s.stratum],
      metric = s.sm ? 'f1' : 'recall',
      D = group.map((k) => m.strata[key + '/' + k]);
    const top = Math.ceil(Math.max(...D.map((a) => a[metric + '_hi'])) * 10 + 1) / 10;
    const { P, p, width, height } = chartFrame(v, {
      yMax: top,
      yTicks: 4,
      yLabel: (y) => pct(y, 1),
      xMax: group.length,
      xTicks: 0,
      xAxis: strataNames[s.stratum],
      yAxis: s.sm ? 'F1' : 'Recall',
    });
    const order = D.map((a, i) => ({ a, i, pt: p(i + 0.5, a[metric], 0) })).sort((a, b) => a.pt[2] - b.pt[2]);
    for (const { a, i, pt } of order) {
      const x = i + 0.5,
        h = (a[metric] / top) * height;
      v.box(P, (x / group.length - 0.5) * width, -height / 2 + h / 2, 0, 0.205, h, v.flat ? 0.001 : 0.19, s.rm ? hot : blue);
      const lo = a[metric + '_lo'],
        hi = a[metric + '_hi'];
      for (const bound of [lo, hi]) v.path([p(x - 0.064, bound, 0.5), p(x + 0.064, bound, 0.5)], off, 1.7);
      v.path([p(x, lo, 0.5), p(x, hi, 0.5)], off, 1.7);
      v.label(p(x, hi, 0.5), pct(a[metric], 1), off, 11, 'center', -13, true);
      v.label(p(x, 0, 0.5), groupLabel(group[i]), dim, 11, 'center', 17);
      const text =
        '<strong>' +
        groupLabel(group[i]) +
        '</strong><br>' +
        num(a.pixels) +
        ' pixels · ' +
        num(a.tp + a.fn) +
        ' fires<br>95% interval <b>' +
        pct(lo) +
        ' – ' +
        pct(hi) +
        '</b>';
      for (let f = 0; f <= 1; f += 0.1) v.mark(p(x, a[metric] * f, 0.4), text, i, v.w * 0.047);
    }
  } else drawOverlap(v);
}
function drawOverlap(v) {
  const f = rs.place / 100,
    g = v.ctx,
    S = Math.min(v.w / 169, (v.h - 124) / 103),
    P = v.project(S, v.flat ? 0 : v.yaw, v.flat ? Math.PI * 0.5 : v.pitch);
  const coords = overlapFrames.map((a, j) => {
    const sign = j === 0 ? -1 : 1;
    return (col, row) =>
      P(
        sign * 37 * (1 - f) + col - 32 + (0.5 * (pair.a[2] + pair.b[2]) - a.c) * f,
        sign * f * 6,
        row - 32 + (0.5 * (pair.a[1] + pair.b[1]) - a.r) * f,
      );
  });
  const order = [0, 1].sort((a, b) => coords[a](32, 32)[2] - coords[b](32, 32)[2]);
  for (const j of order) {
    const a = overlapFrames[j],
      F = coords[j],
      q = a.scores[rs.rm],
      img = document.createElement('canvas');
    img.width = img.height = 64;
    const ctx = img.getContext('2d'),
      data = ctx.createImageData(64, 64);
    for (let i = 0; i < 4096; i++) {
      let u = clamp(q[i] * 1.65, 0, 1),
        tone = 24 + Math.min(40, a.e[i] / 55);
      data.data.set([tone + 194 * u, tone + 7 + 50 * u, tone + 17 - 8 * u, 255], 4 * i);
    }
    ctx.putImageData(data, 0, 0);
    const o = F(0, 0),
      u = F(1, 0),
      w = F(0, 1);
    g.save();
    g.transform(u[0] - o[0], u[1] - o[1], w[0] - o[0], w[1] - o[1], o[0], o[1]);
    g.globalAlpha = 1 - 0.38 * f;
    g.imageSmoothingEnabled = false;
    g.drawImage(img, 0, 0);
    g.restore();
    for (const n of [0, 16]) {
      const b = 64 - n;
      v.path([F(n, n), F(b, n), F(b, b), F(n, b), F(n, n)], n ? blue : '#ffffff69', 1.2, null, n ? [4, 4] : []);
    }
    const p = F(32, 32);
    v.label([p[0], v.h - 66], '#' + a.id, off, 12, 'center', j * 17 - 10, true);
  }
  const [h, w] = pair.shape,
    matched = [];
  for (let i = 0; i < h * w; i++)
    if (overlapMask[i]) {
      const c = i % w,
        r = (i / w) | 0,
        indices = overlapFrames.map((a) => (a.r + r) * 64 + c + a.c);
      if (overlapFrames[0].y[indices[0]] === 1) matched.push({ c, r, indices });
    }
  for (let k = 0; k < matched.length; k += Math.ceil(matched.length / 15)) {
    const { c, r, indices } = matched[k],
      dots = overlapFrames.map((a, j) => coords[j](c + a.c + 0.5, r + a.r + 0.5));
    v.path(dots, '#ffc99069', 0.8, null, [3, 3]);
    const text =
      '<strong>Same fire location</strong>' +
      indices
        .map(
          (index, j) =>
            '<br>#' +
            overlapFrames[j].id +
            ' score <b>' +
            fixed(overlapFrames[j].scores[rs.rm][index], 5) +
            '</b>',
        )
        .join('');
    for (const p of dots) {
      v.dot(p, pale, 2.5, 5);
      v.mark(p, text, null, 10);
    }
  }
  v.exportLabel = modelNames[rs.rm] + ' · registered views #' + pair.a[0] + ' and #' + pair.b[0];
}
const reliability = new Plot(
  'analysis',
  ['Calibration', 'Threshold', 'Errors', 'Overlap'],
  reliabilityPanel,
  drawReliability,
);
reliability.render(true);

const bs = { bm: 1, budget: 1, res: 4 };
const reserves = [0, 2.5, 5, 7.5, 10, 15, 20];
function allocations() {
  const rows = models[bs.bm].allocation.filter((r) => r.budget === (bs.budget + 1) / 100);
  return { rows, base: rows[0], chosen: rows[bs.res] };
}
function reserveStats() {
  const { chosen: a, base: b } = allocations(),
    gain = a.far - b.far,
    lost = b.overall - a.overall;
  return (
    '<div><div class="key">Distant outer hits</div><div class="big">' +
    num(b.far) +
    ' <span class="orange">→ ' +
    num(a.far) +
    '</span></div><p>out of 7,324 distant fire pixels near tile edges.</p></div>' +
    rows([
      ['Additional distant hits', '+' + num(gain)],
      ['Correct alerts overall', num(a.overall)],
      ['Change in all hits', (lost > 0 ? '−' : lost < 0 ? '+' : '') + num(Math.abs(lost))],
    ]) +
    '<small class="footnote">The reserve is a share of the alert budget. Both strategies use the same total. Fractional counts split ties at the cutoff.</small>'
  );
}
function makeBudget(v) {
  v.start = v.tab ? [-0.37, 0.28] : [-0.49, 0.73];
  v.minPitch = v.tab ? -0.42 : 0.12;
  v.setPanel(
    v.tab ? 'Allocation trade-off' : 'Distant hits · 64 × 64',
    v.tab
      ? [['Outer hits', hot]]
      : [
          ['Outer hits', hot],
          ['Centre', dim],
        ],
    choice('Ensemble', 'bm', modelNames, bs.bm) +
      seg('Alert budget', 'budget', ['1% of pixels', '2% of pixels'], bs.budget) +
      range(
        'Reserve',
        'reserve',
        0,
        6,
        1,
        bs.res,
        reserves[bs.res] + '%',
        '<button data-action="clear">No reserve</button>',
      ) +
      '<div id="budgetOut">' +
      reserveStats() +
      '</div>',
    'We pool 6,727,699 observed test pixels and rank them by model score. The reserve guarantees a minimum share for previously clear pixels outside the central 32 × 32 area and more than five pixels from current fire. The map adds true positives at each row and column across all 1,689 test tiles. Height shows the count at that position. The 0% and 10% settings match the paper. Other positions are fresh calculations on the same frozen predictions.',
  );
  v.change = (key, n) => {
    if (key === 'clear') bs.res = 0;
    else bs[key] = n;
    v.render();
  };
  v.input = (key, n, el) => {
    bs.res = n;
    $('output', el.parentElement).value = reserves[n] + '%';
    $('#budgetOut').innerHTML = reserveStats();
    v.paint();
  };
  v.onpick = v.tab
    ? (m) => {
        if (m) v.change('res', m.i);
      }
    : null;
}
function drawBudget(v) {
  const { rows: data, chosen: a } = allocations();
  v.exportLabel = modelNames[bs.bm] + ' · ' + (bs.budget + 1) + '% budget · ' + reserves[bs.res] + '% reserve';
  if (v.tab) {
    const xMax = Math.ceil(Math.max(...data.map((o) => o.overall)) / 100) * 100 + 100,
      xMin = Math.floor(Math.min(...data.map((o) => o.overall)) / 100) * 100 - 100;
    const yMax = Math.ceil(data[6].far / 40) * 40 + 40;
    const { p } = chartFrame(v, {
      xMin,
      xMax,
      yMax,
      xAxis: 'Correct alerts overall',
      yAxis: 'Outer hits',
      depth: 0.35,
    });
    const pts = data.map((d, i) => p(d.overall, d.far, i / 3 - 1));
    v.path(pts, hot, 2);
    data.forEach((d, i) => {
      const pt = pts[i];
      v.dot(pt, i === bs.res ? off : hot, i === bs.res ? 6 : 4, 10);
      if (i === bs.res || i === 0 || i === 6) v.label(pt, reserves[i] + '%', off, 11, 'center', -17);
      v.mark(
        pt,
        '<strong>Reserve ' +
          reserves[i] +
          '%</strong><br>Outer hits <b>' +
          num(d.far) +
          '</b><br>Total hits <b>' +
          num(d.overall) +
          '</b>',
        i,
        15,
      );
    });
    return;
  }
  const pitch = v.flat ? Math.PI / 2 : v.pitch;
  const scale = v.flat
    ? Math.min((v.w - 46) / 64, (v.h - 120) / 64)
    : Math.min((v.w - 26) / 91, (v.h - 115) / (91 * Math.sin(pitch) + 19 * Math.cos(pitch)));
  const P = v.project(scale, v.flat ? 0 : v.yaw, pitch);
  const plane = (h, c, stroke) => v.path([P(-h, 0, -h), P(h, 0, -h), P(h, 0, h), P(-h, 0, h)], stroke, 1, c);
  plane(32, '#20252d', '#687280');
  plane(16, '#313740', '#728098');
  for (let i = -32; i <= 32; i += 4) {
    v.path([P(i, 0, -32), P(i, 0, 32)], '#ffffff1c', 0.8);
    v.path([P(-32, 0, i), P(32, 0, i)], '#ffffff1c', 0.8);
  }
  const points = a.locations
    .map(([i, n]) => ({ i, n, x: (i % 64) - 31.5, z: (i >> 6) - 31.5 }))
    .sort((l, r) => P(l.x, 0, l.z)[2] - P(r.x, 0, r.z)[2]);
  const peak = Math.max(1, ...data.flatMap((d) => d.locations.map((pair) => pair[1])));
  for (const { i, n, x, z } of points) {
    const h = (15 * n) / peak,
      color = n === 1 ? hot : pale,
      top = P(x, h, z);
    v.box(P, x, h * 0.5, z, 1.02, h, 1.02, color);
    v.dot(top, color, v.flat ? Math.max(2, scale * 0.54) : 1.6, 7);
    v.mark(
      top,
      '<strong>Row ' + (i >> 6) + ' · Column ' + (i % 64) + '</strong><br>Correct alerts <b>' + num(n) + '</b>',
      i,
      9,
    );
  }
  v.label(P(0, 0, 0), '32 × 32', dim, 12, 'center', 0, true);
  if (!a.far) v.label([v.w / 2, v.h - 65], 'No correct alerts in this group', off, 12);
  else if (!v.narrow) v.label([v.w - 20, 28], num(a.far) + ' hits across 1,689 test tiles', dim, 11, 'right');
}
const budget = new Plot('allocate', ['Coverage map', 'Trade-off'], makeBudget, drawBudget);
budget.render(true);
const finalRows = [
  ['Overall AP', 'ap'],
  ['New fire AP', 'new_ap'],
  ['Distant fire AP', 'far_ap'],
  ['Overall F1', 'selected_f1'],
  ['Distant recall', 'dist'],
  ['False positives', 'fp'],
  ['Calibrated Brier', 'scaled_brier'],
];
$('#scoreTable').innerHTML =
  '<table><thead><tr><th>1,689 test tiles</th><th>Proximity U-Net</th><th>Four-model ensemble</th></tr></thead><tbody>' +
  finalRows
    .map(([name, k]) => {
      const values = models.map((m) =>
        k === 'dist' ? m.strata['distance/over_5px'].recall : k === 'fp' ? m.strata.all.fp : m.assessment[k],
      );
      return (
        '<tr><td>' +
        name +
        '</td>' +
        values
          .map(
            (n, i) =>
              '<td class="' +
              (!['scaled_brier', 'selected_f1'].includes(k) && (k === 'fp' ? n < values[1 - i] : n > values[1 - i]) ? 'best' : '') +
              '">' +
              (k === 'dist' ? pct(n) : k === 'fp' ? num(n) : fixed(n, k === 'scaled_brier' ? 6 : 5)) +
              '</td>',
          )
          .join('') +
        '</tr>'
      );
    })
    .join('') +
  '</tbody></table><p class="notes" style="margin-top:14px">Paired 95% intervals (four-model minus Proximity) include zero for calibrated Brier (−0.000295 to +0.000005) and F1 (−0.00389 to +0.01446). These two differences remain uncertain.</p>';
document.fonts.ready.then(() => [explorer, network, reliability, budget].forEach((v) => v.paint()));
