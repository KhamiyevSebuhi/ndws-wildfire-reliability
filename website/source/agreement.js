'use strict';

// This explorer uses exact pairs of scores on observed fire pixels. Only the
// drawing is interpolated. All four detection counts use the FP32 values.
const agreement = (() => {
  const N = 40;
  const labels = ['Both missed', 'U-Net only', 'Four-model only', 'Both found'];
  const shades = ['#9297aa', '#80c9ff', '#ff8b4e', '#ffcd75'];
  const selections = ['All fire pixels', 'New fires', 'Distant fires'];
  const a = buffer(JOINT.scores[0]),
    b = buffer(JOINT.scores[1]),
    pop = buffer(JOINT.population, Uint8Array);
  const defaults = models.map((m) => m.assessment.threshold);
  if (a.length !== pop.length || b.length !== pop.length) throw Error('Unpaired scores');
  const bins = Uint16Array.from(a, (value, i) => bin(value) + N * bin(b[i]));
  const group = [0, 1, 2].map((level) => {
    const indices = [],
      cells = new Uint32Array(N * N);
    for (let i = 0; i < pop.length; i++)
      if (pop[i] >= level) {
        indices.push(i);
        cells[bins[i]]++;
      }
    const expected = buffer(JOINT.checks[level].grid, Uint32Array);
    if (cells.some((n, i) => n !== expected[i])) throw Error('Joint histogram differs from the reference');
    return { indices, cells, max: Math.max(...cells), highlighted: new Uint32Array(N * N) };
  });
  const state = { cut: defaults.slice(), focus: -1, selected: -1 };
  function bin(n) {
    return clamp(Math.floor(n * N), 0, N - 1);
  }
  const category = (x, z) => Number(x >= state.cut[0]) + 2 * Number(z >= state.cut[1]);
  function tally(data) {
    const counts = [0, 0, 0, 0];
    data.highlighted.fill(0);
    for (const i of data.indices) {
      const groupId = category(a[i], b[i]);
      counts[groupId]++;
      if (groupId === state.focus) data.highlighted[bins[i]]++;
    }
    return counts;
  }
  function panel(plot) {
    const data = group[plot.tab];
    if (plot.previousTab !== plot.tab) {
      state.selected = state.focus = -1;
      plot.previousTab = plot.tab;
    }
    plot.start = [-0.83, 0.53];
    plot.minPitch = 0.11;
    const blocks = [3, 1, 2, 0]
      .map(
        (i) =>
          `<button data-set="highlight" data-value="${i}" style="--hue:${shades[i]}" aria-pressed="false"><span>${labels[i]}</span><strong></strong></button>`,
      )
      .join('');
    plot.setPanel(
      'Score pairs · ' + num(data.indices.length) + ' pixels',
      [
        ['U-Net cutoff', shades[1]],
        ['Four-model cutoff', shades[2]],
      ],
      '<div><span class="key" data-summary></span><div class="readout"><strong></strong><span></span></div><p data-explanation></p><div class="pair-summary" aria-hidden="true"></div></div>' +
        '<div class="pair-box" role="group" aria-label="Highlight a detection group">' +
        blocks +
        '</div>' +
        '<div class="pair-cuts">' +
        range('Proximity U-Net', 'aCut', 0, 1, 0.001, state.cut[0], fixed(state.cut[0], 5)) +
        range('Four-model ensemble', 'bCut', 0, 1, 0.001, state.cut[1], fixed(state.cut[1], 5)) +
        '</div>' +
        '<div class="pair-reset"><span></span><button data-action="restoreCuts">' +
        icon('reset') +
        ' Fitted cutoffs</button></div>' +
        '<p class="pair-note">Higher peaks mean more fire pixels. Select a group to highlight it or a bin for its count.</p>',
      'Each fire pixel contributes one raw score from each ensemble. The two horizontal axes show those scores. Height uses the square root of the pixel count in each 0.025 × 0.025 bin. The smooth surface connects bin centres for display. Choose 2D to see the individual bins.</p><p>New fires were clear the previous day. Distant fires were also more than five pixels from a known fire on that tile. All three groups come from the same 1,689 official test tiles. Counts are per pixel, not per incident.</p><p>The two cutoffs are applied directly to the original scores, including values equal to the cutoff. A coloured line marks each cutoff. These sliders explore fire detections only and do not count false alarms. The fitted settings restore the published thresholds.',
    );
    plot.change = (key, n) => {
      if (key === 'restoreCuts') {
        state.cut = defaults.slice();
        state.focus = -1;
        state.selected = -1;
        plot.render();
        return;
      }
      if (key === 'highlight') {
        state.focus = n === state.focus ? -1 : n;
        update(plot);
      }
    };
    plot.input = (key, value) => {
      state.cut[key === 'aCut' ? 0 : 1] = value;
      update(plot);
    };
    plot.onpick = (point) => {
      state.selected = !point || state.selected === point.i ? -1 : point.i;
      plot.paint();
    };
    plot.scoreState = state;
    plot.scoreData = data;
    update(plot);
  }
  function update(v) {
    const data = group[v.tab],
      counts = tally(data),
      total = data.indices.length;
    const fitted = state.cut.every((x, i) => x === defaults[i]);
    if (fitted && counts.some((x, i) => x !== JOINT.checks[v.tab].counts[i]))
      throw Error('Detection check failed');
    v.counts = counts;
    const view = state.focus < 0 ? total - counts[0] : counts[state.focus],
      p = v.panel;
    $('[data-summary]', p).textContent = state.focus < 0 ? 'Found by at least one model' : labels[state.focus];
    $('.readout strong', p).textContent = num(view);
    $('.readout span', p).textContent = pct(view / total);
    $('[data-explanation]', p).textContent =
      'Decisions differ for ' + num(counts[1] + counts[2]) + ' of ' + num(total) + ' pixels.';
    $('.pair-summary', p).innerHTML = [3, 1, 2, 0]
      .filter((i) => counts[i])
      .map((i) => `<span style="background:${shades[i]};flex:${counts[i]}"></span>`)
      .join('');
    for (const button of $$('.pair-box button', p)) {
      const i = Number(button.dataset.value);
      $('strong', button).textContent = num(counts[i]);
      button.setAttribute('aria-pressed', state.focus === i);
      button.title = labels[i] + ' · ' + pct(counts[i] / total);
    }
    $$('output', p).forEach((el, i) => {
      el.value = fixed(state.cut[i], state.cut[i] === defaults[i] ? 5 : 3);
      document.getElementById(el.htmlFor[0]).setAttribute('aria-valuetext', el.value);
    });
    $('.pair-reset span', p).textContent = fitted ? 'Fitted on 789 tiles' : 'Custom cutoffs';
    $('.pair-reset button', p).disabled = fitted && state.focus < 0;
    v.exportLabel =
      selections[v.tab] +
      ' · U-Net ≥ ' +
      fixed(state.cut[0], 5) +
      ' · Four-model ≥ ' +
      fixed(state.cut[1], 5) +
      ' · ' +
      num(counts[3]) +
      ' shared detections';
    v.hide();
    v.paint();
  }

  // Shape-preserving cubic Hermite interpolation. Extrema remain at data samples.
  function smooth(a, b, c, d, u) {
    const mean = (x, y) => (x * y > 0 ? (2 * x * y) / (x + y) : 0);
    const m = mean(b - a, c - b),
      n = mean(c - b, d - c);
    return b + u * (m + u * (3 * (c - b) - 2 * m - n + u * (m + n + 2 * (b - c))));
  }
  const surfaceHeight = 0.47;
  function elevation(data, x, z) {
    const X = x * N - 0.5,
      Z = z * N - 0.5,
      i = Math.floor(X),
      j = Math.floor(Z);
    const at = (r, k) => (r < 0 || k < 0 || r >= N || k >= N ? 0 : Math.sqrt(data.cells[r * N + k] / data.max));
    const row = (r) => smooth(at(r, i - 1), at(r, i), at(r, i + 1), at(r, i + 2), X - i);
    return surfaceHeight * clamp(smooth(row(j - 1), row(j), row(j + 1), row(j + 2), Z - j), 0, 1);
  }
  const ramp = ['#171e30', '#334a89', '#8151b2', '#d85283', '#fb693e', '#ffb357', '#fff1b5'];
  const colors = ramp.map((hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)));
  function tone(height, factor = 1) {
    const scaled = clamp(height / surfaceHeight, 0, 0.99999) * (colors.length - 1),
      i = Math.floor(scaled),
      f = scaled - i;
    return (
      'rgb(' + colors[i].map((c, k) => Math.round(factor * (c + (colors[i + 1][k] - c) * f))).join(',') + ')'
    );
  }
  const vertex = `
    varying vec3 location;
    varying vec3 normalAtPoint;
    void main(){
      location=position;
      normalAtPoint=normal;
      gl_Position=projectionMatrix * modelViewMatrix * vec4(position,1.0);
    }`;
  const fragment = `
    varying vec3 location;
    varying vec3 normalAtPoint;
    uniform vec2 cut;
    uniform float focus;
    float stroke(float v,float w){
      float d=abs(v)/max(fwidth(v),.00001);
      return 1.-smoothstep(max(w-.55,0.),w+.55,d);
    }
    float rule(float coord,float w){
      float d=abs(fract(coord+.5)-.5);
      return 1.-smoothstep(max(.0,w-.45),w+.5,d/max(fwidth(coord),.00001));
    }
    vec3 palette(float h){
      vec3 c=mix(vec3(23,30,48),vec3(51,74,137),smoothstep(0.,1.,h));
      c=mix(c,vec3(129,81,178),smoothstep(1.,2.,h));
      c=mix(c,vec3(216,82,131),smoothstep(2.,3.,h));
      c=mix(c,vec3(251,105,62),smoothstep(3.,4.,h));
      c=mix(c,vec3(255,179,87),smoothstep(4.,5.,h));
      return mix(c,vec3(255,241,181),smoothstep(5.,6.,h))/255.;
    }
    void main(){
      vec2 scores=vec2(location.x+.5,.5-location.z);
      float h=clamp(location.y/.47,0.,1.);
      vec3 n=normalize(normalAtPoint);
      float light=.75+.33*max(0.,dot(n,normalize(vec3(-.6,.91,.48))));
      vec3 c=palette(h*6.)*light;
      float grid=max(rule(scores.x*40.,.40),rule(scores.y*40.,.40));
      float major=max(rule(scores.x*5.,.6),rule(scores.y*5.,.6));
      float contour=rule(h*13.,.51)*smoothstep(.013,.1,h);
      c+=vec3(.72,.78,1.)*(.092*grid+.097*major+.24*contour+.032*pow(1.-abs(n.y),2.));
      float zone=step(cut.x,scores.x)+2.*step(cut.y,scores.y);
      if(focus>=0.0&&abs(focus-zone)>.4)c=mix(vec3(.07,.08,.12),c,.20);
      vec2 delta=scores-cut;
      c+=vec3(.29,.73,1.)*.34*exp(-abs(delta.x)*100.);
      c+=vec3(1.,.38,.10)*.48*exp(-abs(delta.y)*100.);
      c=mix(c,vec3(.57,.85,1.),stroke(delta.x,1.12));
      c=mix(c,vec3(1.,.58,.23),stroke(delta.y,1.12));
      gl_FragColor=vec4(c,1.);
    }`;
  function initGPU(v) {
    if (v.gl !== undefined) return;
    v.gl = null;
    if (!window.THREE) return;
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('webgl2', { antialias: true, alpha: true, preserveDrawingBuffer: true });
    if (!context) return;
    try {
      const gl = new THREE.WebGLRenderer({ canvas, context, alpha: true, antialias: true });
      gl.setClearColor(0, 0);
      v.gl = gl;
      v.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 25);
      v.ray = new THREE.Raycaster();
      v.pointer = new THREE.Vector2();
      v.scene = new THREE.Scene();
      v.surface = new THREE.Mesh(
        new THREE.PlaneGeometry(1, 1, N * 6, N * 6).rotateX(-Math.PI / 2),
        new THREE.ShaderMaterial({
          side: THREE.DoubleSide,
          uniforms: { cut: { value: new THREE.Vector2() }, focus: { value: -1 } },
          vertexShader: vertex,
          fragmentShader: fragment,
        }),
      );
      v.scene.add(v.surface);
      canvas.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        v.gl = null;
        v.paint();
      });
    } catch {
      v.gl = null;
    }
  }
  function paintSurface(v, data, size, ang, pitch) {
    const gl = v.gl,
      cam = v.camera,
      g = v.surface.geometry;
    if (v.lastData !== data) {
      const pos = g.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        pos.setY(i, elevation(data, pos.getX(i) + 0.5, 0.5 - pos.getZ(i)));
      }
      pos.needsUpdate = true;
      g.computeVertexNormals();
      g.computeBoundingSphere();
      v.lastData = data;
    }
    const uniforms = v.surface.material.uniforms;
    uniforms.cut.value.set(...state.cut);
    uniforms.focus.value = state.focus;
    const px = size * v.zoom;
    Object.assign(cam, {
      left: -v.cx / px,
      right: (v.w - v.cx) / px,
      top: v.cy / px,
      bottom: (v.cy - v.h) / px,
    });
    cam.position.set(
      -Math.sin(ang) * Math.cos(pitch) * 5,
      Math.sin(pitch) * 5,
      Math.cos(ang) * Math.cos(pitch) * 5,
    );
    cam.up.set(Math.sin(ang) * Math.sin(pitch), Math.cos(pitch), -Math.cos(ang) * Math.sin(pitch));
    cam.lookAt(0, 0, 0);
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld();
    const ratio = Math.min(1.6, Math.max(1, v.dpr), 1800 / v.w);
    const w = Math.round(v.w * ratio),
      h = Math.round(v.h * ratio);
    if (gl.domElement.width !== w || gl.domElement.height !== h) gl.setSize(w, h, false);
    gl.render(v.scene, cam);
    v.ctx.drawImage(gl.domElement, 0, 0, v.w, v.h);
    v.hit = (x, y) => {
      v.pointer.set((2 * x) / v.w - 1, 1 - (2 * y) / v.h);
      v.ray.setFromCamera(v.pointer, cam);
      const pt = v.ray.intersectObject(v.surface, false)[0]?.point;
      if (!pt) return;
      return binInfo(data, bin(pt.x + 0.5) + N * bin(0.5 - pt.z));
    };
  }
  function binInfo(data, i) {
    const n = data.cells[i],
      col = i % N,
      row = Math.floor(i / N);
    const interval = (k) => '[' + fixed(k / N, 3) + ', ' + fixed((k + 1) / N, 3) + (k === N - 1 ? ']' : ')');
    const detail =
      state.focus < 0 ? '' : '<br>' + labels[state.focus] + ' in bin <b>' + num(data.highlighted[i]) + '</b>';
    return {
      i,
      html:
        '<strong>' +
        num(n) +
        ' fire pixel' +
        (n === 1 ? '' : 's') +
        '</strong> · ' +
        pct(n / data.indices.length, 3) +
        detail +
        '<br>Proximity U-Net <b>' +
        interval(col) +
        '</b><br>Four-model <b>' +
        interval(row) +
        '</b>',
    };
  }
  // A CPU projection also keeps the chart usable on laptops without WebGL.
  function drawCells(v, data, P) {
    const resolution = v.flat ? N : 2 * N,
      side = resolution + 1,
      vertices = [],
      polys = [];
    const world = v.flat
      ? null
      : (data.cpuHeights ??= Float32Array.from({ length: side * side }, (_, i) =>
          elevation(data, (i % side) / resolution, Math.floor(i / side) / resolution),
        ));
    for (let j = 0; j < side; j++)
      for (let i = 0; i < side; i++) {
        const x = i / resolution,
          z = j / resolution,
          h = v.flat ? 0 : world[i + j * side];
        vertices.push(P(x, h, z));
      }
    for (let j = 0; j < resolution; j++)
      for (let i = 0; i < resolution; i++) {
        const x = (i + 0.5) / resolution,
          z = (j + 0.5) / resolution,
          index = bin(x) + bin(z) * N,
          k = i + j * side;
        const corners = [k, k + 1, k + side + 1, k + side],
          points = corners.map((n) => vertices[n]);
        const h = v.flat
          ? surfaceHeight * Math.sqrt(data.cells[index] / data.max)
          : mean(corners.map((n) => world[n]));
        const strength = v.flat || state.focus < 0 || category(x, z) === state.focus ? 1 : 0.34;
        polys.push({ points, index, depth: points[0][2] + points[2][2], colour: tone(h, strength) });
      }
    if (!v.flat) polys.sort((a, b) => a.depth - b.depth);
    for (const poly of polys)
      v.path(poly.points, v.flat ? '#98a6dd47' : poly.colour, v.flat ? 0.55 : 0.7, poly.colour);
    if (v.flat && state.focus >= 0) {
      // Split boundary bins at the cutoff instead of rounding to a cell edge.
      const [x0, y0] = P(0, 0, 1),
        [x1, y1] = P(1, 0, 0),
        [x, y] = P(state.cut[0], 0, state.cut[1]);
      const g = v.ctx;
      g.save();
      g.beginPath();
      g.rect(x0, y0, x1 - x0, y1 - y0);
      g.rect(x, y, (state.focus & 1 ? x1 : x0) - x, (state.focus & 2 ? y0 : y1) - y);
      g.fillStyle = '#0a0c17bf';
      g.fill('evenodd');
      g.restore();
    }
    for (let i = 0; i < 2; i++) {
      const points = [];
      for (let j = 0; j <= N * 3; j++) {
        const x = i ? j / (N * 3) : state.cut[0],
          z = i ? state.cut[1] : j / (N * 3);
        points.push(P(x, v.flat ? 0 : elevation(data, x, z), z));
      }
      v.path(points, shades[i + 1], 1.7);
    }
    v.hit = (x, y) => {
      for (let j = polys.length - 1; j >= 0; j--) {
        const { points, index } = polys[j];
        let inside = false;
        for (let k = 0, l = 3; k < 4; l = k++) {
          const [u, w] = points[k],
            [r, t] = points[l];
          if (w > y !== t > y && x < ((r - u) * (y - w)) / (t - w) + u) inside = !inside;
        }
        if (inside) return binInfo(data, index);
      }
    };
  }
  function base(v, P) {
    const p = [P(0, 0, 0), P(1, 0, 0), P(1, 0, 1), P(0, 0, 1)];
    const g = v.ctx;
    g.save();
    g.shadowColor = '#070811';
    g.shadowBlur = 23;
    g.shadowOffsetY = 15;
    v.path(p, null, 0, '#101323');
    g.restore();
    if (!v.flat) {
      for (let i = 0; i < 4; i++) {
        const u = p[i],
          q = p[(i + 1) % 4],
          drop = v.narrow ? 4 : 7;
        v.path([u, q, [q[0], q[1] + drop], [u[0], u[1] + drop]], '#45465e', 0.7, i % 2 ? '#1a1d2c' : '#24283c');
      }
    }
    v.path([...p, p[0]], '#e2e5ff88', 1);
  }
  function axes(v, P, ang) {
    const xFront = Math.sin(ang) < 0 ? 1 : 0,
      zFront = Math.cos(ang) > 0 ? 0 : 1;
    const edges = [
      { start: P(0, 0, zFront), end: P(1, 0, zFront), label: 'U-Net score', color: shades[1] },
      { start: P(xFront, 0, 0), end: P(xFront, 0, 1), label: 'Four-model score', color: shades[2] },
    ];
    for (const [i, { start, end, label, color }] of edges.entries()) {
      const dx = end[0] - start[0],
        dy = end[1] - start[1],
        len = Math.hypot(dx, dy);
      if (len < 64) continue;
      let nx = -dy / len,
        ny = dx / len;
      if ((start[0] - v.cx) * nx + (start[1] - v.cy) * ny < 0) {
        nx = -nx;
        ny = -ny;
      }
      const point = (t, d) => [start[0] + dx * t + nx * d, start[1] + dy * t + ny * d];
      v.path([start, end], color, 1.2);
      const steps = len < 192 ? 2 : 4;
      for (let k = 0; k <= steps; k++) {
        const f = k / steps;
        v.path([point(f, 2), point(f, 6)], color, 1);
        if ((i === 0 && f === xFront) || (i === 1 && f === zFront)) continue;
        v.label(point(f, v.narrow ? 12 : 15), tickText(f), '#c3c7d7', v.narrow ? 9 : 10, 'center', 0, true);
      }
      const g = v.ctx,
        pt = point(0.5, v.narrow ? 24 : 32);
      let angle = Math.atan2(dy, dx);
      if (angle > Math.PI / 2) angle -= Math.PI;
      if (angle < -Math.PI / 2) angle += Math.PI;
      g.save();
      g.translate(pt[0], pt[1]);
      g.rotate(angle);
      v.label([0, 0], label, color, v.narrow ? 10 : 12);
      g.restore();
    }
  }
  function scaleKey(v, data) {
    const w = v.narrow ? 60 : 106,
      x = v.w - w - (v.narrow ? 15 : 22),
      y = v.narrow ? 16 : 25;
    const g = v.ctx,
      grad = g.createLinearGradient(x, 0, x + w, 0);
    ramp.forEach((c, i) => grad.addColorStop(i / (ramp.length - 1), c));
    g.fillStyle = grad;
    g.fillRect(x, y, w, 4);
    v.label([x, y + 16], '0', dim, 10, 'center', 0, true);
    v.label([x + w, y + 16], num(data.max), off, 10, 'right', 0, true);
    if (!v.narrow) {
      v.label([x + w / 2, y + 16], num(Math.round(data.max / 4)), dim, 10, 'center', 0, true);
      v.label([x - 10, y + 2], 'Pixels per bin', dim, 11, 'right');
    }
  }
  function draw(v) {
    const d = group[v.tab],
      ang = v.flat ? 0 : v.yaw,
      pitch = v.flat ? Math.PI / 2 : v.pitch;
    const wLimit = (v.w - (v.narrow ? 56 : 100)) / (v.flat ? 1 : 1.43);
    const space = v.h - (v.narrow ? 129 : 150);
    const sp = Math.sin(pitch),
      cp = Math.cos(pitch),
      sa = Math.sin(ang),
      ca = Math.cos(ang);
    let size = Math.min(wLimit, space / (v.flat ? 1 : Math.max(0.78, 1.36 * sp + 0.13 * cp)));
    if (v.flat) {
      v.cx += 11;
      v.cy -= 6;
    } else {
      // Keep the tallest visible peak in frame as it passes behind the base.
      const bottom = (Math.abs(sa) + Math.abs(ca)) * sp * 0.5;
      let top = -bottom;
      for (let i = 0; i < d.cells.length; i++)
        if (d.cells[i]) {
          const x = ((i % N) + 0.5) / N - 0.5,
            z = 0.5 - (Math.floor(i / N) + 0.5) / N;
          const y = surfaceHeight * Math.sqrt(d.cells[i] / d.max);
          top = Math.min(top, (z * ca - x * sa) * sp - y * cp);
        }
      size = Math.min(size, (space + 28) / (bottom - top));
      v.cy += clamp(
        Math.min(47, size * 0.1 * cp),
        -(space + 28) / 2 - size * top,
        (space + 28) / 2 - size * bottom,
      );
    }
    const project = v.project(size, ang, pitch);
    const P = (x, y, z) => project(x - 0.5, y, 0.5 - z);
    base(v, P);
    if (!v.flat) initGPU(v);
    if (v.gl && !v.flat) paintSurface(v, d, size, ang, pitch);
    else drawCells(v, d, P);
    axes(v, P, ang);
    const selection = state.selected;
    if (selection >= 0) {
      const x = ((selection % N) + 0.5) / N,
        z = (Math.floor(selection / N) + 0.5) / N;
      const pt = P(x, v.flat ? 0 : elevation(d, x, z), z),
        g = v.ctx;
      v.dot(pt, '#fff4d5', 4, 14);
      g.beginPath();
      g.arc(pt[0], pt[1], 9, 0, Math.PI * 2);
      g.strokeStyle = '#fff';
      g.lineWidth = 1;
      g.stroke();
      const count =
        state.focus < 0
          ? num(d.cells[selection])
          : num(d.highlighted[selection]) + ' / ' + num(d.cells[selection]);
      v.label(pt, count + ' px', off, 12, 'center', -20, true);
    }
    scaleKey(v, d);
  }
  const plot = new Plot('joint', selections, panel, draw);
  plot.render(true);
  document.fonts.ready.then(() => plot.paint());
  return plot;
})();
