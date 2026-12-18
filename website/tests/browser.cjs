const assert = require('node:assert/strict');
async function validate({ page: p, sz, snap, scroll, errors }) {
  const where = (sel) => p.locator(sel);
  const click = (sel) => where(sel).click({ timeout: 4500 });
  const evalP = (fn, arg) => p.evaluate(fn, arg);
  const input = (id, n) =>
    p.locator('#' + id).evaluate((e, x) => {
      e.value = x;
      e.dispatchEvent(new Event('input', { bubbles: true }));
    }, n);
  const select = (k, n) => p.selectOption('[data-change="' + k + '"]', String(n));
  const tab = (id, n) => click('#' + id + ' [data-tab="' + n + '"]');
  const get = (k) => evalP(k);
  const wait = (ms) => p.waitForTimeout(ms);
  await p.addStyleTag({ content: 'html{scroll-behavior:auto!important}' });
  const imports = await evalP(() => [...document.scripts].map((s) => s.src));
  assert(imports.every((s) => s.startsWith('file:')));
  assert(await get('video.currentTime>0 && video.muted && video.loop && video.videoWidth===1920'));
  assert.equal(await where('#clock, #total, .heroFoot .time, video[controls]').count(), 0);
  await click('#pause');
  assert(await get('video.paused'));
  await click('#pause');
  await wait(200);
  assert(await get('!video.paused'));
  await click('.heroActions .primary');
  await wait(250);
  assert(await get('location.hash==="#explorer"'));
  const q = await evalP(() => [
    document.querySelector('.brand img').naturalWidth,
    document.fonts.check('40px Anton'),
    TILES.length,
  ]);
  assert.deepEqual(q, [795, true, 12]);
  assert.equal(
    await get("performance.getEntriesByType('resource').filter(e=>e.name.startsWith('http')).length"),
    0,
  );
  console.log('Hero video, academy logo, navigation, local fonts and maps passed');
  await scroll('terrain');
  const can = where('#terrain canvas');
  const box = await can.boundingBox();
  await p.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await wait(180);
  assert(await get('explorer.tip.textContent.includes("Row")'));
  await p.mouse.down();
  await p.mouse.move(box.x + box.width * 0.85, box.y + box.height * 0.63, { steps: 6 });
  await p.mouse.up();
  assert(await get('explorer.yaw>0.4 && explorer.pitch>.78'));
  await click('#terrain [data-tool=reset]');
  await select('model', 0);
  assert.deepEqual(await get('tileStats()'), { tp: 62, fp: 35, fn: 28, tn: 3971 });
  await input('tileCut', 1);
  assert.equal(await get('tileStats().tp'), 0);
  await input('tileCut', 0);
  assert.equal(await get('tileStats().fp'), 4006);
  await click('#terrain [data-action=default]');
  assert.equal(await get('tileStats().tp'), 62);
  await click('#terrain [data-tool=right]');
  assert.equal(await get('terrainData.id'), 620);
  await click('#terrain [data-tool=left]');
  await click('#terrain [data-action=challenge]');
  await can.click();
  assert(await get('mapState.picked>=0'));
  await click('#terrain [data-action=again]');
  assert(await get('mapState.picked<0'));
  await click('#terrain [data-action=challenge]');
  await tab('terrain', 1);
  await select('field', 2);
  await wait(160);
  assert(await get('explorer.animate || reduce.matches'));
  await tab('terrain', 2);
  await click('#terrain [data-set=versus][data-value="1"]');
  await where('.compareHandle').focus();
  await p.keyboard.press('ArrowLeft');
  assert.equal(await get('mapState.split'), 47);
  await click('#terrain [data-set=versus][data-value="2"]');
  await can.hover({ position: { x: 280, y: 210 } });
  await wait(120);
  assert(await get('explorer.tip.textContent.includes("Calibrated")'));
  await tab('terrain', 3);
  await select('model', 1);
  await select('model', 0);
  await select('tile', 1);
  assert.deepEqual(await get('tileStats()'), { tp: 11, fp: 18, fn: 77, tn: 3990 });
  assert.deepEqual(await get("['Hit','Miss','False alarm'].map(k=>errors[k])"), ['#66cfff', '#ff662a', '#ffd478']);
  await select('model', 1);
  await select('tile', 9);
  await wait(250);
  await snap('qa-errors');
  console.log('Map controls, threshold counts, gallery, challenge and comparison passed');
  for (const lab of ['terrain', 'network', 'analysis', 'allocate', 'joint']) {
    await scroll(lab);
    for (const key of ['flat', 'plus', 'minus', 'rotate', 'reset', 'expand'])
      await click('#' + lab + ' [data-tool=' + key + ']');
    assert.equal(await get("document.querySelector('.lab.full').id"), lab);
    await p.keyboard.press('Escape');
    assert(await get("!document.querySelector('.lab.full')"));
    await click('#' + lab + ' [data-tool=info]');
    assert(await get("document.querySelector('dialog').open"));
    await p.keyboard.press('Escape');
    const save = p.waitForEvent('download', { timeout: 5000 });
    await click('#' + lab + ' [data-tool=download]');
    const dl = await save;
    assert.match(dl.suggestedFilename(), /\.png$/);
    assert.equal(await dl.failure(), null);
    const ok = await evalP((id) => {
      const plot = [explorer, network, reliability, budget, agreement].find((x) => x.id === id);
      const old = plot.tab;
      for (let k = 0; k < plot.tabs.length; k++) {
        plot.tab = k;
        plot.render(true);
        for (const a of [0, Math.PI / 2, Math.PI, Math.PI * 1.5, Math.PI * 2]) {
          plot.yaw = a;
          plot.paint(true);
          if (plot.marks.some((m) => !m.p.every(Number.isFinite))) return [k, a];
        }
        plot.flat = true;
        plot.paint(true);
        plot.flat = false;
      }
      plot.tab = old;
      plot.render(true);
      return true;
    }, lab);
    assert.deepEqual(ok, true);
    console.log(lab, '360 degree rotation, 2D, zoom, modal, fullscreen and export passed');
  }
  await scroll('network');
  await tab('network', 0);
  await select('layer', 5);
  assert.equal(await get('ns.layer'), 5);
  await click('#attentionHelp');
  assert(await get("document.querySelector('#dialog').open"));
  for (const [g, fire, env] of [[0.5, '1.00×', '1.00×'], [0.75, '1.50×', '0.50×'], [0, '0.00×', '2.00×'], [1, '2.00×', '0.00×']]) {
    await input('h1g', g);
    assert.equal(await where('#h1Fire').textContent(), fire);
    assert.equal(await where('#h1Env').textContent(), env);
  }
  await snap('attention');
  await p.keyboard.press('Escape');
  await where('#dialog').waitFor({ state: 'hidden' });
  assert.equal(await get('ns.layer'), 5);
  await tab('network', 1);
  await select('metric', 3);
  await select('family', 5);
  await snap('performance');
  assert(await get('network.panel.textContent.includes("Seed 303")'));
  await tab('network', 2);
  await select('metric', 0);
  assert(await get('network.panel.textContent.includes("5 / 6")'));
  await snap('transfer');
  await tab('network', 3);
  await select('cost', 6);
  await snap('speed');
  assert(await get('network.panel.textContent.includes("24.81")'));
  await scroll('analysis');
  await tab('analysis', 0);
  assert.deepEqual(await get("Array.from(document.querySelectorAll('#analysis .legend span')).slice(0,2).map(e=>e.style.getPropertyValue('--c').trim())"), await get('[hot,blue]'));
  await tab('analysis', 1);
  for (let model = 0; model < 2; model++) {
    await select('rm', model);
    await input('populationCut', 0);
    assert.equal(await get('countAt(models[rs.rm],rs.cut).tp'), 84331);
    await input('populationCut', 1);
    assert.equal(await get('countAt(models[rs.rm],rs.cut).tp'), 0);
    await click('[data-action=fit]');
    assert.equal(await get('countAt(models[rs.rm],rs.cut).tp'), [42179, 42241][model]);
  }
  await click('[data-set=curves][data-value="1"]');
  await tab('analysis', 2);
  await select('stratum', 3);
  assert(await get("reliability.panel.textContent.includes('17.34%')"));
  await tab('analysis', 3);
  await input('place', 100);
  await wait(100);
  assert.equal(await get('rs.place'), 100);
  await scroll('allocate');
  await tab('allocate', 0);
  await input('reserve', 0);
  assert.equal(await get('allocations().chosen.far'), 6);
  await input('reserve', 4);
  assert.equal(await get('allocations().chosen.far'), 587);
  assert(await get('budget.panel.innerText.includes("−1,793.98")'));
  await click('[data-set=budget][data-value="0"]');
  assert.equal(await get('allocations().chosen.far'), 402.699);
  await select('bm', 0);
  assert.equal(await get('allocations().chosen.far'), 239);
  console.log('Architecture, transfer estimates, fitted cutoffs and 2 × 2 budget matching passed');
  await scroll('joint');
  const expectedPairs = [
    [38132, 3958, 4020, 38221],
    [36952, 2666, 3338, 17802],
    [19384, 1551, 129, 4264],
  ];
  for (const [level, counts] of expectedPairs.entries()) {
    await tab('joint', level);
    assert.deepEqual(await get('agreement.counts'), counts);
    assert.equal(
      await get('agreement.scoreData.cells.reduce((sum,n)=>sum+n,0)'),
      counts.reduce((sum, n) => sum + n, 0),
    );
  }
  await tab('joint', 0);
  const mesh = where('#joint .stage canvas').first();
  await mesh.hover();
  await wait(180);
  assert(await get('agreement.tip.textContent.includes("Four-model")'));
  await mesh.click();
  assert(await get('agreement.scoreState.selected>=0'));
  await click('#joint [data-set="highlight"][data-value="1"]');
  assert.equal(await get('agreement.scoreState.focus'), 1);
  assert.equal(await where('#joint .readout strong').textContent(), '3,958');
  assert.equal(await get('agreement.scoreData.highlighted.reduce((sum,n)=>sum+n,0)'), 3958);
  assert(await get('agreement.scoreData.highlighted.some((n,i)=>n>0 && n<agreement.scoreData.cells[i])'));
  await mesh.hover();
  await wait(120);
  assert(await get('agreement.tip.textContent.includes("U-Net only in bin")'));
  const jointBox = await mesh.boundingBox();
  const startYaw = await get('agreement.yaw');
  await p.mouse.down();
  await p.mouse.move(jointBox.x + jointBox.width * 0.85, jointBox.y + jointBox.height * 0.48, { steps: 8 });
  await p.mouse.up();
  assert((await get('agreement.yaw')) !== startYaw);
  await input('aCut', 0.35);
  await input('bCut', 0.52);
  assert.deepEqual(await get('agreement.counts'), [31223, 26077, 25, 27006]);
  assert.equal(await get('agreement.scoreData.highlighted.reduce((sum,n)=>sum+n,0)'), 26077);
  await input('aCut', 0);
  await input('bCut', 1);
  assert.deepEqual(await get('agreement.counts'), [0, 84331, 0, 0]);
  await input('aCut', 1);
  await input('bCut', 0);
  assert.deepEqual(await get('agreement.counts'), [0, 0, 84331, 0]);
  await click('#joint [data-action="restoreCuts"]');
  assert.deepEqual(await get('agreement.counts'), expectedPairs[0]);
  assert.equal(await get('agreement.scoreState.focus'), -1);
  await click('#joint [data-tool=flat]');
  await mesh.hover();
  await wait(100);
  assert(await get('agreement.tip.textContent.includes("Proximity U-Net")'));
  await click('#joint [data-tool=reset]');
  console.log('Paired FP32 counts, 3 subsets, bin picking, highlighting and custom cutoffs passed');
  await scroll('scoreTable');
  await snap('findings');
  await scroll('overview');
  await click('#present');
  await wait(100);
  for (let n = 1; n <= 7; n++) {
    await p.keyboard.press('ArrowRight');
    await wait(180);
    assert.equal(await get('current'), n);
    if (n === 5) {
      await p.waitForFunction(
        () =>
          agreement.visible &&
          agreement.hit &&
          agreement.ctx.getImageData(agreement.c.width / 2, agreement.c.height / 2, 1, 1).data[3] > 0,
      );
    }
    if (n === 1 || n === 3 || n === 5) await snap('deck' + n);
  }
  await p.keyboard.press('ArrowLeft');
  await wait(150);
  assert.equal(await get('current'), 6);
  await p.keyboard.press('Escape');
  assert(await get('!presenting'));
  await scroll('team');
  await click('#credits');
  assert(await get("document.querySelector('dialog').open"));
  const docs = await get(
    "[...new Set(Array.from(document.querySelectorAll('a[href$=\".pdf\"]'), a=>a.getAttribute('href')))].sort()",
  );
  assert.deepEqual(docs, ['assets/contributions.pdf', 'assets/paper.pdf', 'assets/slides.pdf']);
  await p.keyboard.press('Escape');
  const bad = await get(
    "[...document.querySelectorAll('a[href]')].filter(a=>a.hash&&!document.getElementById(a.hash.slice(1))).length",
  );
  assert.equal(bad, 0);
  for (const [w, h] of [
    [320, 650],
    [360, 780],
    [390, 844],
    [430, 932],
    [540, 820],
    [768, 1024],
    [960, 740],
    [1024, 768],
    [1280, 720],
    [1366, 768],
    [1536, 864],
    [1920, 1080],
    [2560, 1440],
  ]) {
    await sz(w, h);
    assert(await get('document.documentElement.scrollWidth<=innerWidth'), 'overflow ' + w);
    const clipped = await get(
      "[...document.querySelectorAll('.lab .tablist,.panel,.heroActions,.toolbar,.top')].filter(e=>e.scrollWidth>e.clientWidth+3).map(e=>e.className)",
    );
    assert.deepEqual(clipped, [], 'clipped controls at ' + w);
  }
  await sz(390, 844);
  await scroll('overview');
  await click('#menu');
  await click('nav a[href="#budget"]');
  assert(await get("!nav.classList.contains('expanded')"));
  await p.emulateMedia({ reducedMotion: 'reduce' });
  await p.reload();
  await wait(450);
  assert(await get('manualPause && video.paused'));
  assert.equal(errors.length, 0);
  console.log('Presentation, docs, 13 viewport widths, mobile menu and reduced motion passed');
}

const { chromium } = require('playwright'),
  path = require('path'),
  { pathToFileURL } = require('url');
const home = pathToFileURL(path.resolve(__dirname, '..', 'dist', 'index.html')).href;
(async () => {
  const browser = await chromium.launch({
    channel: process.env.BROWSER || 'chrome',
    headless: true,
    args: [...(process.env.CPU ? ['--disable-webgl'] : [])],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1366, height: 768 },
      deviceScaleFactor: 1,
      offline: true,
    });
    let errors = [];
    page.on('pageerror', (e) => {
      console.log('ERR', e.message, e.stack?.slice(0, 360));
      errors.push(e.message);
    });
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text().slice(0, 290));
    });
    page.setDefaultTimeout(10000);
    await page.goto(home);
    await page.waitForFunction(() => document.querySelector('video').currentTime > 0);
    await page.waitForTimeout(550);
    const snap = async (name) => {
      await page.waitForTimeout(240);
      if (process.env.SNAPSHOTS)
        await page.screenshot({ path: path.resolve(process.env.SNAPSHOTS, name + '.jpg'), quality: 88 });
    };
    const scroll = async (id) => {
      await page.evaluate(
        (id) => document.querySelector('#' + id).scrollIntoView({ behavior: 'instant', block: 'start' }),
        id,
      );
      await page.waitForTimeout(320);
    };
    const sz = async (width, height) => {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(180);
    };
    console.log(
      'ready',
      await page.evaluate(() => [
        document.title,
        document.querySelector('video').currentTime,
        document.documentElement.scrollWidth,
        document.fonts.check('32px Anton'),
        !!document.createElement('canvas').getContext('webgl2'),
      ]),
    );
    await snap('desktop');
    await validate({ page, sz, snap, scroll, errors });
    await page.close();

    // Start on a phone viewport. Resizing a loaded desktop video does not change its source.
    const phone = await browser.newPage({
      isMobile: true, hasTouch: true, offline: true, viewport: { width: 390, height: 844 },
    });
    phone.on('pageerror', (e) => errors.push(e.message));
    phone.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text());
    });
    phone.setDefaultTimeout(15000);
    await phone.goto(home);
    await phone.waitForFunction(() => document.getElementById('film').currentTime > 0);
    const film = await phone.locator('#film').evaluate((v) => [
      new URL(v.currentSrc).pathname.split('/').pop(), v.muted, v.loop, v.controls, v.playsInline,
    ]);
    assert.deepEqual(film, ['fire-mobile.mp4', true, true, false, true]);
    if (process.env.SNAPSHOTS) {
      await phone.screenshot({ path: path.resolve(process.env.SNAPSHOTS, 'mobile.jpg'), quality: 88 });
    }
    await phone.tap('#menu');
    await phone.tap('nav a[href="#agreement"]');
    await phone.waitForFunction(() => location.hash === '#agreement');
    assert.deepEqual(errors, []);
    console.log('Offline mobile video, inline playback, touch navigation and PDF links passed');
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e.stack);
  process.exitCode = 1;
});
