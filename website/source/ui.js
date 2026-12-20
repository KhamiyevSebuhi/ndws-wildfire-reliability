'use strict';
const $ = (s, el = document) => el.querySelector(s),
  $$ = (s, el = document) => [...el.querySelectorAll(s)];
const clamp = (v, a, b) => Math.max(a, Math.min(v, b)),
  fixed = (n, d = 4) => Number(n).toFixed(d),
  num = (n) => n.toLocaleString('en-US', { maximumFractionDigits: 2 }),
  pct = (n, d = 2) => fixed(n * 100, d) + '%';
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const icons = {
  down: 'M12 3v18m-7-7 7 7 7-7',
  up: 'M12 21V3m-7 7 7-7 7 7',
  upRight: 'M5 19 19 5M6 5h13v13',
  doc: 'M6 2h8l5 5v15H5V2h1m7 0v6h6M8 12h8m-8 4h6',
  left: 'm15 6-6 6 6 6',
  right: 'm9 6 6 6-6 6',
  menu: 'M3 7h18M3 16h18',
  close: 'M5 5l14 14M5 19 19 5',
  info: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 16v-5m0-3h.01',
  present: 'M3 5h18v12H3zM2 3h20M12 17v5m-4-1 4-3 4 3M10 8l4 2.5L10 13Z',
  mouse: 'M5 9a7 7 0 1 1 14 0v6a7 7 0 1 1-14 0zM12 7v4',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  reset: 'M3 10a9 9 0 1 1 1 6M3 4v6h6',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6',
  expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  shrink: 'M9 3v6H3m12-6v6h6m0 6h-6v6m-6 0v-6H3',
  rotate: 'M3 14c-3-6 18-8 19-2 .5 4-8 5-15 4m3-3-4 3 4 3M12 4v3m0 11v3',
  eye: 'M2 12q10-16 20 0-10 16-20 0zm13 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  pause: 'M7 4h3v16H7zm7 0h3v16h-3z',
  play: 'M6 3v18l14-9z',
  git: 'M12 .7a11.5 11.5 0 0 0-3.63 22.41c.58.1.79-.25.79-.56l-.02-2.15c-3.2.7-3.88-1.36-3.88-1.36-.52-1.33-1.28-1.68-1.28-1.68-1.04-.71.08-.7.08-.7 1.16.08 1.77 1.2 1.77 1.2 1.03 1.76 2.7 1.25 3.36.95.1-.74.4-1.25.73-1.53-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.17 1.18A11 11 0 0 1 12 6.23a11 11 0 0 1 2.89.38c2.2-1.49 3.16-1.18 3.16-1.18.63 1.59.23 2.77.11 3.06.74.81 1.19 1.84 1.19 3.1 0 4.42-2.7 5.39-5.26 5.68.41.36.78 1.06.78 2.14l-.01 3.14c0 .31.21.67.79.56A11.5 11.5 0 0 0 12 .7Z',
};
const icon = (name) =>
  '<svg aria-hidden="true" viewBox="0 0 24 24" ' +
  (['pause', 'play', 'git'].includes(name)
    ? 'fill="currentColor"'
    : 'fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"') +
  '><path d="' +
  icons[name] +
  '"/></svg>';
function notify(s) {
  const el = $('#notice');
  el.innerText = s;
  el.style.display = 'block';
  clearTimeout(el.timer);
  el.timer = setTimeout(() => (el.style.display = 'none'), 3200);
}
function dialog(title, body) {
  $('#dialog h3').innerText = title;
  $('#message').innerHTML = body;
  $('#dialog').showModal();
}
function btn(name, label, cls = 'icon') {
  return (
    '<button type="button" class="' +
    cls +
    '" aria-label="' +
    label +
    '" title="' +
    label +
    '" data-tool="' +
    name +
    '">' +
    icon(name) +
    '</button>'
  );
}
$$('[data-ic]').forEach((el) => (el.innerHTML = icon(el.dataset.ic)));
$('#dialog button').onclick = () => $('#dialog').close();
$('#dialog').onclick = (e) => {
  if (e.target === $('#dialog')) e.target.close();
};
// The hosted study follows main. The downloaded study keeps working offline.
const paperLinks = $$('a[data-paper]');
if (location.protocol === 'file:') {
  paperLinks.forEach((link) => link.setAttribute('href', 'assets/paper.pdf'));
}
const paperHref = paperLinks[0].getAttribute('href');
$('#credits').onclick = () =>
  dialog(
    'Sources & credits',
    '<p><strong>Research</strong><br>Deep Learning, Cohort II, 2026 · AI Academy. The team’s <a target="_blank" rel="noopener" href="' + paperHref + '">paper</a> describes the Next Day Wildfire Spread dataset (Huot et al.), FireComp and the model comparisons.</p><p><strong>Data</strong><br>Official NDWS test set · 1,689 tiles · 6,727,699 known pixels. Proximity U-Net f3de413, four-model study be5aeaa and GPU timings c6fa044. We excluded 463 tiles linked to the validation assessment set, leaving 789 validation tiles for fitting. These maps are retrospective examples at 1 km resolution. They do not show live fire conditions.</p><p><strong>Media</strong><br><a href="https://www.pexels.com/video/wildfire-on-the-mountain-7543653/" target="_blank" rel="noopener">Wildfire on the Mountain</a> by Arnav Kainthola on Pexels. The opening footage is illustrative and separate from the study areas. Academy logo from the team presentation.</p><p><strong>Graphics</strong><br>Three.js · Inter, Anton, Space Grotesk and IBM Plex Mono. Use drag to rotate, Shift + drag to pan, or the toolbar to zoom, reset and download a view.</p>',
  );
const nav = $('#nav'),
  deck = $('#deck'),
  sections = $$('main section,footer');
let current = 0,
  presenting = false,
  previousNav = '';
function menu(open) {
  nav.classList.toggle('expanded', open);
  $('#menu').setAttribute('aria-expanded', open);
  $('#menu').innerHTML = icon(open ? 'close' : 'menu');
}
$('#menu').onclick = () => menu(!nav.classList.contains('expanded'));
$$('nav a,.brand').forEach((el) => el.addEventListener('click', () => menu(false)));
function onScroll() {
  nav.classList.toggle('solid', scrollY > 36);
  current = sections.reduce(
    (last, el, i) => (el.getBoundingClientRect().top < innerHeight * 0.37 ? i : last),
    0,
  );
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 2) current = sections.length - 1;
  const name = sections[current].id,
    id = name === 'team' ? 'findings' : name;
  if (previousNav !== name) {
    $$('nav a').forEach((el) => {
      let yes = el.hash === '#' + id;
      el.classList.toggle('current', yes);
      if (yes) el.setAttribute('aria-current', 'location');
      else el.removeAttribute('aria-current');
    });
    $('#deck span').textContent = current + 1 + ' / ' + sections.length;
    previousNav = name;
  }
}
addEventListener('scroll', onScroll, { passive: true });
onScroll();
const go = (n) =>
  sections[clamp(n, 0, sections.length - 1)].scrollIntoView({
    block: 'start',
    behavior: presenting ? 'instant' : 'auto',
  });
function present(value) {
  const i = current;
  presenting = value;
  document.body.classList.toggle('presenting', value);
  deck.hidden = !value;
  $('#present').setAttribute('aria-pressed', value);
  menu(false);
  go(i);
  if (value) notify('← → to navigate  ·  Esc to exit');
  else $('#notice').style.display = 'none';
}
$('#present').onclick = () => present(!presenting);
$('#deck').onclick = (e) => {
  const action = e.target.closest('button')?.dataset.ic;
  if (action === 'close') present(false);
  else if (action) go(current + (action === 'left' ? -1 : 1));
};
addEventListener('keydown', (e) => {
  if ($('#dialog').open) return;
  if (e.key === 'Escape') {
    if ($('.lab.full')) {
      $('.lab.full [data-tool="expand"]').click();
      return;
    }
    if (presenting) present(false);
    menu(false);
    return;
  }
  if (e.altKey || e.metaKey || e.ctrlKey || e.target.closest('select,input,canvas,[role=slider]')) return;
  if (e.key.toLowerCase() === 'p' && !$('.lab.full')) present(!presenting);
  if (presenting && !$('.lab.full') && ['ArrowRight', 'ArrowLeft'].includes(e.key)) {
    e.preventDefault();
    go(current + (e.key === 'ArrowLeft' ? -1 : 1));
  }
});
const video = $('#film'),
  playButton = $('#pause'),
  sparks = $('#sparks'),
  brush = sparks.getContext('2d');
let manualPause = reduce.matches,
  heroVisible = true,
  videoFrame = 0;
function playFilm() {
  if (manualPause || !heroVisible || document.hidden) {
    video.pause();
    return;
  }
  video.play().catch(() => {
    if (video.paused) updateFilm();
  });
}
function updateFilm() {
  playButton.innerHTML = icon(video.paused ? 'play' : 'pause');
  playButton.setAttribute('aria-label', video.paused ? 'Play video' : 'Pause video');
  cancelAnimationFrame(videoFrame);
  if (!video.paused) videoFrame = requestAnimationFrame(paintFilm);
}
playButton.onclick = () => {
  manualPause = !video.paused;
  playFilm();
};
video.onplay = video.onpause = updateFilm;
const particles = Array.from({ length: 58 }, () => [Math.random(), Math.random(), Math.random()]);
let lastFilm = 0;
function paintFilm(now) {
  if (video.paused) return;
  videoFrame = requestAnimationFrame(paintFilm);
  if (now - lastFilm < 42) return;
  lastFilm = now;
  if (reduce.matches) return;
  const w = sparks.width,
    h = sparks.height;
  brush.clearRect(0, 0, w, h);
  for (const [a, b, c] of particles) {
    const f = (a + now * (0.00006 + 0.00008 * c)) % 1;
    const x = (0.32 + b * 0.78 - 0.14 * f) * w + Math.sin(f * 9 + a * 44) * 15,
      y = (1.1 - f * 0.89) * h;
    brush.fillStyle = 'rgba(255,' + Math.round(105 + c * 82) + ',51,' + 0.8 * c * Math.sin(f * Math.PI) + ')';
    brush.beginPath();
    brush.ellipse(x, y, 0.34 + c * 0.65, 0.7 + 1.6 * c, 0.48, 0, Math.PI * 2);
    brush.fill();
  }
}
new ResizeObserver(() => {
  sparks.width = sparks.clientWidth;
  sparks.height = sparks.clientHeight;
}).observe(sparks);
new IntersectionObserver(([v]) => {
  heroVisible = v.isIntersecting;
  playFilm();
}).observe($('.hero'));
document.addEventListener('visibilitychange', playFilm);
playFilm();
$('#scale').innerHTML = [
  [14979, 'Training tiles'],
  [1877, 'Validation tiles'],
  [1689, 'Test tiles'],
  [12, 'Input layers'],
]
  .map(
    ([n, label]) => '<div><strong data-n="' + n + '">' + num(n) + '</strong><span>' + label + '</span></div>',
  )
  .join('');
const dotCanvas = document.createElement('canvas');
dotCanvas.width = 400;
dotCanvas.height = 160;
$('#dots').append(dotCanvas);
const dot = dotCanvas.getContext('2d');
const countObs = new IntersectionObserver(([e]) => {
  if (!e.isIntersecting) return;
  countObs.disconnect();
  const t0 = performance.now();
  function count(t) {
    const f = reduce.matches ? 1 : clamp((t - t0) / 1000, 0, 1);
    $$('#scale strong').forEach((el) => (el.textContent = num(Math.round(+el.dataset.n * (1 - (1 - f) ** 3)))));
    dot.clearRect(0, 0, 400, 160);
    for (let j = 0; j < 1000 * f; j++) {
      dot.beginPath();
      dot.arc((j % 50) * 8 + 4, Math.floor(j / 50) * 8 + 4, 2.25, 0, 6.29);
      dot.fillStyle = (j * 379) % 1000 < 11 ? '#ff692e' : '#53555d';
      dot.fill();
    }
    if (f < 1) requestAnimationFrame(count);
  }
  requestAnimationFrame(count);
});
countObs.observe($('#scale'));
