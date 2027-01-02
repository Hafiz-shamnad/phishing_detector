'use strict';
const $ = selector => document.querySelector(selector);
const AREAS = {
  sender: ['Sender', 'Who it is really from', 'M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM4.5 20c.8-3.8 3.7-5.5 7.5-5.500s6.7 1.7 7.5 5.5', 'sender'],
  links: ['Links', 'Where they really go', 'M10 14a4.5 4.5 0 0 0 6.5.3l3-3a4.5 4.5 0 0 0-6.4-6.400l-1.3 1.300M14 10a4.5 4.5 0 0 0-6.5-.3l-3 3a4.5 4.5 0 0 0 6.4 6.400l1.3-1.3', 'links'],
  requests: ['Requests', 'What it wants from you', 'M4 5h16v11H11l-4 4v-4H4zM12 8v3M12 13.200v.01', 'text'],
  attachments: ['Attachments', 'What the files can do', 'M19 11l-7.5 7.500a4.5 4.5 0 0 1-6.4-6.400L13 4.300a3 3 0 0 1 4.3 4.300l-7.8 7.700a1.5 1.5 0 0 1-2.1-2.100L14 7.5', 'sender'],
  wording: ['Wording', 'How it compares with known scams', 'M5 6h14M5 11h14M5 16h8', 'map'],
};
const LEVELS = { danger: 'Danger', careful: 'Careful', minor: 'Minor', good: 'Good', clear: 'Clear', none: 'None', unknown: 'Not included' };
const VERDICTS = { phishing: ['Looks like phishing', 'danger'], careful: ['Be careful', 'careful'], safe: ['No strong signs', 'clear'] };
const TACTICS = {
  details: ['Private details', 'M7 11V8a5 5 0 0 1 10 0v3M5 11h14v9H5zM12 14.500v2'], money: ['Money', 'M4 7h16v11H4zM12 15a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5'], threats: ['Threats', 'M12 4l9 16H3zM12 10v4M12 17v.01'],
  urgency: ['Rushing', 'M12 20a8 8 0 1 0 0-16 8 8 0 0 0 0 16M12 8v4l3 2'], rewards: ['Rewards', 'M4 10h16v10H4zM12 10v10M12 10c-7 0-4-7 0-2 4-5 7 2 0 2'], secrecy: ['Secrecy', 'M4 4l16 16M9.5 6A9 9 0 0 1 21 12a14 14 0 0 1-2.5 3.200M6 8a14 14 0 0 0-3 4c2 4 5.5 6 9 6a9 9 0 0 0 3.5-.7'],
};
const ADVICE = {
  phishing: [['Don’t open anything', 'Leave its links and files alone.', 'M5 5l14 14M19 5L5 19'], ['Don’t reply or pay', 'Any answer tells them your address works.', 'M4 6h16v12H4zM4 7l8 6 8-6'], ['Check another way', 'Call or use the app you already trust, not the contacts in this email.', 'M6 4h4l1.5 4.5-2 1.500a10 10 0 0 0 4.5 4.500l1.5-2L20 14v4a2 2 0 0 1-2 2A14 14 0 0 1 4 6a2 2 0 0 1 2-2'], ['Report it', 'Mark it as phishing. If you lost money in India, call 1930 at once.', 'M6 21V4h12l-3 4.5 3 4.500H6']],
  careful: [['Look at the sender', 'Is the full address the one you expect?', AREAS.sender[2]], ['Check before you click', 'Open the company’s site or app yourself.', AREAS.links[2]], ['Ask them another way', 'A short call settles most doubts.', 'M6 4h4l1.5 4.5-2 1.500a10 10 0 0 0 4.5 4.500l1.5-2L20 14v4a2 2 0 0 1-2 2A14 14 0 0 1 4 6a2 2 0 0 1 2-2'], ['Keep codes private', 'Never send passwords or one-time codes.', TACTICS.details[1]]],
  safe: [['Nothing stands out', 'It has no strong signs of phishing. That isn’t a guarantee.', 'M5 12.500l4.5 4.500L19 7.5'], ['Were you expecting it?', 'If not, take a closer look.', TACTICS.urgency[1]], ['Sign in yourself', 'Type the address or use the app.', AREAS.links[2]], ['Keep codes private', 'Never send passwords or one-time codes.', TACTICS.details[1]]],
};
const SVG = new Set(['svg', 'path', 'rect', 'circle', 'g', 'line', 'text', 'defs', 'linearGradient', 'stop']);
let data = null, field = null, picked = null;

// Text is always added as text, so nothing in an email can run here
function make(tag, attributes = {}, ...children) {
  const element = SVG.has(tag) ? document.createElementNS('http://www.w3.org/2000/svg', tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) name === 'on' ? element.addEventListener('click', value) : element.setAttribute(name, value);
  element.append(...children.filter(child => child !== null && child !== undefined));
  return element;
}
const icon = path => make('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' }, make('path', { d: path }));
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const state = level => make('span', { class: `state ${level}` }, LEVELS[level]);

// Heat map ------------------------------------------------------------------
const COLORS = [[0, 9, 20, 40], [.16, 13, 42, 62], [.3, 18, 84, 88], [.42, 30, 120, 84], [.53, 108, 168, 66], [.64, 232, 207, 66], [.75, 244, 160, 48], [.87, 228, 88, 44], [1, 184, 30, 48]];
const PALETTE = Array.from({ length: 27 }, (_, i) => {
  const t = i / 26, k = Math.max(1, COLORS.findIndex(c => c[0] >= t)), [a, b] = [COLORS[k - 1], COLORS[k]], f = (t - a[0]) / (b[0] - a[0]);
  return [1, 2, 3].map(n => a[n] + (b[n] - a[n]) * f);
});
const random = (x, y) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
function noise(x, y) {
  const a = Math.floor(x), b = Math.floor(y), u = (x - a) ** 2 * (3 - 2 * (x - a)), v = (y - b) ** 2 * (3 - 2 * (y - b));
  return (random(a, b) * (1 - u) + random(a + 1, b) * u) * (1 - v) + (random(a, b + 1) * (1 - u) + random(a + 1, b + 1) * u) * v;
}

/* Words run left to right, top to bottom, like the email. Height is the overall score, plus how much
   the words nearby push towards phishing, plus a peak at each warning sign. */
function layout(result, ratio) {
  const count = Math.max(1, result.words.length), columns = clamp(Math.round(Math.sqrt(count * 1.1 * ratio)), 4, 30), rows = Math.max(3, Math.ceil(count / columns));
  const place = i => [((i % columns) + .5) / columns * .88 + .06, (Math.floor(i / columns) + .5) / rows * .84 + .08];
  const wordAt = offset => { const i = result.words.findIndex(w => w[1] > offset); return i < 0 ? count - 1 : i; };
  const scale = result.words.reduce((sum, w) => sum + Math.abs(w[2]), 0) / count * 2.2 || 1;
  const points = result.words.map((w, i) => [...place(i), Math.tanh(w[2] / scale)]);
  const signs = result.signs.filter(s => s.start >= 0 && s.points > 0);
  const peaks = signs.map(s => [...place(Math.round((wordAt(s.start) + wordAt(Math.max(s.start, s.end - 1))) / 2)), clamp(.16 + s.points * .11, 0, .55)]);
  return { points, peaks, signs, base: .1 + result.score / 100 * .46 };
}
function heights(plan, size) {
  const grid = new Float32Array(size * size), near = 1 / (2 * .075 ** 2), wide = 1 / (2 * .085 ** 2);
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const x = i / (size - 1), y = j / (size - 1); let sum = 0, weight = .35, peak = 0;
    for (const [a, b, v] of plan.points) { const g = Math.exp(-((x - a) ** 2 + (y - b) ** 2) * near); sum += v * g; weight += g; }
    for (const [a, b, v] of plan.peaks) peak = Math.max(peak, v * Math.exp(-((x - a) ** 2 + (y - b) ** 2) * wide));
    grid[j * size + i] = plan.base + sum / weight * .34 + peak;
  }
  return grid;
}
function paint(canvas, plan) {
  const box = canvas.getBoundingClientRect(); if (!box.width) return;
  const quality = Math.min(devicePixelRatio || 1, 2, 1100 / box.width), W = canvas.width = Math.round(box.width * quality), H = canvas.height = Math.round(box.height * quality);
  const size = 56, grid = heights(plan, size), level = new Float32Array(W * H), context = canvas.getContext('2d'), image = context.createImageData(W, H), px = image.data;
  for (let y = 0, n = 0; y < H; y++) for (let x = 0; x < W; x++, n++) {
    const u = x / W * 6 * (W / H), v = y / H * 6, bend = noise(u * .9 + 3, v * .9 + 8) - .5, bend2 = noise(u * .9 + 31, v * .9 + 17) - .5;
    const gx = clamp(x / W + bend * .09, 0, .9999) * (size - 1), gy = clamp(y / H + bend2 * .09, 0, .9999) * (size - 1), a = gx | 0, b = gy | 0, f = gx - a, g = gy - b, k = b * size + a;
    const smooth = (grid[k] * (1 - f) + grid[k + 1] * f) * (1 - g) + (grid[k + size] * (1 - f) + grid[k + size + 1] * f) * g;
    level[n] = smooth + (noise(u * 2.1, v * 2.1) - .5) * .12 + (noise(u * 5.5, v * 5.5) - .5) * .055;
  }
  for (let y = 0, n = 0; y < H; y++) for (let x = 0; x < W; x++, n++) {
    const here = level[n], right = level[x < W - 1 ? n + 1 : n], down = level[y < H - 1 ? n + W : n], band = clamp(Math.floor(here * 26), 0, 26), color = PALETTE[band];
    const edge = band !== clamp(Math.floor(right * 26), 0, 26) || band !== clamp(Math.floor(down * 26), 0, 26), light = (edge ? .56 : 1) + clamp((here - down) * 9 + (here - right) * 6, -.16, .16);
    px[n * 4] = color[0] * light; px[n * 4 + 1] = color[1] * light; px[n * 4 + 2] = color[2] * light; px[n * 4 + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}
function drawMap() {
  const box = $('#map').getBoundingClientRect(); if (!box.width) return;
  field = layout(data, box.width / box.height);
  paint($('#terrain'), field);
  $('#terrain').setAttribute('aria-label', `Heat map of the email. ${plural(field.signs.length, 'warning sign')} marked.`);
  const placed = [], radius = 46;
  $('#callout').hidden = true;
  $('#pins').replaceChildren(...field.signs.slice(0, 12).map((sign, i) => {
    let x = field.peaks[i][0] * box.width, y = field.peaks[i][1] * box.height;
    for (let t = 1; t < 40 && placed.some(p => Math.hypot(p[0] - x, p[1] - y) < radius); t++) { x = clamp(field.peaks[i][0] * box.width + Math.cos(t * 2.4) * t * 6, 30, box.width - 30); y = clamp(field.peaks[i][1] * box.height + Math.sin(t * 2.4) * t * 6, 30, box.height - 62); }
    x = clamp(x, 30, box.width - 30); y = clamp(y, 30, box.height - 62); placed.push([x, y]);
    const pin = make('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': `${sign.name}: ${sign.detail}`, on: () => point(sign, x, y, pin) }, make('span', {}, icon(sign.tactic ? TACTICS[sign.tactic][1] : AREAS[sign.area][2])));
    pin.style.left = x + 'px'; pin.style.top = y + 'px';
    pin.addEventListener('mouseenter', () => point(sign, x, y, pin)); pin.addEventListener('focus', () => point(sign, x, y, pin));
    if (!i) setTimeout(() => pin.isConnected && !$('#pins [aria-pressed=true]') && point(sign, x, y, pin));
    return pin;
  }));
}
function point(sign, x, y, pin) {
  document.querySelectorAll('#pins button').forEach(other => other.setAttribute('aria-pressed', other === pin));
  const box = $('#map').getBoundingClientRect(), callout = $('#callout');
  callout.className = sign.level;
  callout.replaceChildren(make('b', {}, sign.name), sign.detail);
  callout.hidden = false;
  // Try the spots around the pin and take the one that covers the fewest others
  const w = callout.offsetWidth, h = callout.offsetHeight, pins = [...document.querySelectorAll('#pins button')].map(p => [parseFloat(p.style.left), parseFloat(p.style.top)]);
  const spots = [[x + 30, y - h / 2], [x - 30 - w, y - h / 2], [x - w / 2, y + 30], [x - w / 2, y - 30 - h], [x + 24, y + 24], [x - 24 - w, y + 24], [x + 24, y - 24 - h], [x - 24 - w, y - 24 - h]].map(([a, b]) => [clamp(a, 10, Math.max(10, box.width - w - 10)), clamp(b, 10, box.height - h - 52)]);
  const covers = ([a, b]) => pins.filter(([p, q]) => p > a - 20 && p < a + w + 20 && q > b - 20 && q < b + h + 20).length;
  const [left, top] = spots.reduce((best, spot) => covers(spot) < covers(best) ? spot : best);
  callout.style.left = left + 'px'; callout.style.top = top + 'px';
}

// Panels --------------------------------------------------------------------
function drawWave() {
  const svg = $('#wave'), W = svg.clientWidth || 280, H = svg.clientHeight || 92, words = data.words, n = Math.min(64, Math.max(12, words.length)), bars = Array(n).fill(0);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  words.forEach((w, i) => { bars[Math.floor(i / words.length * n)] += Math.max(0, w[2]); });
  data.signs.forEach(s => { if (s.start >= 0 && s.points > 0) { const i = words.findIndex(w => w[1] > s.start); if (i >= 0) bars[Math.floor(i / words.length * n)] += s.points * .25; } });
  const size = Math.max(3, Math.round(n * .3)), top = Math.max(...bars, .6); let best = 0, most = -1;
  for (let i = 0; i + size <= n; i++) { const sum = bars.slice(i, i + size).reduce((a, b) => a + b, 0); if (sum > most) { most = sum; best = i; } }
  const step = W / n, base = H - 26, edge = i => clamp(i * step, 8, W - 8), word = i => Math.max(1, Math.round(i / n * words.length)), risky = data.score >= 30;
  svg.replaceChildren(...bars.map((v, i) => make('rect', { x: i * step + step * .2, width: step * .6, y: base - 4 - v / top * (base - 22), height: 4 + v / top * (base - 22), rx: 1, fill: risky && i >= best && i < best + size ? '#ff8a3d' : '#5f6d6a' })),
    ...(risky ? [best, best + size].flatMap((i, k) => [make('line', { x1: edge(i), x2: edge(i), y1: 8, y2: base + 5, stroke: '#fff', 'stroke-dasharray': '2 3', 'stroke-width': 1 }), make('path', { d: `M${edge(i) - 4} 9l4-6 4 6z`, fill: '#fff' }), make('text', { x: clamp(edge(i), 24, W - 28), y: H - 5 }, `${k ? '' : 'word '}${word(i)}`)]) : []));
  svg.setAttribute('aria-label', risky ? `Most of the risk is between words ${word(best)} and ${word(best + size)}` : 'No part of the email stands out');
}
function stat(target, title, number, unit, share, note, level) {
  const fill = make('i'); fill.style.width = clamp(share) * 100 + '%';
  target.className = level; target.replaceChildren(title, make('div', {}, make('b', {}, String(number)), make('span', { class: 'unit' }, ` ${unit}`)), make('div', { class: 'meter' }, fill), make('small', {}, note));
}
function gauge(title, value, unit, note, level, colors) {
  const turn = 2 * Math.PI * 42, angle = value / 100 * 2 * Math.PI, id = 'ring-' + title.length;
  return make('div', { class: `gauge ${level}` }, make('svg', { viewBox: '0 0 110 110', 'aria-hidden': 'true' },
    make('defs', {}, make('linearGradient', { id, x1: 0, y1: 0, x2: 1, y2: 1 }, ...colors.map((c, i) => make('stop', { offset: i / (colors.length - 1), 'stop-color': c })))),
    make('circle', { cx: 55, cy: 55, r: 42, stroke: '#46524f', 'stroke-width': 5 }),
    make('circle', { cx: 55, cy: 55, r: 42, stroke: `url(#${id})`, 'stroke-width': 5, 'stroke-dasharray': `${turn * value / 100} ${turn}`, transform: 'rotate(-90 55 55)' }),
    make('line', { x1: 55, y1: 55, x2: 55 + Math.sin(angle) * 52, y2: 55 - Math.cos(angle) * 52, stroke: '#fff', 'stroke-width': 1.3, 'stroke-dasharray': '3 2' }), make('circle', { cx: 55, cy: 55, r: 3, fill: '#fff' })),
  make('p', {}, title), make('b', {}, String(value)), make('span', { class: 'unit' }, unit), make('small', {}, note));
}
function drawPanels() {
  const wordingLevel = data.areas.wording === 'minor' && data.wording < 50 ? 'clear' : data.areas.wording, [verdict, tone] = VERDICTS[data.verdict], bad = data.signs.filter(s => s.points > 0), serious = bad.filter(s => s.level === 'danger').length, risky = data.links.filter(l => l.points >= .9).length, up = data.words.filter(w => w[2] > .03).length;
  $('#verdict').textContent = verdict; $('#verdict').className = tone;
  $('#subject').textContent = data.subject || 'Pasted text';
  $('#count').textContent = bad.length; $('#count-of').textContent = bad.length === 1 ? 'sign found' : 'signs found';
  $('#serious').textContent = serious ? `${serious} serious` : bad.length ? 'None serious' : 'All clear'; $('#serious').className = serious ? 'danger' : bad.length ? 'minor' : 'clear';
  $('#bars').replaceChildren(...[...bad].reverse().map((s, i) => { const bar = make('i', { class: s.level }); bar.style.height = clamp(.16 + s.points / 5, .16, 1) * 100 + '%'; bar.style.animationDelay = i * 40 + 'ms'; return bar; }));
  $('#ends').hidden = bad.length < 2; $('#bars').hidden = !bad.length; $('#calm').hidden = !!bad.length;
  $('#calm-note').textContent = data.signs.some(s => s.name === 'Confirmed sender') ? 'The sender is confirmed, and no check found a problem.' : data.has_headers ? 'No check found a problem.' : 'No check found a problem in the text. Paste the headers to check the sender too.';
  stat($('#stat-links'), 'Links', data.links.length, data.links.length === 1 ? 'address' : 'addresses', data.links.length ? risky / data.links.length : 0, risky ? `${risky} risky` : data.links.length ? 'None risky' : 'No links', risky ? 'danger' : 'clear');
  stat($('#stat-words'), 'Risky words', up, `of ${data.words.length}`, up / Math.max(1, data.words.length), `${data.wording}% like known scams`, wordingLevel);
  const level = v => v >= 50 ? 'danger' : v >= 30 ? 'careful' : 'clear', colors = v => v >= 50 ? ['#ff4f5e', '#ff8a3d', '#ffc24a'] : v >= 30 ? ['#ffa043', '#f2d04a'] : ['#c5f7de', '#4fd69c'];
  $('#gauges').replaceChildren(gauge('Overall risk', data.score, '/100', { phishing: 'High', careful: 'Medium', safe: 'Low' }[data.verdict], level(data.score), colors(data.score)),
    gauge('Wording alone', data.wording, '%', data.verdict === 'safe' && data.wording >= 50 ? 'Like some scams, but the rest looks fine' : data.wording >= 50 ? 'Similar to known scams' : 'Unlike known scams', wordingLevel, data.verdict === 'safe' && data.wording >= 30 ? colors(40) : colors(data.wording)));
  $('#areas').replaceChildren(...Object.entries(AREAS).map(([key, [name, , path, view]]) => {
    const found = bad.filter(s => s.area === key), text = key === 'wording' ? `${data.wording}% like known scams` : found.length ? found[0].name : { none: key === 'links' ? 'No links' : 'No files', unknown: 'Paste the headers to check' }[data.areas[key]] || 'Nothing unusual';
    return make('li', {}, make('button', { type: 'button', on: () => { open(view); $(`#${view}`).focus({ preventScroll: true }); } }, make('span', { class: `icon ${key}` }, icon(path)), make('span', {}, make('b', {}, name), make('small', {}, text)), state(data.areas[key])));
  }));
  $('#auth').replaceChildren(...['spf', 'dkim', 'dmarc'].map(name => { const value = data.sender.results[name], good = value === 'pass'; return make('div', { class: !value ? 'unknown' : good ? 'clear' : value === 'none' ? 'careful' : 'danger' }, make('b', {}, !value ? 'No data' : good ? 'Passed' : value === 'none' ? 'Missing' : 'Failed'), make('span', {}, name.toUpperCase())); }));
}
function drawText() {
  const marks = data.signs.filter(s => s.start >= 0 && s.points >= 0 && s.end > s.start), cuts = new Set([0, data.text.length]);
  marks.forEach(s => { cuts.add(s.start); cuts.add(Math.min(s.end, data.text.length)); }); data.words.forEach(w => { if (Math.abs(w[2]) > .02) { cuts.add(w[0]); cuts.add(w[1]); } });
  const edges = [...cuts].filter(c => c <= data.text.length).sort((a, b) => a - b), top = Math.max(.12, ...data.words.map(w => Math.abs(w[2]))); let w = 0;
  $('#text').replaceChildren(...edges.slice(0, -1).map((a, i) => {
    const text = data.text.slice(a, edges[i + 1]); while (w < data.words.length && data.words[w][1] <= a) w++;
    const effect = data.words[w] && data.words[w][0] <= a ? data.words[w][2] : 0, sign = marks.find(s => s.start <= a && s.end > a);
    if (Math.abs(effect) <= .02 && !sign) return text;
    const mark = make('mark', sign ? { class: `sign ${sign.level}`, title: sign.name } : {}, text), strength = Math.round(clamp(Math.abs(effect) / top, .12, 1) * 62);
    mark.style.background = Math.abs(effect) <= .02 ? 'none' : `color-mix(in srgb, ${effect > 0 ? '#e5402f' : '#1f9d6b'} ${strength}%, transparent)`;
    return mark;
  }));
}
const item = (title, detail, level) => make('div', { class: 'item' }, make('b', {}, title), level ? state(level) : null, make('small', {}, detail));
function drawLists() {
  const level = p => p >= 2 ? 'danger' : p >= .9 ? 'careful' : p > 0 ? 'minor' : 'clear', s = data.sender, of = area => data.signs.filter(x => x.area === area);
  $('#links').replaceChildren(make('h2', {}, data.links.length ? 'Where the links really go' : 'This email has no links'), ...data.links.map(l => item(l.host, l.count > 1 ? `${l.detail}. Used ${l.count} times` : l.detail, level(l.points))));
  $('#sender').replaceChildren(make('h2', {}, 'Sender'), ...(s.address ? [item(s.name || s.address, s.name ? s.address : 'No name given'), ...(s.reply_to ? [item('Replies go to', s.reply_to)] : []), ...of('sender').map(x => item(x.name, x.detail, x.level))] : [item('No sender details', 'You pasted only the text. In Gmail, open the message, choose “Show original” and paste that here.', 'unknown')]),
    make('h2', {}, 'Files'), ...(data.attachments.length ? data.attachments.map(name => { const sign = of('attachments').find(x => x.detail.startsWith(name + ' ')); return item(name, sign ? sign.detail.slice(name.length + 1).replace(/^./, c => c.toUpperCase()) : 'Nothing unusual about this type', sign ? sign.level : 'clear'); }) : [item('No files', data.has_headers ? 'Nothing is attached' : 'Open the .eml file to check attachments')]));
}
function drawTactics() {
  const columns = 40, found = data.signs.filter(s => s.tactic), length = Math.max(1, data.text.length);
  $('#grid').replaceChildren(...Object.entries(TACTICS).map(([key, [name, path]]) => {
    const hits = found.filter(s => s.tactic === key), level = hits.length ? [...hits].sort((a, b) => b.points - a.points)[0].level : 'none', spots = hits.map(s => (s.start + s.end) / 2 / length);
    const dots = Array.from({ length: columns }, (_, i) => { const dot = make('i'), near = Math.max(0, ...spots.map(x => 1 - Math.abs(x * (columns - 1) - i) / 5)); if (near > 0) { dot.style.width = dot.style.height = 4 + near * 8 + 'px'; dot.style.background = `color-mix(in srgb, var(--tone) ${Math.round(35 + near * 65)}%, #56625f)`; } return dot; });
    const buttons = hits.slice(0, 6).map((s, i) => { const pin = make('button', { type: 'button', title: s.detail, 'aria-label': `${name}: ${s.detail}. Show in the email`, on: () => { open('text'); [...document.querySelectorAll('#text .sign')].find(m => m.title === s.name)?.scrollIntoView({ block: 'center', behavior: 'smooth' }); } }, icon(path)); pin.style.left = spots[i] * 100 + '%'; return pin; });
    return make('div', { class: `line ${level}${hits.length ? ' on' : ''}` }, make('span', {}, name), make('div', { class: 'dots' }, ...dots, ...buttons));
  }));
  $('#advice-note').textContent = { phishing: 'Treat this email as a scam.', careful: 'Something is off, or there isn’t enough to go on.', safe: 'A few habits that keep you safe.' }[data.verdict];
  $('#advice').className = VERDICTS[data.verdict][1];
  $('#advice').replaceChildren(...ADVICE[data.verdict].map(([title, text, path]) => make('div', {}, icon(path), make('b', {}, title), make('span', {}, text))));
}
function open(view) {
  for (const tab of document.querySelectorAll('[data-view]')) { const on = tab.dataset.view === view; tab.setAttribute('aria-selected', on); tab.tabIndex = on ? 0 : -1; $('#' + tab.dataset.view).hidden = !on; }
  if (view === 'map') drawMap();
}

// Checking --------------------------------------------------------------------
async function check() {
  const box = $('#email'), button = $('#form .main'), fail = text => { $('#error').textContent = text; $('#error').hidden = false; box.focus(); };
  $('#error').hidden = true;
  if (button.disabled) return;
  if (!box.value.trim()) return fail('Paste an email first.');
  button.disabled = true; button.textContent = 'Checking…';
  try {
    const response = await fetch('/api/check', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-CSRFToken': $('[name=csrfmiddlewaretoken]').value }, body: JSON.stringify({ email: box.value }) });
    if (!response.ok) return fail(response.status === 413 || response.status === 400 && box.value.trim() ? 'That email is too large to check. Try it without its attachments.' : 'Couldn’t check it. Reload the page and try again.');
    data = await response.json();
    $('#form').hidden = true; $('#result').hidden = false; $('#result').classList.remove('fresh'); void $('#result').offsetWidth; $('#result').classList.add('fresh');
    drawPanels(); drawText(); drawLists(); drawTactics(); drawWave(); open('map'); scrollTo(0, 0);
  } catch { fail('Couldn’t reach TrustGrid. Make sure it is still running.'); } finally { button.disabled = false; button.textContent = 'Check email'; }
}
function backdrop() { paint($('#backdrop'), { points: [], peaks: [[.2, .12, .42], [.75, .05, .5], [.5, .2, .36], [.85, .55, .25], [.1, .6, .14]], base: .3 }); }
function route() {
  const view = ['signs', 'accuracy'].find(name => location.hash === '#' + name) || 'check';
  for (const name of ['check', 'signs', 'accuracy']) $('#view-' + name).hidden = name !== view;
  document.querySelectorAll('.tool').forEach(link => link.getAttribute('href') === '#' + view ? link.setAttribute('aria-current', 'page') : link.removeAttribute('aria-current'));
  if (view === 'check') redraw();
  scrollTo(0, 0);
}
function redraw() { if (!$('#form').hidden) backdrop(); else if (data) { drawWave(); if (!$('#map').hidden) drawMap(); } }
function odds() {
  const d = $('#view-accuracy').dataset, rate = +$('#rate').value / 100, real = rate * d.caught / d.phishing, wrong = (1 - rate) * d.false / d.safe, right = Math.round(real / (real + wrong) * 100);
  $('#rate-now').textContent = $('#rate').value; $('#right').textContent = right;
  $('#people').replaceChildren(...Array.from({ length: 100 }, (_, i) => make('i', i < right ? { class: 'real' } : {})));
}

$('#looks').append(...Object.entries(AREAS).map(([key, [name, text, path]]) => make('li', {}, make('span', { class: `icon ${key}` }, icon(path)), make('div', {}, make('b', {}, name), make('small', {}, text)))));
$('#form').addEventListener('submit', event => { event.preventDefault(); check(); });
$('#email').addEventListener('keydown', event => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) check(); });
const samples = JSON.parse($('#samples').textContent);
document.querySelectorAll('.sample').forEach(button => button.addEventListener('click', () => { $('#email').value = samples[button.dataset.sample]; check(); }));
$('#file').addEventListener('change', async event => {
  const file = event.target.files[0]; event.target.value = ''; if (!file) return;
  if (file.size > 10e6) { $('#error').textContent = 'That file is larger than 10 MB.'; $('#error').hidden = false; return; }
  $('#email').value = await file.text(); check();
});
$('#again').addEventListener('click', () => { data = null; $('#result').hidden = true; $('#form').hidden = false; $('#email').value = ''; backdrop(); $('#email').focus(); });
const tabs = [...document.querySelectorAll('[data-view]')];
tabs.forEach((tab, i) => { tab.addEventListener('click', () => open(tab.dataset.view)); tab.addEventListener('keydown', event => { const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key]; if (move) { const next = tabs[(i + move + tabs.length) % tabs.length]; open(next.dataset.view); next.focus(); } }); });
let wait; addEventListener('resize', () => { clearTimeout(wait); wait = setTimeout(redraw, 120); });
addEventListener('hashchange', route);
$('#rate').addEventListener('input', odds);
odds(); route();
