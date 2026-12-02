// Space Data Centre Explorer: the interface. All calculations happen in the
// Python model (spacedc), which runs in a Web Worker via Pyodide.

(function () {

  // ==================================================================
  // Talking to the Python model
  // ==================================================================

  const worker = new Worker('web/worker.js');
  const pending = new Map();
  let nextId = 1;

  worker.onmessage = ({ data }) => {
    if (data.progress) { setStatus(data.progress + ' (first visit downloads about 10 MB)'); return; }
    const p = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) p.reject(new Error(data.error)); else p.resolve(data.result);
  };

  const py = (cmd, ...args) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, cmd, args });
  });

  // ==================================================================
  // Formatting and parsing numbers
  // ==================================================================

  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

  // 3 significant figures; standard form (a × 10ⁿ) when very large or small
  function fmt(x) {
    if (x === null || x === undefined || !Number.isFinite(x)) return String(x);
    const a = Math.abs(x);
    if (a !== 0 && (a >= 1e4 || a < 1e-2)) {
      const [m, e] = x.toExponential(2).split('e');
      const mant = String(Number(m));
      const pow = '10' + String(Number(e)).replace(/./g, (c) => SUP[c]);
      return mant === '1' ? pow : mant === '-1' ? '−' + pow : `${mant} × ${pow}`;
    }
    return String(Number(x.toPrecision(3)));
  }

  // Editable text for an input box
  function fmtInput(x) {
    if (!Number.isFinite(x)) return '';
    const a = Math.abs(x);
    return a !== 0 && (a >= 1e4 || a < 1e-2)
      ? Number(x.toPrecision(4)).toExponential().replace('e+', 'e')
      : String(Number(x.toPrecision(4)));
  }

  // Accepts 3e11, 3E11, 300000000000, 300,000,000,000, 3x10^11, 3×10^11, 10^11
  function parseNumber(text) {
    let t = String(text).trim().replace(/[\s,_]/g, '').replace(/−/g, '-');
    t = t.replace(/^(-?)10\^/, '$11e').replace(/[x×*]10\^/i, 'e');
    return t === '' ? NaN : Number(t);
  }

  const withUnit = (label, unit) => (unit ? `${label} (${unit})` : label);
  const unitOf = (name) => ((VARS[name] || {}).unit || '');
  const unitHTML = (name) => (unitOf(name) ? ` <span class="unit">(${unitOf(name)})</span>` : '');

  // ==================================================================
  // Catalogue: parameters, variables, groups, normalisers, series
  // ==================================================================

  let CAT = null;        // from spacedc.web.catalogue()
  let VARS = {};         // name -> {label, unit, description, input}
  let PRESETS = [];      // from config/views.yaml

  const label = (name) => (VARS[name] || CAT.series[name] || { label: name }).label;
  const groupLabel = (path) => CAT.groups[path] || path.split('.').pop().replace(/_/g, ' ');
  // Where a variable sits in the website's folders (cost inputs live under Economics)
  const folderOf = (name) => ((VARS[name] || {}).folder || name).split('.');

  // ==================================================================
  // Info popover (ⓘ buttons)
  // ==================================================================

  const popover = document.createElement('div');
  popover.id = 'info-popover';
  popover.hidden = true;
  document.body.append(popover);

  function showPopover(html, anchor) {
    popover.innerHTML = html;
    popover.hidden = false;
    const r = anchor.getBoundingClientRect();
    popover.style.left = Math.max(8, Math.min(r.left, innerWidth - popover.offsetWidth - 8)) + 'px';
    const below = r.bottom + 6 + popover.offsetHeight < innerHeight;
    popover.style.top = (below ? r.bottom + 6 : r.top - popover.offsetHeight - 6) + 'px';
  }

  function infoHTML(name) {
    const v = VARS[name];
    if (!v) return `<strong>${label(name)}</strong>`;
    return `<strong style="color:${v.input ? '#1a7f37' : '#1f5fae'}">${v.label}</strong><p>${v.description || ''}</p>`
      + `<p class="code">${v.unit ? v.unit + ' · ' : ''}code: <code>${name}</code></p>`;
  }

  function infoButton(getName) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'info';
    b.textContent = 'ⓘ';
    b.title = 'What is this?';
    b.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const name = typeof getName === 'function' ? getName() : getName;
      if (!popover.hidden && popover.dataset.anchor === b.dataset.uid) { popover.hidden = true; return; }
      showPopover(infoHTML(name), b);
      popover.dataset.anchor = b.dataset.uid;
    });
    b.dataset.uid = String(Math.random());
    return b;
  }

  document.addEventListener('click', (e) => { if (!popover.contains(e.target)) popover.hidden = true; });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') popover.hidden = true; });
  document.addEventListener('scroll', () => { popover.hidden = true; }, true);

  // ==================================================================
  // Settings: every input is fixed or sampled from a range
  // ==================================================================

  // {name, mode: 'range' | 'normal' | 'fixed', value, min, max, scale, mean, sd, bounds}
  let params = [];
  let seed = 1;
  const openKeys = new Set();

  const midpoint = (p) => (p.scale === 'log' ? Math.sqrt(p.min * p.max) : (p.min + p.max) / 2);

  function resetParams() {
    params = CAT.parameters.filter((p) => !p.name.startsWith('simulation.')).map((p) => {
      const q = { name: p.name, bounds: p.bounds, scale: p.scale || 'lin', advanced: !!p.advanced };
      if ('value' in p) return Object.assign(q, { mode: 'fixed', value: p.value, min: p.value, max: p.value,
                                                  mean: p.value, sd: 0 });
      if (p.distribution === 'normal') {
        return Object.assign(q, { mode: 'normal', mean: p.range[0], sd: p.range[1], value: p.range[0],
                                  min: p.range[0] - 2 * p.range[1], max: p.range[0] + 2 * p.range[1] });
      }
      Object.assign(q, { mode: 'range', min: p.range[0], max: p.range[1] });
      q.value = q.mean = midpoint(q);
      q.sd = (q.max - q.min) / 4;
      return q;
    });
  }
  const paramByName = (name) => params.find((p) => p.name === name);

  function paramError(p) {
    if (p.mode === 'fixed') return Number.isFinite(p.value) ? '' : 'Enter a value';
    if (p.mode === 'normal') {
      if (!(Number.isFinite(p.mean) && Number.isFinite(p.sd))) return 'Enter mean and standard deviation';
      return p.sd < 0 ? 'Standard deviation must be ≥ 0' : '';
    }
    if (!(Number.isFinite(p.min) && Number.isFinite(p.max))) return 'Enter min and max';
    if (p.min > p.max) return 'Min is above max';
    if (p.scale === 'log' && p.min <= 0) return 'Log scale needs min > 0';
    return '';
  }

  function override(p) {
    if (p.mode === 'fixed') return { value: p.value };
    const o = p.mode === 'normal'
      ? { distribution: 'normal', range: [p.mean, p.sd] }
      : { range: [p.min, p.max], scale: p.scale };
    if (p.bounds) o.bounds = p.bounds;
    return o;
  }
  const overrides = () => Object.fromEntries(params.map((p) => [p.name, override(p)]));

  function collapsible(key, summaryHTML, className) {
    const d = document.createElement('details');
    d.className = className;
    d.open = openKeys.has(key);
    d.addEventListener('toggle', () => { if (d.open) openKeys.add(key); else openKeys.delete(key); });
    const s = document.createElement('summary');
    s.innerHTML = summaryHTML;
    d.append(s);
    return d;
  }

  const summaryText = (p) => (p.mode === 'fixed' ? `= ${fmt(p.value)}`
    : p.mode === 'normal' ? `${fmt(p.mean)} ± ${fmt(p.sd)}` : `${fmt(p.min)} – ${fmt(p.max)}`);

  function paramRow(p) {
    const error = paramError(p);
    const row = collapsible('param:' + p.name,
      `<span class="name" title="${withUnit(label(p.name), unitOf(p.name))}">${label(p.name)}${unitHTML(p.name)}</span>`
      + `<span class="count">${summaryText(p)}</span>`, 'param' + (error ? ' error' : ''));
    row.querySelector('summary').append(infoButton(p.name));

    const form = document.createElement('div');
    form.className = 'param-form';

    const field = (text, key) => {
      const wrap = document.createElement('label');
      wrap.className = 'field';
      const input = document.createElement('input');
      input.setAttribute('aria-label', text);
      input.placeholder = text.toLowerCase();
      input.value = fmtInput(p[key]);
      input.title = `${text}: e.g. 3e11, 3x10^11 or 300000000000`;
      input.addEventListener('change', () => {
        const x = parseNumber(input.value);
        if (!Number.isFinite(x)) {
          input.setCustomValidity('Enter a number, e.g. 3e11, 3x10^11 or 300000');
          input.reportValidity();
          return;
        }
        input.setCustomValidity('');
        p[key] = x;
        settingsChanged();
      });
      wrap.append(input);
      return wrap;
    };

    const mode = document.createElement('select');
    mode.className = 'mode';
    mode.title = 'Uniform: sample between min and max. Normal: mean ± standard deviation. Fixed: one value.';
    mode.add(new Option('Uniform', 'range'));
    mode.add(new Option('Normal', 'normal'));
    mode.add(new Option('Fixed', 'fixed'));
    mode.value = p.mode;
    mode.addEventListener('change', () => {
      // Carry the centre across when switching
      const centre = p.mode === 'fixed' ? p.value : p.mode === 'normal' ? p.mean : midpoint(p);
      if (mode.value === 'fixed') p.value = centre;
      if (mode.value === 'normal') {
        p.mean = centre;
        if (p.mode === 'range') p.sd = (p.max - p.min) / 4;
      }
      if (mode.value === 'range' && p.mode !== 'range') {
        p.min = p.mode === 'normal' ? p.mean - 2 * p.sd : p.value;
        p.max = p.mode === 'normal' ? p.mean + 2 * p.sd : p.value;
        if (p.scale === 'log' && p.min <= 0) p.scale = 'lin';
      }
      p.mode = mode.value;
      settingsChanged();
    });
    form.append(mode);

    if (p.mode === 'fixed') {
      form.append(field('Value', 'value'));
    } else if (p.mode === 'normal') {
      const pm = Object.assign(document.createElement('span'), { className: 'dash', textContent: '±' });
      form.append(field('Mean', 'mean'), pm, field('SD', 'sd'));
    } else {
      const dash = Object.assign(document.createElement('span'), { className: 'dash', textContent: '–' });
      const scale = document.createElement('select');
      scale.className = 'scale';
      scale.title = 'Sampling: lin = uniform, log = log-uniform (for values spanning orders of magnitude)';
      scale.add(new Option('lin', 'lin'));
      scale.add(new Option('log', 'log'));
      scale.value = p.scale;
      scale.addEventListener('change', () => { p.scale = scale.value; settingsChanged(); });
      form.append(field('Min', 'min'), dash, field('Max', 'max'), scale);
    }
    row.append(form);
    if (error) row.insertAdjacentHTML('beforeend', `<p class="param-error">${error}</p>`);
    return row;
  }

  // Nested folders from the parameter names, e.g. spacecraft > solar > area
  function renderSettings() {
    const root = document.getElementById('parameters');
    root.innerHTML = '';
    const nodes = new Map();
    for (const p of params) {
      // Advanced parameters sit in an 'Advanced' folder inside their group
      const folder = folderOf(p.name);
      const parts = p.advanced ? [...folder.slice(0, -1), '_advanced', folder[folder.length - 1]] : folder;
      let parent = root;
      for (let i = 1; i < parts.length; i++) {
        const path = parts.slice(0, i).join('.');
        if (!nodes.has(path)) {
          const name = parts[i - 1] === '_advanced' ? 'Advanced' : groupLabel(path);
          const d = collapsible('folder:' + path, name, 'folder' + (parts[i - 1] === '_advanced' ? ' advanced' : ''));
          parent.append(d);
          nodes.set(path, d);
        }
        parent = nodes.get(path);
      }
      const firstSub = [...parent.children].find((c) => c.classList && c.classList.contains('folder'));
      parent.insertBefore(paramRow(p), firstSub || null);
    }
  }

  function settingsChanged() {
    renderSettings();
    scheduleRun();
  }

  // ==================================================================
  // Variable menus: folders open sideways (desktop) or downwards (phones)
  // ==================================================================

  const PHONE = window.matchMedia('(max-width: 800px)').matches;
  const TOUCH = window.matchMedia('(hover: none)').matches;

  function variableTree() {
    const tree = { children: new Map(), vars: [] };
    for (const name of Object.keys(VARS)) {
      const parts = folderOf(name);
      let node = tree;
      for (let i = 1; i < parts.length; i++) {
        const path = parts.slice(0, i).join('.');
        if (!node.children.has(path)) node.children.set(path, { children: new Map(), vars: [] });
        node = node.children.get(path);
      }
      node.vars.push(name);
    }
    return tree;
  }

  // A button showing the chosen variable; picking one calls onPick(name)
  function cascadeMenu(allowNone, getValue, onPick) {
    const root = document.createElement('div');
    root.className = 'cascade';
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'cascade-button';
    root.append(button);

    const refresh = () => {
      const v = getValue();
      button.textContent = v ? withUnit(label(v), unitOf(v)) : '— none —';
      button.title = v || '';
      button.classList.toggle('is-input', !!(VARS[v] || {}).input);
    };

    const close = () => {
      root.classList.remove('open');
      root.querySelectorAll('li.open').forEach((li) => li.classList.remove('open'));
    };
    const pick = (v) => { close(); onPick(v); refresh(); };

    // Place a menu as a fixed box fully inside the window: beside its anchor
    // (or below the button), moved up/left if needed, never taller than the
    // window, scrolling inside when it is long.
    function place(menuEl, anchor, beside) {
      if (PHONE) return;
      const a = anchor.getBoundingClientRect();
      menuEl.style.position = 'fixed';
      menuEl.style.margin = '0';
      menuEl.style.maxHeight = (innerHeight - 16) + 'px';
      menuEl.style.overflowY = 'auto';
      menuEl.style.left = '0px';
      menuEl.style.top = '0px';
      const w = menuEl.offsetWidth, h = Math.min(menuEl.scrollHeight, innerHeight - 16);
      let left = beside ? a.right + 2 : a.left;
      if (beside && left + w > innerWidth - 8) left = a.left - w - 2;    // open to the left instead
      left = Math.max(8, Math.min(left, innerWidth - w - 8));
      let top = beside ? a.top - 4 : a.bottom + 2;
      top = Math.max(8, Math.min(top, innerHeight - h - 8));
      menuEl.style.left = left + 'px';
      menuEl.style.top = top + 'px';
    }

    function flip(li) {
      const sub = li.querySelector(':scope > .cascade-menu');
      if (li.classList.contains('open')) place(sub, li, true);
    }

    function menu(node, top) {
      const ul = document.createElement('ul');
      ul.className = 'cascade-menu' + (node.children.size ? '' : ' leaves');
      if (top) {
        ul.insertAdjacentHTML('beforeend', '<li class="key"><span class="dot input"></span>Input you set'
          + '<span class="dot result"></span>Calculated result</li>');
        if (allowNone) {
          const li = Object.assign(document.createElement('li'), { className: 'item', textContent: '— none —' });
          li.addEventListener('click', (e) => { e.stopPropagation(); pick(''); });
          ul.append(li);
        }
      }
      for (const [path, child] of node.children) {
        const li = document.createElement('li');
        li.className = 'folder';
        li.innerHTML = `<span>${groupLabel(path)}</span>`;
        li.append(menu(child, false));
        li.addEventListener('mouseenter', () => {
          if (TOUCH) return;
          [...ul.children].forEach((x) => x !== li && x.classList.remove('open'));
          li.classList.add('open');
          flip(li);
        });
        li.firstChild.addEventListener('click', (e) => {
          e.stopPropagation();
          li.classList.toggle('open');
          flip(li);
        });
        ul.append(li);
      }
      for (const name of node.vars) {
        const v = VARS[name];
        const li = document.createElement('li');
        li.className = 'item ' + (v.input ? 'input' : 'result');
        li.innerHTML = `<span class="dot ${v.input ? 'input' : 'result'}"></span>`;
        li.append(v.label);
        if (v.unit) li.insertAdjacentHTML('beforeend', unitHTML(name));
        li.title = v.description || '';
        li.addEventListener('click', (e) => { e.stopPropagation(); pick(name); });
        ul.append(li);
      }
      return ul;
    }

    root.append(menu(variableTree(), true));
    button.addEventListener('click', (e) => {
      e.stopPropagation();
      const opening = !root.classList.contains('open');
      document.querySelectorAll('.cascade.open').forEach((c) => c.classList.remove('open'));
      if (opening) {
        root.classList.add('open');
        // Fixed overlay at the button, so a scrolling panel cannot clip it
        place(root.querySelector(':scope > .cascade-menu'), button, false);
      } else close();
    });
    document.addEventListener('click', (e) => { if (!root.contains(e.target)) close(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
    document.getElementById('settings').addEventListener('scroll', (e) => {
      if (!root.contains(e.target)) close();
    });
    refresh();
    root.refresh = refresh;
    return root;
  }

  // Normalisation box; disabled for rates, ratios and prices (never normalised)
  function perSelect(getValue, onChange, getName) {
    const s = document.createElement('select');
    s.className = 'per';
    s.title = 'Normalise: divide by this quantity, per sample';
    for (const [key, n] of Object.entries(CAT.normalisers)) s.add(new Option(n.label, key));
    s.value = getValue();
    s.addEventListener('change', () => onChange(s.value));
    s.refresh = () => {
      s.value = getValue();
      const name = getName ? getName() : '';
      const meta = VARS[name] || (CAT.series[name]) || {};
      s.disabled = !!name && meta.normalisable === false;
      s.title = s.disabled ? 'Rates, ratios and prices are not normalised'
                           : 'Normalise: fleet total, or divide by this quantity';
    };
    return s;
  }

  // ==================================================================
  // Plot state and controls
  // ==================================================================

  const AXES = ['x', 'y', 'z', 'c'];
  const AXIS_NAMES = { x: 'X axis', y: 'Y axis', z: 'Z axis', c: 'Colour' };
  const state = {
    type: 'scatter',
    axes: { x: { name: '', per: 'none', log: false }, y: { name: '', per: 'none', log: false },
            z: { name: '', per: 'none', log: false }, c: { name: '', per: 'none', log: false } },
    fan: { series: 'Fleet.Finance.Cash', compare: '', per: 'GW', yearly: false },
    hist: { name: '', per: 'none', log: false },
  };
  const controls = [];     // things to refresh when a view is applied

  function buildControls() {
    // Scatter
    const sc = document.getElementById('controls-scatter');
    for (const a of AXES) {
      const ax = () => state.axes[a];   // looked up each time: views replace it
      const box = document.createElement('div');
      box.className = 'axis';
      box.innerHTML = `<label>${AXIS_NAMES[a]}</label>`;
      const row = document.createElement('span');
      row.className = 'select-row';
      const menu = cascadeMenu(a === 'z' || a === 'c', () => ax().name, (v) => { ax().name = v; refreshControls(); refreshPlot(); });
      const info = infoButton(() => ax().name);
      row.append(menu, info);
      const opts = document.createElement('span');
      opts.className = 'axis-options';
      const per = perSelect(() => ax().per, (v) => { ax().per = v; refreshPlot(); }, () => ax().name);
      const logBox = document.createElement('label');
      logBox.className = 'log';
      const cb = Object.assign(document.createElement('input'), { type: 'checkbox' });
      cb.addEventListener('change', () => { ax().log = cb.checked; refreshPlot(); });
      logBox.append(cb, ' log');
      opts.append(per, logBox);
      box.append(row, opts);
      sc.append(box);
      controls.push(() => { menu.refresh(); per.refresh(); cb.checked = ax().log;
                            info.style.visibility = ax().name ? 'visible' : 'hidden'; });
    }

    // Over time (fan chart)
    const fc = document.getElementById('controls-fan');
    const seriesSelect = (key, allowNone) => {
      const s = document.createElement('select');
      if (allowNone) s.add(new Option('— none —', ''));
      // Every monthly series, grouped: Fleet, Market, Finance space / ground
      const groups = {};
      for (const [name, meta] of Object.entries(CAT.series)) {
        const g = meta.group;
        (groups[g] = groups[g] || []).push([name, meta]);
      }
      for (const [g, items] of Object.entries(groups)) {
        const og = document.createElement('optgroup');
        og.label = CAT.series_groups[g] || g;
        for (const [name, meta] of items) {
          og.append(Object.assign(new Option(withUnit(meta.label, meta.unit), name), { title: meta.description || '' }));
        }
        s.append(og);
      }
      s.addEventListener('change', () => { state.fan[key] = s.value; refreshControls(); refreshPlot(); });
      controls.push(() => { s.value = state.fan[key]; });
      return s;
    };
    const fanBox = (title, el) => {
      const box = document.createElement('div');
      box.className = 'axis';
      box.innerHTML = `<label>${title}</label>`;
      box.append(el);
      return box;
    };
    const fanPer = perSelect(() => state.fan.per, (v) => { state.fan.per = v; refreshPlot(); }, () => state.fan.series);
    const yearly = document.createElement('label');
    yearly.className = 'log';
    const yb = Object.assign(document.createElement('input'), { type: 'checkbox' });
    yb.addEventListener('change', () => { state.fan.yearly = yb.checked; refreshPlot(); });
    yearly.append(yb, ' yearly');
    controls.push(() => { fanPer.refresh(); yb.checked = state.fan.yearly; });
    fc.append(fanBox('Series', seriesSelect('series', false)),
              fanBox('Compare with', seriesSelect('compare', true)),
              fanBox('Normalise', fanPer), fanBox('Steps', yearly));

    // Distribution (histogram)
    const hc = document.getElementById('controls-hist');
    const hbox = document.createElement('div');
    hbox.className = 'axis';
    hbox.innerHTML = '<label>Variable</label>';
    const hrow = document.createElement('span');
    hrow.className = 'select-row';
    const hmenu = cascadeMenu(false, () => state.hist.name, (v) => { state.hist.name = v; refreshControls(); refreshPlot(); });
    hrow.append(hmenu, infoButton(() => state.hist.name));
    const hopts = document.createElement('span');
    hopts.className = 'axis-options';
    const hper = perSelect(() => state.hist.per, (v) => { state.hist.per = v; refreshPlot(); }, () => state.hist.name);
    const hlog = document.createElement('label');
    hlog.className = 'log';
    const hcb = Object.assign(document.createElement('input'), { type: 'checkbox' });
    hcb.addEventListener('change', () => { state.hist.log = hcb.checked; refreshPlot(); });
    hlog.append(hcb, ' log');
    hopts.append(hper, hlog);
    hbox.append(hrow, hopts);
    hc.append(hbox);
    controls.push(() => { hmenu.refresh(); hper.refresh(); hcb.checked = state.hist.log; });

    // Plot type
    document.querySelectorAll('#plot-type button').forEach((b) => b.addEventListener('click', () => {
      state.type = b.dataset.type;
      refreshControls();
      refreshPlot();
    }));
  }

  function refreshControls() {
    controls.forEach((f) => f());
    document.querySelectorAll('#plot-type button').forEach((b) =>
      b.setAttribute('aria-pressed', String(b.dataset.type === state.type)));
    for (const t of ['scatter', 'fan', 'hist']) {
      document.getElementById(`controls-${t}`).hidden = state.type !== (t === 'hist' ? 'histogram' : t);
    }
  }

  // ==================================================================
  // Running the simulation
  // ==================================================================

  const statusEl = document.getElementById('status');
  const plotEl = document.getElementById('plot');
  const samplesEl = document.getElementById('samples');
  let lastRun = null;
  let runToken = 0;
  let runTimer = null;

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle('error', !!isError);
  }

  function scheduleRun() {
    clearTimeout(runTimer);
    runTimer = setTimeout(runSimulation, 60);
  }

  async function runSimulation() {
    const bad = params.filter(paramError);
    if (bad.length) {
      setStatus(`Fix the settings for: ${bad.map((p) => `${label(p.name)} (${paramError(p)})`).join(', ')}`, true);
      return;
    }
    const token = ++runToken;
    const n = Math.max(100, Math.round(parseNumber(samplesEl.value)) || 10000);
    setStatus(`Simulating ${n.toLocaleString()} spacecraft month by month…`);
    const t0 = performance.now();
    try {
      lastRun = await py('Simulate_', overrides(), n, seed);
      sampleCache.clear(); sensCache.clear(); current = null;
      const note = document.getElementById('analysis-sample');
      if (note) note.textContent = 'Double-click a point on a scatter plot to pick a sample, or start from the best case.';
    } catch (err) {
      setStatus(`Simulation failed: ${err.message}`, true);
      return;
    }
    if (token !== runToken) return;
    lastRun.seconds = (performance.now() - t0) / 1000;
    await refreshPlot();
  }

  // ==================================================================
  // Plots
  // ==================================================================

  const BLUE = '#1f5fae';
  const INPUT_COLOUR = '#1a7f37';      // inputs you set
  const OUTPUT_COLOUR = '#1f5fae';     // calculated results
  const isInput = (name) => !!(VARS[name] || {}).input;
  const varColour = (name) => (isInput(name) ? INPUT_COLOUR : OUTPUT_COLOUR);
  const BASIS_TAG = { spacecraft: 'per spacecraft', fleet: 'fleet total', rack: 'per rack' };
  const basisTag = (name) => BASIS_TAG[(VARS[name] || {}).basis] || '';
  const ORANGE = '#c4570f';
  const COLORSCALE = [[0, '#c6dbef'], [0.5, '#4a8bc9'], [1, '#08306b']];
  const BASE_LAYOUT = () => ({
    margin: { l: 70, r: 20, t: 20, b: 60 },
    paper_bgcolor: '#fff', plot_bgcolor: '#fff', showlegend: false,
    font: { family: 'system-ui, sans-serif', size: 13, color: '#1d2329' },
    hoverlabel: { bgcolor: '#fff', bordercolor: '#dde1e6', font: { color: '#1d2329' } },
  });
  const axisStyle = (title, log, values) => {
    const a = { title: { text: title }, type: log ? 'log' : 'linear', exponentformat: 'power',
                gridcolor: '#eceff2', zeroline: false };
    if (log && values && values.length) {
      let lo = Infinity, hi = -Infinity;
      for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
      if (Math.log10(hi / lo) < 3) a.dtick = 'D1';
    }
    return a;
  };
  // Double-click is ours (opens a sample), not Plotly's zoom reset
  const CONFIG = { responsive: true, displaylogo: false, doubleClick: false };

  let shownIndex = [];     // sample index behind each scatter point
  let lastScatter = null;

  async function refreshPlot() {
    if (!lastRun) return;
    const token = runToken;
    try {
      if (state.type === 'scatter') await drawScatter(token);
      else if (state.type === 'fan') await drawFan(token);
      else await drawHistogram(token);
    } catch (err) {
      setStatus(`Could not plot: ${err.message}`, true);
    }
  }

  const runText = () => `${lastRun.n.toLocaleString()} Monte Carlo samples (seed ${seed}) · `
    + `${lastRun.valid.toLocaleString()} valid · ${lastRun.months} months · ${lastRun.seconds.toFixed(1)} s`;

  async function drawScatter(token) {
    const used = AXES.filter((a) => state.axes[a].name);
    if (!state.axes.x.name || !state.axes.y.name) { setStatus('Choose X and Y variables.'); return; }
    const spec = Object.fromEntries(used.map((a) => [a, state.axes[a]]));
    const data = await py('Points_', spec);
    if (token !== runToken) return;
    shownIndex = data.index;
    const ax = data.axes;
    const is3D = used.includes('z');

    const marker = { size: is3D ? 3 : 5, opacity: 0.6, color: BLUE };
    if (ax.c) {
      let c = ax.c.values;
      const colorbar = { title: { text: withUnit(ax.c.label, ax.c.unit), side: 'right',
                                  font: { color: varColour(state.axes.c.name) } }, thickness: 14 };
      if (state.axes.c.log) {
        c = c.map(Math.log10);
        let lo = Infinity, hi = -Infinity;
        for (const v of c) { if (v < lo) lo = v; if (v > hi) hi = v; }
        const vals = [], text = [];
        for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) { vals.push(e); text.push(fmt(10 ** e)); }
        Object.assign(colorbar, { tickvals: vals, ticktext: text });
      }
      Object.assign(marker, { color: c, colorscale: COLORSCALE, colorbar, showscale: true });
    }
    const hover = data.index.map((_, i) => used.map((a) =>
      `<b>${ax[a].label}</b>: ${fmt(ax[a].values[i])} ${ax[a].unit}`).join('<br>')
      + '<br><i>Click for the full breakdown</i>');
    const trace = { type: is3D ? 'scatter3d' : 'scattergl', mode: 'markers',
                    x: ax.x.values, y: ax.y.values, marker, text: hover,
                    hovertemplate: '%{text}<extra></extra>' };
    if (is3D) trace.z = ax.z.values;

    const layout = BASE_LAYOUT();
    layout.uirevision = used.map((a) => state.axes[a].name + state.axes[a].per + state.axes[a].log).join('|');
    const style = (a) => {
      const st = axisStyle(withUnit(ax[a].label, ax[a].unit), state.axes[a].log, ax[a].values);
      st.title.font = { color: varColour(state.axes[a].name) };
      return st;
    };
    // Turntable: dragging spins about the vertical axis and tilts, never rolls.
    // uirevision keeps the camera where you left it when the points redraw.
    if (is3D) layout.scene = { xaxis: style('x'), yaxis: style('y'), zaxis: style('z'),
                               dragmode: 'turntable', uirevision: layout.uirevision,
                               camera: { eye: { x: 1.6, y: 1.6, z: 0.9 } } };
    else { layout.xaxis = style('x'); layout.yaxis = style('y'); }

    // Ground reference on space finance plots
    if (!is3D) await addGroundReference(layout, token);
    lastScatter = { trace, layout };
    drawScatterWith(null);
    setStatus(`${runText()} · ${data.index.length.toLocaleString()} plotted`);
  }

  async function addGroundReference(layout, token) {
    const y = state.axes.y;
    let yRef = null, text = '';
    if (/^Comparison\.(Cost|Breakeven)_Ratio$/.test(y.name) && y.per === 'none') {
      yRef = 1; text = 'parity with ground';
    } else if (y.name.startsWith('Fleet.Finance.')) {
      const ground = y.name.replace('Fleet.Finance.', 'Ground_Data_Centre.Finance.');
      if (VARS[ground]) {
        const h = await py('Histogram_', ground, y.per);
        if (token !== runToken || !h.values.length) return;
        const v = h.values.slice().sort((a, b) => a - b);
        yRef = v[Math.floor(v.length / 2)];
        text = `ground (median): ${fmt(yRef)}`;
      }
    }
    if (yRef === null) return;
    layout.shapes = [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: yRef, y1: yRef,
                       line: { color: '#5f6b76', width: 1.5, dash: 'dash' } }];
    layout.annotations = [{ xref: 'paper', x: 1, y: y.log ? Math.log10(yRef) : yRef, text,
                            showarrow: false, xanchor: 'right', yanchor: 'bottom',
                            font: { size: 12, color: '#5f6b76' } }];
  }

  // Redraw the scatter with an optional ring round the selected point
  function drawScatterWith(i) {
    const { trace, layout } = lastScatter;
    const traces = [trace];
    if (i !== null && i >= 0) {
      const ring = { type: trace.type, mode: 'markers', hoverinfo: 'skip',
                     x: [trace.x[i]], y: [trace.y[i]],
                     marker: { size: trace.type === 'scatter3d' ? 8 : 14, color: 'rgba(0,0,0,0)',
                               line: { color: '#d9480f', width: 3 } } };
      if (trace.z) ring.z = [trace.z[i]];
      traces.push(ring);
    }
    Plotly.react(plotEl, traces, layout, CONFIG).then(attachClick);
  }

  async function drawFan(token) {
    const f = state.fan;
    const main = await py('Fan_', f.series, f.per, f.yearly);
    const cmp = f.compare ? await py('Fan_', f.compare, f.per, f.yearly) : null;
    if (token !== runToken) return;
    const traces = [];
    const band = (d, colour, name) => {
      const [p10, p25, p50, p75, p90] = d.bands;
      const t = d.time;
      const fill = (lo, hi, alpha, label) => ({
        x: [...t, ...t.slice().reverse()], y: [...hi, ...lo.slice().reverse()],
        fill: 'toself', type: 'scatter', mode: 'lines', line: { width: 0 },
        fillcolor: colour + alpha, hoverinfo: 'skip', name: `${name} ${label}` });
      traces.push(fill(p10, p90, '22', '10–90 %'), fill(p25, p75, '44', '25–75 %'));
      traces.push({ x: t, y: p50, type: 'scatter', mode: 'lines', name: `${name} median`,
                    line: { color: colour, width: 2.5 },
                    hovertemplate: `${name}<br>year %{x:.2f}: %{y:.3s}<extra></extra>` });
    };
    const short = (series, d) => ({ 'Fleet.Finance': 'Space', 'Ground_Data_Centre.Finance': 'Ground' }[CAT.series[series].group] || d.label);
    band(main, BLUE, short(f.series, main));
    if (cmp) band(cmp, ORANGE, short(f.compare, cmp));
    const layout = BASE_LAYOUT();
    layout.showlegend = !!cmp;
    layout.legend = { orientation: 'h', y: 1.08 };
    layout.xaxis = axisStyle('Years from launch', false);
    const title = cmp ? main.label.replace(/ \(ground\)/i, '') : main.label;   // series are outputs
    layout.yaxis = Object.assign(axisStyle(withUnit(title, main.unit), false), { zeroline: true, zerolinecolor: '#5f6b76' });
    layout.yaxis.title.font = { color: OUTPUT_COLOUR };
    Plotly.react(plotEl, traces, layout, CONFIG);
    setStatus(`${runText()} · median and 10–90 % / 25–75 % bands across valid samples`);
  }

  async function drawHistogram(token) {
    const h = state.hist;
    if (!h.name) { setStatus('Choose a variable.'); return; }
    const d = await py('Histogram_', h.name, h.per);
    if (token !== runToken) return;
    let v = d.values;
    if (h.log) v = v.filter((x) => x > 0);
    const sorted = v.slice().sort((a, b) => a - b);
    const q = (p) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
    const x = h.log ? v.map(Math.log10) : v;
    const layout = BASE_LAYOUT();
    layout.xaxis = axisStyle(withUnit(d.label, d.unit), false);
    layout.xaxis.title.font = { color: varColour(h.name) };
    if (h.log) {
      const lo = Math.floor(Math.log10(sorted[0])), hi = Math.ceil(Math.log10(sorted[sorted.length - 1]));
      const vals = [], text = [];
      const steps = hi - lo <= 2 ? [1, 2, 5] : [1];      // more ticks for narrow ranges
      for (let e = lo; e <= hi; e++) {
        for (const m of steps) { vals.push(Math.log10(m) + e); text.push(fmt(m * 10 ** e)); }
      }
      Object.assign(layout.xaxis, { tickvals: vals, ticktext: text });
    }
    layout.yaxis = axisStyle('Samples', false);
    layout.bargap = 0.05;
    const median = q(0.5);
    const at = (val) => (h.log ? Math.log10(val) : val);
    layout.shapes = [{ type: 'line', x0: at(median), x1: at(median), yref: 'paper', y0: 0, y1: 1,
                       line: { color: '#1d2329', width: 1.5, dash: 'dash' } }];
    const below1 = /ratio$/.test(h.name)
      ? ` · ${(100 * v.filter((x) => x < 1).length / v.length).toFixed(1)} % below 1` : '';
    layout.annotations = [{ x: at(median), yref: 'paper', y: 1, text: `median ${fmt(median)}`,
                            showarrow: false, xanchor: 'left', yanchor: 'bottom' }];
    Plotly.react(plotEl, [{ type: 'histogram', x, nbinsx: 60, marker: { color: BLUE },
                            hovertemplate: '%{y} samples<extra></extra>' }], layout, CONFIG);
    setStatus(`${runText()} · median ${fmt(median)}, 10–90 %: ${fmt(q(0.1))} – ${fmt(q(0.9))}${below1}`);
  }

  // ==================================================================
  // Details panel: one sample, and global drivers
  // ==================================================================

  const detailsEl = document.getElementById('details');
  const detailsBody = document.getElementById('details-body');
  const detailsTitle = document.getElementById('details-title');
  const detailsSub = document.getElementById('details-sub');
  const TARGET = () => CAT.target;
  const MINI = { margin: { l: 10, r: 10, t: 4, b: 30 }, paper_bgcolor: 'rgba(0,0,0,0)',
                 plot_bgcolor: 'rgba(0,0,0,0)', showlegend: false,
                 font: { family: 'system-ui, sans-serif', size: 11, color: '#1d2329' } };
  const MINI_CONFIG = { displayModeBar: false, responsive: true };

  function openDetails(title) {
    detailsTitle.textContent = title;
    detailsBody.innerHTML = '<p class="hint">Calculating…</p>';
    if (detailsEl.hidden) {
      detailsEl.hidden = false;
      plotEl.hidden = true;
    }
    detailsSub.textContent = '';
  }

  // A chart that fills the figure area (height is only a minimum)
  function miniChart(height) {
    const div = document.createElement('div');
    div.className = 'fig';
    div.style.minHeight = Math.round(Math.max(height, 300)) + 'px';
    return div;
  }
  function markActive(kind) {
    document.querySelectorAll('#section-analysis button').forEach((b) =>
      b.classList.toggle('active', (b.dataset.analysis || b.id) === kind));
  }

  // ------------------------------------------------------------------
  // Analysis of one sample: each button draws one graph
  // ------------------------------------------------------------------

  let current = null;          // {index, why}: the sample being analysed
  let lastAnalysis = 'summary';
  const sampleCache = new Map();
  const getSample = (i) => {
    if (!sampleCache.has(i)) sampleCache.set(i, py('Sample_', i));
    return sampleCache.get(i);
  };
  const sensCache = new Map();
  const getSens = (i) => {
    if (!sensCache.has(i)) sensCache.set(i, py('Sensitivity_', i));
    return sensCache.get(i);
  };
  const sampleNote = () => document.getElementById('analysis-sample');

  async function ensureSample() {
    if (current) return current.index;
    const i = await py('Cheapest_');
    if (i < 0) throw new Error('No valid sample.');
    setCurrent(i, 'best case: lowest GPU-hour cost');
    return i;
  }
  function setCurrent(index, why) {
    current = { index, why };
    sampleNote().innerHTML = `Analysing <strong>sample ${index}</strong> (${why}).`;
  }
  function noCost(v) {
    if (Number.isFinite(v[TARGET()])) return false;
    detailsBody.insertAdjacentHTML('beforeend', '<p class="hint">This sample has no valid GPU-hour '
      + 'cost (no racks, or too heavy for one launch).</p>');
    return true;
  }

  const ANALYSES = {
    summary: { title: 'Key numbers', scroll: true, run: async (index) => {
      const v = (await getSample(index)).values;
    const keys = ['Fleet.Finance.Breakeven_Price', 'Ground_Data_Centre.Finance.Breakeven_Price',
                  'Comparison.Breakeven_Ratio', 'Fleet.Finance.Price', TARGET(),
                  'Steady_State.Cost_Per_GPU_Hour', 'Fleet.Capital.Spacecraft_Cost',
                  'Steady_State.Lifecycle_Cost', 'Fleet.Finance.NPV', 'Fleet.Finance.Payback',
                  ...AXES.map((a) => state.axes[a].name).filter(Boolean)];
    const dl = document.createElement('dl');
    dl.className = 'plotted';
    for (const k of [...new Set(keys)]) dl.insertAdjacentHTML('beforeend',
      `<dt style="color:${varColour(k)}">${withUnit(label(k), VARS[k].unit)}`
      + `${basisTag(k) ? ` <span class="basis">${basisTag(k)}</span>` : ''}</dt><dd>${fmt(v[k])}</dd>`);
    detailsBody.append(dl);

    } },
    breakdown: { title: 'GPU-hour cost breakdown', run: async (index) => {
      const v = (await getSample(index)).values;
      if (noCost(v)) return;
      const parts = ['Racks', 'Solar_Panels', 'Radiators', 'Structure', 'Bus', 'Launch', 'Launch_Insurance',
                     'In_Orbit_Insurance', 'Ground_Control']
        .map((k) => ({ k, v: v[`Fleet.Breakdown.${k}`] })).sort((a, b) => a.v - b.v);
      const names = { In_Orbit_Insurance: 'In-orbit insurance' };
      detailsBody.insertAdjacentHTML('beforeend', `<p class="hint">Space ${fmt(v[TARGET()])} $/GPU-h · ground ${fmt(v['Ground_Data_Centre.Finance.Cost_Per_GPU_Hour'])} $/GPU-h</p>`);
      const c1 = miniChart(230);
      detailsBody.append(c1);
      Plotly.newPlot(c1, [{ type: 'bar', orientation: 'h', marker: { color: BLUE },
        y: parts.map((p) => names[p.k] || p.k[0] + p.k.slice(1).replace(/_/g, ' ').toLowerCase()), x: parts.map((p) => p.v),
        text: parts.map((p) => `${fmt(p.v)} (${Math.round(100 * p.v / v[TARGET()])}%)`),
        textposition: 'outside', cliponaxis: false, hovertemplate: '%{y}: %{x:.3g} $/GPU-h<extra></extra>' }],
        Object.assign({}, MINI, { margin: { l: 110, r: 80, t: 4, b: 30 },
          xaxis: { title: { text: 'Cost per GPU-hour ($/GPU-h)' }, gridcolor: '#e3e7eb', showline: true, linecolor: '#5f6b76' },
          yaxis: { automargin: true, showline: true, linecolor: '#5f6b76', tickfont: { color: OUTPUT_COLOUR } } }), MINI_CONFIG);

    } },
    cash: { title: 'Cash position over time', run: async (index) => {
      const s = await getSample(index);
      if (noCost(s.values)) return;
      detailsBody.insertAdjacentHTML('beforeend', '<p class="hint">Starts at minus the capital cost; crosses zero at payback.</p>');
      const c2 = miniChart(200);
      detailsBody.append(c2);
      Plotly.newPlot(c2, [
        { x: s.months, y: s.path['Fleet.Finance.Cash'], name: 'Space', line: { color: BLUE, width: 2 } },
        { x: s.months, y: s.path['Ground_Data_Centre.Finance.Cash'], name: 'Ground', line: { color: ORANGE, width: 2 } },
      ], Object.assign({}, MINI, { showlegend: true, legend: { orientation: 'h', y: 1.15 },
        margin: { l: 70, r: 10, t: 20, b: 40 },
        xaxis: { title: { text: 'Time (years)' }, gridcolor: '#e3e7eb', showline: true, linecolor: '#5f6b76' },
        yaxis: { title: { text: 'Cash position ($)' }, exponentformat: 'power', gridcolor: '#e3e7eb',
                 zerolinecolor: '#5f6b76', showline: true, linecolor: '#5f6b76' } }), MINI_CONFIG);

    } },
    sensitivity: { title: 'Sensitivity: each input ±10 %', run: async (index) => {
      const [s, sens] = await Promise.all([getSample(index), getSens(index)]);
      if (noCost(s.values)) return;
      const rows = sens.slice(0, 12).reverse();
      detailsBody.insertAdjacentHTML('beforeend', '<p class="hint">Change in GPU-hour cost when each input is moved down or up 10 %. '
        + '<span style="color:#2e9e4f">Green bars lower the cost</span>, '
        + '<span style="color:#d1453b">red bars raise it</span>; hover to see which move. Longest bars are '
        + 'the bottlenecks. Moves stop at physical limits (e.g. a learning rate cannot exceed 1).</p>');
      const c3 = miniChart(Math.max(180, 30 * rows.length + 60));
      detailsBody.append(c3);
      const finite = (x) => (Number.isFinite(x) ? x : 0);
      // Both moves of an input sit on the same row at the same height. The
      // larger is drawn first so the smaller stays visible on top of it.
      const LOWER = '#2e9e4f', RAISE = '#d1453b';
      const pairs = rows.map((r) => {
        const d = { label: 'Input −10 %', x: finite(r.down) };
        const u = { label: 'Input +10 %', x: finite(r.up) };
        return Math.abs(d.x) >= Math.abs(u.x) ? [d, u] : [u, d];
      });
      const bars = (which) => ({
        type: 'bar', orientation: 'h', width: 0.75, y: rows.map((r) => label(r.name)),
        x: pairs.map((pr) => pr[which].x), customdata: pairs.map((pr) => pr[which].label),
        marker: { color: pairs.map((pr) => (pr[which].x < 0 ? LOWER : RAISE)),
                  line: { color: '#fff', width: 1 } },
        hovertemplate: '%{customdata}: %{x:+.3g} % GPU-hour cost<extra></extra>',
      });
      Plotly.newPlot(c3, [bars(0), bars(1)], Object.assign({}, MINI, {
        barmode: 'overlay', margin: { l: 10, r: 10, t: 4, b: 40 },
        xaxis: { title: { text: 'Change in cost per GPU-hour (%)' }, ticksuffix: '%', gridcolor: '#e3e7eb',
                 zeroline: true, zerolinecolor: '#5f6b76', showline: true, linecolor: '#5f6b76' },
        yaxis: { automargin: true, tickfont: { color: INPUT_COLOUR } } }), MINI_CONFIG);
    } },
    proportions: { title: 'Satellite proportions', run: async (index) => {
      const v = (await getSample(index)).values;
      const vol = v['Spacecraft.Compute_Racks.Volume'], solar = v['Spacecraft.Solar_Panels.Area'], rad = v['Spacecraft.Thermal_System.Radiators.Area'];
      if (![vol, solar, rad].every((x) => Number.isFinite(x) && x > 0)) {
        detailsBody.insertAdjacentHTML('beforeend', '<p class="hint">This sample has no valid design to draw.</p>');
        return;
      }
      detailsBody.append(satelliteDiagram(vol, solar, rad));
      detailsBody.insertAdjacentHTML('beforeend', `<p class="hint">Drawn to scale, seen face-on. The centre square `
        + `is the compute racks packed into a cube (${fmt(vol)} m³, side ${fmt(Math.cbrt(vol))} m). The blue planes `
        + `are the solar panels (${fmt(solar)} m² in total, half on each side); the white planes are the radiators `
        + `(${fmt(rad)} m², half on each side). Each plane is drawn as a square of its true area.</p>`);
    } },
    settings: { title: 'Sample settings', scroll: true, run: async (index) => {
      const v = (await getSample(index)).values;
      detailsBody.insertAdjacentHTML('beforeend', `<p class="hint">The inputs this sample drew, and where each sits in `
        + `the range it was sampled from. Break-even price: <strong>${fmt(v['Fleet.Finance.Breakeven_Price'])} $/GPU-h</strong> `
        + `in space, ${fmt(v['Ground_Data_Centre.Finance.Breakeven_Price'])} $/GPU-h on the ground.</p>`);
      const sampled = params.filter((p) => p.mode !== 'fixed'), fixed = params.filter((p) => p.mode === 'fixed');
      const pos = (p, x) => {
        if (p.mode === 'normal') return Math.min(1, Math.max(0, 0.5 + (x - p.mean) / (4 * p.sd)));
        const t = (a) => (p.scale === 'log' ? Math.log(a) : a);
        return Math.min(1, Math.max(0, (t(x) - t(p.min)) / (t(p.max) - t(p.min))));
      };
      const range = (p) => (p.mode === 'normal' ? `${fmt(p.mean)} ± ${fmt(p.sd)}` : `${fmt(p.min)} – ${fmt(p.max)}`
        + (p.scale === 'log' ? ' (log)' : ''));
      const rows = (list, withBar) => list.map((p) => {
        const x = v[p.name];
        const bar = withBar ? `<td class="pos"><span class="track"><span class="mark" style="left:${(100 * pos(p, x)).toFixed(1)}%"></span></span></td>` : '';
        return `<tr><td class="in">${label(p.name)}${unitHTML(p.name)}</td><td class="num">${fmt(x)}</td>`
          + `${bar}<td class="rng">${withBar ? range(p) : ''}</td></tr>`;
      }).join('');
      const head = (title, list) => {
        const groups = new Map();
        for (const p of list) {
          const g = groupLabel(folderOf(p.name).slice(0, -1).join('.'));
          if (!groups.has(g)) groups.set(g, []);
          groups.get(g).push(p);
        }
        return groups;
      };
      let html = '<table class="settings"><thead><tr><th>Sampled input</th><th class="num">This sample</th>'
        + '<th>Low ← → high</th><th class="rng">Sampled from</th></tr></thead>';
      for (const [g, list] of head('', sampled)) html += `<tbody><tr class="grp"><td colspan="4">${g}</td></tr>${rows(list, true)}</tbody>`;
      html += '</table>';
      detailsBody.insertAdjacentHTML('beforeend', html);
      const d = collapsible('detail:fixed-inputs', `Fixed inputs (${fixed.length})`, 'folder');
      d.insertAdjacentHTML('beforeend', `<table class="settings">${rows(fixed, false)}</table>`);
      detailsBody.append(d);
    } },
    values: { title: 'All values', scroll: true, run: async (index) => {
      const v = (await getSample(index)).values;
    const nodes = new Map();
    for (const name of Object.keys(VARS)) {
      const parts = folderOf(name);
      let parent = detailsBody;
      for (let i = 1; i < parts.length; i++) {
        const path = parts.slice(0, i).join('.');
        if (!nodes.has(path)) {
          const d = collapsible('detail:' + path, groupLabel(path), 'folder');
          d.table = document.createElement('table');
          d.append(d.table);
          parent.append(d);
          nodes.set(path, d);
        }
        parent = nodes.get(path);
      }
      const tr = document.createElement('tr');
      if (VARS[name].input) tr.className = 'input';
      tr.innerHTML = `<td>${withUnit(VARS[name].label, VARS[name].unit)}`
        + `${basisTag(name) ? ` <span class="basis">${basisTag(name)}</span>` : ''} </td><td>${fmt(v[name])}</td>`;
      tr.classList.add(VARS[name].input ? 'input' : 'result');
      tr.firstChild.append(infoButton(name));
      parent.table.append(tr);
    }
    } },
  };

  // Simple 2D sketch, to scale: rack cube in the centre, solar panels above
  // and below, radiators left and right; each plane a square of its area.
  function satelliteDiagram(volume, solarArea, radiatorArea) {
    const c = Math.cbrt(volume), s = Math.sqrt(solarArea / 2), r = Math.sqrt(radiatorArea / 2);
    // Booms push the planes clear of each other when they are wider than the racks
    const gap = 0.04 * (c + s + r);
    const ys = c / 2 + Math.max(0, (r - c) / 2 + gap);     // solar panels start here
    const xr = c / 2 + Math.max(0, (s - c) / 2 + gap);     // radiators start here
    const W = 2 * (xr + r), H = 2 * (ys + s), pad = 0.08 * Math.max(W, H);
    const vb = [-W / 2 - pad, -H / 2 - pad, W + 2 * pad, H + 2 * pad];
    const k = Math.max(W, H) / 100;            // stroke and text scale
    const rect = (x, y, w, h, fill, stroke) =>
      `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" stroke-width="${0.3 * k}"/>`;
    const text = (x, y, t) => `<text x="${x}" y="${y}" font-size="${2.6 * k}" text-anchor="middle" `
      + `dominant-baseline="middle" fill="#24292f">${t}</text>`;
    // Scale bar: a round length about a fifth of the width
    const raw = W / 5, mag = 10 ** Math.floor(Math.log10(raw));
    const bar = [1, 2, 5, 10].map((m) => m * mag).filter((x) => x <= raw).pop() || mag;
    const bx = -W / 2 + pad * 0.2, by = H / 2 + pad * 0.55;
    const svg = `<svg class="sat-diagram" viewBox="${vb.join(' ')}" preserveAspectRatio="xMidYMid meet"
      xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Satellite proportions">
      <path d="M0 ${-ys} V${ys} M${-xr} 0 H${xr}" stroke="#8c959f" stroke-width="${0.6 * k}"/>
      ${rect(-s / 2, -ys - s, s, s, '#2f6fd6', '#1a4c9c')}
      ${rect(-s / 2, ys, s, s, '#2f6fd6', '#1a4c9c')}
      ${rect(-xr - r, -r / 2, r, r, '#ffffff', '#5f6b76')}
      ${rect(xr, -r / 2, r, r, '#ffffff', '#5f6b76')}
      ${rect(-c / 2, -c / 2, c, c, '#3b3f45', '#24292f')}
      ${text(0, -ys - s / 2, `<tspan fill="#fff">Solar panel ${fmt(solarArea / 2)} m²</tspan>`)}
      ${text(0, ys + s / 2, `<tspan fill="#fff">Solar panel ${fmt(solarArea / 2)} m²</tspan>`)}
      ${text(-xr - r / 2, r / 2 + 2.5 * k, `Radiator ${fmt(radiatorArea / 2)} m²`)}
      ${text(xr + r / 2, r / 2 + 2.5 * k, `Radiator ${fmt(radiatorArea / 2)} m²`)}
      ${text(0, c / 2 + 2.5 * k, `Racks ${fmt(volume)} m³`)}
      <line x1="${bx}" y1="${by}" x2="${bx + bar}" y2="${by}" stroke="#24292f" stroke-width="${0.5 * k}"/>
      ${text(bx + bar / 2, by + 2.5 * k, `${fmt(bar)} m`)}
    </svg>`;
    const wrap = document.createElement('div');
    wrap.innerHTML = svg;
    return wrap.firstElementChild;
  }

  async function showAnalysis(kind) {
    lastAnalysis = kind;
    markActive(kind);
    const index = await ensureSample();
    const a = ANALYSES[kind];
    openDetails(`${a.title}`);
    detailsSub.textContent = `Sample ${index} · ${current.why}`;
    if (PHONE) openSettings(false);
    detailsBody.innerHTML = '';
    detailsBody.classList.toggle('scroll', !!a.scroll);
    await a.run(index);
    requestAnimationFrame(() => detailsBody.querySelectorAll('.fig').forEach((f) => f.data && Plotly.Plots.resize(f)));
  }
  const showSample = (index, why = 'clicked') => {
    setCurrent(index, why);
    return showAnalysis(lastAnalysis === 'drivers' ? 'summary' : lastAnalysis);
  };

  async function showDrivers() {
    lastAnalysis = 'drivers';
    markActive('show-drivers');
    openDetails('What drives the GPU-hour cost');
    detailsSub.textContent = 'All valid samples';
    detailsBody.classList.remove('scroll');
    const d = await py('Drivers_');
    detailsBody.innerHTML = '';
    if (!d.r2) { detailsBody.innerHTML = '<p class="hint">Not enough valid samples.</p>'; return; }
    if (PHONE) openSettings(false);
    detailsBody.insertAdjacentHTML('beforeend', '<p class="hint">Across all valid samples: the share of '
      + 'the spread in GPU-hour cost explained by each sampled input (log-linear fit, '
      + `explains ${Math.round(100 * d.r2)} %). "Min → max" is the factor on cost when the input moves `
      + 'across its whole range, others equal.</p>');
    const top = d.drivers.slice(0, 15).reverse();
    const c = miniChart(Math.max(200, 24 * top.length + 50));
    detailsBody.append(c);
    Plotly.newPlot(c, [{ type: 'bar', orientation: 'h', marker: { color: BLUE },
      y: top.map((r) => label(r.name)), x: top.map((r) => 100 * r.share),
      text: top.map((r) => `× ${fmt(r.range_factor)}`), textposition: 'outside', cliponaxis: false,
      hovertemplate: '%{y}: %{x:.3g} % of the spread<extra></extra>' }],
      Object.assign({}, MINI, { margin: { l: 10, r: 60, t: 4, b: 30 },
        yaxis: { automargin: true, tickfont: { color: INPUT_COLOUR } },
        xaxis: { ticksuffix: '%', gridcolor: '#e3e7eb', title: { text: 'Share of spread in cost per GPU-hour (%)' },
                 showline: true, linecolor: '#5f6b76' } }), MINI_CONFIG);
  }

  document.getElementById('details-close').addEventListener('click', () => {
    detailsEl.hidden = true;
    plotEl.hidden = false;
    markActive('');
    if (lastScatter && state.type === 'scatter') drawScatterWith(null);
    requestAnimationFrame(() => Plotly.Plots.resize(plotEl));
  });

  // Plotly adds .on() to the element after its first plot
  let clickAttached = false;
  function attachClick() {
    if (clickAttached || !plotEl.on) return;
    clickAttached = true;
    // A sample opens on a double-click on its point (two clicks on the same
    // point within 400 ms), so single clicks and drags only move the view
    let last = { i: -1, t: 0 };
    plotEl.on('plotly_click', (e) => {
      if (state.type !== 'scatter') return;
      const pt = e.points.find((q) => q.curveNumber === 0);
      if (!pt) return;
      const i = pt.pointNumber ?? pt.pointIndex;
      const now = performance.now();
      const double = last.i === i && now - last.t < 400;
      last = double ? { i: -1, t: 0 } : { i, t: now };
      if (!double) return;
      // Redraw after Plotly has finished handling the click (3D needs this)
      setTimeout(() => { drawScatterWith(i); showSample(shownIndex[i]).catch(showError); }, 0);
    });
  }
  const showError = (err) => setStatus(err.message, true);

  document.getElementById('analyse-cheapest').addEventListener('click', async () => {
    const i = await py('Cheapest_');
    if (i < 0) { setStatus('No valid sample.', true); return; }
    if (state.type === 'scatter' && lastScatter) drawScatterWith(shownIndex.indexOf(i));
    showSample(i, 'best case: lowest GPU-hour cost').catch(showError);
  });
  document.querySelectorAll('[data-analysis]').forEach((b) => b.addEventListener('click',
    () => showAnalysis(b.dataset.analysis).catch(showError)));
  document.getElementById('show-drivers').addEventListener('click', () => showDrivers().catch(showError));

  // ==================================================================
  // Views: presets, saved views, files, export
  // ==================================================================

  const STORAGE_KEY = 'space-dc-explorer.v3.views';
  const savedViews = () => JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');

  // Preset from views.yaml -> plot state
  function presetToState(v) {
    const s = JSON.parse(JSON.stringify(state));
    s.type = v.type;
    const log = v.log || '';
    if (v.type === 'scatter') {
      const key = { x: 'x', y: 'y', z: 'z', c: 'colour' };
      for (const a of AXES) {
        s.axes[a] = { name: v[key[a]] || '', per: v[`per_${key[a]}`] || 'none', log: log.includes(a) };
      }
    } else if (v.type === 'fan') {
      s.fan = { series: v.series, compare: v.compare || '', per: v.per || 'none', yearly: !!v.yearly };
    } else {
      s.hist = { name: v.x, per: v.per_x || 'none', log: log.includes('x') };
    }
    return s;
  }

  function applyState(s) {
    state.type = s.type;
    Object.assign(state.axes, s.axes);
    Object.assign(state.fan, s.fan);
    Object.assign(state.hist, s.hist);
    refreshControls();
    refreshPlot();
  }

  function currentView(name) {
    return { name, state: JSON.parse(JSON.stringify(state)), params: params.map((p) => ({ ...p })),
             samples: samplesEl.value, seed };
  }

  function applySavedView(view) {
    if (view.params) {
      resetParams();
      for (const saved of view.params) {
        const p = paramByName(saved.name);
        if (p) Object.assign(p, saved, { mode: saved.mode || 'range' });
      }
      renderSettings();
    }
    if (view.samples) samplesEl.value = view.samples;
    if (view.seed) seed = view.seed;
    if (view.state) { applyStateOnly(view.state); }
    scheduleRun();
  }
  function applyStateOnly(s) {
    state.type = s.type;
    Object.assign(state.axes, s.axes);
    Object.assign(state.fan, s.fan);
    Object.assign(state.hist, s.hist);
    refreshControls();
  }

  function viewItem(name, onClick, onDelete) {
    const li = document.createElement('li');
    li.className = 'view';
    const b = Object.assign(document.createElement('button'), { type: 'button', textContent: name });
    b.addEventListener('click', () => {
      document.querySelectorAll('#view-list li.active').forEach((x) => x.classList.remove('active'));
      li.classList.add('active');
      onClick();
      if (PHONE) openSettings(false);
    });
    li.append(b);
    if (onDelete) {
      const del = Object.assign(document.createElement('button'),
        { type: 'button', className: 'remove', textContent: '×', title: 'Delete saved view' });
      del.addEventListener('click', onDelete);
      li.append(del);
    }
    return li;
  }

  function renderViews() {
    const presets = document.getElementById('presets');
    presets.innerHTML = '';
    for (const group of PRESETS) {
      presets.insertAdjacentHTML('beforeend', `<li class="view-group">${group.group}</li>`);
      for (const v of group.views) presets.append(viewItem(v.name, () => applyState(presetToState(v))));
    }
    const saved = document.getElementById('saved');
    saved.innerHTML = '';
    const list = savedViews();
    if (!list.length) saved.innerHTML = '<li class="hint">None yet. Use "Save view" below.</li>';
    list.forEach((v, i) => saved.append(viewItem(v.name, () => applySavedView(v), () => {
      const l = savedViews();
      l.splice(i, 1);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(l));
      renderViews();
    })));
  }

  function download(filename, text, type) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  document.getElementById('save-view').addEventListener('click', () => {
    const name = prompt('Name for this view:');
    if (!name) return;
    const list = savedViews().filter((v) => v.name !== name);
    list.push(currentView(name));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    renderViews();
  });
  document.getElementById('download-view').addEventListener('click', () =>
    download('view.json', JSON.stringify(currentView('Downloaded view'), null, 1), 'application/json'));
  const loadInput = document.getElementById('load-view');
  loadInput.addEventListener('change', async () => {
    const file = loadInput.files[0];
    if (!file) return;
    try {
      const view = JSON.parse(await file.text());
      view.name = view.name || file.name.replace(/\.json$/, '');
      const list = savedViews().filter((v) => v.name !== view.name);
      list.push(view);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
      renderViews();
      applySavedView(view);
    } catch (err) { setStatus(`Could not read ${file.name}: ${err.message}`, true); }
    loadInput.value = '';
  });
  document.getElementById('export-points').addEventListener('click', async () => {
    let spec;
    if (state.type === 'scatter') {
      spec = Object.fromEntries(AXES.filter((a) => state.axes[a].name).map((a) => [a, state.axes[a]]));
    } else if (state.type === 'histogram') {
      spec = { x: state.hist };
    } else {
      const f = await py('Fan_', state.fan.series, state.fan.per, state.fan.yearly);
      const rows = ['time_years,p10,p25,p50,p75,p90',
        ...f.time.map((t, i) => [t, ...f.bands.map((b) => b[i])].join(','))];
      download('fan.csv', rows.join('\n'), 'text/csv');
      return;
    }
    download('points.csv', await py('Export_CSV_', spec), 'text/csv');
  });

  // ==================================================================
  // Layout: tabs, phone drawer, samples
  // ==================================================================

  const settingsEl = document.getElementById('settings');
  const backdrop = document.getElementById('backdrop');
  function openSettings(open) { settingsEl.classList.toggle('open', open); backdrop.hidden = !open; }
  document.getElementById('settings-open').addEventListener('click', () => openSettings(true));
  document.getElementById('settings-close').addEventListener('click', () => openSettings(false));
  backdrop.addEventListener('click', () => openSettings(false));

  let mathRendered = false;
  document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    document.querySelectorAll('.tab').forEach((t) => { t.hidden = t.id !== 'tab-' + b.dataset.tab; });
    if (b.dataset.tab === 'model' && !mathRendered && window.renderMathInElement) {
      renderMathInElement(document.getElementById('tab-model'), {
        delimiters: [{ left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }] });
      mathRendered = true;
    }
    if (b.dataset.tab === 'explorer') requestAnimationFrame(() => Plotly.Plots.resize(plotEl));
  }));

  samplesEl.addEventListener('change', scheduleRun);
  document.getElementById('resample').addEventListener('click', () => {
    seed = Math.floor(Math.random() * 1e9);
    scheduleRun();
  });
  document.getElementById('reset').addEventListener('click', () => { resetParams(); settingsChanged(); });

  // ==================================================================
  // Start
  // ==================================================================

  (async () => {
    try {
      const init = await py('init');
      CAT = init.catalogue;
      PRESETS = init.views;
      VARS = Object.fromEntries(CAT.variables.map((v) => [v.name, v]));
      samplesEl.value = PHONE ? 2000 : 5000;
      resetParams();
      renderSettings();
      buildControls();
      renderViews();
      applyStateOnly(presetToState(PRESETS[0].views[0]));
      document.querySelector('#presets li.view').classList.add('active');
      await runSimulation();
    } catch (err) {
      setStatus(`Could not start the model: ${err.message}`, true);
    }
  })();

})();
