// Space Data Centre Explorer: settings panel + 2D/3D scatter plot.

(function () {

  const FOLDERS = window.DEFAULTS.folders;
  const VARIABLES = FOLDERS.flatMap((f) => f.variables);
  const LABELS = Object.fromEntries(VARIABLES.map((v) => [v.name, v.label]));
  const label = (name) => LABELS[name] || name;
  const INFO = Object.fromEntries(VARIABLES.map((v) => [v.name, v]));

  // ---- Info popover: one shared box, opened by any ⓘ button ----
  const popover = document.createElement('div');
  popover.id = 'info-popover';
  popover.hidden = true;
  document.body.append(popover);

  function showInfo(name, anchor) {
    const v = INFO[name];
    if (!v) return;
    popover.innerHTML =
      `<strong>${v.label}</strong>`
      + `<p>${v.description}</p>`
      + `<p class="code">${v.input ? 'Input' : 'Result'} · code: <code>${v.name}</code></p>`;
    popover.hidden = false;
    const r = anchor.getBoundingClientRect();
    const w = popover.offsetWidth, h = popover.offsetHeight;
    popover.style.left = Math.max(8, Math.min(r.left, innerWidth - w - 8)) + 'px';
    popover.style.top = (r.bottom + 6 + h > innerHeight ? r.top - h - 6 : r.bottom + 6) + 'px';
  }

  function infoButton(name) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'info';
    b.textContent = 'ⓘ';
    b.title = 'What is this?';
    b.addEventListener('click', (e) => {
      e.preventDefault();                 // don't toggle a surrounding <details>
      e.stopPropagation();
      const name_ = typeof name === 'function' ? name() : name;
      if (!popover.hidden && popover.dataset.for === name_ + b.dataset.uid) {
        popover.hidden = true;
        return;
      }
      showInfo(name_, b);
      popover.dataset.for = name_ + b.dataset.uid;
    });
    b.dataset.uid = Math.random();
    return b;
  }

  document.addEventListener('click', (e) => {
    if (!popover.contains(e.target)) popover.hidden = true;
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') popover.hidden = true; });
  document.addEventListener('scroll', () => { popover.hidden = true; }, true);

  // State: each input is either fixed or sampled from a range.
  //   { name, mode: 'fixed' | 'range', value, min, max, scale: 'lin' | 'log' }
  let params;
  let seed = 1;

  const midpoint = (p) => (p.scale === 'log' ? Math.sqrt(p.min * p.max) : (p.min + p.max) / 2);

  function paramFromSpec(name, spec) {
    return 'value' in spec
      ? { name, mode: 'fixed', value: spec.value, min: spec.value, max: spec.value, scale: 'lin' }
      : { name, mode: 'range', min: spec.min, max: spec.max, scale: spec.scale,
          value: spec.scale === 'log' ? Math.sqrt(spec.min * spec.max) : (spec.min + spec.max) / 2 };
  }

  function resetParams() {
    params = VARIABLES.filter((v) => v.input).map((v) => paramFromSpec(v.name, v.spec));
  }

  // Problems that stop sampling, e.g. min > max
  function paramError(p) {
    if (p.mode === 'fixed') return Number.isFinite(p.value) ? '' : 'Enter a value';
    if (!(Number.isFinite(p.min) && Number.isFinite(p.max))) return 'Enter min and max';
    if (p.min > p.max) return 'Min is above max';
    if (p.scale === 'log' && p.min <= 0) return 'Log scale needs min > 0';
    return '';
  }
  const paramByName = (name) => params.find((p) => p.name === name);

  // Display in standard form (a × 10ⁿ) for very large or small numbers
  const SUPERSCRIPT = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴',
                        5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const fmt = (x) => {
    if (!Number.isFinite(x)) return String(x);
    const a = Math.abs(x);
    if (a !== 0 && (a >= 1e4 || a < 1e-2)) {
      const [m, e] = x.toExponential(2).split('e');
      const mantissa = String(Number(m));
      const power = '10' + String(Number(e)).replace(/./g, (c) => SUPERSCRIPT[c]);
      return mantissa === '1' ? power : mantissa === '-1' ? '−' + power : `${mantissa} × ${power}`;
    }
    return String(Number(x.toPrecision(3)));
  };

  // Editable text for an input box: 3e4 style for large or small numbers
  const fmtInput = (x) => {
    if (!Number.isFinite(x)) return '';
    const a = Math.abs(x);
    return a !== 0 && (a >= 1e4 || a < 1e-2)
      ? Number(x.toPrecision(4)).toExponential().replace('e+', 'e')
      : String(Number(x.toPrecision(4)));
  };

  // Accepts 3e11, 3E11, 300000000000, 300,000,000,000, 3x10^11, 3×10^11,
  // 3*10^11, 10^11. Returns NaN if the text is not a number.
  function parseNumber(text) {
    let t = String(text).trim().replace(/[\s,_]/g, '').replace(/−/g, '-');
    t = t.replace(/^(-?)10\^/, '$11e').replace(/[x×*]10\^/i, 'e');
    return t === '' ? NaN : Number(t);
  }


  // ------------------------------------------------------------------
  // Settings panel
  // ------------------------------------------------------------------

  const paramsEl = document.getElementById('parameters');

  // Which folders / parameters are expanded; everything starts collapsed.
  const openKeys = new Set();

  function collapsible(key, summaryHTML, className) {
    const d = document.createElement('details');
    d.className = className;
    d.open = openKeys.has(key);
    d.addEventListener('toggle', () => {
      if (d.open) openKeys.add(key); else openKeys.delete(key);
    });
    const s = document.createElement('summary');
    s.innerHTML = summaryHTML;
    d.append(s);
    return d;
  }

  function changed() {
    renderSettings();
    scheduleUpdate();
  }

  function paramSummary(p) {
    if (p.mode === 'fixed') return `= ${fmt(p.value)}`;
    return `${fmt(p.min)} – ${fmt(p.max)}`;
  }

  function paramRow(p) {
    const error = paramError(p);
    const row = collapsible(
      'param:' + p.name,
      `<span class="name" title="${label(p.name)}">${label(p.name)}</span>`
      + `<span class="count">${paramSummary(p)}</span>`,
      'param' + (error ? ' error' : '')
    );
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
      input.title = `${text} — e.g. 3e11, 3E11, 3x10^11 or 300000000000`;
      input.addEventListener('change', () => {
        const x = parseNumber(input.value);
        if (!Number.isFinite(x)) {
          input.setCustomValidity('Enter a number, e.g. 3e11, 3x10^11 or 300000');
          input.reportValidity();
          return;
        }
        input.setCustomValidity('');
        p[key] = x;
        changed();
      });
      wrap.append(input);
      return wrap;
    };

    const mode = document.createElement('select');
    mode.className = 'mode';
    mode.title = 'Sample from a range, or keep fixed';
    mode.add(new Option('Range', 'range'));
    mode.add(new Option('Fixed', 'fixed'));
    mode.value = p.mode;
    mode.addEventListener('change', () => {
      if (mode.value === 'fixed') p.value = paramError(p) ? p.value : midpoint(p);
      else if (p.min === p.max) { p.min = p.value; p.max = p.value; }
      p.mode = mode.value;
      changed();
    });
    form.append(mode);

    if (p.mode === 'fixed') {
      form.append(field('Value', 'value'));
    } else {
      const dash = document.createElement('span');
      dash.className = 'dash';
      dash.textContent = '–';
      form.append(field('Min', 'min'), dash, field('Max', 'max'));
      const sc = document.createElement('select');
      sc.className = 'scale';
      sc.title = 'Sampling: lin = uniform, log = log-uniform (for values spanning orders of magnitude)';
      sc.add(new Option('lin', 'lin'));
      sc.add(new Option('log', 'log'));
      sc.value = p.scale;
      sc.addEventListener('change', () => { p.scale = sc.value; changed(); });
      form.append(sc);
    }
    row.append(form);
    if (error) row.insertAdjacentHTML('beforeend', `<p class="param-error">${error}</p>`);
    return row;
  }

  // Build nested folders from the folder paths, e.g. Spacecraft > Radiators
  function renderSettings() {
    paramsEl.innerHTML = '';
    const nodes = new Map();      // path key -> element holding its children

    for (const folder of FOLDERS) {
      const inputs = folder.variables.filter((v) => v.input);
      if (!inputs.length && folder.path.length === 1) continue;

      let parent = paramsEl;
      folder.path.forEach((name, depth) => {
        const key = folder.path.slice(0, depth + 1).join(' > ');
        if (!nodes.has(key)) {
          const d = collapsible('folder:' + key, name, 'folder');
          parent.append(d);
          nodes.set(key, d);
        }
        parent = nodes.get(key);
      });

      // Parameters sit above any sub-folders of the same folder
      const firstSub = [...parent.children].find((c) => c.classList.contains('folder'));
      inputs.forEach((v) => parent.insertBefore(paramRow(paramByName(v.name)), firstSub || null));
    }
  }

  document.getElementById('reset').addEventListener('click', () => {
    resetParams();
    renderSettings();
    scheduleUpdate();
  });

  // ------------------------------------------------------------------
  // Axis selectors
  // ------------------------------------------------------------------

  const AXES = ['x', 'y', 'z', 'c'];
  const PHONE = window.matchMedia('(max-width: 800px)').matches;
  const TOUCH = window.matchMedia('(hover: none)').matches;
  const sel = Object.fromEntries(AXES.map((a) => [a, document.getElementById(`axis-${a}`)]));
  const log = Object.fromEntries(AXES.map((a) => [a, document.getElementById(`log-${a}`)]));
  const maxPointsEl = document.getElementById('max-points');

  function buildSelectors() {
    for (const a of AXES) {
      const s = sel[a];
      if (a === 'z' || a === 'c') s.add(new Option('— none —', ''));
      for (const folder of FOLDERS) {
        const og = document.createElement('optgroup');
        og.label = folder.path.join(' › ');
        folder.variables.forEach((v) =>
          og.append(Object.assign(
            new Option(v.label + (v.input ? '  (input)' : ''), v.name),
            { title: v.description })));
        s.append(og);
      }
      const info = infoButton(() => s.value);
      const wrap = document.createElement('span');
      wrap.className = 'select-row';
      s.before(wrap);
      wrap.append(cascadeMenu(s, a === 'z' || a === 'c'), s, info);
      s.hidden = true;                    // the menu drives the hidden select
      const toggleInfo = () => { info.style.visibility = s.value ? 'visible' : 'hidden'; };
      s.addEventListener('change', toggleInfo);
      s.addEventListener('change', scheduleUpdate);
      log[a].addEventListener('change', scheduleUpdate);
    }
    maxPointsEl.addEventListener('change', scheduleUpdate);
    document.getElementById('resample').addEventListener('click', () => {
      seed = Math.floor(Math.random() * 1e9);
      scheduleUpdate();
    });
  }

  // Cascading menu: folders open sideways, matching the settings panel.
  // Picking a variable sets the hidden <select> and fires its change event.
  function cascadeMenu(select, allowNone) {
    const root = document.createElement('div');
    root.className = 'cascade';

    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'cascade-button';
    root.append(button);

    const setLabel = () => {
      button.textContent = select.value ? label(select.value) : '— none —';
      button.classList.toggle('is-input', !!(INFO[select.value] || {}).input);
      button.title = select.value || '';
    };
    select.addEventListener('change', setLabel);

    // Build a tree of folders from the folder paths
    const tree = { children: new Map(), variables: [] };
    for (const folder of FOLDERS) {
      let node = tree;
      for (const name of folder.path) {
        if (!node.children.has(name)) node.children.set(name, { children: new Map(), variables: [] });
        node = node.children.get(name);
      }
      node.variables.push(...folder.variables);
    }

    const close = () => {
      root.classList.remove('open');
      root.querySelectorAll('li.open').forEach((li) => li.classList.remove('open'));
    };

    const pick = (value) => {
      select.value = value;
      select.dispatchEvent(new Event('change'));
      close();
    };

    // Open a sub-menu to the left if it would run off the right edge
    function flipIfNeeded(li) {
      const sub = li.querySelector(':scope > .cascade-menu');
      sub.classList.remove('flip');
      if (sub.getBoundingClientRect().right > window.innerWidth - 8) sub.classList.add('flip');
    }

    function menu(node, isTop) {
      const ul = document.createElement('ul');
      ul.className = 'cascade-menu' + (node.children.size ? '' : ' leaves');

      if (isTop) {
        const key = document.createElement('li');
        key.className = 'key';
        key.innerHTML = '<span class="dot input"></span>Input you set'
          + '<span class="dot result"></span>Calculated result';
        ul.append(key);
      }
      if (isTop && allowNone) {
        const li = document.createElement('li');
        li.className = 'item';
        li.textContent = '— none —';
        li.addEventListener('click', () => pick(''));
        ul.append(li);
      }
      for (const [name, child] of node.children) {
        const li = document.createElement('li');
        li.className = 'folder';
        li.innerHTML = `<span>${name}</span>`;
        li.append(menu(child, false));
        // Hover opens on desktop; click toggles for touch screens
        li.addEventListener('mouseenter', () => {
          if (TOUCH) return;                // touch screens use tap instead
          [...ul.children].forEach((x) => x !== li && x.classList.remove('open'));
          li.classList.add('open');
          flipIfNeeded(li);
        });
        li.firstChild.addEventListener('click', (e) => {
          e.stopPropagation();
          li.classList.toggle('open');
          flipIfNeeded(li);
        });
        ul.append(li);
      }
      for (const v of node.variables) {
        const li = document.createElement('li');
        li.className = 'item ' + (v.input ? 'input' : 'result');
        li.innerHTML = `<span class="dot ${v.input ? 'input' : 'result'}"></span>`;
        li.append(v.label);
        li.title = v.description;
        li.addEventListener('click', (e) => { e.stopPropagation(); pick(v.name); });
        ul.append(li);
      }
      return ul;
    }

    root.append(menu(tree, true));
    button.addEventListener('click', (e) => {
      e.stopPropagation();
      const opening = !root.classList.contains('open');
      document.querySelectorAll('.cascade.open').forEach((c) => c.classList.remove('open'));
      if (opening) root.classList.add('open'); else close();
    });
    document.addEventListener('click', (e) => { if (!root.contains(e.target)) close(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });

    setLabel();
    return root;
  }

  // ------------------------------------------------------------------
  // Monte Carlo sampling
  // ------------------------------------------------------------------

  // Seeded random numbers (mulberry32) so a view can be reproduced exactly
  function rng(seed_) {
    let a = seed_ >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Monte Carlo: each sample draws every ranged input independently
  function sample(n) {
    const rand = rng(seed);
    const configs = [];
    for (let i = 0; i < n; i++) {
      const c = {};
      for (const p of params) {
        if (p.mode === 'fixed') { c[p.name] = p.value; continue; }
        const u = rand();
        c[p.name] = p.scale === 'log'
          ? Math.exp(Math.log(p.min) + u * (Math.log(p.max) - Math.log(p.min)))
          : p.min + u * (p.max - p.min);
      }
      configs.push(c);
    }
    return configs;
  }

  // ------------------------------------------------------------------
  // Plot
  // ------------------------------------------------------------------

  const statusEl = document.getElementById('status');
  const plotEl = document.getElementById('plot');

  // Sequential, single hue: light to dark blue
  const COLORSCALE = [[0, '#c6dbef'], [0.5, '#4a8bc9'], [1, '#08306b']];

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle('error', !!isError);
  }

  function logTicks(min, max) {
    const vals = [], text = [];
    for (let e = Math.floor(min); e <= Math.ceil(max); e++) {
      vals.push(e);
      text.push(fmt(10 ** e));
    }
    return { tickvals: vals, ticktext: text };
  }

  function update() {
    const bad = params.filter((p) => paramError(p));
    if (bad.length) {
      setStatus(`Fix the settings for: ${bad.map((p) => `${label(p.name)} (${paramError(p)})`).join(', ')}`, true);
      return;
    }

    const axes = AXES.filter((a) => sel[a].value);
    const names = Object.fromEntries(axes.map((a) => [a, sel[a].value]));
    const nSamples = Math.max(100, Number(maxPointsEl.value) || 20000);
    const configs = sample(nSamples);

    // Evaluate, keeping only points that can be drawn
    const data = Object.fromEntries(axes.map((a) => [a, []]));
    const hover = [];
    shown = [];

    for (const c of configs) {
      const out = Model.evaluate(c);
      const ok = axes.every((a) => {
        const v = out[names[a]];
        return Number.isFinite(v) && (!log[a].checked || v > 0);
      });
      if (!ok) continue;
      axes.forEach((a) => data[a].push(out[names[a]]));
      shown.push(c);
      hover.push(
        axes.map((a) => `<b>${label(names[a])}</b>: ${fmt(out[names[a]])}`).join('<br>')
        + '<br><i>Click for the full configuration</i>'
      );
    }

    const is3D = axes.includes('z');
    const marker = { size: is3D ? 3 : 5, opacity: 0.6 };

    if (names.c) {
      let cvals = data.c;
      const colorbar = { title: { text: label(names.c), side: 'right' }, thickness: 14 };
      if (log.c.checked) {
        cvals = cvals.map(Math.log10);
        let lo = Infinity, hi = -Infinity;
        for (const v of cvals) { if (v < lo) lo = v; if (v > hi) hi = v; }
        Object.assign(colorbar, logTicks(lo, hi));
      }
      Object.assign(marker, { color: cvals, colorscale: COLORSCALE, colorbar, showscale: true });
    } else {
      marker.color = '#1f5fae';
    }

    const trace = {
      type: is3D ? 'scatter3d' : 'scattergl',
      mode: 'markers',
      x: data.x, y: data.y,
      marker,
      text: hover,
      hovertemplate: '%{text}<extra></extra>',
    };
    if (is3D) trace.z = data.z;

    const axisLayout = (a) => {
      const axis = {
        title: { text: label(names[a]) },
        type: log[a].checked ? 'log' : 'linear',
        exponentformat: 'power',
        gridcolor: '#eceff2',
        zeroline: false,
      };
      // Narrow log ranges: label 2, 3, 4… between powers of ten
      if (log[a].checked && data[a].length) {
        let lo = Infinity, hi = -Infinity;
        for (const v of data[a]) { if (v < lo) lo = v; if (v > hi) hi = v; }
        if (Math.log10(hi / lo) < 3) axis.dtick = 'D1';
      }
      return axis;
    };

    const layout = {
      margin: { l: 70, r: 20, t: 20, b: 60 },
      showlegend: false,
      paper_bgcolor: '#fff',
      plot_bgcolor: '#fff',
      font: { family: 'system-ui, sans-serif', size: 13, color: '#1d2329' },
      hoverlabel: { bgcolor: '#fff', bordercolor: '#dde1e6', font: { color: '#1d2329' } },
      uirevision: axes.map((a) => names[a] + log[a].checked).join('|'),
    };
    // Dashed ground reference on 2D plots of space GPU-hour cost or price
    const REFERENCE = {
      cost_per_GPU_hour_space_: 'cost_per_GPU_hour_ground_',
      price_breakeven_GPU_hour_space_: 'price_breakeven_GPU_hour_ground_',
      price_customer_GPU_hour_space_: 'price_customer_GPU_hour_ground_',
      cost_per_GPU_hour_ratio_: 1,
      price_breakeven_ratio_: 1,
    };
    const ref = REFERENCE[names.y];
    if (!is3D && ref !== undefined && shown.length) {
      // Ground also varies between samples: use the median of the plotted ones
      let yRef = ref;
      if (typeof ref !== 'number') {
        const step = Math.max(1, Math.floor(shown.length / 2000));
        const g = [];
        for (let i = 0; i < shown.length; i += step) g.push(Model.evaluate(shown[i])[ref]);
        g.sort((u, w) => u - w);
        yRef = g[Math.floor(g.length / 2)];
      }
      layout.shapes = [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: yRef, y1: yRef,
                         line: { color: '#5f6b76', width: 1.5, dash: 'dash' } }];
      layout.annotations = [{ xref: 'paper', x: 1, y: log.y.checked ? Math.log10(yRef) : yRef,
                              text: typeof ref === 'number' ? 'parity with ground' : `ground (median): ${fmt(yRef)}`,
                              showarrow: false, xanchor: 'right', yanchor: 'bottom',
                              font: { size: 12, color: '#5f6b76' } }];
    }

    if (is3D) {
      layout.scene = { xaxis: axisLayout('x'), yaxis: axisLayout('y'), zaxis: axisLayout('z') };
    } else {
      layout.xaxis = axisLayout('x');
      layout.yaxis = axisLayout('y');
    }

    lastPlot = { trace, layout, names, axes, data };
    drawPlot(null);

    const plotted = axes.map((a) => `${{ x: 'X', y: 'Y', z: 'Z', c: 'colour' }[a]} = ${label(names[a])}`);
    setStatus(
      `${configs.length.toLocaleString()} Monte Carlo samples (seed ${seed})`
      + ` · ${data.x.length.toLocaleString()} valid`
      + ` · ${plotted.join(', ')}`
    );
  }

  // ------------------------------------------------------------------
  // Click a point: show its full configuration
  // ------------------------------------------------------------------

  let shown = [];        // configuration behind each plotted point
  let lastPlot = null;
  const detailsEl = document.getElementById('details');
  const detailsBody = document.getElementById('details-body');

  // Redraw with an optional ring around the selected point
  function drawPlot(index) {
    const { trace, layout, axes, data } = lastPlot;
    const traces = [trace];
    if (index !== null) {
      const ring = {
        type: trace.type, mode: 'markers', hoverinfo: 'skip', showlegend: false,
        x: [data.x[index]], y: [data.y[index]],
        marker: {
          size: trace.type === 'scatter3d' ? 8 : 14, color: 'rgba(0,0,0,0)',
          line: { color: '#d9480f', width: 3 },
        },
      };
      if (axes.includes('z')) ring.z = [data.z[index]];
      traces.push(ring);
    }
    Plotly.react(plotEl, traces, layout, { responsive: true, displaylogo: false });
  }

  // ---- Bottleneck analysis for one configuration ----

  const TARGET = 'cost_per_GPU_hour_space_';
  const SPACE_PARTS = ['compute', 'solar', 'radiator', 'structure', 'bus',
                       'launch', 'insurance', 'operations'];
  const CHART_LAYOUT = {
    margin: { l: 150, r: 50, t: 8, b: 30 },
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'system-ui, sans-serif', size: 11, color: '#1d2329' },
    xaxis: { gridcolor: '#e3e7eb', zeroline: false, ticksuffix: '' },
    yaxis: { automargin: true },
    showlegend: false, bargap: 0.35,
  };

  // % change in GPU-hour cost when each input is moved by ±step
  function sensitivity(config, step = 0.1) {
    const base = Model.evaluate(config)[TARGET];
    if (!Number.isFinite(base)) return [];
    const rows = [];
    for (const p of params) {
      const v0 = config[p.name];
      if (!v0) continue;
      const at = (sign) => Model.evaluate(Object.assign({}, config,
        { [p.name]: v0 * (1 + sign * step) }))[TARGET];
      const down = (at(-1) / base - 1) * 100;
      const up = (at(+1) / base - 1) * 100;
      rows.push({ name: p.name, down, up,
                  size: Math.max(Number.isFinite(down) ? Math.abs(down) : 1e9,
                                 Number.isFinite(up) ? Math.abs(up) : 1e9) });
    }
    return rows.filter((r) => r.size > 0.05).sort((a, b) => b.size - a.size);
  }

  function insights(config, out) {
    const box = document.createElement('section');
    box.className = 'insights';

    if (!Number.isFinite(out[TARGET])) {
      box.innerHTML = '<p class="hint">This configuration has no valid GPU-hour cost '
        + '(e.g. no racks, or the spacecraft does not fit on a launch).</p>';
      return box;
    }

    // 1. Where the GPU-hour cost comes from
    const parts = SPACE_PARTS.map((k) => ({ k, v: out[`cost_per_GPU_hour_${k}_space_`] }))
      .sort((a, b) => a.v - b.v);
    box.insertAdjacentHTML('beforeend',
      `<h3>Where the GPU-hour cost comes from ${infoText('breakdown')}</h3>`
      + `<p class="hint">Space ${fmt(out[TARGET])} $/GPU-hour · ground `
      + `${fmt(out.cost_per_GPU_hour_ground_)} $/GPU-hour</p>`);
    const c1 = document.createElement('div');
    c1.className = 'mini-chart';
    box.append(c1);

    // 2. What moves it
    const rows = sensitivity(config).slice(0, 12).reverse();
    box.insertAdjacentHTML('beforeend',
      `<h3>What moves it: each input ±10% ${infoText('sensitivity')}</h3>`
      + '<p class="hint">Change in GPU-hour cost. The longest bars are the '
      + 'bottlenecks; inputs with no effect are not shown.</p>');
    const c2 = document.createElement('div');
    c2.className = 'mini-chart';
    c2.style.height = Math.max(160, 26 * rows.length + 50) + 'px';
    box.append(c2);

    requestAnimationFrame(() => {
      Plotly.newPlot(c1, [{
        type: 'bar', orientation: 'h',
        y: parts.map((p) => ({ compute: 'Compute (racks)', solar: 'Solar panels',
          radiator: 'Radiators' }[p.k] || p.k[0].toUpperCase() + p.k.slice(1))),
        x: parts.map((p) => p.v),
        marker: { color: '#1f5fae' },
        text: parts.map((p) => `${fmt(p.v)} (${Math.round(100 * p.v / out[TARGET])}%)`),
        textposition: 'outside', cliponaxis: false,
        hovertemplate: '%{y}: %{x:.3g} $/GPU-hour<extra></extra>',
      }], Object.assign({}, CHART_LAYOUT, {
        margin: { l: 80, r: 80, t: 4, b: 30 },
        xaxis: Object.assign({}, CHART_LAYOUT.xaxis, { title: { text: '$ per GPU-hour' } }),
      }), { displayModeBar: false, responsive: true });

      const clip = (x) => (Number.isFinite(x) ? x : NaN);
      Plotly.newPlot(c2, [
        { type: 'bar', orientation: 'h', name: 'Input −10%',
          y: rows.map((r) => label(r.name)), x: rows.map((r) => clip(r.down)),
          marker: { color: '#9cc3ea' },
          hovertemplate: 'Input −10%: %{x:+.3g}% GPU-hour cost<extra></extra>' },
        { type: 'bar', orientation: 'h', name: 'Input +10%',
          y: rows.map((r) => label(r.name)), x: rows.map((r) => clip(r.up)),
          marker: { color: '#1f5fae' },
          hovertemplate: 'Input +10%: %{x:+.3g}% GPU-hour cost<extra></extra>' },
      ], Object.assign({}, CHART_LAYOUT, {
        barmode: 'group', bargap: 0.25, bargroupgap: 0.05, showlegend: true,
        legend: { orientation: 'h', y: -0.12, x: 0 },
        margin: { l: 10, r: 10, t: 4, b: 50 },
        xaxis: Object.assign({}, CHART_LAYOUT.xaxis, { ticksuffix: '%', zeroline: true, zerolinecolor: '#5f6b76' }),
      }), { displayModeBar: false, responsive: true });
    });

    box.querySelectorAll('button.info-static').forEach((b) =>
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        popover.innerHTML = b.dataset.text;
        popover.hidden = false;
        const r = b.getBoundingClientRect();
        popover.style.left = Math.max(8, Math.min(r.left, innerWidth - popover.offsetWidth - 8)) + 'px';
        popover.style.top = (r.bottom + 6) + 'px';
      }));
    return box;
  }

  const INSIGHT_TEXT = {
    breakdown: '<strong>GPU-hour cost breakdown</strong><p>Each part\'s lifetime cost per GW '
      + 'divided by the GPU-hours delivered per GW. The parts add up to the average '
      + 'cost per GPU-hour, so the biggest bar is where the money goes.</p>',
    sensitivity: '<strong>Sensitivity</strong><p>Each input is moved 10% down and 10% up '
      + 'on its own, everything else fixed, and the GPU-hour cost recalculated. Long bars '
      + 'are bottlenecks. A bar on one side only means a threshold: e.g. extra solar '
      + 'power does nothing until it is enough for one more whole rack.</p>',
  };
  const infoText = (key) =>
    `<button type="button" class="info info-static" data-text="${INSIGHT_TEXT[key].replace(/"/g, '&quot;')}">ⓘ</button>`;

  // Find the cheapest GPU-hour among the plotted points and analyse it
  function analyseCheapest() {
    let best = -1, bestCost = Infinity;
    shown.forEach((c, i) => {
      const v = Model.evaluate(c)[TARGET];
      if (v < bestCost) { bestCost = v; best = i; }
    });
    if (best < 0) {
      setStatus('No plotted point has a valid GPU-hour cost.', true);
      return;
    }
    showDetails(shown[best]);
    drawPlot(best);
  }

  function showDetails(config) {
    const out = Model.evaluate(config);
    const plottedNames = Object.values(lastPlot.names);
    detailsBody.innerHTML = '';

    const summary = document.createElement('dl');
    summary.className = 'plotted';
    for (const n of plottedNames) {
      summary.insertAdjacentHTML('beforeend',
        `<dt>${label(n)}</dt><dd>${fmt(out[n])}</dd>`);
    }
    detailsBody.append(summary);
    detailsBody.append(insights(config, out));

    const nodes = new Map();
    for (const folder of FOLDERS) {
      let parent = detailsBody;
      folder.path.forEach((name, depth) => {
        const key = folder.path.slice(0, depth + 1).join(' > ');
        if (!nodes.has(key)) {
          const d = collapsible('detail:' + key, name, 'folder');
          parent.append(d);
          nodes.set(key, d);
        }
        parent = nodes.get(key);
      });

      const table = document.createElement('table');
      for (const v of [...folder.variables].sort((a, b) => b.input - a.input)) {
        const tr = document.createElement('tr');
        if (v.input) tr.className = 'input';
        if (plottedNames.includes(v.name)) tr.classList.add('plotted-row');
        tr.innerHTML = `<td>${v.label} </td><td>${fmt(out[v.name])}</td>`;
        tr.firstChild.append(infoButton(v.name));
        tr.title = v.name + (v.input ? ' (input)' : '');
        table.append(tr);
      }
      const firstSub = [...parent.children].find((c) => c.tagName === 'DETAILS');
      parent.insertBefore(table, firstSub || null);
    }
    if (detailsEl.hidden) {
      detailsEl.hidden = false;
      requestAnimationFrame(() => Plotly.Plots.resize(plotEl));   // reflow once
    }
  }

  function attachClick() {
    plotEl.on('plotly_click', (e) => {
      const pt = e.points.find((q) => q.curveNumber === 0);
      if (!pt) return;
      const index = pt.pointNumber ?? pt.pointIndex;
      if (!(index >= 0 && index < shown.length)) return;
      // Redraw after Plotly has finished handling the click: redrawing a 3D
      // scene from inside its own click event breaks Plotly's WebGL renderer.
      setTimeout(() => {
        try {
          showDetails(shown[index]);
          drawPlot(index);
        } catch (err) {
          console.error(err);
          setStatus(`Could not show that point: ${err.message}`, true);
        }
      }, 0);
    });
  }

  document.getElementById('details-close').addEventListener('click', () => {
    detailsEl.hidden = true;
    if (lastPlot) drawPlot(null);
    requestAnimationFrame(() => Plotly.Plots.resize(plotEl));
  });

  let timer = null;
  function scheduleUpdate() {
    clearTimeout(timer);
    setStatus('Calculating…');
    timer = setTimeout(update, 30);
  }

  // ------------------------------------------------------------------
  // Views: presets, saved views, export
  // ------------------------------------------------------------------

  // x, y, z, c = variable names ('' for none); log = axes on a log scale
  const T = 'cost_per_GPU_hour_space_';     // the target: minimise this
  const PRESETS = [
    { name: 'GPU-hour cost vs total spacecraft cost per GW',
      x: 'cost_spacecraft_per_GW_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs solar panel cost share',
      x: 'cost_per_GPU_hour_solar_space_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs spacecraft size',
      x: 'power_compute_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs solar panel area',
      x: 'area_solar_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs radiator area',
      x: 'area_radiator_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs solar panel efficiency',
      x: 'efficiency_solar_', y: T, c: 'lifetime_years_', log: 'y' },
    { name: 'GPU-hour cost vs radiator temperature',
      x: 'temp_radiator_C_', y: T, c: 'lifetime_years_', log: 'y' },
    { name: 'GPU-hour cost vs solar panel cost ($/m²)',
      x: 'cost_solar_per_m2_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs radiator cost ($/m²)',
      x: 'cost_radiator_per_m2_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs rack price',
      x: 'price_per_rack_', y: T, c: 'lifetime_years_', log: 'y' },
    { name: 'GPU-hour cost vs radiator sizing margin',
      x: 'margin_radiator_', y: T, c: 'lifetime_years_', log: 'y' },
    { name: 'GPU-hour cost vs launch price',
      x: 'price_per_launch_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs launch payload',
      x: 'payload_per_launch_', y: T, c: 'lifetime_years_', log: 'y' },
    { name: 'GPU-hour cost vs overhead power',
      x: 'power_overhead_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs bus mass',
      x: 'mass_bus_', y: T, c: 'lifetime_years_', log: 'xy' },
    { name: 'GPU-hour cost vs structure mass fraction',
      x: 'fraction_structure_', y: T, c: 'lifetime_years_', log: 'y' },
    { name: 'Space / ground GPU-hour cost ratio',
      x: 'cost_spacecraft_hardware_per_GW_', y: 'cost_per_GPU_hour_ratio_', log: 'xy' },
    { name: 'Break-even price vs GPU-hour cost',
      x: T, y: 'price_breakeven_GPU_hour_space_', c: 'lifetime_years_', log: 'xy' },
    { name: 'NPV vs GPU-hour cost',
      x: T, y: 'NPV_space_per_GW_', c: 'lifetime_years_', log: 'x' },
    { name: 'Solar panels: mass vs power',
      x: 'mass_solar_', y: 'power_solar_', log: 'xy' },
    { name: 'Radiators: mass vs heat rejected',
      x: 'mass_radiator_', y: 'power_radiator_', log: 'xy' },
    { name: '3D: solar area & radiator temperature → GPU-hour cost',
      x: 'area_solar_', y: 'temp_radiator_C_', z: T, c: 'lifetime_years_', log: 'xz' },
  ];

  const STORAGE_KEY = 'space-dc-explorer.views';
  const savedViews = () => JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');

  function currentView(name) {
    return {
      name,
      x: sel.x.value, y: sel.y.value, z: sel.z.value, c: sel.c.value,
      log: AXES.filter((a) => log[a].checked).join(''),
      maxPoints: Number(maxPointsEl.value),
      seed,
      params: params.map((p) => Object.assign({}, p)),
    };
  }

  // Presets only set the axes; saved views also restore parameters.
  function applyView(view) {
    for (const a of AXES) {
      sel[a].value = view[a] || '';
      log[a].checked = (view.log || '').includes(a);
      sel[a].dispatchEvent(new Event('change'));
    }
    if (view.maxPoints) maxPointsEl.value = view.maxPoints;
    if (view.seed) seed = view.seed;
    if (view.params) {
      resetParams();
      for (const saved of view.params) {
        const p = paramByName(saved.name);
        if (!p) continue;
        if (saved.mode) Object.assign(p, saved, { name: p.name });
        else if (saved.values) {           // views saved before Monte Carlo
          const v = saved.values.filter((x, i) => saved.on[i]);
          if (v.length) Object.assign(p, v.length === 1
            ? { mode: 'fixed', value: v[0] }
            : { mode: 'range', min: Math.min(...v), max: Math.max(...v),
                scale: Math.max(...v) / Math.min(...v) > 20 ? 'log' : 'lin' });
        }
      }
      renderSettings();
    }
    scheduleUpdate();
  }

  const presetsEl = document.getElementById('presets');
  const savedEl = document.getElementById('saved');

  function viewButton(view, onDelete) {
    const wrap = document.createElement('li');
    wrap.className = 'view';
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = view.name;
    b.addEventListener('click', () => {
      document.querySelectorAll('#view-list li.active').forEach((x) => x.classList.remove('active'));
      wrap.classList.add('active');
      applyView(view);
    });
    wrap.append(b);
    if (onDelete) {
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'remove';
      del.textContent = '×';
      del.title = 'Delete saved view';
      del.addEventListener('click', onDelete);
      wrap.append(del);
    }
    return wrap;
  }

  function renderViews() {
    presetsEl.replaceChildren(...PRESETS.map((v) => viewButton(v)));
    const saved = savedViews();
    savedEl.replaceChildren(...(saved.length
      ? saved.map((v, i) => viewButton(v, () => {
          const list = savedViews();
          list.splice(i, 1);
          localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
          renderViews();
        }))
      : [Object.assign(document.createElement('li'),
          { className: 'hint', textContent: 'None yet. Use "Save current view" under the plot.' })]));
  }

  function download(filename, text, type) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  document.getElementById('save-view').addEventListener('click', () => {
    const name = prompt('Name for this view:',
      `${label(sel.y.value)} vs ${label(sel.x.value)}`);
    if (!name) return;
    const list = savedViews().filter((v) => v.name !== name);
    list.push(currentView(name));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    renderViews();
  });

  document.getElementById('download-view').addEventListener('click', () => {
    download('view.json', JSON.stringify(currentView('Downloaded view'), null, 1),
             'application/json');
  });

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
      applyView(view);
    } catch (err) {
      setStatus(`Could not read ${file.name}: ${err.message}`, true);
    }
    loadInput.value = '';
  });

  // Export every plotted point: plotted variables first, then all inputs.
  document.getElementById('analyse-cheapest').addEventListener('click', analyseCheapest);

  document.getElementById('export-points').addEventListener('click', () => {
    if (!shown.length) return;
    const plotted = [...new Set(AXES.map((a) => sel[a].value).filter(Boolean))];
    const columns = [...plotted, ...params.map((p) => p.name).filter((n) => !plotted.includes(n))];
    const rows = [columns.join(',')];
    for (const c of shown) {
      const out = Model.evaluate(c);
      rows.push(columns.map((n) => out[n]).join(','));
    }
    download('points.csv', rows.join('\n'), 'text/csv');
  });

  // ------------------------------------------------------------------

  // ---- Phones: settings drawer ----
  const settingsEl = document.getElementById('settings');
  const backdrop = document.getElementById('backdrop');
  const openSettings = (open) => {
    settingsEl.classList.toggle('open', open);
    backdrop.hidden = !open;
  };
  document.getElementById('settings-open').addEventListener('click', () => openSettings(true));
  document.getElementById('settings-close').addEventListener('click', () => openSettings(false));
  backdrop.addEventListener('click', () => openSettings(false));
  // Close the drawer after picking a view, so the plot is visible
  document.getElementById('view-list').addEventListener('click', (e) => {
    if (PHONE && e.target.closest('li.view > button:first-child')) openSettings(false);
  });
  if (PHONE) maxPointsEl.value = 5000;    // lighter default for phones

  // ---- Tabs: Explorer / Model equations ----
  let mathRendered = false;
  document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach((x) =>
      x.setAttribute('aria-selected', String(x === b)));
    document.querySelectorAll('.tab').forEach((t) => { t.hidden = t.id !== 'tab-' + b.dataset.tab; });
    if (b.dataset.tab === 'model' && !mathRendered && window.renderMathInElement) {
      renderMathInElement(document.getElementById('tab-model'), {
        delimiters: [{ left: '\\[', right: '\\]', display: true },
                     { left: '\\(', right: '\\)', display: false }],
      });
      mathRendered = true;
    }
    if (b.dataset.tab === 'explorer') requestAnimationFrame(() => Plotly.Plots.resize(plotEl));
  }));

  resetParams();
  renderSettings();
  buildSelectors();
  renderViews();
  presetsEl.querySelector("button").click();
  setTimeout(function wait() {
    if (plotEl.on) attachClick(); else setTimeout(wait, 100);
  }, 100);

})();
