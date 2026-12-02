// Runs the Python model (spacedc) in the browser with Pyodide, off the main
// thread so the page stays responsive. Messages: {id, cmd, args} -> {id, result|error}.

importScripts('https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.js');

// Every file of the Python package (checked by tests/test_web.py)
const FILES = [
  'spacedc/__init__.py',
  'spacedc/component.py',
  'spacedc/config.py',
  'spacedc/economics.py',
  'spacedc/finance.py',
  'spacedc/fleet.py',
  'spacedc/ground.py',
  'spacedc/launch.py',
  'spacedc/results.py',
  'spacedc/simulation.py',
  'spacedc/spacecraft.py',
  'spacedc/steady_state.py',
  'spacedc/web.py',
];

let api = null;
let pyodide = null;

const text = async (path) => {
  const response = await fetch(new URL(`../${path}`, self.location), { cache: 'no-cache' });
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.text();
};

async function init() {
  const progress = (message) => postMessage({ progress: message });
  progress('Loading Python…');
  const py = pyodide = await loadPyodide();
  progress('Loading NumPy…');
  await py.loadPackage(['numpy', 'pyyaml']);
  progress('Loading the model…');
  const files = await Promise.all(FILES.map(text));
  py.FS.mkdirTree('/home/pyodide/spacedc');
  FILES.forEach((f, i) => py.FS.writeFile(`/home/pyodide/${f}`, files[i]));
  api = py.pyimport('spacedc.web').Explorer;
  const [config, views] = await Promise.all([text('config/parameters.yaml'), text('config/views.yaml')]);
  return { catalogue: convert(api.Catalogue_(config)), views: convert(api.Views_(views)) };
}

// Python -> plain JavaScript objects and arrays
function convert(value) {
  if (value && typeof value.toJs === 'function') {
    const js = value.toJs({ dict_converter: Object.fromEntries, create_pyproxies: false });
    value.destroy();
    return js;
  }
  return value;
}

const ready = init();

onmessage = async ({ data: { id, cmd, args } }) => {
  try {
    const result = cmd === 'init' ? await ready : (await ready, convert(callPython(cmd, args)));
    postMessage({ id, result });
  } catch (err) {
    postMessage({ id, error: String(err && err.message || err) });
  }
};

function callPython(cmd, args) {
  const fn = api[cmd];
  if (!fn || !cmd.endsWith('_')) throw new Error(`Unknown command ${cmd}`);
  // Plain JS objects and arrays become Python dicts and lists
  const pyArgs = (args || []).map((a) => (a !== null && typeof a === 'object'
    ? pyodide.toPy(a) : a));
  return fn(...pyArgs);
}
