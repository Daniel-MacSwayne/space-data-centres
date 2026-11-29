"""
Check that the web viewer matches the Python model:
  1. docs/defaults.js holds the same parameter specs (fixed values and
     ranges) as INDEPENDENT_
  2. docs/model.js gives the same results as the Python model on randomly
     chosen Monte Carlo samples
Requires Node.js. Exits with an error if either check fails.
"""
import json
import runpy
import subprocess
from pathlib import Path

import numpy as np

ROOT_ = Path(__file__).resolve().parent.parent
N_CHECK_ = 300

g_ = runpy.run_path(str(ROOT_ / 'ai_data_centres.py'))
V_, INDEPENDENT_, N_ = g_['V_'], g_['INDEPENDENT_'], g_['N_SAMPLES_']

# --- 1. Defaults parity ---
text_ = (ROOT_ / 'docs' / 'defaults.js').read_text()
web_ = json.loads(text_[text_.index('{'):text_.rindex('}') + 1])
web_specs_ = {
    v_['name']: v_['spec']
    for f_ in web_['folders'] for v_ in f_['variables'] if v_['input']
}
if web_specs_ != INDEPENDENT_:
    stale_ = sorted(
        k_ for k_ in set(web_specs_) | set(INDEPENDENT_)
        if web_specs_.get(k_) != INDEPENDENT_.get(k_)
    )
    print('MISMATCH: docs/defaults.js is out of date for:', stale_)
    print('Run: python3 tools/export_web_defaults.py')
    raise SystemExit(1)
print('OK: web defaults match the Python defaults.')

# --- 2. Model parity on random samples ---
rng_ = np.random.default_rng(1)
cases_ = []
for k_ in rng_.choice(N_, N_CHECK_, replace=False):
    at_ = lambda a_: float(np.broadcast_to(a_, (N_,))[k_])
    expected_ = {}
    for name_, array_ in V_.items():
        x_ = at_(array_)
        expected_[name_] = None if np.isnan(x_) else (
            ('Infinity' if x_ > 0 else '-Infinity') if np.isinf(x_) else x_)
    cases_.append({
        'inputs': {name_: at_(V_[name_]) for name_ in INDEPENDENT_},
        'expected': expected_,
    })

script_ = r'''
const { evaluate } = require(process.argv[1]);
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const fails = [];
for (const c of cases) {
  const got = evaluate(c.inputs);
  for (const [k, e] of Object.entries(c.expected)) {
    const g = got[k];
    let ok;
    if (g === undefined) ok = false;
    else if (e === null) ok = Number.isNaN(g);
    else if (typeof e === 'string') ok = g === Number(e);
    else ok = Math.abs(g - e) <= 1e-9 * Math.max(1, Math.abs(e));
    if (!ok) fails.push(`${k}: python=${e} js=${g}`);
  }
}
console.log(JSON.stringify(fails.slice(0, 20)));
process.exit(fails.length ? 1 : 0);
'''
result_ = subprocess.run(
    ['node', '-e', script_, str(ROOT_ / 'docs' / 'model.js')],
    input=json.dumps(cases_), capture_output=True, text=True
)
fails_ = json.loads(result_.stdout or '[]')
if result_.returncode == 0:
    print(f'OK: JS matches Python on {N_CHECK_} samples, '
          f'{len(V_)} variables each.')
else:
    print('MISMATCH:', *fails_, result_.stderr, sep='\n')
    raise SystemExit(1)
