# Space Data Centres

How much does a GPU-hour cost when the data centre is a spacecraft in orbit, and can it beat a data centre on the ground?

**Live explorer: https://daniel-macswayne.github.io/space-data-centres/**

A month-by-month Monte Carlo simulation of solar-powered AI compute in a dawn-dusk sun-synchronous orbit. Each sample is one spacecraft: its parameters are drawn from ranges, it is designed at month 0 (solar arrays sized → racks fill the power budget → radiators sized to the heat → structure), launched on Starship, then stepped through its life one month at a time: solar degradation, GPU failures, falling GPU-hour prices, revenue, running costs and discounting. A ground data centre with the same compute runs through the same months for comparison.

## How it fits together

All logic is in Python. The website runs that same Python in the browser with [Pyodide](https://pyodide.org), so there is one model and no duplication.

| Path | What it is |
|---|---|
| `config/parameters.yaml` | Every input: label, unit, description, and a fixed value or a range to sample. The single source of defaults. |
| `config/views.yaml` | Preset plots for the website. |
| `spacedc/` | The Python model, laid out by subsystem (below). |
| `index.html`, `web/` | The website: interface and plots only (JavaScript, Plotly). `web/worker.js` loads Pyodide and the package. |
| `tests/` | Model tests. `python -m tests` (pytest also works). |
| `legacy/` | The original one-shot model, kept as the reference the tests check the design against. |

### The Python package

```
spacedc/
├── config.py          load the YAML, draw Monte Carlo samples
├── spacecraft/        design at month 0
│   ├── solar.py, thermal.py, compute.py, bus.py
│   └── design.py      combines them into one spacecraft
├── launch.py          spacecraft per launch, launch cost share
├── capital.py         capital cost, space and ground
├── operations.py      each month: degraded power, surviving GPUs, GPU-hours
├── market.py          each month: GPU-hour price, discount factor
├── ground.py          each month: the ground data centre
├── finance.py         ledger of monthly cash flows → NPV, payback, break-even, breakdown
├── history.py         monthly series for fan charts
├── metrics.py         normalisers: per kg, per $, per GW, per launch, per GPU-hour …
├── results.py         every result as a labelled variable
├── simulation.py      the main loop
└── web.py             the functions the website calls
```

The main loop in `simulation.py` reads as:

```python
craft  = design_spacecraft(p)
launch = plan_launch(craft, p)
...
for month in range(n_months):
    clock  = get_clock(month, p)
    market = get_market(p, clock)
    power  = get_power(craft, p, clock)
    ops    = get_space_operations(craft, power, p, clock)
    space.record_month(clock, ops.gpu_hours, market, get_space_costs(craft, p, clock), ...)
    ...
```

## Running it

```bash
pip install numpy pyyaml matplotlib
python -m spacedc            # run the defaults and show a few plots
python -m tests              # run the tests
```

From Python:

```python
from spacedc import run
r = run(n=20000, overrides={'operations.lifetime': {'value': 7}})
r.value('finance.space.cost_per_gpu_hour')
r.normalised('capital.space.total', per='kg')       # capital cost per kg
r.fan('space.cash', per='GW')                        # monthly percentiles
```

## The website locally

Pyodide cannot load from `file://`, so serve the folder:

```bash
python -m http.server
```

then open http://localhost:8000.

## Tests before every commit

```bash
git config core.hooksPath .githooks
```

## Licence

MIT. See [LICENSE](LICENSE).

Authored by Daniel MacSwayne, PhD Student.
