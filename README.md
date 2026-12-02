# Space Data Centres

How much does a GPU-hour cost when the data centre is a spacecraft in orbit, and can it beat a data centre on the ground?

**Live explorer: https://daniel-macswayne.github.io/space-data-centres/**

A month-by-month Monte Carlo simulation of solar-powered AI compute in a dawn-dusk sun-synchronous orbit. Each sample is a fleet of identical spacecraft: its parameters are drawn from ranges, the spacecraft is designed (solar arrays sized → racks fill the power budget → radiators sized to the heat → structure), and the fleet is built up on Starship and maintained to its size, one month at a time: solar degradation, GPU failures, losses, retirements and replacements, scale efficiency, running costs and discounting. The GPU-hour price is set cost-plus from the break-even price. A ground data centre with the same compute runs through the same months for comparison.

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

The code is a tree of classes that mirrors the config file. Every input and
result has a dotted name from where it sits, e.g. `Spacecraft.Solar_Panels.Area`
(an input) and `Spacecraft.Solar_Panels.Mass` (a result); the website uses the
same names. Classes, methods and functions end in `_`; attributes do not.

```
Simulation_                              simulation.py   the monthly loop
├── Environment                                          (inputs only)
├── Spacecraft_                          spacecraft.py   designed at launch
│   ├── Solar_Panels_
│   ├── Thermal_System_  → Radiators_, Cooling_Loop_
│   ├── Compute_Racks_   → Rack_
│   ├── Bus_, Structure_
│   └── Reliability                                      (inputs only)
├── Launch_Vehicle_, Deployment_         launch.py       per launch; launch rate
├── Fleet_                               fleet.py        pools stepped each month
│   ├── Lifecycle_                                       one satellite's life
│   └── Capital, Costs, Finance, Breakdown               finance.py
├── Scale_Efficiency_, Operations_, Market_   economics.py   learning, running costs, pricing
├── Ground_Data_Centre_                  ground.py       the comparison
├── Comparison_                          finance.py
└── Steady_State_                        steady_state.py
```

Supporting pieces: `component.py` (`Component_`, `Output_`, `Record_`: the
building blocks), `config.py` (`Config_`, `Parameter_`, `Inputs_`: the YAML and
the samples), `results.py` (`Results_`, normalisers), `web.py` (`Explorer_`:
what the website calls).

A result is declared on its class, with its label and unit:

```python
class Solar_Panels_(Part_):

    @Output_('Solar panel mass', 'kg')
    def Mass(self):
        """Areal mass × area."""
        return self.Mass_Per_M2 * self.Area
```

The main loop:

```python
for month in self.Months:
    fleet = self.Fleet.Step_(month)                 # age, retire, launch; book costs
    self.Ground_Data_Centre.Step_(month, fleet)     # the same compute on the ground
space = self.Fleet.Settle_()                        # cost-plus pricing
ground = self.Ground_Data_Centre.Settle_()
```

## Running it

```bash
pip install numpy pyyaml matplotlib
python -m spacedc            # run the defaults and show a few plots
python -m tests              # run the tests
```

From Python:

```python
from spacedc import Config_, Simulation_
config = Config_.Load_().With_({'Spacecraft.Reliability.Mean_Satellite_Lifetime': {'value': 7}})
r = Simulation_(config.Sample_(n=20000)).Run_()
r.Value_('Fleet.Finance.Breakeven_Price')
r.Normalised_('Fleet.Finance.Capital', per='kg')    # capital per kg
r.Fan_('Fleet.Finance.Cash', per='GW')              # monthly percentiles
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
