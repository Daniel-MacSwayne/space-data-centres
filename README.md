# Space Data Centres

How much does a GPU-hour cost when the data centre is a spacecraft in orbit, and can it beat a data centre on the ground?

**Live explorer: https://daniel-macswayne.github.io/space-data-centres/**

This is a Monte Carlo model of solar-powered AI compute in a dawn-dusk sun-synchronous orbit. Each sample is one spacecraft design: solar arrays power GPU racks (Vera Rubin NVL72-class), radiators sized to the heat load reject it, and Starship launches it. The model works out the upfront cost, GPU-hours delivered over the mission life, and the average cost per GPU-hour, then compares them with an equivalent ground data centre.

## The explorer

- **Settings (left):** every input is either fixed or sampled from a range (linear or log). Changes recompute instantly in the browser.
- **Plot:** choose any variables for the X, Y and Z axes and colour. Click a point to see its full configuration, where its GPU-hour cost comes from, and which inputs move it most.
- **Preset views:** ready-made plots, mostly of GPU-hour cost against each driver.
- **Model equations tab:** every equation in the model, with explanations and the matching variable names in the code.
- Views can be saved, downloaded and shared; plotted points can be exported to CSV.

## Repository layout

| Path | What it is |
|---|---|
| `ai_data_centres.py` | The model in Python (NumPy). Run it to sample the design space and draw the example plots. |
| `docs/` | The website (served by GitHub Pages). `model.js` is the same model in JavaScript. |
| `docs/defaults.js` | Parameter ranges, labels and descriptions, **generated** from the Python. Do not edit by hand. |
| `tools/export_web_defaults.py` | Regenerates `docs/defaults.js`; also defines the folder layout and descriptions. |
| `tools/check_web_model.py` | Checks that the web defaults match the Python, and that the JS model gives identical results on random samples. |

## Running the Python model

```bash
pip install numpy matplotlib
python ai_data_centres.py
```

Edit the ranges in `INDEPENDENT_` at the top of the file. `Fixed_(value)` keeps a parameter constant; `Range_(min, max, 'lin' | 'log')` samples it.

## Keeping the website in sync

The Python file is the source of truth for parameter ranges. After changing it:

```bash
python tools/export_web_defaults.py   # regenerate docs/defaults.js
python tools/check_web_model.py       # requires Node.js
```

If you change an equation, change it in both `ai_data_centres.py` and `docs/model.js` (and the Model equations tab in `docs/index.html`). The check fails if the two models disagree.

To run both automatically before every commit:

```bash
git config core.hooksPath .githooks
```

## Viewing the site locally

Open `docs/index.html` in a browser (it needs internet access for Plotly and KaTeX).

## Licence

MIT. See [LICENSE](LICENSE).

Authored by Daniel MacSwayne, PhD Student.
