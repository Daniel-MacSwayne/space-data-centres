"""What the website calls works and returns plain data."""
import json
import re
from pathlib import Path

import numpy as np

from spacedc.web import Explorer_

ROOT = Path(__file__).resolve().parent.parent


def test_web_api_round_trip():
    e = Explorer_()
    json.dumps(e.Catalogue_())
    status = e.Simulate_({'Spacecraft.Solar_Panels.Area': {'range': [2000, 20000], 'scale': 'log'}}, 2000, 1)
    assert status['valid'] > 0
    points = e.Points_({'x': {'name': 'Economics.Manufacturing.Average_Spacecraft_Cost', 'per': 'GW', 'log': True},
                        'y': {'name': e.TARGET, 'log': True}})
    assert len(points['index']) == len(points['axes']['x']['values']) > 0
    json.dumps(e.Fan_('Fleet.Finance.Cash', 'GW', True))
    json.dumps(e.Histogram_('Comparison.Breakeven_Ratio'))
    i = e.Cheapest_()
    sample = e.Sample_(i)
    assert abs(sample['values'][e.TARGET] - min(points['axes']['y']['values'])) < 1e-9
    sensitivity = e.Sensitivity_(i)
    assert sensitivity and all({'name', 'down', 'up'} <= set(d) for d in sensitivity)
    drivers = e.Drivers_()
    assert drivers['r2'] > 0.5 and drivers['drivers'][0]['share'] > 0
    json.dumps([sample, sensitivity, drivers])


def test_costs_shown_under_economics():
    """Costs live with their component in the code, but the website groups
    them under Economics."""
    cat = Explorer_().Catalogue_()
    folder = {v['name']: v['folder'] for v in cat['variables']}
    assert folder['Spacecraft.Solar_Panels.Cost_Per_M2'] == 'Economics.Unit_Costs.Cost_Per_M2'
    assert folder['Operations.Launch_Insurance_Rate'] == 'Economics.Operations.Launch_Insurance_Rate'
    assert folder['Spacecraft.Solar_Panels.Area'] == 'Spacecraft.Solar_Panels.Area'
    assert cat['groups']['Economics.Unit_Costs'] == 'Unit costs'
    # Money results sit together under Economics, space and ground side by side
    assert folder['Fleet.Finance.Breakeven_Price'] == 'Economics.Space.Breakeven_Price'
    assert folder['Ground_Data_Centre.Finance.Breakeven_Price'] == 'Economics.Ground.Breakeven_Price'
    assert folder['Ground_Data_Centre.Facility_Cost'] == 'Economics.Ground.Facility_Cost'
    assert folder['Spacecraft.Compute_Racks.Rack.Mass'] == 'Spacecraft.Compute_Racks.Mass'
    assert folder['Spacecraft.Mass'] == 'Spacecraft.Totals.Mass'
    # A shortcut entry picks its own normalisation
    per = {v['name']: v['per'] for v in cat['variables']}
    assert per['Economics.Manufacturing.Average_Spacecraft_Cost'] == 'spacecraft'
    assert per['Fleet.Finance.Revenue'] == 'none'
    for path in {f.rsplit('.', 1)[0] for f in folder.values() if f.startswith('Economics.')}:
        assert path in cat['groups'], path
    # Inputs come in website order: engineering first, then Economics
    tops = [p['folder'].split('.')[0] for p in cat['parameters']]
    assert tops.index('Economics') > tops.index('Fleet')
    assert all(t == 'Economics' for t in tops[tops.index('Economics'):])


def test_sensitivity_respects_bounds():
    e = Explorer_()
    e.Catalogue_()
    e.Simulate_({'Scale_Efficiency.Manufacturing_Learning_Rate': {'value': 0.95}}, 300, 3)
    sensitivity = {d['name']: d for d in e.Sensitivity_(e.Cheapest_())}
    # 0.95 × 1.1 would exceed 1: clipped to 1 (no learning)
    assert np.isfinite(sensitivity['Scale_Efficiency.Manufacturing_Learning_Rate']['up'])


def test_no_folder_holds_variables_and_folders():
    """Every website folder holds either variables or sub-folders, never both."""
    paths = [v['folder'] for v in Explorer_().Catalogue_()['variables']]
    holds_variables = {p.rsplit('.', 1)[0] for p in paths}
    holds_folders = {p.rsplit('.', 1)[0] for p in holds_variables if '.' in p}
    assert holds_variables & holds_folders == set()
    assert all('.' in p for p in paths)


def test_preset_views_use_real_names():
    e = Explorer_()
    cat = e.Catalogue_()
    names = {v['name'] for v in cat['variables']}
    for group in e.Views_():
        for view in group['views']:
            for key in ('x', 'y', 'z', 'colour'):
                if key in view:
                    assert view[key] in names, f"{view['name']}: unknown {view[key]}"
            for key in ('per', 'per_x', 'per_y', 'per_z', 'per_colour'):
                if key in view:
                    assert view[key] in cat['normalisers'], f"{view['name']}: unknown {view[key]}"
            for key in ('series', 'compare'):
                if key in view:
                    assert view[key] in cat['series'], f"{view['name']}: unknown {view[key]}"


def test_website_uses_real_names():
    """Every quoted variable or folder name in the website's JavaScript exists."""
    cat = Explorer_().Catalogue_()
    names = {v['name'] for v in cat['variables']} | set(cat['series']) | set(cat['groups'])
    script = (ROOT / 'web' / 'app.js').read_text()
    quoted = set(re.findall(r"'((?:[A-Z][A-Za-z]*_?)+(?:\.[A-Z][A-Za-z0-9_]*)+)'", script))
    assert quoted - names == set(), quoted - names


def test_csv_export():
    e = Explorer_()
    e.Catalogue_()
    e.Simulate_({}, 300, 2)
    lines = e.Export_CSV_({'x': {'name': 'Spacecraft.Solar_Panels.Area'}, 'y': {'name': e.TARGET}}).splitlines()
    assert lines[0].startswith('"sample"') and len(lines) > 10


def test_worker_loads_every_package_file():
    listed = set(re.findall(r"'(spacedc/[^']+\.py)'", (ROOT / 'web' / 'worker.js').read_text()))
    actual = {str(p.relative_to(ROOT)) for p in (ROOT / 'spacedc').rglob('*.py')}
    actual -= {'spacedc/plots.py', 'spacedc/__main__.py'}     # matplotlib, desktop only
    assert listed == actual, f'missing: {actual - listed}, extra: {listed - actual}'
