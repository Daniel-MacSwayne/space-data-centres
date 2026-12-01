"""The functions the website calls work and return plain data."""
import json

from spacedc import web


def test_web_api_round_trip():
    cat = web.catalogue()
    json.dumps(cat)
    status = web.simulate_run({'spacecraft.solar.area': {'range': [2000, 20000], 'scale': 'log'}},
                              2000, 1)
    assert status['valid'] > 0
    pts = web.points({'x': {'name': 'spacecraft.totals.cost', 'per': 'GW', 'log': True},
                      'y': {'name': web.TARGET, 'log': True}})
    assert len(pts['index']) == len(pts['axes']['x']['values']) > 0
    json.dumps(web.fan('space.cash', 'GW', True))
    json.dumps(web.histogram('finance.comparison.cost_ratio'))
    i = web.cheapest()
    s = web.sample(i)
    assert abs(s['values'][web.TARGET] - min(pts['axes']['y']['values'])) < 1e-9
    sens = web.sensitivity(i)
    assert sens and all({'name', 'down', 'up'} <= set(d) for d in sens)
    d = web.drivers()
    assert d['r2'] > 0.5 and d['drivers'][0]['share'] > 0
    json.dumps([s, sens, d])


def test_preset_views_use_real_names():
    cat = web.catalogue()
    names = {v['name'] for v in cat['variables']}
    for group in web.views():
        for v in group['views']:
            for key in ('x', 'y', 'z', 'colour'):
                if key in v:
                    assert v[key] in names, f"{v['name']}: unknown {v[key]}"
            for key in ('per', 'per_x', 'per_y', 'per_z', 'per_colour'):
                if key in v:
                    assert v[key] in cat['normalisers'], f"{v['name']}: unknown {v[key]}"
            for key in ('series', 'compare'):
                if key in v:
                    assert v[key] in cat['series'], f"{v['name']}: unknown {v[key]}"


def test_csv_export():
    web.catalogue()
    web.simulate_run({}, 300, 2)
    text = web.export_csv({'x': {'name': 'spacecraft.solar.area'},
                           'y': {'name': web.TARGET}})
    lines = text.splitlines()
    assert lines[0].startswith('"sample"') and len(lines) > 10


def test_worker_loads_every_package_file():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    listed = set(re.findall(r"'(spacedc/[^']+\.py)'", (root / 'web' / 'worker.js').read_text()))
    actual = {str(p.relative_to(root)) for p in (root / 'spacedc').rglob('*.py')}
    actual -= {'spacedc/plots.py', 'spacedc/__main__.py'}     # matplotlib, desktop only
    assert listed == actual, f'missing: {actual - listed}, extra: {listed - actual}'
