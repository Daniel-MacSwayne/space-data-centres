"""Quick matplotlib plots of a Results object (the website does the rest)."""
import matplotlib.pyplot as plt
import numpy as np


def scatter(results, x, y, per_x='spacecraft', per_y='spacecraft', logx=True, logy=True,
            colour=None, max_points=20000):
    xv, xl, xu = results.normalised(x, per_x)
    yv, yl, yu = results.normalised(y, per_y)
    ok = results.valid & np.isfinite(xv) & np.isfinite(yv)
    idx = np.flatnonzero(ok)[:max_points]
    fig, ax = plt.subplots()
    c = results.value(colour)[idx] if colour else None
    sc = ax.scatter(xv[idx], yv[idx], s=4, alpha=0.5, c=c)
    if colour:
        fig.colorbar(sc, label=results.variables[colour]['label'])
    ax.set_xlabel(f'{xl} ({xu})' if xu else xl)
    ax.set_ylabel(f'{yl} ({yu})' if yu else yl)
    ax.set_xscale('log' if logx else 'linear')
    ax.set_yscale('log' if logy else 'linear')
    ax.grid(alpha=0.2)
    return fig, ax


def fan(results, series, per='spacecraft', yearly=False):
    f = results.fan(series, per, yearly=yearly)
    t, b = f['time'] / (1 if yearly else 12), f['bands']
    fig, ax = plt.subplots()
    ax.fill_between(t, b[0], b[4], alpha=0.2, label='10–90 %')
    ax.fill_between(t, b[1], b[3], alpha=0.35, label='25–75 %')
    ax.plot(t, b[2], label='median')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('Years')
    ax.set_ylabel(f"{f['label']} ({f['unit']})")
    ax.legend()
    ax.grid(alpha=0.2)
    return fig, ax


def histogram(results, name, per='spacecraft', log=False, bins=60):
    v, label, unit = results.normalised(name, per)
    v = v[results.valid & np.isfinite(v)]
    fig, ax = plt.subplots()
    if log:
        v = v[v > 0]
        bins = np.geomspace(v.min(), v.max(), bins)
        ax.set_xscale('log')
    ax.hist(v, bins=bins)
    ax.set_xlabel(f'{label} ({unit})' if unit else label)
    ax.set_ylabel('Samples')
    return fig, ax
