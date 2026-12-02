"""Quick matplotlib plots of a run (the website does the rest)."""
import matplotlib.pyplot as plt
import numpy as np


class Plots_:

    def __init__(self, Results):
        self.Results = Results

    @staticmethod
    def Axis_Label_(label, unit):
        return f'{label} ({unit})' if unit else label

    def Scatter_(self, x, y, per_x='none', per_y='none', log_x=True, log_y=True, colour=None, max_points=20000):
        r = self.Results
        xv, x_label, x_unit = r.Normalised_(x, per_x)
        yv, y_label, y_unit = r.Normalised_(y, per_y)
        index = np.flatnonzero(r.Valid & np.isfinite(xv) & np.isfinite(yv))[:max_points]
        fig, ax = plt.subplots()
        points = ax.scatter(xv[index], yv[index], s=4, alpha=0.5, c=r.Value_(colour)[index] if colour else None)
        if colour:
            fig.colorbar(points, label=r.Variables[colour]['label'])
        ax.set_xlabel(self.Axis_Label_(x_label, x_unit))
        ax.set_ylabel(self.Axis_Label_(y_label, y_unit))
        ax.set_xscale('log' if log_x else 'linear')
        ax.set_yscale('log' if log_y else 'linear')
        ax.grid(alpha=0.2)
        return fig, ax

    def Fan_(self, series, per='none', yearly=False):
        f = self.Results.Fan_(series, per, yearly=yearly)
        t, b = f['time'] / (1 if yearly else 12), f['bands']
        fig, ax = plt.subplots()
        ax.fill_between(t, b[0], b[4], alpha=0.2, label='10–90 %')
        ax.fill_between(t, b[1], b[3], alpha=0.35, label='25–75 %')
        ax.plot(t, b[2], label='median')
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xlabel('Years')
        ax.set_ylabel(self.Axis_Label_(f['label'], f['unit']))
        ax.legend()
        ax.grid(alpha=0.2)
        return fig, ax

    def Histogram_(self, name, per='none', log=False, bins=60):
        r = self.Results
        values, label, unit = r.Normalised_(name, per)
        values = values[r.Valid & np.isfinite(values)]
        fig, ax = plt.subplots()
        if log:
            values = values[values > 0]
            bins = np.geomspace(values.min(), values.max(), bins)
            ax.set_xscale('log')
        ax.hist(values, bins=bins)
        ax.set_xlabel(self.Axis_Label_(label, unit))
        ax.set_ylabel('Samples')
        return fig, ax
