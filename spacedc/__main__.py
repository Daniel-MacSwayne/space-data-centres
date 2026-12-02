"""python -m spacedc : run the default simulation and show a few plots."""
import matplotlib.pyplot as plt
import numpy as np

from . import plots, run

r = run()
c = r.value('finance.space.cost_per_gpu_hour')[r.valid]
g = r.value('finance.comparison.cost_ratio')[r.valid]
print(f'{r.n:,} samples, {r.valid.mean():.0%} valid')
print(f'Cost per GPU-hour in space: median {np.median(c):.2f} $, best {c.min():.2f} $')
print(f'Share of samples cheaper than the ground: {np.mean(g < 1):.1%}')

plots.scatter(r, 'spacecraft.totals.cost', 'finance.space.cost_per_gpu_hour', per_x='GW',
              colour='spacecraft.reliability.mean_satellite_lifetime')
plots.fan(r, 'space.cash', per='GW')
plots.histogram(r, 'finance.comparison.cost_ratio', log=True)
plt.show()
