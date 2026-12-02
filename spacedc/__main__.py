"""python -m spacedc : run the default simulation and show a few plots."""
import matplotlib.pyplot as plt
import numpy as np

from . import Config_, Simulation_
from .plots import Plots_

r = Simulation_(Config_.Load_().Sample_()).Run_()
ok = r.Valid
price = r.Value_('Fleet.Finance.Breakeven_Price')[ok]
ratio = r.Value_('Comparison.Breakeven_Ratio')[ok]
print(f'{r.N:,} samples, {ok.mean():.0%} valid')
print(f'Break-even GPU-hour price in space: median {np.median(price):.2f} $, best {price.min():.2f} $')
print(f'Share of samples cheaper than the ground: {np.mean(ratio < 1):.1%}')

plots = Plots_(r)
plots.Scatter_('Scale_Efficiency.Initial_Spacecraft_Cost', 'Fleet.Finance.Breakeven_Price', per_x='GW',
               colour='Spacecraft.Reliability.Target_Lifetime')
plots.Fan_('Fleet.Finance.Cash', per='GW')
plots.Histogram_('Comparison.Breakeven_Ratio', log=True)
plt.show()
