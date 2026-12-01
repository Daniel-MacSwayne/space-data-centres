"""Build-out and replacement: how many spacecraft launch each month.

The launch rate rises linearly from a starting rate to a full-scale rate over
a ramp-up time. Each month, spacecraft are launched to bring the fleet in
service up to the constellation size (building it up at first, then replacing
retired or lost spacecraft), limited by the launch rate. The fleet is
maintained right up to the end of the simulation, which is only the deadline
for evaluating the economics.
"""
import numpy as np

from .core import out, result


def capacity(p, month, spacecraft_per_launch):
    """Spacecraft that can be launched this month."""
    d = p.deployment
    ramp = np.maximum(d.ramp_time * 12, 1e-9)
    rate = d.launches_start + (d.launches_max - d.launches_start) * np.minimum(month / ramp, 1)
    return np.nan_to_num(rate * spacecraft_per_launch)


def launches_this_month(p, month, spacecraft_per_launch, in_service):
    """Spacecraft to launch: up to the constellation size, within capacity."""
    wanted = np.maximum(p.fleet.size - in_service, 0)
    return np.minimum(wanted, capacity(p, month, spacecraft_per_launch))


@result
class Deployment:
    built: object = out('Spacecraft built', 'spacecraft',
                        'Every spacecraft launched over the simulation, replacements included.',
                        basis='fleet')
    launches: object = out('Launches', 'launches', 'Launches over the simulation (shared launches '
                           'counted as fractions).', basis='fleet')
    peak_in_service: object = out('Peak spacecraft in service', 'spacecraft', '', basis='fleet')
    time_to_full: object = out('Time to full constellation', 'yr',
                               'From the first launch until the constellation size is reached '
                               '(within 1 %). NaN if never.', basis='intensive')


def summarise(launched, in_service, spacecraft_per_launch, p):
    """launched, in_service: monthly series (months × samples)."""
    full = in_service >= 0.99 * p.fleet.size
    first = np.argmax(full, axis=0)
    return Deployment(
        built=launched.sum(0),
        launches=np.where(spacecraft_per_launch > 0,
                          launched.sum(0) / np.where(spacecraft_per_launch > 0, spacecraft_per_launch, 1),
                          np.nan),
        peak_in_service=in_service.max(0),
        time_to_full=np.where(full.any(axis=0), first / 12, np.nan),
    )
