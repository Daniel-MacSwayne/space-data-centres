"""Build-out: how many spacecraft launch each month.

The launch rate rises linearly from a starting rate to a full-scale rate over
a ramp-up time. Each launch carries `spacecraft per launch` spacecraft, until
the fleet is complete or the longest build-out is reached.
"""
import numpy as np

from .core import out, result


@result
class Deployment:
    fleet_size: object = out('Fleet size, built', 'spacecraft',
                             'Spacecraft actually launched: the target, unless the build-out '
                             'would take longer than the longest build-out allowed.', basis='fleet')
    build_time: object = out('Build-out time', 'yr',
                             'Time from the first launch to the last.', basis='intensive')
    cut_off: object = out('Share of target fleet not built', '',
                          'Fraction of the target fleet that could not be launched in time.',
                          basis='intensive')


def launch_rate(p, months):
    """Launches per month for each month (months × samples)."""
    d = p.deployment
    ramp = np.maximum(d.ramp_time * 12, 1e-9)
    progress = np.minimum(months[:, None] / ramp, 1)
    return d.launches_start + (d.launches_max - d.launches_start) * progress


def schedule(p, spacecraft_per_launch, horizon_months):
    """Spacecraft launched each month (months × samples), and a summary."""
    months = np.arange(horizon_months, dtype=float)
    capacity = launch_rate(p, months) * spacecraft_per_launch      # spacecraft per month
    target = np.broadcast_to(p.fleet.size, (p.n,))
    built_by = np.minimum(np.cumsum(capacity, axis=0), target)
    built_by = np.where(np.isfinite(built_by), built_by, 0)
    counts = np.diff(built_by, axis=0, prepend=0)
    built = built_by[-1]
    # Month in which the last spacecraft launches
    done = built_by >= built * (1 - 1e-9)
    last_month = np.argmax(done, axis=0)
    return counts, Deployment(
        fleet_size=built,
        build_time=np.where(built > 0, last_month / 12, np.nan),
        cut_off=np.where(target > 0, 1 - built / target, 0),
    )
