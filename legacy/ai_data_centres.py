import numpy as np

import matplotlib.pyplot as plt

###############################################################################
# 1. FUNCTIONS
###############################################################################


def Plot_(x_name_, y_name_, logx_=False, logy_=False,
          marker_size_=10, alpha_=1, colour_name_=None, logc_=False,
          hline_=None, max_points_=200_000, title_=None):
    """
    Plot any two variables from V_, optionally coloured by a third.

    Expands only the dimensions needed by the selected variables.
    Zeros / NaNs / infs are deliberately kept in V_ as markers of faulty
    configurations; they are only masked out here for plotting.

    hline_       draw a dashed reference line at this y value
    max_points_  randomly subsample to keep scatter plots fast
    """

    names_ = [x_name_, y_name_] + ([colour_name_] if colour_name_ else [])

    # Expand the variables to their common configuration space and flatten
    arrays_ = [
        a_.reshape(-1)
        for a_ in np.broadcast_arrays(*(V_[n_] for n_ in names_))
    ]

    mask_ = np.logical_and.reduce([np.isfinite(a_) for a_ in arrays_])

    for a_, log_ in zip(arrays_, [logx_, logy_, logc_]):
        if log_:
            mask_ &= a_ > 0

    index_ = np.flatnonzero(mask_)

    if index_.size > max_points_:
        index_ = np.random.default_rng(0).choice(
            index_, max_points_, replace=False
        )

    x_, y_ = arrays_[0][index_], arrays_[1][index_]

    Fig_, Axes_ = plt.subplots()

    if colour_name_:
        c_ = arrays_[2][index_]
        Scatter_ = Axes_.scatter(
            x_, y_, c=c_, s=marker_size_, alpha=alpha_, cmap='viridis',
            norm='log' if logc_ else None
        )
        Fig_.colorbar(Scatter_, label=LABELS_.get(colour_name_, colour_name_))
    else:
        Axes_.scatter(x_, y_, s=marker_size_, alpha=alpha_)

    if hline_ is not None:
        Axes_.axhline(hline_, color='k', linestyle='--', linewidth=1)

    Axes_.set_xlabel(LABELS_.get(x_name_, x_name_))
    Axes_.set_ylabel(LABELS_.get(y_name_, y_name_))

    if logx_:
        Axes_.set_xscale('log')

    if logy_:
        Axes_.set_yscale('log')

    if title_:
        Axes_.set_title(title_)

    Axes_.grid(True, which='both', alpha=.1)

    Fig_.tight_layout()

    return Fig_, Axes_


###############################################################################
# 2. CONSTANTS
###############################################################################

# Physics
sigma_sb_ = 5.670374419e-8       # W m^-2 K^-4
T_CK_ = 273.15                   # K


###############################################################################
# 3. INDEPENDENT PARAMETERS
###############################################################################

# Each parameter is either Fixed_(value) or Range_(min, max, scale).
# Monte Carlo sampling: every sample draws each Range_ parameter
# independently, uniformly ('lin') or log-uniformly ('log') between its
# limits. Discrete quantities are fixed.
#
# Orbit assumption: dawn-dusk sun-synchronous LEO (~600 km), permanent
# sunlight. Solar panels face the sun; radiators are held edge-on to the sun
# so they receive no direct sunlight, but each face sees part of the Earth.


def Fixed_(value_):
    return {'value': float(value_)}


def Range_(min_, max_, scale_='lin'):
    assert scale_ in ('lin', 'log') and min_ <= max_
    if scale_ == 'log':
        assert min_ > 0
    return {'min': float(min_), 'max': float(max_), 'scale': scale_}


INDEPENDENT_ = {

    # Environment
    # Solar irradiance at 1 AU (AM0) varies from ~1317 W/m² (aphelion) to
    # ~1414 W/m² (perihelion) over a year.
    'flux_sun_': Range_(1317, 1414),
    'flux_earth_IR_': Range_(220, 260),              # W/m², outgoing longwave
    'albedo_earth_': Range_(0.25, 0.35),
    # Dawn-dusk orbit: ground below is near the day/night line, so only a
    # fraction of the full reflected sunlight reaches the radiators.
    'albedo_terminator_factor_': Range_(0.1, 0.4),

    # Solar panels
    'area_solar_': Range_(300, 30000, 'log'),        # m²
    'efficiency_solar_': Range_(0.15, 0.32),         # BOL, AM0
    # ~0.5 %/yr triple-junction GaAs in LEO, ~2-3 %/yr silicon / thin film
    'degradation_solar_per_year_': Range_(0.005, 0.03),
    'mass_solar_per_m2_': Range_(1, 5),              # kg/m²
    # ~$1k/m² mass-produced silicon, ~$10k/m² Starlink-class,
    # ~$50k/m² space-grade multi-junction GaAs
    'cost_solar_per_m2_': Range_(3e3, 3e4, 'log'),

    # Radiators (area is calculated: sized to the heat load x margin)
    'margin_radiator_': Range_(1.0, 1.3),
    'temp_radiator_C_': Range_(20, 80),
    'faces_radiator_': Fixed_(2),
    'emissivity_radiator_': Range_(0.8, 0.95),       # IR (= IR absorptivity)
    'absorptivity_solar_radiator_': Range_(0.1, 0.3),
    # View factor from one face to the Earth (~0.25 edge-on at ~600 km)
    'view_factor_earth_': Range_(0.2, 0.3),
    'mass_radiator_per_m2_': Range_(3, 12),          # kg/m², incl. fluid loop
    'cost_radiator_per_m2_': Range_(1e3, 1e4, 'log'),

    # Active cooling loop
    'delta_temp_exchanger_K_': Range_(3, 10),        # K, per heat exchanger
    'fraction_pump_power_': Range_(0.01, 0.04),      # of heat moved
    'fraction_carnot_': Range_(0.3, 0.6),            # heat pump efficiency

    # Fixed power for avionics, attitude control, comms, heaters. Its heat
    # is rejected by the radiators without a heat pump.
    'power_overhead_': Range_(1e3, 2e4, 'log'),      # W

    # Spacecraft structure and bus
    'mass_bus_': Range_(1e3, 1e4, 'log'),            # kg
    # Structure, harness, plumbing, power electronics as a fraction of
    # solar + radiator + compute mass
    'fraction_structure_': Range_(0.1, 0.3),
    # Starlink-class mass production ~ $1-3k/kg; traditional $50k+/kg
    'cost_structure_per_kg_': Range_(1e3, 1e4, 'log'),
    'cost_bus_per_kg_': Range_(1e3, 2e4, 'log'),

    # Starship
    'price_per_launch_': Range_(1e6, 1e8, 'log'),
    'payload_per_launch_': Range_(100e3, 200e3),     # kg
    'diameter_fairing_': Fixed_(8),                  # m, usable bay
    'length_fairing_': Fixed_(17.2),                 # m, usable bay
    'packing_fairing_': Range_(0.4, 0.7),            # bay volume usable

    # Insurance as a fraction of insured value (spacecraft incl. racks
    # + launch), paid once at launch
    'fraction_insurance_': Range_(0.02, 0.10),

    # Compute rack (Vera Rubin NVL72-class)
    'memory_GPU_rack_TB_': Fixed_(20.7),
    'memory_CPU_rack_TB_': Fixed_(54),
    'height_rack_': Fixed_(2.3),
    'width_rack_': Fixed_(0.6),
    'depth_rack_': Fixed_(1.2),
    'mass_rack_': Range_(1500, 2000),                # kg
    'power_rack_': Range_(190e3, 230e3),             # W
    # Liquid coolant supply temperature (ASHRAE W32 - W45)
    'temp_rack_C_': Range_(35, 45),
    'GPUs_per_rack_': Fixed_(72),
    'price_per_rack_': Range_(6e6, 9e6),
    # GPUs lost per year in orbit (no repair). Ground GPUs are replaced.
    'failure_GPU_per_year_space_': Range_(0.01, 0.05),

    # Operations and revenue (shared by space and ground)
    'lifetime_years_': Range_(3, 10),                # years (last one partial)
    'utilisation_': Range_(0.6, 0.95),
    # Year-1 market rental price, $/GPU-hour (Rubin-class GPU ~ $100k+)
    'price_GPU_hour_': Range_(5, 12),
    'decline_price_GPU_hour_per_year_': Range_(0.10, 0.30),
    # Operations cost per GW-year excl. electricity; same for space and
    # ground, so not varied
    'cost_operations_per_GW_year_': Fixed_(3e8),
    'discount_rate_': Range_(0.06, 0.14),
    # Customer price = break-even / (1 - margin)
    'margin_profit_': Range_(0.1, 0.4),

    # Ground comparison
    'cost_facility_ground_per_GW_': Range_(8e9, 15e9),   # building, power, cooling
    'price_electricity_ground_per_kWh_': Range_(0.04, 0.12),
    'PUE_ground_': Range_(1.1, 1.4),
}


###############################################################################
# 4. MONTE CARLO SAMPLING
###############################################################################

N_SAMPLES_ = 200_000
SEED_ = 0

rng_ = np.random.default_rng(SEED_)

V_ = {}
for name_, spec_ in INDEPENDENT_.items():
    if 'value' in spec_:
        V_[name_] = np.float64(spec_['value'])
    else:
        u_ = rng_.random(N_SAMPLES_)
        lo_, hi_ = spec_['min'], spec_['max']
        if spec_['scale'] == 'log':
            V_[name_] = np.exp(np.log(lo_) + u_ * (np.log(hi_) - np.log(lo_)))
        else:
            V_[name_] = lo_ + u_ * (hi_ - lo_)

print(f'Samples: {N_SAMPLES_:,} (seed {SEED_}), '
      f'{sum("value" not in s_ for s_ in INDEPENDENT_.values())} '
      f'parameters sampled')


###############################################################################
# 5. DEPENDENT VARIABLES
###############################################################################

# Divisions by zero are expected for faulty configurations (e.g. zero racks)
# and produce inf/NaN on purpose.
np.seterr(divide='ignore', invalid='ignore')

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

V_['area_fairing_'] = (
    np.pi * V_['diameter_fairing_']**2 / 4
)

V_['volume_fairing_'] = (
    V_['area_fairing_'] * V_['length_fairing_']
)

V_['volume_rack_'] = (
    V_['height_rack_']
    * V_['width_rack_']
    * V_['depth_rack_']
)

# Maximum racks that fit inside one fairing by volume
V_['racks_per_fairing_'] = np.floor(
    V_['packing_fairing_'] * V_['volume_fairing_'] / V_['volume_rack_']
)


# ---------------------------------------------------------------------------
# Solar panels
# ---------------------------------------------------------------------------

# Power generated per unit area, beginning of life
V_['power_solar_per_m2_'] = (
    V_['efficiency_solar_'] * V_['flux_sun_']
)

# Power generated per unit mass, beginning of life
V_['power_solar_per_kg_'] = (
    V_['power_solar_per_m2_']
    / V_['mass_solar_per_m2_']
)

# Total solar panel mass
V_['mass_solar_'] = (
    V_['mass_solar_per_m2_'] * V_['area_solar_']
)

# Total solar panel power, beginning of life
V_['power_solar_'] = (
    V_['power_solar_per_m2_'] * V_['area_solar_']
)

# Fraction of BOL power remaining at end of life
V_['factor_solar_EOL_'] = (
    (1 - V_['degradation_solar_per_year_']) ** V_['lifetime_years_']
)

# Total solar panel power, end of life
V_['power_solar_EOL_'] = (
    V_['power_solar_'] * V_['factor_solar_EOL_']
)


# ---------------------------------------------------------------------------
# Radiators
# ---------------------------------------------------------------------------

V_['temp_radiator_K_'] = V_['temp_radiator_C_'] + T_CK_
V_['temp_rack_K_'] = V_['temp_rack_C_'] + T_CK_

# Emitted heat per unit radiator area (all faces)
V_['power_radiator_emitted_per_m2_'] = (
    V_['faces_radiator_']
    * V_['emissivity_radiator_']
    * sigma_sb_
    * V_['temp_radiator_K_']**4
)

# Earth IR absorbed per unit radiator area (all faces)
V_['power_radiator_earth_IR_per_m2_'] = (
    V_['faces_radiator_']
    * V_['view_factor_earth_']
    * V_['emissivity_radiator_']
    * V_['flux_earth_IR_']
)

# Reflected sunlight (albedo) absorbed per unit radiator area (all faces).
# Radiators are edge-on to the sun, so no direct sunlight is absorbed.
V_['power_radiator_albedo_per_m2_'] = (
    V_['faces_radiator_']
    * V_['view_factor_earth_']
    * V_['absorptivity_solar_radiator_']
    * V_['albedo_earth_']
    * V_['albedo_terminator_factor_']
    * V_['flux_sun_']
)

# Net heat rejection per unit area
V_['power_radiator_per_m2_'] = (
    V_['power_radiator_emitted_per_m2_']
    - V_['power_radiator_earth_IR_per_m2_']
    - V_['power_radiator_albedo_per_m2_']
)

# Net heat rejection per unit mass
V_['power_radiator_per_kg_'] = (
    V_['power_radiator_per_m2_']
    / V_['mass_radiator_per_m2_']
)

# (Radiator area, mass and capacity are sized below, once the heat load
#  is known.)


# ---------------------------------------------------------------------------
# Active cooling loop
# ---------------------------------------------------------------------------

# Heat is picked up from the racks at (T_rack - dT) and delivered to the
# radiator at (T_radiator + dT). If the radiator is hotter than that cold
# side, a heat pump has to lift the heat; its work is set by a fraction of
# the Carnot COP. If the radiator is colder, the loop is pumped only.
V_['temp_cold_side_K_'] = (
    V_['temp_rack_K_'] - V_['delta_temp_exchanger_K_']
)

V_['temp_hot_side_K_'] = (
    V_['temp_radiator_K_'] + V_['delta_temp_exchanger_K_']
)

V_['temp_lift_K_'] = np.maximum(
    V_['temp_hot_side_K_'] - V_['temp_cold_side_K_'],
    0
)

# Heat-pump work per unit of heat removed from the racks (1 / COP)
V_['fraction_heat_pump_power_'] = (
    V_['temp_lift_K_']
    / V_['temp_cold_side_K_']
    / V_['fraction_carnot_']
)

# Total cooling power per unit of compute power
V_['fraction_cooling_power_'] = (
    V_['fraction_pump_power_'] + V_['fraction_heat_pump_power_']
)


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

# Power balance: solar >= compute * (1 + f_cooling) + overhead.
# The radiators are then sized to reject all of it, so solar sets the size.
# Clipped at zero: a spacecraft that cannot cover its overhead gets no racks.
V_['power_available_'] = np.maximum(
    V_['power_solar_'] - V_['power_overhead_'], 0
) / (1 + V_['fraction_cooling_power_'])

# Number of complete racks installed (sized at BOL)
V_['number_racks_'] = np.floor(
    V_['power_available_'] / V_['power_rack_']
)

# Compute power at beginning of life
V_['power_compute_'] = (
    V_['number_racks_'] * V_['power_rack_']
)

# Power available for compute at end of life
V_['power_available_EOL_'] = np.maximum(
    V_['power_solar_EOL_'] - V_['power_overhead_'], 0
) / (1 + V_['fraction_cooling_power_'])

# Compute power at end of life (racks throttled if power falls short)
V_['power_compute_EOL_'] = np.minimum(
    V_['power_compute_'],
    V_['power_available_EOL_']
)

# Cooling-loop power at BOL
V_['power_cooling_'] = (
    V_['power_compute_'] * V_['fraction_cooling_power_']
)

# ---------------------------------------------------------------------------
# Radiator sizing
# ---------------------------------------------------------------------------

# All electrical power ends up as heat: compute + cooling loop + overhead.
# Largest at BOL, so radiators sized for BOL are enough for the whole life.
V_['power_heat_'] = (
    V_['power_compute_'] + V_['power_cooling_'] + V_['power_overhead_']
)

# Area to reject that heat, times a design margin. NaN if the radiator
# absorbs more than it emits (it can then never reject heat).
V_['area_radiator_'] = np.where(
    V_['power_radiator_per_m2_'] > 0,
    V_['margin_radiator_'] * V_['power_heat_'] / V_['power_radiator_per_m2_'],
    np.nan
)

V_['mass_radiator_'] = (
    V_['mass_radiator_per_m2_'] * V_['area_radiator_']
)

# Net heat rejection capacity (= heat load x margin)
V_['power_radiator_'] = (
    V_['power_radiator_per_m2_'] * V_['area_radiator_']
)

# Compute system mass and volume
V_['mass_compute_'] = (
    V_['number_racks_'] * V_['mass_rack_']
)

V_['volume_compute_'] = (
    V_['number_racks_'] * V_['volume_rack_']
)

V_['memory_GPU_TB_'] = (
    V_['number_racks_'] * V_['memory_GPU_rack_TB_']
)

V_['memory_CPU_TB_'] = (
    V_['number_racks_'] * V_['memory_CPU_rack_TB_']
)

# Compute system hardware cost
V_['cost_compute_'] = (
    V_['number_racks_'] * V_['price_per_rack_']
)


# ---------------------------------------------------------------------------
# Spacecraft mass and launch
# ---------------------------------------------------------------------------

V_['mass_payload_systems_'] = (
    V_['mass_solar_']
    + V_['mass_radiator_']
    + V_['mass_compute_']
)

# Structure, harness, cooling plumbing, power electronics (excludes the bus)
V_['mass_structure_'] = (
    V_['fraction_structure_'] * V_['mass_payload_systems_']
)

V_['mass_spacecraft_'] = (
    V_['mass_payload_systems_'] + V_['mass_structure_'] + V_['mass_bus_']
)

# Spacecraft per launch, limited by payload mass and by fairing volume
# (solar panels and radiators are assumed to fold away). Zero means the
# spacecraft does not fit in one launch.
V_['spacecraft_per_launch_mass_'] = np.floor(
    V_['payload_per_launch_'] / V_['mass_spacecraft_']
)

V_['spacecraft_per_launch_volume_'] = np.floor(
    V_['racks_per_fairing_'] / V_['number_racks_']
)

V_['spacecraft_per_launch_'] = np.minimum(
    V_['spacecraft_per_launch_mass_'],
    V_['spacecraft_per_launch_volume_']
)

V_['GW_per_launch_'] = (
    V_['power_compute_'] * V_['spacecraft_per_launch_'] / 1e9
)

V_['GW_per_launch_EOL_'] = (
    V_['power_compute_EOL_'] * V_['spacecraft_per_launch_'] / 1e9
)

V_['launches_per_GW_'] = (
    1 / V_['GW_per_launch_']
)

V_['launches_per_GW_EOL_'] = (
    1 / V_['GW_per_launch_EOL_']
)

V_['launch_cost_per_GW_'] = (
    V_['launches_per_GW_'] * V_['price_per_launch_']
)

V_['launch_cost_per_GW_EOL_'] = (
    V_['launches_per_GW_EOL_'] * V_['price_per_launch_']
)


# ---------------------------------------------------------------------------
# Finance
# ---------------------------------------------------------------------------

# All finance metrics are normalised per GW of beginning-of-life compute
# power, so space and ground can be compared directly.

HOURS_PER_YEAR_ = 8760

# --- Space: capital cost per spacecraft, broken down ---

V_['cost_solar_'] = V_['cost_solar_per_m2_'] * V_['area_solar_']
V_['cost_radiator_'] = V_['cost_radiator_per_m2_'] * V_['area_radiator_']
V_['cost_structure_'] = V_['cost_structure_per_kg_'] * V_['mass_structure_']
V_['cost_bus_'] = V_['cost_bus_per_kg_'] * V_['mass_bus_']

# Everything except the racks
V_['cost_spacecraft_hardware_'] = (
    V_['cost_solar_'] + V_['cost_radiator_']
    + V_['cost_structure_'] + V_['cost_bus_']
)

# Whole spacecraft, racks included (before launch and insurance)
V_['cost_spacecraft_'] = V_['cost_spacecraft_hardware_'] + V_['cost_compute_']

# Share of one launch used by one spacecraft (inf if it does not fit)
V_['cost_launch_'] = V_['price_per_launch_'] / V_['spacecraft_per_launch_']

insured_ = V_['cost_spacecraft_'] + V_['cost_launch_']
V_['cost_insurance_'] = V_['fraction_insurance_'] * insured_
V_['capex_spacecraft_'] = insured_ + V_['cost_insurance_']

# --- Space: capital cost per GW ---
# (launch cost per GW is launch_cost_per_GW_, calculated above)

for part_ in ['compute', 'solar', 'radiator', 'structure', 'bus',
              'spacecraft_hardware', 'spacecraft', 'insurance']:
    V_[f'cost_{part_}_per_GW_'] = (
        V_[f'cost_{part_}_'] / V_['power_compute_'] * 1e9
    )

V_['capex_space_per_GW_'] = V_['capex_spacecraft_'] / V_['power_compute_'] * 1e9

# --- Ground: capital and running cost per GW ---

racks_per_GW_ = 1e9 / V_['power_rack_']      # identical for space and ground

V_['cost_compute_ground_per_GW_'] = racks_per_GW_ * V_['price_per_rack_']

V_['capex_ground_per_GW_'] = (
    V_['cost_compute_ground_per_GW_'] + V_['cost_facility_ground_per_GW_']
)

V_['cost_electricity_ground_per_GW_year_'] = (
    1e6 * HOURS_PER_YEAR_                 # kWh per GW-year
    * V_['PUE_ground_']
    * V_['price_electricity_ground_per_kWh_']
)


# --- Lifetime cash flows ---

GPU_hours_per_GW_year_ = (
    racks_per_GW_ * V_['GPUs_per_rack_']
    * HOURS_PER_YEAR_ * V_['utilisation_']
)


def Running_space_(t_):
    """Fraction of BOL compute still running in year t_: limited by solar
    degradation (racks throttled) and by unrepaired GPU failures."""
    power_solar_t_ = (
        V_['power_solar_'] * (1 - V_['degradation_solar_per_year_']) ** t_
    )
    # Radiators are sized for the BOL heat load, so solar is the limit
    power_available_t_ = np.maximum(
        power_solar_t_ - V_['power_overhead_'], 0
    ) / (1 + V_['fraction_cooling_power_'])

    return (
        np.minimum(power_available_t_ / V_['power_compute_'], 1)
        * (1 - V_['failure_GPU_per_year_space_']) ** t_
    )


def Lifetime_(capex_, running_, opex_per_year_):
    """
    Year-by-year cash flows per GW over the mission lifetime.

    capex_          upfront cost per GW, paid at t = 0
    running_(t)     fraction of BOL compute running in year t
    opex_per_year_  running cost per GW-year

    Payback is undiscounted and linear within each year; NaN if capex is
    never recovered within the lifetime.

    Break-even price: the year-1 GPU-hour price (falling each year at the
    same rate as the market price) that makes NPV exactly zero, i.e. earns
    exactly the discount rate. NPV is linear in price, so
        break-even = (capex + PV of opex) / PV of (GPU-hours x price profile)
    """
    GPU_hours_ = revenue_ = opex_ = PV_net_ = cumulative_ = 0.0
    PV_opex_ = PV_priced_hours_ = 0.0
    payback_ = np.nan

    for t_ in range(int(np.ceil(np.max(V_['lifetime_years_'])))):
        # Fraction of year t_ in service: 1 for full years, partial for the last
        active_ = np.clip(V_['lifetime_years_'] - t_, 0, 1)
        discount_ = (1 + V_['discount_rate_']) ** -(t_ + 1)
        profile_ = (1 - V_['decline_price_GPU_hour_per_year_']) ** t_
        price_ = V_['price_GPU_hour_'] * profile_

        hours_t_ = GPU_hours_per_GW_year_ * running_(t_) * active_
        revenue_t_ = hours_t_ * price_
        opex_t_ = opex_per_year_ * active_
        net_t_ = revenue_t_ - opex_t_

        GPU_hours_ = GPU_hours_ + hours_t_
        revenue_ = revenue_ + revenue_t_
        opex_ = opex_ + opex_t_
        PV_net_ = PV_net_ + net_t_ * discount_
        PV_opex_ = PV_opex_ + opex_t_ * discount_
        PV_priced_hours_ = PV_priced_hours_ + hours_t_ * profile_ * discount_

        previous_, cumulative_ = cumulative_, cumulative_ + net_t_
        payback_ = np.where(
            np.isnan(payback_) & (cumulative_ >= capex_),
            t_ + (capex_ - previous_) / (cumulative_ - previous_),
            payback_
        )

    TCO_ = capex_ + opex_                  # amortised total cost of ownership
    breakeven_ = (capex_ + PV_opex_) / PV_priced_hours_

    return {
        'GPU_hours_{}_per_GW_': GPU_hours_,
        'revenue_{}_per_GW_': revenue_,
        'TCO_{}_per_GW_': TCO_,
        'cost_per_GPU_hour_{}_': TCO_ / GPU_hours_,
        'NPV_{}_per_GW_': PV_net_ - capex_,
        'ROI_{}_': revenue_ / TCO_,
        'payback_{}_years_': payback_,
        'price_breakeven_GPU_hour_{}_': breakeven_,
        'price_customer_GPU_hour_{}_': breakeven_ / (1 - V_['margin_profit_']),
    }


for site_, capex_, running_, opex_ in [
    ('space',
     V_['capex_space_per_GW_'],
     Running_space_,
     V_['cost_operations_per_GW_year_']),
    ('ground',
     V_['capex_ground_per_GW_'],
     lambda t_: 1.0,                       # failed GPUs replaced
     V_['cost_operations_per_GW_year_']
     + V_['cost_electricity_ground_per_GW_year_']),
]:
    for name_, value_ in Lifetime_(capex_, running_, opex_).items():
        V_[name_.format(site_)] = value_

# --- Where each GPU-hour's cost comes from ---
# Each part's lifetime cost per GW / lifetime GPU-hours per GW. The parts
# add up to the average cost per GPU-hour.

for part_ in ['compute', 'solar', 'radiator', 'structure', 'bus',
              'insurance']:
    V_[f'cost_per_GPU_hour_{part_}_space_'] = (
        V_[f'cost_{part_}_per_GW_'] / V_['GPU_hours_space_per_GW_']
    )
V_['cost_per_GPU_hour_launch_space_'] = (
    V_['launch_cost_per_GW_'] / V_['GPU_hours_space_per_GW_']
)
V_['cost_per_GPU_hour_operations_space_'] = (
    V_['TCO_space_per_GW_'] - V_['capex_space_per_GW_']
) / V_['GPU_hours_space_per_GW_']

V_['cost_per_GPU_hour_compute_ground_'] = (
    V_['cost_compute_ground_per_GW_'] / V_['GPU_hours_ground_per_GW_']
)
V_['cost_per_GPU_hour_facility_ground_'] = (
    V_['cost_facility_ground_per_GW_'] / V_['GPU_hours_ground_per_GW_']
)
V_['cost_per_GPU_hour_electricity_ground_'] = (
    V_['cost_electricity_ground_per_GW_year_'] * V_['lifetime_years_']
    / V_['GPU_hours_ground_per_GW_']
)
V_['cost_per_GPU_hour_operations_ground_'] = (
    V_['cost_operations_per_GW_year_'] * V_['lifetime_years_']
    / V_['GPU_hours_ground_per_GW_']
)

# --- Space versus ground ---

# Below 1 means a GPU-hour is cheaper in space
V_['cost_per_GPU_hour_ratio_'] = (
    V_['cost_per_GPU_hour_space_'] / V_['cost_per_GPU_hour_ground_']
)

# Below 1 means space can charge less and still break even
V_['price_breakeven_ratio_'] = (
    V_['price_breakeven_GPU_hour_space_'] / V_['price_breakeven_GPU_hour_ground_']
)

# Positive means space is the better investment
V_['NPV_advantage_space_per_GW_'] = (
    V_['NPV_space_per_GW_'] - V_['NPV_ground_per_GW_']
)


###############################################################################
# 6. VARIABLE LABELS
###############################################################################

LABELS_ = {
    # Environment
    'flux_sun_': 'Solar flux (W/m²)',
    'flux_earth_IR_': 'Earth infrared flux (W/m²)',
    'albedo_earth_': 'Earth albedo',
    'albedo_terminator_factor_': 'Earth albedo terminator factor',

    # Solar
    'efficiency_solar_': 'Solar panel efficiency, BOL',
    'area_solar_': 'Solar panel area (m²)',
    'mass_solar_per_m2_': 'Solar panel areal mass (kg/m²)',
    'degradation_solar_per_year_': 'Solar panel degradation (/yr)',
    'lifetime_years_': 'Lifetime (yr)',
    'power_solar_per_m2_': 'Solar panel power density, BOL (W/m²)',
    'power_solar_per_kg_': 'Solar panel specific power, BOL (W/kg)',
    'mass_solar_': 'Solar panel mass (kg)',
    'power_solar_': 'Solar panel power, BOL (W)',
    'factor_solar_EOL_': 'Solar panel power retained at EOL',
    'power_solar_EOL_': 'Solar panel power, EOL (W)',

    # Radiators
    'area_radiator_': 'Radiator area (m²)',
    'margin_radiator_': 'Radiator sizing margin',
    'power_heat_': 'Heat to reject, BOL (W)',
    'mass_radiator_per_m2_': 'Radiator areal mass (kg/m²)',
    'temp_radiator_C_': 'Radiator temperature (°C)',
    'temp_radiator_K_': 'Radiator temperature (K)',
    'faces_radiator_': 'Radiator faces',
    'emissivity_radiator_': 'Radiator emissivity',
    'absorptivity_solar_radiator_': 'Radiator solar absorptivity',
    'view_factor_earth_': 'Radiator view factor to Earth (per face)',
    'power_radiator_emitted_per_m2_': 'Radiator emitted heat (W/m²)',
    'power_radiator_earth_IR_per_m2_': 'Radiator absorbed Earth infrared (W/m²)',
    'power_radiator_albedo_per_m2_': 'Radiator absorbed albedo (W/m²)',
    'power_radiator_per_m2_': 'Radiator net heat rejection (W/m²)',
    'power_radiator_per_kg_': 'Radiator net heat rejection per kg (W/kg)',
    'mass_radiator_': 'Radiator mass (kg)',
    'power_radiator_': 'Radiator net heat rejection (W)',

    # Cooling loop
    'fraction_pump_power_': 'Cooling loop pump power / heat moved',
    'fraction_carnot_': 'Cooling loop heat pump fraction of Carnot',
    'delta_temp_exchanger_K_': 'Cooling loop heat exchanger ΔT (K)',
    'temp_cold_side_K_': 'Cooling loop cold side (K)',
    'temp_hot_side_K_': 'Cooling loop hot side (K)',
    'temp_lift_K_': 'Cooling loop heat pump lift (K)',
    'fraction_heat_pump_power_': 'Cooling loop heat pump power / heat moved',
    'fraction_cooling_power_': 'Cooling loop power / compute power',
    'power_cooling_': 'Cooling loop power, BOL (W)',

    # Compute
    'memory_GPU_rack_TB_': 'Rack GPU memory (TB)',
    'memory_CPU_rack_TB_': 'Rack CPU memory (TB)',
    'height_rack_': 'Rack height (m)',
    'width_rack_': 'Rack width (m)',
    'depth_rack_': 'Rack depth (m)',
    'volume_rack_': 'Rack volume (m³)',
    'mass_rack_': 'Rack mass (kg)',
    'power_rack_': 'Rack power (W)',
    'temp_rack_C_': 'Rack coolant supply temperature (°C)',
    'temp_rack_K_': 'Rack coolant supply temperature (K)',
    'power_available_': 'Power available for compute, BOL (W)',
    'power_available_EOL_': 'Power available for compute, EOL (W)',
    'number_racks_': 'Racks per spacecraft',
    'power_compute_': 'Compute power, BOL (W)',
    'power_compute_EOL_': 'Compute power, EOL (W)',
    'mass_compute_': 'Compute mass (kg)',
    'volume_compute_': 'Compute volume (m³)',
    'memory_GPU_TB_': 'Compute GPU memory (TB)',
    'memory_CPU_TB_': 'Compute CPU memory (TB)',
    'cost_compute_': 'Compute cost per spacecraft ($)',

    # Spacecraft and launch
    'power_overhead_': 'Overhead power (W)',
    'mass_bus_': 'Bus mass (kg)',
    'fraction_structure_': 'Structure mass fraction',
    'mass_payload_systems_': 'Solar + radiator + compute mass (kg)',
    'mass_structure_': 'Structure mass (kg)',
    'mass_spacecraft_': 'Total spacecraft mass (kg)',
    'price_per_launch_': 'Launch price ($)',
    'payload_per_launch_': 'Launch payload (kg)',
    'diameter_fairing_': 'Fairing diameter (m)',
    'length_fairing_': 'Fairing length (m)',
    'packing_fairing_': 'Fairing packing fraction',
    'area_fairing_': 'Fairing cross-section (m²)',
    'volume_fairing_': 'Fairing volume (m³)',
    'racks_per_fairing_': 'Racks per launch (volume limit)',
    'spacecraft_per_launch_mass_': 'Spacecraft per launch (mass limit)',
    'spacecraft_per_launch_volume_': 'Spacecraft per launch (volume limit)',
    'spacecraft_per_launch_': 'Spacecraft per launch',
    'GW_per_launch_': 'Compute per launch, BOL (GW)',
    'GW_per_launch_EOL_': 'Compute per launch, EOL (GW)',
    'launches_per_GW_': 'Launches per GW, BOL',
    'launches_per_GW_EOL_': 'Launches per GW, EOL',
    'launch_cost_per_GW_': 'Launch cost per GW, BOL ($)',
    'launch_cost_per_GW_EOL_': 'Launch cost per GW, EOL ($)',

    'GPUs_per_rack_': 'Rack GPUs',

    # Finance inputs
    'price_per_rack_': 'Rack price ($)',
    'cost_solar_per_m2_': 'Solar panel cost ($/m²)',
    'cost_radiator_per_m2_': 'Radiator cost ($/m²)',
    'cost_structure_per_kg_': 'Structure cost ($/kg)',
    'fraction_insurance_': 'Insurance rate',
    'cost_operations_per_GW_year_': 'Operations cost ($/GW-yr)',
    'utilisation_': 'GPU utilisation',
    'failure_GPU_per_year_space_': 'Rack GPU failure rate in orbit (/yr)',
    'price_GPU_hour_': 'Market GPU-hour price, year 1 ($)',
    'decline_price_GPU_hour_per_year_': 'Market GPU-hour price decline (/yr)',
    'discount_rate_': 'Discount rate',
    'cost_facility_ground_per_GW_': 'Facility cost per GW, ground ($)',
    'price_electricity_ground_per_kWh_': 'Electricity price, ground ($/kWh)',
    'PUE_ground_': 'PUE, ground',

    # Space capital cost
    'cost_solar_': 'Solar panel cost per spacecraft ($)',
    'cost_radiator_': 'Radiator cost per spacecraft ($)',
    'cost_structure_': 'Structure cost per spacecraft ($)',
    'cost_spacecraft_hardware_': 'Spacecraft cost excluding racks ($)',
    'cost_launch_': 'Launch cost per spacecraft ($)',
    'cost_insurance_': 'Insurance cost per spacecraft ($)',
    'capex_spacecraft_': 'Capital cost per spacecraft ($)',
    'cost_compute_per_GW_': 'Compute cost per GW ($)',
    'cost_solar_per_GW_': 'Solar panel cost per GW ($)',
    'cost_radiator_per_GW_': 'Radiator cost per GW ($)',
    'cost_structure_per_GW_': 'Structure cost per GW ($)',
    'cost_spacecraft_hardware_per_GW_': 'Spacecraft cost excluding racks per GW ($)',
    'cost_insurance_per_GW_': 'Insurance cost per GW ($)',
    'capex_space_per_GW_': 'Capital cost per GW, space ($)',

    # Ground capital cost
    'cost_compute_ground_per_GW_': 'Compute cost per GW, ground ($)',
    'capex_ground_per_GW_': 'Capital cost per GW, ground ($)',
    'cost_electricity_ground_per_GW_year_': 'Electricity cost per GW-yr, ground ($)',

    # Lifetime metrics
    'GPU_hours_space_per_GW_': 'Lifetime GPU-hours per GW, space',
    'revenue_space_per_GW_': 'Lifetime revenue per GW, space ($)',
    'TCO_space_per_GW_': 'Total cost of ownership per GW, space ($)',
    'cost_per_GPU_hour_space_': 'Average cost per GPU-hour, space ($)',
    'NPV_space_per_GW_': 'NPV per GW, space ($)',
    'ROI_space_': 'Lifetime revenue / TCO, space',
    'payback_space_years_': 'Payback time, space (yr)',
    'GPU_hours_ground_per_GW_': 'Lifetime GPU-hours per GW, ground',
    'revenue_ground_per_GW_': 'Lifetime revenue per GW, ground ($)',
    'TCO_ground_per_GW_': 'Total cost of ownership per GW, ground ($)',
    'cost_per_GPU_hour_ground_': 'Average cost per GPU-hour, ground ($)',
    'NPV_ground_per_GW_': 'NPV per GW, ground ($)',
    'ROI_ground_': 'Lifetime revenue / TCO, ground',
    'payback_ground_years_': 'Payback time, ground (yr)',
    'cost_per_GPU_hour_ratio_': 'Average cost per GPU-hour, space / ground',
    'cost_bus_per_kg_': 'Bus cost ($/kg)',
    'cost_bus_': 'Bus cost per spacecraft ($)',
    'cost_spacecraft_': 'Total spacecraft cost ($)',
    'cost_bus_per_GW_': 'Bus cost per GW ($)',
    'cost_spacecraft_per_GW_': 'Total spacecraft cost per GW ($)',
    'cost_per_GPU_hour_compute_space_': 'GPU-hour cost from compute, space ($)',
    'cost_per_GPU_hour_solar_space_': 'GPU-hour cost from solar panels, space ($)',
    'cost_per_GPU_hour_radiator_space_': 'GPU-hour cost from radiators, space ($)',
    'cost_per_GPU_hour_structure_space_': 'GPU-hour cost from structure, space ($)',
    'cost_per_GPU_hour_bus_space_': 'GPU-hour cost from bus, space ($)',
    'cost_per_GPU_hour_launch_space_': 'GPU-hour cost from launch, space ($)',
    'cost_per_GPU_hour_insurance_space_': 'GPU-hour cost from insurance, space ($)',
    'cost_per_GPU_hour_operations_space_': 'GPU-hour cost from operations, space ($)',
    'cost_per_GPU_hour_compute_ground_': 'GPU-hour cost from compute, ground ($)',
    'cost_per_GPU_hour_facility_ground_': 'GPU-hour cost from facility, ground ($)',
    'cost_per_GPU_hour_electricity_ground_': 'GPU-hour cost from electricity, ground ($)',
    'cost_per_GPU_hour_operations_ground_': 'GPU-hour cost from operations, ground ($)',
    'NPV_advantage_space_per_GW_': 'NPV advantage per GW, space − ground ($)',
    'margin_profit_': 'Profit margin',
    'price_breakeven_GPU_hour_space_': 'Break-even GPU-hour price, space ($)',
    'price_customer_GPU_hour_space_': 'Customer GPU-hour price, space ($)',
    'price_breakeven_GPU_hour_ground_': 'Break-even GPU-hour price, ground ($)',
    'price_customer_GPU_hour_ground_': 'Customer GPU-hour price, ground ($)',
    'price_breakeven_ratio_': 'Break-even GPU-hour price, space / ground',
}


###############################################################################
# 7. PLOTTING
###############################################################################

if __name__ == '__main__':

    # Solar panel mass against power
    Plot_('mass_solar_', 'power_solar_', logx_=True, logy_=True)

    # Radiator mass against net heat rejection
    Plot_('mass_radiator_', 'power_radiator_', logx_=True, logy_=True)

    # Cooling overhead against radiator temperature
    # Plot_('temp_radiator_C_', 'fraction_cooling_power_')

    # Compute power against spacecraft mass
    Plot_('mass_spacecraft_', 'power_compute_', logx_=True, logy_=True)

    # BOL against EOL compute power
    # Plot_('power_compute_', 'power_compute_EOL_', logx_=True, logy_=True)

    # Spacecraft per launch against launch cost per GW
    Plot_('spacecraft_per_launch_', 'launch_cost_per_GW_', logy_=True)

    # --- Finance story ---
    # Dashed line at 1 = cost parity with a ground data centre.

    # 1. Where the money goes: hardware per GW is the main driver of
    #    space versus ground, coloured by spacecraft mass.
    Plot_('cost_spacecraft_hardware_per_GW_', 'cost_per_GPU_hour_ratio_',
          logx_=True, logy_=True, hline_=1, alpha_=.3, marker_size_=4,
          colour_name_='mass_spacecraft_', logc_=True,
          title_='Spacecraft hardware cost drives the space premium')

    # 2. Launch price barely matters: vertical spread at each launch cost
    #    is set by everything else.
    Plot_('launch_cost_per_GW_', 'cost_per_GPU_hour_ratio_',
          logx_=True, logy_=True, hline_=1, alpha_=.3, marker_size_=4,
          colour_name_='price_per_launch_', logc_=True,
          title_='Launch cost is a small part of the total')

    # 3. Upfront cost against payback: longer than the lifetime means NaN
    #    (not shown). Ground payback shown as the dashed line.
    Plot_('capex_space_per_GW_', 'payback_space_years_',
          logx_=True, alpha_=.3, marker_size_=4,
          hline_=float(np.nanmedian(V_['payback_ground_years_'])),
          colour_name_='cost_spacecraft_hardware_per_GW_', logc_=True,
          title_='Payback in space versus ground (dashed)')

    # 4. Spacecraft size: small spacecraft are dominated by fixed bus
    #    mass and overhead power, large ones stop fitting on a launch.
    Plot_('power_compute_', 'cost_per_GPU_hour_space_',
          logx_=True, logy_=True, alpha_=.3, marker_size_=4,
          hline_=float(np.nanmedian(V_['cost_per_GPU_hour_ground_'])),
          colour_name_='mass_spacecraft_', logc_=True,
          title_='Cost per GPU-hour by spacecraft size (dashed = ground)')

    # 5. Radiator temperature trade: hotter radiators are smaller and
    #    cheaper but need more heat-pump power.
    Plot_('temp_radiator_C_', 'cost_per_GPU_hour_ratio_',
          logy_=True, hline_=1, alpha_=.3, marker_size_=4,
          colour_name_='fraction_cooling_power_',
          title_='Radiator temperature trade-off')

    # 6. Investment view: NPV of space versus its cost per GPU-hour.
    Plot_('cost_per_GPU_hour_space_', 'NPV_space_per_GW_',
          logx_=True, hline_=0, alpha_=.3, marker_size_=4,
          colour_name_='capex_space_per_GW_', logc_=True,
          title_='NPV per GW in space (dashed = break-even)')

    plt.show()
