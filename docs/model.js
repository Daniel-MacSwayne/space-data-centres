// Space data centre model, evaluated for ONE configuration.
// Mirrors "ai_data_centres.py" section 5. Keep the two in sync and run
// tools/check_web_model.py after any change.
//
// p: object of independent parameters (plain numbers)
// returns: object of every variable (independent + dependent)

(function (root) {

  const SIGMA_SB = 5.670374419e-8;   // W m^-2 K^-4
  const T_CK = 273.15;               // K
  const HOURS_PER_YEAR = 8760;

  function evaluate(p) {
    const v = Object.assign({}, p);

    // Geometry
    v.area_fairing_ = Math.PI * v.diameter_fairing_ ** 2 / 4;
    v.volume_fairing_ = v.area_fairing_ * v.length_fairing_;
    v.volume_rack_ = v.height_rack_ * v.width_rack_ * v.depth_rack_;
    v.racks_per_fairing_ = Math.floor(
      v.packing_fairing_ * v.volume_fairing_ / v.volume_rack_);

    // Solar panels
    v.power_solar_per_m2_ = v.efficiency_solar_ * v.flux_sun_;
    v.power_solar_per_kg_ = v.power_solar_per_m2_ / v.mass_solar_per_m2_;
    v.mass_solar_ = v.mass_solar_per_m2_ * v.area_solar_;
    v.power_solar_ = v.power_solar_per_m2_ * v.area_solar_;
    v.factor_solar_EOL_ =
      (1 - v.degradation_solar_per_year_) ** v.lifetime_years_;
    v.power_solar_EOL_ = v.power_solar_ * v.factor_solar_EOL_;

    // Radiators
    v.temp_radiator_K_ = v.temp_radiator_C_ + T_CK;
    v.temp_rack_K_ = v.temp_rack_C_ + T_CK;
    v.power_radiator_emitted_per_m2_ =
      v.faces_radiator_ * v.emissivity_radiator_ * SIGMA_SB
      * v.temp_radiator_K_ ** 4;
    v.power_radiator_earth_IR_per_m2_ =
      v.faces_radiator_ * v.view_factor_earth_ * v.emissivity_radiator_
      * v.flux_earth_IR_;
    v.power_radiator_albedo_per_m2_ =
      v.faces_radiator_ * v.view_factor_earth_
      * v.absorptivity_solar_radiator_ * v.albedo_earth_
      * v.albedo_terminator_factor_ * v.flux_sun_;
    v.power_radiator_per_m2_ = v.power_radiator_emitted_per_m2_
      - v.power_radiator_earth_IR_per_m2_ - v.power_radiator_albedo_per_m2_;
    v.power_radiator_per_kg_ = v.power_radiator_per_m2_ / v.mass_radiator_per_m2_;

    // Active cooling loop
    v.temp_cold_side_K_ = v.temp_rack_K_ - v.delta_temp_exchanger_K_;
    v.temp_hot_side_K_ = v.temp_radiator_K_ + v.delta_temp_exchanger_K_;
    v.temp_lift_K_ = Math.max(v.temp_hot_side_K_ - v.temp_cold_side_K_, 0);
    v.fraction_heat_pump_power_ =
      v.temp_lift_K_ / v.temp_cold_side_K_ / v.fraction_carnot_;
    v.fraction_cooling_power_ =
      v.fraction_pump_power_ + v.fraction_heat_pump_power_;

    // Compute
    // Solar sets the size; radiators are then sized to reject all the heat
    const available = (solar) => Math.max(solar - v.power_overhead_, 0)
      / (1 + v.fraction_cooling_power_);

    v.power_available_ = available(v.power_solar_);
    v.number_racks_ = Math.floor(v.power_available_ / v.power_rack_);
    v.power_compute_ = v.number_racks_ * v.power_rack_;
    v.power_available_EOL_ = available(v.power_solar_EOL_);
    v.power_compute_EOL_ = Math.min(v.power_compute_, v.power_available_EOL_);
    v.power_cooling_ = v.power_compute_ * v.fraction_cooling_power_;

    // Radiator sizing: all electrical power becomes heat, largest at BOL
    v.power_heat_ = v.power_compute_ + v.power_cooling_ + v.power_overhead_;
    v.area_radiator_ = v.power_radiator_per_m2_ > 0
      ? v.margin_radiator_ * v.power_heat_ / v.power_radiator_per_m2_ : NaN;
    v.mass_radiator_ = v.mass_radiator_per_m2_ * v.area_radiator_;
    v.power_radiator_ = v.power_radiator_per_m2_ * v.area_radiator_;
    v.mass_compute_ = v.number_racks_ * v.mass_rack_;
    v.volume_compute_ = v.number_racks_ * v.volume_rack_;
    v.memory_GPU_TB_ = v.number_racks_ * v.memory_GPU_rack_TB_;
    v.memory_CPU_TB_ = v.number_racks_ * v.memory_CPU_rack_TB_;
    v.cost_compute_ = v.number_racks_ * v.price_per_rack_;

    // Spacecraft mass and launch
    v.mass_payload_systems_ = v.mass_solar_ + v.mass_radiator_ + v.mass_compute_;
    v.mass_structure_ = v.fraction_structure_ * v.mass_payload_systems_;
    v.mass_spacecraft_ = v.mass_payload_systems_ + v.mass_structure_ + v.mass_bus_;
    v.spacecraft_per_launch_mass_ =
      Math.floor(v.payload_per_launch_ / v.mass_spacecraft_);
    v.spacecraft_per_launch_volume_ =
      Math.floor(v.racks_per_fairing_ / v.number_racks_);
    v.spacecraft_per_launch_ =
      Math.min(v.spacecraft_per_launch_mass_, v.spacecraft_per_launch_volume_);
    v.GW_per_launch_ = v.power_compute_ * v.spacecraft_per_launch_ / 1e9;
    v.GW_per_launch_EOL_ = v.power_compute_EOL_ * v.spacecraft_per_launch_ / 1e9;
    v.launches_per_GW_ = 1 / v.GW_per_launch_;
    v.launches_per_GW_EOL_ = 1 / v.GW_per_launch_EOL_;
    v.launch_cost_per_GW_ = v.launches_per_GW_ * v.price_per_launch_;
    v.launch_cost_per_GW_EOL_ = v.launches_per_GW_EOL_ * v.price_per_launch_;

    // Finance: space capital cost
    v.cost_solar_ = v.cost_solar_per_m2_ * v.area_solar_;
    v.cost_radiator_ = v.cost_radiator_per_m2_ * v.area_radiator_;
    v.cost_structure_ = v.cost_structure_per_kg_ * v.mass_structure_;
    v.cost_bus_ = v.cost_bus_per_kg_ * v.mass_bus_;
    v.cost_spacecraft_hardware_ =
      v.cost_solar_ + v.cost_radiator_ + v.cost_structure_ + v.cost_bus_;
    v.cost_spacecraft_ = v.cost_spacecraft_hardware_ + v.cost_compute_;
    v.cost_launch_ = v.price_per_launch_ / v.spacecraft_per_launch_;
    const insured = v.cost_spacecraft_ + v.cost_launch_;
    v.cost_insurance_ = v.fraction_insurance_ * insured;
    v.capex_spacecraft_ = insured + v.cost_insurance_;

    for (const part of ['compute', 'solar', 'radiator', 'structure', 'bus',
                        'spacecraft_hardware', 'spacecraft', 'insurance']) {
      v[`cost_${part}_per_GW_`] = v[`cost_${part}_`] / v.power_compute_ * 1e9;
    }
    v.capex_space_per_GW_ = v.capex_spacecraft_ / v.power_compute_ * 1e9;

    // Finance: ground
    const racks_per_GW = 1e9 / v.power_rack_;
    v.cost_compute_ground_per_GW_ = racks_per_GW * v.price_per_rack_;
    v.capex_ground_per_GW_ =
      v.cost_compute_ground_per_GW_ + v.cost_facility_ground_per_GW_;
    v.cost_electricity_ground_per_GW_year_ =
      1e6 * HOURS_PER_YEAR * v.PUE_ground_ * v.price_electricity_ground_per_kWh_;

    // Finance: lifetime cash flows
    const GPU_hours_per_GW_year =
      racks_per_GW * v.GPUs_per_rack_ * HOURS_PER_YEAR * v.utilisation_;

    const running_space = (t) => {
      const solar_t = v.power_solar_ * (1 - v.degradation_solar_per_year_) ** t;
      return Math.min(available(solar_t) / v.power_compute_, 1)
        * (1 - v.failure_GPU_per_year_space_) ** t;
    };

    const lifetime = (capex, running, opex_per_year) => {
      let hours = 0, revenue = 0, opex = 0, PV_net = 0, cumulative = 0;
      let PV_opex = 0, PV_priced_hours = 0;
      let payback = NaN;
      for (let t = 0; t < Math.ceil(v.lifetime_years_); t++) {
        // Fraction of year t in service: 1 for full years, partial for the last
        const active = Math.min(1, v.lifetime_years_ - t);
        const discount = (1 + v.discount_rate_) ** -(t + 1);
        const profile = (1 - v.decline_price_GPU_hour_per_year_) ** t;
        const price = v.price_GPU_hour_ * profile;
        const hours_t = GPU_hours_per_GW_year * running(t) * active;
        const opex_t = opex_per_year * active;
        const net_t = hours_t * price - opex_t;
        hours += hours_t;
        revenue += hours_t * price;
        opex += opex_t;
        PV_net += net_t * discount;
        PV_opex += opex_t * discount;
        PV_priced_hours += hours_t * profile * discount;
        const previous = cumulative;
        cumulative += net_t;
        if (Number.isNaN(payback) && cumulative >= capex) {
          payback = t + (capex - previous) / (cumulative - previous);
        }
      }
      const TCO = capex + opex;
      // Year-1 price (same yearly decline) at which NPV = 0
      const breakeven = (capex + PV_opex) / PV_priced_hours;
      return {
        GPU_hours: hours, revenue, TCO,
        cost_per_GPU_hour: TCO / hours,
        NPV: PV_net - capex,
        ROI: revenue / TCO,
        payback,
        breakeven,
        customer: breakeven / (1 - v.margin_profit_),
      };
    };

    const sites = {
      space: lifetime(v.capex_space_per_GW_, running_space,
                      v.cost_operations_per_GW_year_),
      ground: lifetime(v.capex_ground_per_GW_, () => 1,
                       v.cost_operations_per_GW_year_
                       + v.cost_electricity_ground_per_GW_year_),
    };
    for (const [site, r] of Object.entries(sites)) {
      v[`GPU_hours_${site}_per_GW_`] = r.GPU_hours;
      v[`revenue_${site}_per_GW_`] = r.revenue;
      v[`TCO_${site}_per_GW_`] = r.TCO;
      v[`cost_per_GPU_hour_${site}_`] = r.cost_per_GPU_hour;
      v[`NPV_${site}_per_GW_`] = r.NPV;
      v[`ROI_${site}_`] = r.ROI;
      v[`payback_${site}_years_`] = r.payback;
      v[`price_breakeven_GPU_hour_${site}_`] = r.breakeven;
      v[`price_customer_GPU_hour_${site}_`] = r.customer;
    }

    // Where each GPU-hour's cost comes from (parts add up to the average)
    const hs = v.GPU_hours_space_per_GW_, hg = v.GPU_hours_ground_per_GW_;
    for (const part of ['compute', 'solar', 'radiator', 'structure', 'bus', 'insurance']) {
      v[`cost_per_GPU_hour_${part}_space_`] = v[`cost_${part}_per_GW_`] / hs;
    }
    v.cost_per_GPU_hour_launch_space_ = v.launch_cost_per_GW_ / hs;
    v.cost_per_GPU_hour_operations_space_ = (v.TCO_space_per_GW_ - v.capex_space_per_GW_) / hs;
    v.cost_per_GPU_hour_compute_ground_ = v.cost_compute_ground_per_GW_ / hg;
    v.cost_per_GPU_hour_facility_ground_ = v.cost_facility_ground_per_GW_ / hg;
    v.cost_per_GPU_hour_electricity_ground_ =
      v.cost_electricity_ground_per_GW_year_ * v.lifetime_years_ / hg;
    v.cost_per_GPU_hour_operations_ground_ =
      v.cost_operations_per_GW_year_ * v.lifetime_years_ / hg;

    v.cost_per_GPU_hour_ratio_ =
      v.cost_per_GPU_hour_space_ / v.cost_per_GPU_hour_ground_;
    v.price_breakeven_ratio_ =
      v.price_breakeven_GPU_hour_space_ / v.price_breakeven_GPU_hour_ground_;
    v.NPV_advantage_space_per_GW_ = v.NPV_space_per_GW_ - v.NPV_ground_per_GW_;

    return v;
  }

  const api = { evaluate };
  if (typeof module !== 'undefined') module.exports = api;
  else root.Model = api;

})(this);
