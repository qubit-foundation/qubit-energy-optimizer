"""Peak shaving controller using battery storage."""

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..base import BaseOptimizer, OptimizationConfig, OptimizationResult


@dataclass
class BatterySpec:
    """Battery storage system specification."""

    asset_id: str
    capacity_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    efficiency_charge: float = 0.95  # One-way charging efficiency
    efficiency_discharge: float = 0.95  # One-way discharging efficiency
    min_soc_percent: float = 10.0
    max_soc_percent: float = 90.0
    initial_soc_percent: float = 50.0
    degradation_cost_per_kwh: float = 0.02  # Cost of battery wear per kWh cycled


class PeakShavingController(BaseOptimizer):
    """Optimize battery dispatch to minimize peak demand and demand charges.

    Strategy: use load forecast to identify peaks, pre-charge the battery
    during off-peak, and discharge during peak periods to keep net load
    below a target threshold.
    """

    def __init__(
        self,
        config: Optional[OptimizationConfig] = None,
        peak_target_kw: Optional[float] = None,
    ):
        super().__init__(config)
        self.peak_target_kw = peak_target_kw

    def optimize(
        self,
        battery: BatterySpec,
        load_forecast: np.ndarray,
        tariff: Optional[Dict] = None,
        solar_forecast: Optional[np.ndarray] = None,
        start_time: Optional[datetime] = None,
    ) -> OptimizationResult:
        """Optimize battery dispatch schedule for peak shaving.

        Args:
            battery: Battery storage specification
            load_forecast: Predicted site load per time slot (kW)
            tariff: Optional tariff for cost calculation
            solar_forecast: Optional solar generation forecast (kW)
            start_time: Start of optimization window

        Returns:
            OptimizationResult with battery dispatch schedule
        """
        t_start = time.time()

        start_time = start_time or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        time_slots = self.generate_time_slots(start_time)
        n_slots = len(time_slots)
        slot_hours = self.parse_resolution(self.config.resolution).total_seconds() / 3600

        load = np.asarray(load_forecast[:n_slots], dtype=float)
        solar = np.zeros(n_slots) if solar_forecast is None else np.asarray(solar_forecast[:n_slots], dtype=float)
        net_load = load - solar

        # Price vector
        prices = np.zeros(n_slots)
        if tariff:
            prices = self.build_tariff_vector(time_slots, tariff)

        # Determine peak target
        peak_target = self.peak_target_kw
        if peak_target is None:
            # Auto-target: aim to shave top 20% of forecast peak
            peak_target = np.percentile(net_load, 80)

        # Battery state
        usable_min = battery.capacity_kwh * battery.min_soc_percent / 100
        usable_max = battery.capacity_kwh * battery.max_soc_percent / 100
        soc_kwh = battery.capacity_kwh * battery.initial_soc_percent / 100

        # Output arrays
        charge_kw = np.zeros(n_slots)     # positive = charging from grid
        discharge_kw = np.zeros(n_slots)  # positive = discharging to site
        soc_profile = np.zeros(n_slots)

        # Two-pass algorithm:
        # Pass 1: Identify discharge needs (slots where net_load > peak_target)
        # Pass 2: Schedule charging in cheapest available slots

        # --- Pass 1: Discharge schedule ---
        discharge_needed = np.maximum(0, net_load - peak_target)

        for t in range(n_slots):
            if discharge_needed[t] > 0:
                # How much can we actually discharge?
                max_from_soc = (soc_kwh - usable_min) / slot_hours / battery.efficiency_discharge
                actual_discharge = min(
                    discharge_needed[t],
                    battery.max_discharge_kw,
                    max(0, max_from_soc),
                )
                discharge_kw[t] = actual_discharge
                soc_kwh -= actual_discharge * slot_hours / battery.efficiency_discharge
            soc_profile[t] = soc_kwh

        # Total energy we discharged — need to recharge this much
        total_discharged_kwh = float(discharge_kw.sum() * slot_hours)
        recharge_needed = total_discharged_kwh / battery.efficiency_charge

        # --- Pass 2: Charge schedule (cheapest slots where net_load < peak_target) ---
        # Reset SOC for second pass
        soc_kwh = battery.capacity_kwh * battery.initial_soc_percent / 100

        # Find charging opportunities: slots with low net load, sorted by price
        charge_opportunity = np.where(net_load < peak_target)[0]
        sorted_by_price = charge_opportunity[np.argsort(prices[charge_opportunity])]

        energy_to_charge = recharge_needed
        for t in sorted_by_price:
            if energy_to_charge <= 0:
                break

            headroom = peak_target - net_load[t]  # Don't push load above target
            max_rate = min(
                battery.max_charge_kw,
                max(0, headroom),
            )
            energy_this_slot = max_rate * slot_hours

            if energy_this_slot > energy_to_charge:
                max_rate = energy_to_charge / slot_hours
                energy_this_slot = energy_to_charge

            charge_kw[t] = max_rate
            energy_to_charge -= energy_this_slot

        # --- Final SOC profile ---
        soc_kwh = battery.capacity_kwh * battery.initial_soc_percent / 100
        for t in range(n_slots):
            soc_kwh += charge_kw[t] * slot_hours * battery.efficiency_charge
            soc_kwh -= discharge_kw[t] * slot_hours / battery.efficiency_discharge
            soc_kwh = np.clip(soc_kwh, usable_min, usable_max)
            soc_profile[t] = soc_kwh

        # Net battery power (positive = consuming from grid, negative = feeding site)
        battery_net_kw = charge_kw - discharge_kw
        final_net_load = net_load + battery_net_kw

        # Build schedule DataFrame
        schedule_df = pd.DataFrame(index=time_slots)
        schedule_df["load_forecast_kw"] = load
        schedule_df["solar_forecast_kw"] = solar
        schedule_df["net_load_before_kw"] = net_load
        schedule_df["battery_charge_kw"] = charge_kw
        schedule_df["battery_discharge_kw"] = discharge_kw
        schedule_df["battery_soc_kwh"] = soc_profile
        schedule_df["battery_soc_percent"] = soc_profile / battery.capacity_kwh * 100
        schedule_df["net_load_after_kw"] = final_net_load
        schedule_df["peak_target_kw"] = peak_target
        schedule_df["price_per_kwh"] = prices
        schedule_df["slot_cost_before"] = np.maximum(0, net_load) * prices * slot_hours
        schedule_df["slot_cost_after"] = np.maximum(0, final_net_load) * prices * slot_hours

        # Metrics
        peak_before = float(net_load.max())
        peak_after = float(final_net_load.max())
        cost_before = float(schedule_df["slot_cost_before"].sum())
        cost_after = float(schedule_df["slot_cost_after"].sum())
        battery_wear_cost = total_discharged_kwh * battery.degradation_cost_per_kwh
        total_cost = cost_after + battery_wear_cost

        # Demand charge savings
        demand_charge_rate = 0.0
        if tariff:
            for dc in tariff.get("demand_charges", []):
                demand_charge_rate = max(demand_charge_rate, dc.get("rate_per_kw", 0))
        demand_charge_savings = (peak_before - peak_after) * demand_charge_rate

        constraints_met = {
            "peak_target": peak_after <= peak_target * 1.01,
            "soc_min": float(soc_profile.min()) >= usable_min * 0.99,
            "soc_max": float(soc_profile.max()) <= usable_max * 1.01,
        }

        solve_time = (time.time() - t_start) * 1000

        result = OptimizationResult(
            schedule=schedule_df,
            objective_value=total_cost,
            status="optimal" if all(constraints_met.values()) else "feasible",
            solve_time_ms=solve_time,
            total_cost=total_cost,
            total_energy_kwh=total_discharged_kwh,
            peak_demand_kw=peak_after,
            solver="two_pass_greedy",
            constraints_satisfied=constraints_met,
        )

        # Attach extra metrics to the result
        result.constraints_satisfied["peak_reduction_kw"] = peak_before - peak_after
        result.constraints_satisfied["cost_savings"] = cost_before - cost_after
        result.constraints_satisfied["demand_charge_savings"] = demand_charge_savings
        result.constraints_satisfied["battery_wear_cost"] = battery_wear_cost

        return result
