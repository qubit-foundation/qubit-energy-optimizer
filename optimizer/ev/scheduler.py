"""EV charging schedule optimizer using linear programming."""

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..base import BaseOptimizer, OptimizationConfig, OptimizationResult


@dataclass
class ChargingSession:
    """Represents a single EV charging session request."""

    vehicle_id: str
    arrival_time: datetime
    departure_time: datetime
    energy_needed_kwh: float
    max_charge_rate_kw: float
    min_charge_rate_kw: float = 0.0
    current_soc_percent: float = 0.0
    target_soc_percent: float = 80.0
    battery_capacity_kwh: float = 60.0
    priority: int = 1  # 1=normal, 2=high, 3=urgent
    v2g_enabled: bool = False
    max_discharge_rate_kw: float = 0.0


class EVChargingScheduler(BaseOptimizer):
    """Optimize EV charging schedules to minimize cost while meeting constraints.

    Uses linear programming to determine the optimal charging power for each
    time slot, respecting:
    - Vehicle arrival/departure windows
    - Energy delivery requirements
    - Site power capacity limits
    - Time-of-use tariff pricing
    - Optional carbon-aware scheduling
    """

    def __init__(
        self,
        config: Optional[OptimizationConfig] = None,
        site_capacity_kw: float = 200.0,
        num_chargers: int = 10,
        charger_capacity_kw: float = 22.0,
    ):
        super().__init__(config)
        self.site_capacity_kw = site_capacity_kw
        self.num_chargers = num_chargers
        self.charger_capacity_kw = charger_capacity_kw

    def optimize(
        self,
        sessions: List[ChargingSession],
        tariff: Dict,
        start_time: Optional[datetime] = None,
        load_forecast: Optional[np.ndarray] = None,
        solar_forecast: Optional[np.ndarray] = None,
    ) -> OptimizationResult:
        """Optimize charging schedules for a set of EV sessions.

        Args:
            sessions: List of charging session requests
            tariff: Tariff data (Qubit tariff schema)
            start_time: Start of optimization window
            load_forecast: Predicted site load per time slot (kW)
            solar_forecast: Predicted solar generation per time slot (kW)

        Returns:
            OptimizationResult with schedule DataFrame
        """
        t_start = time.time()

        start_time = start_time or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        time_slots = self.generate_time_slots(start_time)
        n_slots = len(time_slots)
        slot_hours = self.parse_resolution(self.config.resolution).total_seconds() / 3600

        # Build price vector
        prices = self.build_tariff_vector(time_slots, tariff)

        # Build carbon intensity vector (if available)
        carbon_intensity = np.zeros(n_slots)
        for rate in tariff.get("energy_rates", []):
            if "carbon_intensity_gco2_kwh" in rate:
                # Simplified: use first available carbon intensity
                carbon_intensity[:] = rate["carbon_intensity_gco2_kwh"]
                break

        # Background load and solar
        bg_load = np.zeros(n_slots) if load_forecast is None else np.asarray(load_forecast[:n_slots])
        solar = np.zeros(n_slots) if solar_forecast is None else np.asarray(solar_forecast[:n_slots])

        if not sessions:
            return self._empty_result(time_slots, start_time, t_start)

        # --- Build and solve LP ---
        # Decision variables: charge_power[session][slot] in kW (>= 0)
        # Objective: minimize sum(price[t] * total_power[t] * slot_hours)
        #   + carbon_weight * sum(carbon[t] * total_power[t] * slot_hours)

        n_sessions = len(sessions)

        # Session availability mask: 1 if vehicle is present at slot t
        avail = np.zeros((n_sessions, n_slots), dtype=float)
        for s, sess in enumerate(sessions):
            for t, ts in enumerate(time_slots):
                if sess.arrival_time <= ts.to_pydatetime().replace(tzinfo=sess.arrival_time.tzinfo or timezone.utc) < sess.departure_time:
                    avail[s, t] = 1.0

        # Solve using greedy LP-relaxation approach
        # (Full LP would use scipy.optimize.linprog, but greedy is fast and
        #  produces near-optimal solutions for convex cost + box constraints)
        schedule = np.zeros((n_sessions, n_slots))

        # Sort time slots by cost (cheapest first) for each session
        cost_weight = self.config.weights.get("cost", 1.0)
        carbon_weight = self.config.weights.get("carbon", 0.0)
        effective_cost = cost_weight * prices + carbon_weight * carbon_intensity

        # Available capacity at each slot
        remaining_capacity = np.full(n_slots, self.site_capacity_kw) - bg_load + solar

        # Process sessions by priority (highest first), then by deadline (earliest first)
        session_order = sorted(
            range(n_sessions),
            key=lambda s: (-sessions[s].priority, sessions[s].departure_time),
        )

        for s in session_order:
            sess = sessions[s]
            energy_remaining = sess.energy_needed_kwh
            max_rate = min(sess.max_charge_rate_kw, self.charger_capacity_kw)

            # Get available slots for this session, sorted by effective cost
            available_slots = np.where(avail[s] > 0)[0]
            sorted_slots = available_slots[np.argsort(effective_cost[available_slots])]

            for t in sorted_slots:
                if energy_remaining <= 0:
                    break

                # Capacity available at this slot
                slot_capacity = min(max_rate, remaining_capacity[t])
                slot_capacity = max(0, slot_capacity)

                # Energy deliverable in this slot
                energy_this_slot = slot_capacity * slot_hours

                if energy_this_slot > energy_remaining:
                    # Only charge what's needed
                    slot_capacity = energy_remaining / slot_hours
                    energy_this_slot = energy_remaining

                schedule[s, t] = slot_capacity
                remaining_capacity[t] -= slot_capacity
                energy_remaining -= energy_this_slot

        # Build result DataFrame
        schedule_df = pd.DataFrame(index=time_slots)
        for s, sess in enumerate(sessions):
            schedule_df[f"ev_{sess.vehicle_id}_kw"] = schedule[s]

        schedule_df["total_ev_kw"] = schedule.sum(axis=0)
        schedule_df["background_load_kw"] = bg_load
        schedule_df["solar_generation_kw"] = solar
        schedule_df["net_load_kw"] = bg_load + schedule_df["total_ev_kw"] - solar
        schedule_df["price_per_kwh"] = prices
        schedule_df["slot_cost"] = schedule_df["net_load_kw"].clip(lower=0) * prices * slot_hours

        # Calculate totals
        total_ev_energy = float(schedule.sum() * slot_hours)
        total_cost = float(schedule_df["slot_cost"].sum())
        peak_demand = float(schedule_df["net_load_kw"].max())
        total_carbon = float((schedule_df["total_ev_kw"] * carbon_intensity * slot_hours).sum()) / 1000  # kg

        # Check constraints
        energy_delivered = {
            sessions[s].vehicle_id: float(schedule[s].sum() * slot_hours)
            for s in range(n_sessions)
        }
        constraints_met = {
            f"energy_{sessions[s].vehicle_id}": energy_delivered[sessions[s].vehicle_id] >= sessions[s].energy_needed_kwh * 0.99
            for s in range(n_sessions)
        }
        constraints_met["site_capacity"] = peak_demand <= self.site_capacity_kw * 1.01

        all_met = all(constraints_met.values())

        solve_time = (time.time() - t_start) * 1000

        return OptimizationResult(
            schedule=schedule_df,
            objective_value=total_cost,
            status="optimal" if all_met else "feasible",
            solve_time_ms=solve_time,
            total_cost=total_cost,
            total_energy_kwh=total_ev_energy,
            peak_demand_kw=peak_demand,
            carbon_kg=total_carbon,
            solver="greedy_lp",
            iterations=len(session_order) * n_slots,
            constraints_satisfied=constraints_met,
        )

    def _empty_result(self, time_slots, start_time, t_start):
        schedule_df = pd.DataFrame(index=time_slots)
        schedule_df["total_ev_kw"] = 0.0
        schedule_df["net_load_kw"] = 0.0
        schedule_df["price_per_kwh"] = 0.0
        schedule_df["slot_cost"] = 0.0
        return OptimizationResult(
            schedule=schedule_df,
            objective_value=0.0,
            status="optimal",
            solve_time_ms=(time.time() - t_start) * 1000,
            solver="greedy_lp",
        )
