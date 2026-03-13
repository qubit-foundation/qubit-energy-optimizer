"""Base classes for energy optimization."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class OptimizationConfig(BaseModel):
    """Configuration for optimization problems."""

    horizon: str = Field("24h", description="Optimization horizon (e.g., '24h', '7d')")
    resolution: str = Field("15min", description="Time resolution (e.g., '15min', '1h')")
    objective: str = Field("minimize_cost", description="Primary optimization objective")
    max_iterations: int = Field(1000, description="Maximum solver iterations")
    tolerance: float = Field(1e-6, description="Solver convergence tolerance")
    weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "cost": 1.0,
            "carbon": 0.0,
            "peak": 0.0,
        },
        description="Objective weights for multi-objective optimization",
    )


@dataclass
class OptimizationResult:
    """Container for optimization results."""

    schedule: pd.DataFrame
    objective_value: float
    status: str  # "optimal", "feasible", "infeasible", "timeout"
    solve_time_ms: float

    # Breakdown
    total_cost: float = 0.0
    total_energy_kwh: float = 0.0
    peak_demand_kw: float = 0.0
    carbon_kg: float = 0.0

    # Metadata
    solver: str = ""
    iterations: int = 0
    constraints_satisfied: Dict[str, bool] = field(default_factory=dict)

    @property
    def is_optimal(self) -> bool:
        return self.status == "optimal"

    @property
    def is_feasible(self) -> bool:
        return self.status in ("optimal", "feasible")

    def summary(self) -> Dict[str, float]:
        """Return a summary dict of key metrics."""
        return {
            "objective_value": self.objective_value,
            "total_cost": self.total_cost,
            "total_energy_kwh": self.total_energy_kwh,
            "peak_demand_kw": self.peak_demand_kw,
            "carbon_kg": self.carbon_kg,
            "solve_time_ms": self.solve_time_ms,
        }


class BaseOptimizer(ABC):
    """Abstract base class for all energy optimizers."""

    def __init__(self, config: Optional[OptimizationConfig] = None):
        self.config = config or OptimizationConfig()

    @abstractmethod
    def optimize(self, **kwargs) -> OptimizationResult:
        """Run the optimization and return results."""
        pass

    def parse_horizon(self, horizon: str) -> timedelta:
        """Parse horizon string to timedelta."""
        import re

        match = re.match(r"(\d+)([hdwm])", horizon.lower())
        if not match:
            raise ValueError(f"Invalid horizon format: {horizon}")

        value, unit = int(match.group(1)), match.group(2)
        return {
            "h": timedelta(hours=value),
            "d": timedelta(days=value),
            "w": timedelta(weeks=value),
            "m": timedelta(days=value * 30),
        }[unit]

    def parse_resolution(self, resolution: str) -> timedelta:
        """Parse resolution string to timedelta."""
        import re

        match = re.match(r"(\d+)(min|h|d)", resolution.lower())
        if not match:
            raise ValueError(f"Invalid resolution format: {resolution}")

        value, unit = int(match.group(1)), match.group(2)
        return {"min": timedelta(minutes=value), "h": timedelta(hours=value), "d": timedelta(days=value)}[unit]

    def generate_time_slots(
        self,
        start: datetime,
        horizon: Optional[str] = None,
        resolution: Optional[str] = None,
    ) -> pd.DatetimeIndex:
        """Generate time slots for the optimization window."""
        horizon = horizon or self.config.horizon
        resolution = resolution or self.config.resolution

        end = start + self.parse_horizon(horizon)
        freq = self.parse_resolution(resolution)

        return pd.date_range(start=start, end=end, freq=freq, inclusive="left")

    def build_tariff_vector(
        self,
        time_slots: pd.DatetimeIndex,
        tariff: Dict,
    ) -> np.ndarray:
        """Build a price vector from tariff data for each time slot.

        Args:
            time_slots: DatetimeIndex of optimization time slots
            tariff: Tariff dict conforming to the Qubit tariff schema

        Returns:
            Array of prices (cost per kWh) for each time slot
        """
        prices = np.zeros(len(time_slots))
        energy_rates = tariff.get("energy_rates", [])

        if not energy_rates:
            return prices

        # Day name lookup
        day_names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

        for i, ts in enumerate(time_slots):
            ts_hour_min = ts.strftime("%H:%M")
            ts_day = day_names[ts.dayofweek]
            ts_month = ts.month

            # Find the matching rate (last match wins for overlapping schedules)
            matched_rate = energy_rates[0]["rate"]  # default to first rate

            for rate_entry in energy_rates:
                schedule = rate_entry.get("schedule")
                if schedule is None:
                    matched_rate = rate_entry["rate"]
                    continue

                # Check weekday match
                weekdays = schedule.get("weekdays")
                if weekdays and ts_day not in weekdays:
                    continue

                # Check month match
                months = schedule.get("months")
                if months and ts_month not in months:
                    continue

                # Check time window
                start_time = schedule.get("start_time", "00:00")
                end_time = schedule.get("end_time", "23:59")
                if start_time <= ts_hour_min <= end_time:
                    matched_rate = rate_entry["rate"]

            prices[i] = matched_rate

        return prices

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(config={self.config})"
