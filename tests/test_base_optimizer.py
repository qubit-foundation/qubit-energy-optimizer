"""Tests for BaseOptimizer and supporting classes."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone

from optimizer.base import BaseOptimizer, OptimizationConfig, OptimizationResult


# --- OptimizationConfig ---

class TestOptimizationConfig:
    def test_defaults(self):
        cfg = OptimizationConfig()
        assert cfg.horizon == "24h"
        assert cfg.resolution == "15min"
        assert cfg.objective == "minimize_cost"
        assert cfg.weights["cost"] == 1.0

    def test_custom(self):
        cfg = OptimizationConfig(
            horizon="7d", resolution="1h",
            objective="minimize_carbon",
            weights={"cost": 0.5, "carbon": 0.5, "peak": 0.0},
        )
        assert cfg.horizon == "7d"
        assert cfg.weights["carbon"] == 0.5


# --- OptimizationResult ---

class TestOptimizationResult:
    def test_is_optimal(self):
        r = OptimizationResult(schedule=pd.DataFrame(), objective_value=100.0, status="optimal", solve_time_ms=10.0)
        assert r.is_optimal
        assert r.is_feasible

    def test_is_feasible_not_optimal(self):
        r = OptimizationResult(schedule=pd.DataFrame(), objective_value=100.0, status="feasible", solve_time_ms=10.0)
        assert not r.is_optimal
        assert r.is_feasible

    def test_infeasible(self):
        r = OptimizationResult(schedule=pd.DataFrame(), objective_value=0.0, status="infeasible", solve_time_ms=10.0)
        assert not r.is_optimal
        assert not r.is_feasible

    def test_summary(self):
        r = OptimizationResult(
            schedule=pd.DataFrame(), objective_value=100.0, status="optimal",
            solve_time_ms=42.0, total_cost=50.0, total_energy_kwh=200.0,
            peak_demand_kw=150.0, carbon_kg=10.0,
        )
        s = r.summary()
        assert s["total_cost"] == 50.0
        assert s["peak_demand_kw"] == 150.0


# --- Concrete optimizer for testing base methods ---

class DummyOptimizer(BaseOptimizer):
    def optimize(self, **kwargs):
        return OptimizationResult(
            schedule=pd.DataFrame(), objective_value=0.0, status="optimal", solve_time_ms=0.0
        )


# --- Parsing ---

class TestParsing:
    def test_parse_horizon_hours(self):
        o = DummyOptimizer()
        assert o.parse_horizon("24h") == timedelta(hours=24)

    def test_parse_horizon_days(self):
        o = DummyOptimizer()
        assert o.parse_horizon("7d") == timedelta(days=7)

    def test_parse_horizon_invalid(self):
        o = DummyOptimizer()
        with pytest.raises(ValueError, match="Invalid horizon"):
            o.parse_horizon("abc")

    def test_parse_resolution_minutes(self):
        o = DummyOptimizer()
        assert o.parse_resolution("15min") == timedelta(minutes=15)

    def test_parse_resolution_hours(self):
        o = DummyOptimizer()
        assert o.parse_resolution("1h") == timedelta(hours=1)

    def test_parse_resolution_invalid(self):
        o = DummyOptimizer()
        with pytest.raises(ValueError, match="Invalid resolution"):
            o.parse_resolution("xyz")


# --- Time slot generation ---

class TestTimeSlots:
    def test_correct_count_hourly(self):
        o = DummyOptimizer(OptimizationConfig(horizon="24h", resolution="1h"))
        start = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)
        slots = o.generate_time_slots(start)
        assert len(slots) == 24

    def test_correct_count_15min(self):
        o = DummyOptimizer(OptimizationConfig(horizon="24h", resolution="15min"))
        start = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)
        slots = o.generate_time_slots(start)
        assert len(slots) == 96  # 24 * 4

    def test_correct_range(self):
        o = DummyOptimizer(OptimizationConfig(horizon="24h", resolution="1h"))
        start = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)
        slots = o.generate_time_slots(start)
        assert slots[0].to_pydatetime().replace(tzinfo=None) == datetime(2025, 1, 15, 0, 0)
        assert slots[-1].to_pydatetime().replace(tzinfo=None) == datetime(2025, 1, 15, 23, 0)


# --- Tariff vector ---

class TestTariffVector:
    def test_simple_flat_rate(self):
        o = DummyOptimizer(OptimizationConfig(horizon="24h", resolution="1h"))
        start = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)
        slots = o.generate_time_slots(start)
        tariff = {"energy_rates": [{"name": "flat", "rate": 0.15}]}
        prices = o.build_tariff_vector(slots, tariff)
        assert len(prices) == 24
        assert all(p == 0.15 for p in prices)

    def test_tou_tariff(self):
        o = DummyOptimizer(OptimizationConfig(horizon="24h", resolution="1h"))
        start = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)
        slots = o.generate_time_slots(start)
        tariff = {
            "energy_rates": [
                {"name": "off_peak", "rate": 0.08, "schedule": {"start_time": "00:00", "end_time": "06:59"}},
                {"name": "peak", "rate": 0.25, "schedule": {"start_time": "07:00", "end_time": "22:59"}},
                {"name": "night", "rate": 0.08, "schedule": {"start_time": "23:00", "end_time": "23:59"}},
            ]
        }
        prices = o.build_tariff_vector(slots, tariff)
        assert prices[3] == 0.08   # 3am = off peak
        assert prices[12] == 0.25  # noon = peak
        assert prices[23] == 0.08  # 11pm = night

    def test_empty_tariff(self):
        o = DummyOptimizer(OptimizationConfig(horizon="24h", resolution="1h"))
        start = datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)
        slots = o.generate_time_slots(start)
        tariff = {"energy_rates": []}
        prices = o.build_tariff_vector(slots, tariff)
        assert all(p == 0.0 for p in prices)
