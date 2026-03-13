"""Tests for EVChargingScheduler."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

from optimizer.base import OptimizationConfig, OptimizationResult
from optimizer.ev.scheduler import EVChargingScheduler, ChargingSession


@pytest.fixture
def config():
    return OptimizationConfig(horizon="24h", resolution="1h")


@pytest.fixture
def scheduler(config):
    return EVChargingScheduler(config=config, site_capacity_kw=200.0, charger_capacity_kw=22.0)


@pytest.fixture
def tariff():
    return {
        "energy_rates": [
            {"name": "off_peak", "rate": 0.08, "schedule": {"start_time": "00:00", "end_time": "06:59"}},
            {"name": "peak", "rate": 0.25, "schedule": {"start_time": "07:00", "end_time": "22:59"}},
            {"name": "off_peak_night", "rate": 0.08, "schedule": {"start_time": "23:00", "end_time": "23:59"}},
        ]
    }


@pytest.fixture
def start_time():
    return datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)


def make_session(vehicle_id="ev_001", arrival_hour=8, departure_hour=17, energy=30.0, max_rate=22.0, priority=1):
    return ChargingSession(
        vehicle_id=vehicle_id,
        arrival_time=datetime(2025, 1, 15, arrival_hour, 0, tzinfo=timezone.utc),
        departure_time=datetime(2025, 1, 15, departure_hour, 0, tzinfo=timezone.utc),
        energy_needed_kwh=energy,
        max_charge_rate_kw=max_rate,
        priority=priority,
    )


# --- Basic optimization ---

class TestBasicOptimization:
    def test_returns_optimization_result(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert isinstance(result, OptimizationResult)

    def test_result_is_feasible(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert result.is_feasible

    def test_delivers_required_energy(self, scheduler, tariff, start_time):
        sessions = [make_session(energy=30.0)]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert result.total_energy_kwh >= 29.5  # Allow small tolerance

    def test_schedule_has_correct_columns(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert "total_ev_kw" in result.schedule.columns
        assert "net_load_kw" in result.schedule.columns
        assert "price_per_kwh" in result.schedule.columns
        assert "ev_ev_001_kw" in result.schedule.columns

    def test_schedule_length_matches_horizon(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert len(result.schedule) == 24  # 24h at 1h resolution

    def test_empty_sessions(self, scheduler, tariff, start_time):
        result = scheduler.optimize(sessions=[], tariff=tariff, start_time=start_time)
        assert result.is_optimal
        assert result.total_cost == 0.0


# --- Tariff-aware scheduling ---

class TestTariffAware:
    def test_prefers_cheap_slots(self, scheduler, tariff, start_time):
        # EV is available all day, needs only 10 kWh at 22 kW — can be done in 1 slot
        sessions = [make_session(arrival_hour=0, departure_hour=23, energy=10.0)]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        # Should charge mostly in off-peak hours (0-6)
        off_peak_energy = float(result.schedule["ev_ev_001_kw"].iloc[0:7].sum())
        peak_energy = float(result.schedule["ev_ev_001_kw"].iloc[7:23].sum())
        assert off_peak_energy >= peak_energy

    def test_cost_is_positive(self, scheduler, tariff, start_time):
        sessions = [make_session(energy=30.0)]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert result.total_cost > 0


# --- Constraint enforcement ---

class TestConstraints:
    def test_respects_site_capacity(self, scheduler, tariff, start_time):
        # 15 EVs at 22 kW each = 330 kW, but site capacity is 200 kW
        sessions = [make_session(vehicle_id=f"ev_{i:03d}") for i in range(15)]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert result.schedule["total_ev_kw"].max() <= 200.0 + 0.1

    def test_respects_charger_capacity(self, scheduler, tariff, start_time):
        sessions = [make_session(max_rate=50.0)]  # Vehicle supports 50 kW but charger is 22 kW
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert result.schedule["ev_ev_001_kw"].max() <= 22.0 + 0.1

    def test_only_charges_during_availability(self, scheduler, tariff, start_time):
        sessions = [make_session(arrival_hour=8, departure_hour=12)]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        # No charging outside 8-12
        before = result.schedule["ev_ev_001_kw"].iloc[0:8].sum()
        after = result.schedule["ev_ev_001_kw"].iloc[12:].sum()
        assert before == 0.0
        assert after == 0.0

    def test_non_negative_charging(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert (result.schedule["ev_ev_001_kw"] >= 0).all()


# --- Multiple sessions ---

class TestMultipleSessions:
    def test_multiple_vehicles(self, scheduler, tariff, start_time):
        sessions = [
            make_session(vehicle_id="ev_001", arrival_hour=8, departure_hour=17, energy=30.0),
            make_session(vehicle_id="ev_002", arrival_hour=9, departure_hour=15, energy=20.0),
            make_session(vehicle_id="ev_003", arrival_hour=10, departure_hour=18, energy=40.0),
        ]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        assert result.is_feasible
        assert "ev_ev_001_kw" in result.schedule.columns
        assert "ev_ev_002_kw" in result.schedule.columns
        assert "ev_ev_003_kw" in result.schedule.columns

    def test_priority_scheduling(self, scheduler, tariff, start_time):
        # Two EVs competing for limited capacity in same window
        sessions = [
            make_session(vehicle_id="ev_low", priority=1, energy=50.0, arrival_hour=8, departure_hour=12),
            make_session(vehicle_id="ev_high", priority=3, energy=50.0, arrival_hour=8, departure_hour=12),
        ]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        # High priority should get more energy
        high_energy = result.schedule["ev_ev_high_kw"].sum()
        low_energy = result.schedule["ev_ev_low_kw"].sum()
        assert high_energy >= low_energy


# --- Integration with forecasts ---

class TestForecastIntegration:
    def test_with_load_forecast(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        load = np.full(24, 100.0)  # 100 kW background load
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time, load_forecast=load)
        assert result.is_feasible
        assert "background_load_kw" in result.schedule.columns

    def test_with_solar_forecast(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        solar = np.zeros(24)
        solar[8:17] = 50.0  # 50 kW solar during day
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time, solar_forecast=solar)
        assert result.is_feasible
        assert "solar_generation_kw" in result.schedule.columns


# --- Result summary ---

class TestResultSummary:
    def test_summary_keys(self, scheduler, tariff, start_time):
        sessions = [make_session()]
        result = scheduler.optimize(sessions=sessions, tariff=tariff, start_time=start_time)
        summary = result.summary()
        assert "objective_value" in summary
        assert "total_cost" in summary
        assert "total_energy_kwh" in summary
        assert "peak_demand_kw" in summary
        assert "solve_time_ms" in summary
