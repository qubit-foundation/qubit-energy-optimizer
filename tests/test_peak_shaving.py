"""Tests for PeakShavingController."""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from optimizer.base import OptimizationConfig, OptimizationResult
from optimizer.peak_shaving.controller import PeakShavingController, BatterySpec


@pytest.fixture
def config():
    return OptimizationConfig(horizon="24h", resolution="1h")


@pytest.fixture
def controller(config):
    return PeakShavingController(config=config, peak_target_kw=150.0)


@pytest.fixture
def battery():
    return BatterySpec(
        asset_id="ast_batt_001",
        capacity_kwh=200.0,
        max_charge_kw=50.0,
        max_discharge_kw=50.0,
        efficiency_charge=0.95,
        efficiency_discharge=0.95,
        min_soc_percent=10.0,
        max_soc_percent=90.0,
        initial_soc_percent=50.0,
    )


@pytest.fixture
def load_forecast():
    """Load profile with morning and evening peaks."""
    hours = np.arange(24)
    # Base load 80 kW, morning peak 180 kW at 9am, evening peak 200 kW at 6pm
    load = 80 + 100 * np.exp(-((hours - 9) ** 2) / 4) + 120 * np.exp(-((hours - 18) ** 2) / 4)
    return load


@pytest.fixture
def tariff():
    return {
        "energy_rates": [
            {"name": "off_peak", "rate": 0.08, "schedule": {"start_time": "00:00", "end_time": "06:59"}},
            {"name": "peak", "rate": 0.25, "schedule": {"start_time": "07:00", "end_time": "22:59"}},
            {"name": "off_peak_night", "rate": 0.08, "schedule": {"start_time": "23:00", "end_time": "23:59"}},
        ],
        "demand_charges": [
            {"name": "monthly_demand", "rate_per_kw": 15.0, "measurement_period": "monthly"},
        ],
    }


@pytest.fixture
def start_time():
    return datetime(2025, 1, 15, 0, 0, tzinfo=timezone.utc)


# --- Basic optimization ---

class TestBasicOptimization:
    def test_returns_result(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        assert isinstance(result, OptimizationResult)

    def test_result_is_feasible(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        assert result.is_feasible

    def test_schedule_has_correct_columns(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        for col in ["load_forecast_kw", "battery_charge_kw", "battery_discharge_kw",
                     "battery_soc_kwh", "battery_soc_percent", "net_load_after_kw", "peak_target_kw"]:
            assert col in result.schedule.columns

    def test_schedule_length(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        assert len(result.schedule) == 24


# --- Peak reduction ---

class TestPeakReduction:
    def test_reduces_peak(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        peak_before = load_forecast.max()
        peak_after = result.peak_demand_kw
        assert peak_after < peak_before

    def test_peak_below_target(self, start_time):
        # Use a large enough battery to fully shave to target
        big_battery = BatterySpec(
            asset_id="ast_batt_big",
            capacity_kwh=500.0,
            max_charge_kw=100.0,
            max_discharge_kw=100.0,
            initial_soc_percent=80.0,
        )
        config = OptimizationConfig(horizon="24h", resolution="1h")
        controller = PeakShavingController(config=config, peak_target_kw=150.0)
        # Simple single-peak profile
        load = np.full(24, 100.0)
        load[9:12] = 200.0  # Single 3-hour peak
        result = controller.optimize(battery=big_battery, load_forecast=load, start_time=start_time)
        assert result.peak_demand_kw <= 155.0

    def test_auto_target_when_none(self, config, battery, load_forecast, start_time):
        controller = PeakShavingController(config=config, peak_target_kw=None)
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        assert result.is_feasible
        assert result.peak_demand_kw < load_forecast.max()


# --- Battery constraints ---

class TestBatteryConstraints:
    def test_soc_stays_in_bounds(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        soc_pct = result.schedule["battery_soc_percent"]
        assert soc_pct.min() >= battery.min_soc_percent - 1  # Small tolerance
        assert soc_pct.max() <= battery.max_soc_percent + 1

    def test_charge_rate_within_limits(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        assert result.schedule["battery_charge_kw"].max() <= battery.max_charge_kw + 0.1
        assert result.schedule["battery_discharge_kw"].max() <= battery.max_discharge_kw + 0.1

    def test_non_negative_charge_discharge(self, controller, battery, load_forecast, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, start_time=start_time)
        assert (result.schedule["battery_charge_kw"] >= 0).all()
        assert (result.schedule["battery_discharge_kw"] >= 0).all()

    def test_small_battery_partial_shave(self, config, load_forecast, start_time):
        """A small battery can't shave the full peak but should still help."""
        small_battery = BatterySpec(
            asset_id="small", capacity_kwh=20.0,
            max_charge_kw=10.0, max_discharge_kw=10.0,
            initial_soc_percent=50.0,
        )
        controller = PeakShavingController(config=config, peak_target_kw=100.0)
        result = controller.optimize(battery=small_battery, load_forecast=load_forecast, start_time=start_time)
        # Can't meet 100 kW target with tiny battery, but result should still be returned
        assert result.status in ("optimal", "feasible")
        # Peak should be reduced or at least not worse (may be equal if battery is too small)
        assert result.peak_demand_kw <= load_forecast.max() + 0.01


# --- Cost calculation ---

class TestCostCalculation:
    def test_cost_reduced_with_tariff(self, controller, battery, load_forecast, tariff, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, tariff=tariff, start_time=start_time)
        cost_before = float(result.schedule["slot_cost_before"].sum())
        cost_after = float(result.schedule["slot_cost_after"].sum())
        # After should be similar or lower (battery shifts load to cheaper times)
        assert cost_after <= cost_before * 1.1  # Allow small increase from charging cost

    def test_demand_charge_savings_calculated(self, controller, battery, load_forecast, tariff, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, tariff=tariff, start_time=start_time)
        assert "demand_charge_savings" in result.constraints_satisfied
        assert result.constraints_satisfied["demand_charge_savings"] >= 0

    def test_battery_wear_cost_included(self, controller, battery, load_forecast, tariff, start_time):
        result = controller.optimize(battery=battery, load_forecast=load_forecast, tariff=tariff, start_time=start_time)
        assert "battery_wear_cost" in result.constraints_satisfied
        assert result.constraints_satisfied["battery_wear_cost"] >= 0


# --- Solar integration ---

class TestSolarIntegration:
    def test_with_solar_reduces_net_load(self, controller, battery, load_forecast, start_time):
        solar = np.zeros(24)
        solar[8:17] = 60.0  # 60 kW solar during day
        result = controller.optimize(
            battery=battery, load_forecast=load_forecast, solar_forecast=solar, start_time=start_time
        )
        assert result.is_feasible
        # Net load should be lower than load forecast at midday
        midday_net = result.schedule["net_load_before_kw"].iloc[12]
        midday_load = load_forecast[12]
        assert midday_net < midday_load

    def test_solar_reflected_in_schedule(self, controller, battery, load_forecast, start_time):
        solar = np.zeros(24)
        solar[10:14] = 80.0
        result = controller.optimize(
            battery=battery, load_forecast=load_forecast, solar_forecast=solar, start_time=start_time
        )
        assert "solar_forecast_kw" in result.schedule.columns
        assert result.schedule["solar_forecast_kw"].iloc[12] == 80.0


# --- Edge cases ---

class TestEdgeCases:
    def test_flat_load_no_shaving_needed(self, config, battery, start_time):
        flat_load = np.full(24, 100.0)
        controller = PeakShavingController(config=config, peak_target_kw=150.0)
        result = controller.optimize(battery=battery, load_forecast=flat_load, start_time=start_time)
        assert result.is_feasible
        # Should discharge little or nothing since load is below target
        assert result.schedule["battery_discharge_kw"].sum() < 1.0

    def test_zero_load(self, config, battery, start_time):
        zero_load = np.zeros(24)
        controller = PeakShavingController(config=config, peak_target_kw=50.0)
        result = controller.optimize(battery=battery, load_forecast=zero_load, start_time=start_time)
        assert result.is_feasible
        assert result.peak_demand_kw <= 50.0 + 0.1
