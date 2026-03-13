# Qubit Energy Optimizer

Optimization algorithms for energy management and scheduling.

## Components

### EV Charging Scheduler
Optimizes EV charging schedules to minimize electricity costs while respecting:
- Vehicle arrival/departure windows and energy requirements
- Site power capacity limits
- Time-of-use tariff pricing
- Optional carbon-aware scheduling
- Priority-based scheduling (normal, high, urgent)

### Peak Shaving Controller
Optimizes battery dispatch to minimize peak demand and demand charges:
- Two-pass algorithm: discharge during peaks, charge during off-peak
- Respects battery SOC limits and charge/discharge rates
- Accounts for battery degradation costs
- Integrates with solar generation forecasts

## Installation

```bash
pip install qubit-energy-optimizer
```

## Quick Start

```python
from datetime import datetime, timezone
from optimizer import EVChargingScheduler, OptimizationConfig
from optimizer.ev.scheduler import ChargingSession

# Configure optimizer
config = OptimizationConfig(horizon="24h", resolution="15min")
scheduler = EVChargingScheduler(config=config, site_capacity_kw=200.0)

# Define charging sessions
sessions = [
    ChargingSession(
        vehicle_id="ev_001",
        arrival_time=datetime(2025, 1, 15, 8, 0, tzinfo=timezone.utc),
        departure_time=datetime(2025, 1, 15, 17, 0, tzinfo=timezone.utc),
        energy_needed_kwh=30.0,
        max_charge_rate_kw=22.0,
    ),
]

# Define tariff
tariff = {
    "energy_rates": [
        {"name": "off_peak", "rate": 0.08, "schedule": {"start_time": "00:00", "end_time": "06:59"}},
        {"name": "peak", "rate": 0.25, "schedule": {"start_time": "07:00", "end_time": "22:59"}},
        {"name": "off_peak_night", "rate": 0.08, "schedule": {"start_time": "23:00", "end_time": "23:59"}},
    ]
}

# Optimize
result = scheduler.optimize(sessions=sessions, tariff=tariff)
print(f"Status: {result.status}")
print(f"Total cost: ${result.total_cost:.2f}")
print(f"Peak demand: {result.peak_demand_kw:.1f} kW")
```

## Architecture

Layer 3 in the Qubit Foundation 6-layer architecture:

```
Layer 1 (Data) → Layer 2 (Prediction) → Layer 3 (Optimization)
  Tariffs          Load Forecast          EV Scheduler
  Assets           Solar Forecast         Peak Shaving
  TimeSeries       Demand Forecast        Cost Minimization
```
