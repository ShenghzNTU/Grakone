"""Energy management of an electric vehicle (EV) charging station.

Background: This test case considers the day-ahead energy management of an EV
charging station equipped with an energy storage system (ESS).
Objective: Minimize the electricity cost and the ESS degradation cost.
Constraints: ESS operating constraints and non-negative grid import power.
Type: Linear program (LP).
"""
from pathlib import Path

import cvxpy as cp
import numpy as np

STEPS, DT = 96, 0.25    # number of steps, and their length in hours
# Power and energy are in units of the station's 95th-percentile training load.
POWER = 0.5             # ESS charging and discharging limit
CAPACITY = 1.0          # ESS energy capacity
EFFICIENCY = 0.95       # of charging, and of discharging
ENERGY_MIN, ENERGY_START, ENERGY_MAX = (f * CAPACITY for f in (0.1, 0.5, 0.9))
BATTERY_COST = 0.01     # ESS degradation cost per unit of energy charged or discharged


def tariff():
    """Time-of-use price of the 96 steps: valley 0.32, flat 1, peak 1.53."""
    hourly = np.ones(24)
    hourly[:8] = 0.32
    hourly[[10, 11, 14, 15, 16, 17, 18]] = 1.53
    return np.repeat(hourly, 4)


def load_data(split="test"):
    """Arrays of the split "train", "val" or "test", one row per station and day.

    ``load`` is the realized load; ``history`` is the load of the seven days
    before, for predicting it; ``station`` and ``date`` identify the row.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Expected 'train', 'val' or 'test', got {split!r}")
    with np.load(Path(__file__).parent / "data/charging_station.npz") as data:
        rows = data["split"] == split
        return {name: data[name][rows] for name in ("load", "history", "station", "date")}


def build_problem():
    """Return the CVXPY problem, its parameters and its decision variables."""
    load = cp.Parameter(STEPS, nonneg=True, name="load")
    buy = cp.Variable(STEPS, nonneg=True, name="buy")
    charge = cp.Variable(STEPS, nonneg=True, name="charge")
    discharge = cp.Variable(STEPS, nonneg=True, name="discharge")
    energy = cp.Variable(STEPS + 1, name="energy")
    constraints = [
        buy + discharge - charge == load,
        energy[0] == ENERGY_START,
        energy[-1] == ENERGY_START,
        energy[1:] == energy[:-1] + DT * (EFFICIENCY * charge - discharge / EFFICIENCY),
        energy >= ENERGY_MIN, energy <= ENERGY_MAX,
        charge <= POWER,
        discharge <= POWER,
    ]
    cost = DT * cp.sum(cp.multiply(tariff(), buy)) + BATTERY_COST * DT * cp.sum(charge + discharge)
    return cp.Problem(cp.Minimize(cost), constraints), [load], [charge, discharge]
