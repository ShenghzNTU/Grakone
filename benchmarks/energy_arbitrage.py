"""Energy storage system (ESS) arbitrage.

Background: This test case considers an ESS arbitrage problem, where the ESS
operator aims to charge during low-price periods and discharge during
high-price periods.
Objective: Maximize the total profits in a day with a regularization term on
the charging and discharging power.
Constraints: Energy balance of an ESS considering its charging and discharging
efficiency.
Type: Quadratic program (QP).
"""
from pathlib import Path

import cvxpy as cp
import numpy as np

HOURS = 24
CAPACITY = 5.0          # ESS energy capacity in MWh
POWER = 2.5             # charging and discharging limit in MW
EFFICIENCY = 0.95       # of charging, and of discharging
ENERGY_MIN, ENERGY_START, ENERGY_MAX = (f * CAPACITY for f in (0.1, 0.5, 0.9))
REGULARIZATION = 0.01


def load_data(split="test"):
    """Arrays of the split "train", "val" or "test", one row per 24-hour window.

    ``price`` is the realized price, scaled to [-1, 1]; ``features`` has six
    inputs per hour from the preceding 24 hours.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Expected 'train', 'val' or 'test', got {split!r}")
    with np.load(Path(__file__).parent / "data/energy_arbitrage.npz") as data:
        rows = data["split"] == split
        hours = np.arange("2022-01-01", "2025-01-01", dtype="datetime64[h]")
        cuts = (len(hours) * 70 // 100, len(hours) * 85 // 100)
        period = np.split(hours, cuts)[("train", "val", "test").index(split)]
        expected = period[HOURS:len(period) - HOURS + 1]
        if "forecast_start" not in data or not np.array_equal(data["forecast_start"][rows], expected):
            raise ValueError(f"Invalid New South Wales forecast timestamps in {split} split")
        return {name: data[name][rows] for name in ("price", "features")}


def build_problem():
    """Return the CVXPY problem, its parameters and its decision variables."""
    price = cp.Parameter(HOURS, name="price")
    charge = cp.Variable(HOURS, nonneg=True, name="charge")
    discharge = cp.Variable(HOURS, nonneg=True, name="discharge")
    energy = cp.Variable(HOURS, name="energy")          # at the start of each hour
    net = EFFICIENCY * charge - (1.0 / EFFICIENCY) * discharge
    energy_end = energy[-1] + net[-1]
    constraints = [
        energy[0] == ENERGY_START,
        energy[1:] == energy[:-1] + net[:-1],
        energy >= ENERGY_MIN, energy <= ENERGY_MAX,
        energy_end >= ENERGY_START, energy_end <= ENERGY_MAX,
        charge <= POWER,
        discharge <= POWER,
    ]
    cost = price @ (charge - discharge) + REGULARIZATION * (
        cp.sum_squares(charge) + cp.sum_squares(discharge))
    return cp.Problem(cp.Minimize(cost), constraints), [price], [charge, discharge]
