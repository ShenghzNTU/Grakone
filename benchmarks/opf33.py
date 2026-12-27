"""Multi-period optimal power flow (OPF) of a 33-bus distribution network.

Background: This test case considers a multi-period OPF problem of a
distribution network under uncertain renewable generation.
Objective: Minimize the network loss over a day by dispatching the distributed
energy resources (DERs), including gas turbines (GTs), energy storage systems
(ESSs), and photovoltaic (PV) units.
Constraints: Alternating current (AC) power flow, relaxed to second-order
cones, and operating constraints of DERs.
Type: Second-order cone program (SOCP).
"""
from pathlib import Path

import cvxpy as cp
import numpy as np

HOURS = 24
BASE_MVA, BASE_KV = 10.0, 30.0              # base of the per-unit variables
PV_BUSES = (16, 29, 13, 24)
PV_INVERTER_MVA = 0.6                       # rating of each PV inverter
GENERATORS = {7: 0.6, 21: 0.6}              # GTs, as bus: rating in MVA
BATTERIES = (10, 31)                        # buses of the ESSs
BATTERY_MWH, BATTERY_MW = 0.5, 0.25         # energy capacity and power limit of each ESS
EFFICIENCY = 0.95                           # of charging, and of discharging

DATA = Path(__file__).parent / "data"
BRANCHES = np.genfromtxt(DATA / "opf33_branches.csv", delimiter=",", names=True)
BUSES = np.genfromtxt(DATA / "opf33_buses.csv", delimiter=",", names=True)


def load_data(split="test"):
    """Arrays of the split "train", "val" or "test", one row per day.

    ``pv_mw`` (24, 4) is the output at each of PV_BUSES; ``p_load_mw`` and
    ``q_load_mvar`` (24, 33) are the loads of every bus, the same every day.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Expected 'train', 'val' or 'test', got {split!r}")
    with np.load(DATA / "opf33_days.npz") as data:
        rows = data["split"] == split
        pv, profile, dates = data["pv_mw"][rows], data["load_profile"], data["date"][rows]
    days = len(pv)
    every_day = lambda peak_kw: np.tile(np.outer(profile, peak_kw / 1000), (days, 1, 1))  # noqa: E731
    return {
        "pv_mw": np.repeat(pv[:, :, None], len(PV_BUSES), axis=2),
        "p_load_mw": every_day(BUSES["p_peak_kw"]),
        "q_load_mvar": every_day(BUSES["q_at_p_peak_kvar"]),
        "date": dates,
    }


def at_buses(buses):
    """Matrix that places one column per device on its bus."""
    matrix = np.zeros((len(BUSES), len(buses)))
    matrix[np.array(buses) - 1, np.arange(len(buses))] = 1
    return matrix


def build_problem():
    """Return the CVXPY problem, its parameters and its decision variables."""
    n_bus, n_branch = len(BUSES), len(BRANCHES)
    start, end = (BRANCHES[name].astype(int) for name in ("from_bus", "to_bus"))
    ohm = BASE_KV ** 2 / BASE_MVA
    r, x = BRANCHES["r_ohm"] / ohm, BRANCHES["x_ohm"] / ohm
    leaves, arrives, substation = at_buses(start), at_buses(end), at_buses([1])

    pv = cp.Parameter((HOURS, len(PV_BUSES)), nonneg=True, name="pv_mw")
    p_load = cp.Parameter((HOURS, n_bus), nonneg=True, name="p_load_mw")
    q_load = cp.Parameter((HOURS, n_bus), nonneg=True, name="q_load_mvar")

    p = cp.Variable((HOURS, n_branch), name="p_flow")
    q = cp.Variable((HOURS, n_branch), name="q_flow")
    current = cp.Variable((HOURS, n_branch), nonneg=True, name="current_squared")
    voltage = cp.Variable((HOURS, n_bus), name="voltage_squared")
    p_grid = cp.Variable((HOURS, 1), name="p_grid")
    q_grid = cp.Variable((HOURS, 1), name="q_grid")
    p_gen = cp.Variable((HOURS, len(GENERATORS)), name="p_generator")
    q_gen = cp.Variable((HOURS, len(GENERATORS)), name="q_generator")
    q_pv = cp.Variable(pv.shape, name="pv_q_pu")
    charge = cp.Variable((HOURS, len(BATTERIES)), nonneg=True, name="charge")
    discharge = cp.Variable((HOURS, len(BATTERIES)), nonneg=True, name="discharge")
    energy = cp.Variable((HOURS + 1, len(BATTERIES)), name="energy")

    capacity, power = BATTERY_MWH / BASE_MVA, BATTERY_MW / BASE_MVA
    generators = at_buses(list(GENERATORS))
    inverters = at_buses(PV_BUSES)
    constraints = [
        # active and reactive power balance at every bus
        (p - cp.multiply(current, r)) @ arrives.T - p @ leaves.T
        + p_grid @ substation.T + p_gen @ generators.T
        + (pv / BASE_MVA) @ inverters.T
        + (discharge - charge) @ at_buses(BATTERIES).T - p_load / BASE_MVA == 0,
        (q - cp.multiply(current, x)) @ arrives.T - q @ leaves.T
        + q_grid @ substation.T + q_gen @ generators.T
        + q_pv @ inverters.T - q_load / BASE_MVA == 0,
        # voltage drop along every branch
        voltage[:, end - 1] == voltage[:, start - 1]
        - 2 * (cp.multiply(p, r) + cp.multiply(q, x)) + cp.multiply(current, r ** 2 + x ** 2),
        voltage[:, 0] == 1,
        p_gen >= 0,
        # ESSs
        charge <= power, discharge <= power,
        energy >= 0.1 * capacity, energy <= 0.9 * capacity,
        energy[0] == 0.5 * capacity, energy[-1] >= energy[0],
        energy[1:] == energy[:-1] + EFFICIENCY * charge - discharge / EFFICIENCY,
    ]
    for k in range(n_branch):               # p^2 + q^2 <= current * voltage
        sending = voltage[:, start[k] - 1]
        constraints.append(cp.SOC(current[:, k] + sending, cp.vstack(
            (2 * p[:, k], 2 * q[:, k], current[:, k] - sending))))
    for j, rating in enumerate(GENERATORS.values()):
        constraints.append(cp.SOC(np.full(HOURS, rating / BASE_MVA), cp.vstack(
            (p_gen[:, j], q_gen[:, j]))))
    # PV active power is fixed at the forecast; reactive power can have either sign.
    for j in range(len(PV_BUSES)):
        constraints.append(cp.SOC(np.full(HOURS, PV_INVERTER_MVA / BASE_MVA), cp.vstack(
            (pv[:, j] / BASE_MVA, q_pv[:, j]))))
    problem = cp.Problem(cp.Minimize(BASE_MVA * cp.sum(current @ r)), constraints)
    return problem, [pv, p_load, q_load], [p_gen, q_gen, charge, discharge, q_pv]
