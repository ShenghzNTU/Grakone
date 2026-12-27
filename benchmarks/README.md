# Benchmark problems

Three optimization problems with their data. Each file has `build_problem()`,
which returns a CVXPY problem with its parameters and decision variables, and
`load_data(split)`, which returns the arrays of the `train`, `val` or `test`
split.

| File | Problem description | Type | Forecast parameters |
|---|---|---|---|
| `energy_arbitrage.py` | Energy storage system (ESS) arbitrage: charging during low-price periods and discharging during high-price periods | Quadratic program (QP) | Electricity price |
| `opf33.py` | Multi-period optimal power flow (OPF) of a distribution network under uncertain renewable generation | Second-order cone program (SOCP) | Photovoltaic (PV) output; the active and reactive loads are also inputs, but are known |
| `charging_station.py` | Day-ahead energy management of an electric vehicle (EV) charging station equipped with an ESS | Linear program (LP) | Charging load |

## Quick Start

```python
# run from this directory
import torch
from grakone import GrakoneLayer
import energy_arbitrage as case

problem, parameters, variables = case.build_problem()
layer = GrakoneLayer(problem, parameters=parameters, variables=variables)

data = case.load_data("test")
inputs = [torch.tensor(data[p.name()][:128], dtype=torch.float64, device="cuda",
                       requires_grad=True) for p in parameters]
solution = layer(*inputs)
sum(x.sum() for x in solution).backward()
```

## Data

- `energy_arbitrage.npz`: New South Wales spot prices from the Australian
  National Electricity Market, 2022–2024 [1]. Five-minute prices are averaged
  by hour, clipped and scaled to `[-1, 1]` separately for positive and negative
  prices. The hourly series is split chronologically into training, validation
  and test periods (70/15/15%). Each sample pairs 24 hours of history with the
  next 24 hours of prices. Windows advance hourly and stay within their split.
- `opf33_days.npz`: hourly PV output, 2021–2025, simulated with pvlib [2] using
  Singapore weather data from Open-Meteo [3]. The four 0.6 MW sites share the
  same simulated profile. The load profile is the winter weekday curve from the
  IEEE Reliability Test System [4, Table 4].
- `opf33_branches.csv` and `opf33_buses.csv`: a modified 30 kV version of the
  IEEE 33-bus feeder [5].
- `charging_station.npz`: charging load of 12 stations in Shenzhen, September
  2022 to February 2023, from UrbanEV [6].

## References

1. Australian Energy Market Operator (AEMO),
   [Aggregated price and demand data](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data).
2. K. S. Anderson et al., "pvlib python: 2023 project update," *Journal of Open
   Source Software*, 8(92), 5994, 2023. [doi:10.21105/joss.05994](https://doi.org/10.21105/joss.05994)
3. P. Zippenfenig, "Open-Meteo.com Weather API," Zenodo.
   [doi:10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649).
   [Historical data](https://open-meteo.com/en/docs/historical-weather-api)
   under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
4. C. Grigg et al., "The IEEE Reliability Test System-1996," *IEEE Transactions
   on Power Systems*, 14(3), 1010–1020, 1999. [doi:10.1109/59.780914](https://doi.org/10.1109/59.780914)
5. M. E. Baran and F. F. Wu, "Network reconfiguration in distribution systems
   for loss reduction and load balancing," *IEEE Transactions on Power
   Delivery*, 4(2), 1401–1407, 1989. [doi:10.1109/61.25627](https://doi.org/10.1109/61.25627)
6. H. Li et al., "UrbanEV: An open benchmark dataset for urban electric vehicle
   charging demand prediction," *Scientific Data*, 12, 2025.
   [doi:10.1038/s41597-025-04874-4](https://doi.org/10.1038/s41597-025-04874-4).
   [Data](https://github.com/IntelligentSystemsLab/UrbanEV) under CC0 1.0.
