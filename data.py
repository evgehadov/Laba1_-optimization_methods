import json
from pathlib import Path

import numpy as np
import pandas as pd

HOURS = 24
Q = 0       # группа 507
N = 7       # номер по списку
SEED = 10000 + 100 * Q + N

STATIONS = pd.DataFrame(
    {
        "station": ["ГЭС", "АЭС", "ТЭС-уголь", "ПГУ-газ", "ГТУ-пик"],
        "pmax_mw": [120, 300, 250, 200, 150],
        "cost_per_mwh": [3, 12, 28, 45, 90],
        "ramp_mw_per_h": [80, 20, 40, 70, 120],
        "energy_limit_mwh": [1800, np.nan, np.nan, 3000, np.nan],
    }
)

# форма суточной нагрузки: доля от пика по часам 1..24
SHAPE = np.array(
    [0.58, 0.55, 0.53, 0.52, 0.54, 0.60, 0.72, 0.85, 0.92, 0.95, 0.94, 0.93,
     0.91, 0.90, 0.91, 0.93, 0.96, 1.00, 0.99, 0.96, 0.90, 0.80, 0.70, 0.62]
)
PEAK_MW = 780


def generate_data(out_dir="data"):
    """Генерирует данные варианта: значения станций слегка зашумляются, seed фиксирован."""
    rng = np.random.default_rng(SEED)
    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    stations = STATIONS.copy()
    stations["pmax_mw"] = (stations["pmax_mw"] * rng.uniform(0.95, 1.05, len(stations))).round(0)
    stations["cost_per_mwh"] = (stations["cost_per_mwh"] * rng.uniform(0.9, 1.1, len(stations))).round(1)
    demand = (PEAK_MW * SHAPE * rng.uniform(0.98, 1.02, HOURS)).round(1)

    stations.to_csv(out / "stations.csv", index=False)
    pd.DataFrame({"hour": range(1, HOURS + 1), "demand_mw": demand}).to_csv(out / "demand.csv", index=False)
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"variant": 6, "N": N, "Q": Q, "seed": SEED, "hours": HOURS}, f, ensure_ascii=False, indent=2)


def load_data(data_dir="data"):
    d = Path(data_dir)
    st = pd.read_csv(d / "stations.csv")
    dem = pd.read_csv(d / "demand.csv")
    energy = st["energy_limit_mwh"].to_numpy(float)
    return {
        "names": st["station"].tolist(),
        "pmax": st["pmax_mw"].to_numpy(float),
        "cost": st["cost_per_mwh"].to_numpy(float),
        "ramp": st["ramp_mw_per_h"].to_numpy(float),
        "energy": np.where(np.isnan(energy), np.inf, energy),
        "demand": dem["demand_mw"].to_numpy(float),
    }


def load_scenarios(data_dir="data"):
    with open(Path(data_dir) / "scenarios.json", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    generate_data()
    print("данные записаны в data/, seed =", SEED)
