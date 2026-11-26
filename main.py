import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_methods import compare_methods
from data import generate_data, load_data, load_scenarios
from model import build_lp
from plots import plot_dispatch, plot_hydro, plot_prices, plot_scenarios
from scenarios import run_scenarios
from solver import STATUS_TEXT, solve
from verify import check_solution

RES = Path("results")


def station_table(data, res):
    T = len(data["demand"])
    df = pd.DataFrame(res["x"].T, columns=data["names"])
    df.insert(0, "hour", range(1, T + 1))
    df["demand_mw"] = data["demand"]
    df["price_per_mwh"] = -res["row_duals"][:T]
    return df


def shadow_table(lp, data, res):
    names, T = data["names"], lp["T"]
    rows = []
    for dual, (kind, s, t) in zip(res["row_duals"], lp["labels"]):
        if abs(dual) < 1e-9:
            continue
        if kind == "demand":
            rows.append(("спрос", f"час {t + 1}", -dual, "у.е. за +1 МВт·ч спроса"))
        elif kind == "energy":
            rows.append(("лимит энергии", names[s], dual, "у.е. за +1 МВт·ч лимита"))
        else:
            rows.append(("скорость изменения", f"{names[s]}, час {t + 1}", dual, "у.е. за +1 МВт/ч"))
    for s, name in enumerate(names):
        total = res["upper_duals"][s].sum()
        if abs(total) > 1e-9:
            hours = int((np.abs(res["upper_duals"][s]) > 1e-9).sum())
            rows.append(("мощность (Pmax)", name, total, f"у.е. за +1 МВт на все {hours} ч, где она предельна"))
    df = pd.DataFrame(rows, columns=["тип", "ограничение", "теневая цена", "единицы"])
    return df


def main():
    RES.mkdir(exist_ok=True)
    (RES / "plots").mkdir(exist_ok=True)
    if not Path("data/stations.csv").exists():
        generate_data()
    data = load_data()
    scenarios = load_scenarios()
    meta = json.load(open("data/meta.json", encoding="utf-8"))
    print(f"Вариант {meta['variant']}, seed {meta['seed']}: {len(data['names'])} станций, {len(data['demand'])} ч")

    # базовый сценарий
    lp = build_lp(data)
    res = solve(lp, log_path=str(RES / "solver_base.log"))
    print("Статус:", STATUS_TEXT[res["status"]])
    print(f"Цель: {res['fun']:.2f} у.е., итераций симплекса: {res['nit']}")

    sol = station_table(data, res)
    sol.round(4).to_csv(RES / "solution_base.csv", index=False)

    table, obj_check, ok = check_solution(res["x"], data)
    pd.DataFrame(table).to_csv(RES / "check_base.csv", index=False)
    print(f"Независимая проверка: допустимо={ok}, цель пересчитана {obj_check:.2f}, "
          f"разница с солвером {abs(obj_check - res['fun']):.2e}")

    shadow = shadow_table(lp, data, res)
    shadow.to_csv(RES / "shadow_prices.csv", index=False)

    # сценарии
    rows, solutions = run_scenarios(data, scenarios, lp, res, str(RES))
    sc_df = pd.DataFrame(rows)
    sc_df.to_csv(RES / "scenarios.csv", index=False)
    cols = ["scenario", "status", "objective", "delta_vs_base", "predicted_delta"]
    print(sc_df[cols].to_string(index=False))
    for name, (d, r, *diag) in [(k, v) for k, v in solutions.items() if len(v) == 3]:
        info = diag[0]
        hours = [int(t) + 1 for t in np.flatnonzero(info["unmet"] > 1e-7)]
        print(f"Сценарий {name}: infeasible, минимальный непокрытый спрос {info['total_unmet']:.1f} МВт·ч, часы {hours}")
        capacity_hours = [int(t) + 1 for t in np.flatnonzero(d["demand"] > d["pmax"].sum())]
        print(f"  спрос выше суммарной мощности ({d['pmax'].sum():.1f} МВт) в часы {capacity_hours}")
        print("  лимиты энергии, участвующие в конфликте:",
              [d["names"][lab[1]] for lab, v in zip(build_lp(d)["labels"], info["row_duals"])
               if lab[0] == "energy" and abs(v) > 1e-9])
        pd.DataFrame({"hour": range(1, len(info["unmet"]) + 1), "unmet_mw": info["unmet"]}).to_csv(
            RES / f"unmet_{name}.csv", index=False)
    for name, v in solutions.items():
        if len(v) == 2:
            station_table(v[0], v[1]).round(4).to_csv(RES / f"solution_{name}.csv", index=False)

    # графики
    plot_dispatch(data, res, RES / "plots" / "dispatch_base.png", "План выработки, базовый сценарий")
    plot_dispatch(solutions["stress"][0], solutions["stress"][1], RES / "plots" / "dispatch_stress.png",
                  "План выработки, стрессовый сценарий")
    plot_prices(res, RES / "plots" / "shadow_price_demand.png")
    plot_scenarios(rows, RES / "plots" / "scenarios_cost.png")
    plot_hydro(solutions, data["names"], RES / "plots" / "hydro_base_vs_deficit.png")

    # дополнительное задание: симплекс против внутренней точки
    cmp = compare_methods(data, [s for s in scenarios if s["name"] != "infeasible"])
    cmp.round(4).to_csv(RES / "methods_comparison.csv", index=False)
    print(cmp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
