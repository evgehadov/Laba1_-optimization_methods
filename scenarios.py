import numpy as np

from model import build_lp
from solver import elastic_diagnosis, solve
from verify import check_solution


def apply_scenario(data, sc):
    new = {k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in data.items()}
    new["demand"] = new["demand"] * sc.get("demand_factor", 1.0)
    for key, field in [("pmax_factor", "pmax"), ("energy_factor", "energy"), ("ramp_factor", "ramp")]:
        for name, factor in sc.get(key, {}).items():
            new[field][new["names"].index(name)] *= factor
    return new


def predicted_change(base_lp, base_res, lp):
    """Прогноз изменения цели по теневым ценам базового плана: сумма (цена * изменение правой части)."""
    d_b = lp["b_ub"] - base_lp["b_ub"]
    ub = np.array([[b[1] for b in lp["bounds"]]]) - np.array([[b[1] for b in base_lp["bounds"]]])
    d_ub = ub.reshape(lp["S"], lp["T"])
    return float(base_res["row_duals"] @ d_b + (base_res["upper_duals"] * d_ub).sum())


def run_scenarios(base_data, scenarios, base_lp, base_res, log_dir):
    rows, solutions = [], {}
    for sc in scenarios:
        data = apply_scenario(base_data, sc)
        lp = build_lp(data)
        res = solve(lp, log_path=f"{log_dir}/solver_{sc['name']}.log")
        row = {"scenario": sc["name"], "title": sc["title"], "description": sc["description"],
               "status": res["status"], "iterations": res["nit"]}
        if res["success"]:
            _, obj_check, ok = check_solution(res["x"], data)
            total_mwh = float(data["demand"].sum())
            row.update({
                "objective": res["fun"],
                "objective_check": obj_check,
                "feasible_check": ok,
                "delta_vs_base": res["fun"] - base_res["fun"],
                "predicted_delta": predicted_change(base_lp, base_res, lp),
                "demand_mwh": total_mwh,
                "avg_cost_per_mwh": res["fun"] / total_mwh,
            })
            for s, name in enumerate(data["names"]):
                row[f"mwh_{name}"] = float(res["x"][s].sum())
            solutions[sc["name"]] = (data, res)
        else:
            diag = elastic_diagnosis(lp)
            row.update({"objective": np.nan, "unmet_mwh": diag["total_unmet"]})
            solutions[sc["name"]] = (data, res, diag)
        rows.append(row)
    return rows, solutions
