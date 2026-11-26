import statistics
import time

import pandas as pd
from scipy.optimize import linprog

from model import build_lp
from scenarios import apply_scenario

REPEATS = 50


def compare_methods(base_data, scenarios):
    rows = []
    for sc in scenarios:
        lp = build_lp(apply_scenario(base_data, sc))
        for method, label in [("highs-ds", "симплекс (dual)"), ("highs-ipm", "внутренняя точка")]:
            times, last = [], None
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                last = linprog(lp["c"], A_ub=lp["A_ub"], b_ub=lp["b_ub"], bounds=lp["bounds"], method=method)
                times.append(time.perf_counter() - t0)
            if last.status != 0:
                continue
            rows.append({"scenario": sc["name"], "method": label, "median_ms": 1000 * statistics.median(times),
                         "iterations": last.nit, "objective": last.fun})
    return pd.DataFrame(rows)
