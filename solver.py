import ctypes
import os
import sys
import time
from contextlib import contextmanager

import numpy as np
from scipy.optimize import linprog

STATUS_TEXT = {
    0: "optimal: найден оптимум, гарантия оптимальности дана солвером",
    1: "лимит итераций или времени: решение не гарантировано оптимальным",
    2: "infeasible: ограничения несовместны, допустимого плана не существует",
    3: "unbounded: цель не ограничена, в модели не хватает ограничения",
    4: "численные трудности солвера",
}


@contextmanager
def capture_log(path):
    """Перенаправляет вывод HiGHS (идёт через C-stdout) в файл."""
    if path is None:
        yield
        return
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    libc.fflush(None)
    saved = os.dup(1)
    with open(path, "w", encoding="utf-8") as f:
        os.dup2(f.fileno(), 1)
        try:
            yield
        finally:
            libc.fflush(None)
            os.dup2(saved, 1)
            os.close(saved)


def solve(lp, method="highs", log_path=None):
    options = {"presolve": True, "disp": log_path is not None}
    start = time.perf_counter()
    with capture_log(log_path):
        res = linprog(lp["c"], A_ub=lp["A_ub"], b_ub=lp["b_ub"], bounds=lp["bounds"],
                      method=method, options=options)
    elapsed = time.perf_counter() - start

    out = {"status": res.status, "message": res.message, "success": res.success,
           "time": elapsed, "nit": getattr(res, "nit", None)}
    if res.success:
        out["fun"] = res.fun
        out["x"] = res.x.reshape(lp["S"], lp["T"])
        out["row_duals"] = res.ineqlin.marginals     # d(цель)/d(b_ub)
        out["upper_duals"] = res.upper.marginals.reshape(lp["S"], lp["T"])  # d(цель)/d(pmax)
    return out


def elastic_diagnosis(lp):
    """Если спрос не покрыть: минимизируем суммарный непокрытый спрос и смотрим, что мешает."""
    S, T = lp["S"], lp["T"]
    n = S * T
    A = lp["A_ub"].toarray()
    A_el = np.hstack([A, np.zeros((A.shape[0], T))])
    for t in range(T):
        A_el[t, n + t] = -1.0           # sum p + s_t >= D_t
    c = np.concatenate([np.zeros(n), np.ones(T)])
    bounds = lp["bounds"] + [(0, None)] * T
    res = linprog(c, A_ub=A_el, b_ub=lp["b_ub"], bounds=bounds, method="highs")
    unmet = res.x[n:]
    x = res.x[:n].reshape(S, T)
    return {"unmet": unmet, "total_unmet": res.fun, "x": x,
            "upper_duals": res.upper.marginals[:n].reshape(S, T),
            "row_duals": res.ineqlin.marginals}
