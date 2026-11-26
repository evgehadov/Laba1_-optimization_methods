import numpy as np

TOL = 1e-7


def check_solution(P, data, tol=TOL):
    """Независимая проверка плана P (станции x часы) только на NumPy, без объекта солвера."""
    S, T = P.shape
    rows = []

    rows.append(("P >= 0", max(0.0, float((-P).max()))))
    rows.append(("P <= Pmax", max(0.0, float((P - data["pmax"][:, None]).max()))))
    rows.append(("спрос покрыт: sum P >= D", max(0.0, float((data["demand"] - P.sum(axis=0)).max()))))

    energy_viol = 0.0
    for s in range(S):
        if np.isfinite(data["energy"][s]):
            energy_viol = max(energy_viol, float(P[s].sum() - data["energy"][s]))
    rows.append(("суточный лимит энергии", max(0.0, energy_viol)))

    diff = np.abs(np.diff(P, axis=1))
    rows.append(("скорость изменения мощности", max(0.0, float((diff - data["ramp"][:, None]).max()))))

    table = [{"ограничение": name, "макс. нарушение": v, "выполнено": v <= tol} for name, v in rows]
    objective = float((data["cost"][:, None] * P).sum())
    return table, objective, all(r["выполнено"] for r in table)
