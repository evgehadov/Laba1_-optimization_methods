import numpy as np
from scipy.sparse import lil_matrix


def idx(s, t, T):
    return s * T + t


def build_lp(data):
    """min c^T x, A_ub x <= b_ub, 0 <= x <= pmax.  x[s,t] -- выработка станции s в час t, МВт.

    Строки A_ub: спрос (>=, записан со знаком минус), суточные лимиты энергии, ограничения на изменение мощности.
    """
    S = len(data["names"])
    T = len(data["demand"])
    n = S * T

    c = np.repeat(data["cost"], T)          # у.е./МВт·ч, шаг по времени 1 ч
    bounds = [(0.0, data["pmax"][s]) for s in range(S) for _ in range(T)]

    rows, b, labels = [], [], []
    A = lil_matrix((T + S + 2 * S * (T - 1), n))
    r = 0

    for t in range(T):
        for s in range(S):
            A[r, idx(s, t, T)] = -1.0
        b.append(-data["demand"][t])
        labels.append(("demand", None, t))
        r += 1

    for s in range(S):
        if np.isfinite(data["energy"][s]):
            for t in range(T):
                A[r, idx(s, t, T)] = 1.0
            b.append(data["energy"][s])
            labels.append(("energy", s, None))
            r += 1

    for s in range(S):
        for t in range(1, T):
            A[r, idx(s, t, T)] = 1.0
            A[r, idx(s, t - 1, T)] = -1.0
            b.append(data["ramp"][s])
            labels.append(("ramp_up", s, t))
            r += 1
            A[r, idx(s, t - 1, T)] = 1.0
            A[r, idx(s, t, T)] = -1.0
            b.append(data["ramp"][s])
            labels.append(("ramp_down", s, t))
            r += 1

    return {
        "c": c,
        "A_ub": A[:r].tocsr(),
        "b_ub": np.array(b),
        "bounds": bounds,
        "labels": labels,
        "S": S,
        "T": T,
        "names": data["names"],
    }
