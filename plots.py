import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_dispatch(data, res, path, title):
    T = len(data["demand"])
    hours = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(hours, res["x"], labels=data["names"])
    ax.plot(hours, data["demand"], "k--", label="Спрос")
    ax.set_xlabel("Час суток")
    ax.set_ylabel("Мощность, МВт")
    ax.set_title(title)
    ax.set_xlim(1, T)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_prices(res, path):
    price = -res["row_duals"][:24]
    hours = np.arange(1, 25)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(hours, price, color="#4477aa")
    ax.set_xlabel("Час суток")
    ax.set_ylabel("Теневая цена спроса, у.е./МВт·ч")
    ax.set_title("Предельная стоимость электроэнергии по часам (базовый сценарий)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_scenarios(rows, path):
    ok = [r for r in rows if r["status"] == 0]
    names = [r["title"] for r in ok]
    values = [r["objective"] for r in ok]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(names, values, color="#4477aa")
    ax.bar_label(bars, labels=[f"{v:,.0f}".replace(",", " ") for v in values], fontsize=9)
    ax.set_ylabel("Суточные затраты, у.е.")
    ax.set_title("Затраты по допустимым сценариям")
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_hydro(solutions, data_names, path):
    s = data_names.index("ГЭС")
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, label in [("base", "Базовый"), ("deficit", "Дефицитный (воды -20%)")]:
        ax.plot(range(1, 25), solutions[name][1]["x"][s], marker="o", ms=3, label=label)
    ax.set_xlabel("Час суток")
    ax.set_ylabel("Выработка ГЭС, МВт")
    ax.set_title("Куда ГЭС тратит воду: базовый и дефицитный сценарий")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
