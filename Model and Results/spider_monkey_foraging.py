"""Two-spider-monkey cooperative foraging model (SCUDEM 26103).

This program preserves the assumptions in SCUDEM 26103.pdf:
    C(d; D0) = max(0, 1 - (d/D0)**2)
    omega = beta * C
    epsilon = k1 * alpha * omega + k2 * (1 - omega)

Food collection and food replenishment are modeled as:
    dH/dt = h_max * epsilon * F/(K+F)
    dF/dt = r - dH/dt

All parameters below are ILLUSTRATIVE and not field estimates.

Run: python spider_monkey_foraging.py
Dependencies: numpy, scipy, matplotlib
Output: plots in foraging_figures/, summary text and CSV tables.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import lambertw


@dataclass(frozen=True)
class Parameters:
    # Food is measured in kg; time in h; distance in m.
    F0: float = 100.0      # Initial food (kg)
    H0: float = 0.0        # Initially harvested food (kg)
    K: float = 20.0        # Half-saturation food quantity (kg)
    K_variation: float = 0.0  # Optional relative variation in K(t); 0 => constant
    K_period: float = 24.0    # Period for optional time-varying K(t) (hours)
    h_max: float = 10.0    # Maximum rate for the pair (kg/h)
    r: float = 2.0         # Constant food replenishment rate (kg/h)
    alpha: float = 0.90    # Accuracy, 0 to 1
    beta: float = 0.80     # Detail, 0 to 1
    d: float = 40.0        # Monkey separation (m)
    D0: float = 100.0      # Max communication distance (m)
    k1: float = 0.90       # Guided foraging coefficient, 0 to 1
    k2: float = 0.50       # Independent foraging coefficient, 0 to 1
    T: float = 12.0       # Foraging time (h)

    def validate(self) -> None:
        for name in ("F0", "H0", "K", "h_max", "r", "d", "T"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.K <= 0 or self.D0 <= 0 or self.K_period <= 0:
            raise ValueError("K, D0 and K_period must be strictly positive")
        if not 0 <= self.K_variation < 1:
            raise ValueError("K_variation must lie in [0, 1)")
        for name in ("alpha", "beta", "k1", "k2"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")


def communication(d: np.ndarray | float, D0: float) -> np.ndarray | float:
    """Conditional reception probability; zero outside the communication range."""
    x = np.asarray(d, dtype=float)
    result = np.maximum(0.0, 1.0 - (x / D0) ** 2)
    return float(result) if result.ndim == 0 else result


def efficiency(p: Parameters) -> float:
    omega = p.beta * communication(p.d, p.D0)
    return p.k1 * p.alpha * omega + p.k2 * (1 - omega)


def effective_max_rate(p: Parameters) -> float:
    return p.h_max * efficiency(p)


def K_of_t(t: float, p: Parameters) -> float:
    """Half-saturation K(t), in kg. Baseline K_variation=0 gives K(t)=K.

    Nonzero variation supplies an optional environmental extension for the
    numerical solver. The Lambert-W formula assumes K_variation=0.
    """
    return p.K * (1 + p.K_variation * np.sin(2 * np.pi * t / p.K_period))


def ode(t: float, y: np.ndarray, p: Parameters) -> np.ndarray:
    """State order: [H, F]."""
    H, F = y
    F_nonnegative = max(0.0, F)
    harvest_rate = effective_max_rate(p) * F_nonnegative / (K_of_t(t, p) + F_nonnegative)
    return np.array([harvest_rate, p.r - harvest_rate])


def trajectory(p: Parameters, points: int = 501):
    p.validate()
    times = np.linspace(0.0, p.T, points)
    solution = solve_ivp(
        fun=lambda t, y: ode(t, y, p),
        t_span=(0.0, p.T),
        y0=[p.H0, p.F0],
        t_eval=times,
        rtol=2e-10,
        atol=2e-11,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.t, solution.y[0], solution.y[1]


def analytical_food(times: np.ndarray, p: Parameters) -> np.ndarray:
    """Closed-form solution F(t) for A > r, and the A == r special case.

    A = h_max * epsilon. The A < r case is still solved numerically.
    """
    times = np.asarray(times, dtype=float)
    if p.K_variation:
        raise ValueError("The Lambert-W formula requires time-constant K")
    A = effective_max_rate(p)
    B = A - p.r
    if abs(B) < 1e-12:
        return -p.K + np.sqrt((p.K + p.F0) ** 2 + 2 * p.r * p.K * times)
    if B < 0:
        raise ValueError("This analytic branch is given only for A >= r")
    F_star = p.r * p.K / B
    scale = p.K + F_star
    u0 = (p.F0 - F_star) / scale
    z = u0 * np.exp(u0 - B * times / scale)
    return F_star + scale * lambertw(z, k=0).real


def terminal_harvest(params: Parameters, efficiencies: np.ndarray) -> np.ndarray:
    """Solve many independent F(t) equations in one efficient IVP call.

    Input can have any shape. Returned cumulative H(T) has the same shape.
    """
    eps = np.asarray(efficiencies, dtype=float)
    shape = eps.shape
    e_flat = eps.ravel()
    rates = params.h_max * e_flat

    def rhs(t, F):
        f = np.maximum(F, 0.0)
        return params.r - rates * f / (K_of_t(t, params) + f)

    sol = solve_ivp(
        rhs, (0, params.T), np.full(e_flat.size, params.F0),
        t_eval=[params.T], rtol=2e-9, atol=2e-10,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    F_T = sol.y[:, -1]
    H_T = params.H0 + params.F0 + params.r * params.T - F_T
    return H_T.reshape(shape)


def terminal_single(p: Parameters) -> float:
    return float(terminal_harvest(p, np.array([efficiency(p)]))[0])


def save_csv(file_path: Path, header: list[str], rows: list[list]):
    with file_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.titlesize": 14,
        "figure.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E0E4E8",
        "grid.alpha": 0.7,
        "grid.linewidth": 0.6,
        "savefig.dpi": 180,
    })


def plot_dynamics(p: Parameters, folder: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.1, 8.1), constrained_layout=True)
    colors = {0.95: "#185A68", 0.65: "#A57732", 0.30: "#A74A54"}
    independent = replace(p, d=p.D0)
    t_ind, H_ind, F_ind = trajectory(independent)
    for alpha, color in colors.items():
        q = replace(p, alpha=alpha)
        t, H, F = trajectory(q)
        axes[0, 0].plot(t, H, color=color, lw=2.4, label=f"Accuracy α={alpha:.2f}")
        axes[0, 1].plot(t, F, color=color, lw=2.4, label=f"α={alpha:.2f}")
    axes[0, 0].plot(t_ind, H_ind, "--", color="#3C4350", lw=1.8, label="Independent / no contact")
    axes[0, 1].plot(t_ind, F_ind, "--", color="#3C4350", lw=1.8, label="Independent")
    axes[0, 0].set(title="Cumulative harvest H(t)", xlabel="Time (hours)", ylabel="Food harvested (kg)")
    axes[0, 1].set(title="Food remaining F(t)", xlabel="Time (hours)", ylabel="Available food (kg)")
    axes[0, 0].legend(fontsize=8.8, frameon=False)
    axes[0, 1].legend(fontsize=8.8, frameon=False)

    t, H, F = trajectory(p)
    dhdt = effective_max_rate(p) * F / (K_of_t(t, p) + F)
    dfdt = p.r - dhdt
    axes[1, 0].plot(t, dhdt, color="#185A68", lw=2.4, label="dH/dt: food harvested")
    axes[1, 0].plot(t, dfdt, color="#A74A54", lw=2.1, label="dF/dt: food change")
    axes[1, 0].axhline(p.r, color="#6F7B87", ls=":", label="Replenishment r")
    axes[1, 0].axhline(0, color="#313945", lw=0.7)
    axes[1, 0].set(title="The two ODE derivatives (baseline)", xlabel="Time (hours)", ylabel="Rate (kg/hour)")
    axes[1, 0].legend(fontsize=8.8, frameon=False)

    F_grid = np.linspace(0, 110, 300)
    F_prime = p.r - effective_max_rate(p) * F_grid / (K_of_t(0.0, p) + F_grid)
    axes[1, 1].plot(F_grid, F_prime, color="#1A6173", lw=2.5)
    axes[1, 1].axhline(0, color="#313945", lw=0.8)
    A = effective_max_rate(p)
    if A > p.r and p.K_variation == 0:
        F_star = p.r * p.K / (A - p.r)
        axes[1, 1].scatter([F_star], [0], color="#A57732", s=80, zorder=3, label=f"Stable F*={F_star:.2f} kg")
        axes[1, 1].legend(fontsize=9, frameon=False)
    phase_title = "Food-stock phase line: dF/dt versus F" if p.K_variation == 0 else "Food-stock rate at t=0 (variable K)"
    axes[1, 1].set(title=phase_title, xlabel="Available food F (kg)", ylabel="dF/dt (kg/hour)")
    fig.suptitle("Two-monkey foraging: trajectories, rates and equilibrium", color="#152F3B", fontweight="bold")
    out = folder / "01_time_dynamics_and_ode.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_accuracy_detail(p: Parameters, folder: Path):
    a_values = np.linspace(0, 1, 101)
    b_values = np.linspace(0, 1, 101)
    aa, bb = np.meshgrid(a_values, b_values)
    cc = communication(p.d, p.D0)
    eps = p.k1 * aa * bb * cc + p.k2 * (1 - bb * cc)
    harvest = terminal_harvest(p, eps)

    fig, ax = plt.subplots(1, 2, figsize=(12.8, 5.1), constrained_layout=True)
    cm1 = ax[0].pcolormesh(aa, bb, eps, shading="auto", cmap="viridis", vmin=0, vmax=p.k1)
    cm2 = ax[1].pcolormesh(aa, bb, harvest, shading="auto", cmap="cividis")
    alpha_star = p.k2 / p.k1
    for a in ax:
        a.axvline(alpha_star, color="white", ls="--", lw=1.8)
        a.set(xlabel="Accuracy α", ylabel="Message detail β")
        a.scatter([p.alpha], [p.beta], color="#F6E5D0", edgecolor="#263F4D", s=57, zorder=4)
    ax[0].set_title("Effective harvesting efficiency ε")
    ax[1].set_title("Total food collected after 12 hours")
    fig.colorbar(cm1, ax=ax[0], label="Dimensionless efficiency")
    fig.colorbar(cm2, ax=ax[1], label="Cumulative harvest (kg)")
    fig.suptitle(f"Accuracy–detail relationship at d={p.d:g} m (dashed threshold α*={alpha_star:.3f})", color="#152F3B", fontweight="bold")
    out = folder / "02_accuracy_and_detail_heatmaps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_distance(p: Parameters, folder: Path):
    distances = np.linspace(0, p.D0 * 1.3, 240)
    C_values = communication(distances, p.D0)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.75), constrained_layout=True)
    for alpha, color in [(0.95, "#185A68"), (0.60, "#A57732"), (0.30, "#A74A54")]:
        eff = p.k1 * alpha * p.beta * C_values + p.k2 * (1 - p.beta * C_values)
        H = terminal_harvest(p, eff)
        axes[0].plot(distances, H, color=color, lw=2.2, label=f"Accuracy α={alpha:.2f}")
    axes[0].axvline(p.D0, color="#3C4350", ls="--", lw=1.3, label="Max communication distance D₀")
    axes[0].set(xlabel="Separation d (m)", ylabel="12-hour harvest (kg)", title="Distance × accuracy")
    axes[0].legend(frameon=False, fontsize=8.7)

    for radius, color in [(40.0, "#A74A54"), (80.0, "#A57732"), (160.0, "#185A68")]:
        C = communication(p.d, radius)
        alpha_grid = np.linspace(0, 1, 201)
        eff = p.k1 * alpha_grid * p.beta * C + p.k2 * (1 - p.beta * C)
        axes[1].plot(alpha_grid, terminal_harvest(p, eff), color=color, lw=2.2, label=f"Maximum range D₀={radius:g} m")
    axes[1].axvline(p.k2 / p.k1, color="#3C4350", ls="--", lw=1.3)
    axes[1].set(xlabel="Accuracy α", ylabel="12-hour harvest (kg)", title=f"Range × accuracy at d={p.d:g} m")
    axes[1].legend(frameon=False, fontsize=8.7)
    fig.suptitle("Communication range and the cost of incorrect information", color="#152F3B", fontweight="bold")
    out = folder / "03_distance_range_accuracy.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_replenishment(p: Parameters, folder: Path):
    r_values = np.linspace(0, 8, 61)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.75), constrained_layout=True)
    for alpha, color in [(0.95, "#185A68"), (0.30, "#A74A54")]:
        H_out, F_out = [], []
        for rate in r_values:
            q = replace(p, r=float(rate), alpha=alpha)
            _, H, F = trajectory(q, points=20)
            H_out.append(H[-1]); F_out.append(F[-1])
        axes[0].plot(r_values, H_out, color=color, lw=2.3, label=f"Accuracy α={alpha:.2f}")
        axes[1].plot(r_values, F_out, color=color, lw=2.3, label=f"Accuracy α={alpha:.2f}")
    for a in axes:
        a.axvline(p.r, ls="--", color="#3C4350", lw=1.3, label="Baseline r")
        a.legend(frameon=False, fontsize=8.8)
        a.set_xlabel("Replenishment (kg/h)")
    axes[0].set(title="Harvest after 12 hours", ylabel="Cumulative harvest (kg)")
    axes[1].set(title="Unharvested food after 12 hours", ylabel="Available food (kg)")
    fig.suptitle("Sensitivity to food replenishment", color="#152F3B", fontweight="bold")
    out = folder / "04_replenishment_sensitivity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def sensitivity(p: Parameters):
    reference = terminal_single(p)
    results = []
    for name in ("alpha", "beta", "d", "D0", "r", "k1", "k2", "K", "F0", "h_max"):
        v = getattr(p, name)
        lo, hi = 0.9 * v, 1.1 * v
        if name in ("alpha", "beta", "k1", "k2"):
            lo, hi = max(0.0, lo), min(1.0, hi)
        if name == "D0" and lo <= 0: continue
        minus = terminal_single(replace(p, **{name: lo}))
        plus = terminal_single(replace(p, **{name: hi}))
        # Relative change in harvest for a symmetric 10%-around-baseline input.
        semi_elastic = (plus - minus) / (hi - lo) * v / reference if hi > lo else 0.0
        results.append((name, v, minus, plus, semi_elastic))
    return sorted(results, key=lambda t: abs(t[-1]), reverse=True)


def main():
    p = Parameters()
    p.validate()
    setup_style()
    folder = Path(__file__).resolve().parent / "foraging_figures"
    folder.mkdir(exist_ok=True)

    paths = [
        plot_dynamics(p, folder),
        plot_accuracy_detail(p, folder),
        plot_distance(p, folder),
        plot_replenishment(p, folder),
    ]

    t, H, F = trajectory(p)
    analytic_error = float(np.max(np.abs(analytical_food(t, p) - F))) if p.K_variation == 0 else float('nan')
    balance_error = float(np.max(np.abs(H + F - (p.H0 + p.F0 + p.r * t))))
    A = effective_max_rate(p)
    equilibrium = p.r * p.K / (A - p.r) if A > p.r and p.K_variation == 0 else None
    baseline_H = H[-1]
    independent_H = terminal_single(replace(p, d=p.D0))
    low_H = terminal_single(replace(p, alpha=0.30))
    perfect_H = terminal_single(replace(p, alpha=1.0))

    sens = sensitivity(p)
    save_csv(folder / "parameter_sensitivity.csv", [
        "parameter", "baseline_value", "harvest_minus_10percent_kg",
        "harvest_plus_10percent_kg", "relative_harvest_sensitivity"
    ], [[n, v, down, up, s] for n, v, down, up, s in sens])
    scenario_rows = []
    for label, q in [
        ("baseline accurate", p),
        ("perfect accuracy", replace(p, alpha=1)),
        ("partly wrong", replace(p, alpha=0.3)),
        ("deceptive", replace(p, alpha=0)),
        ("independent / out of range", replace(p, d=p.D0)),
        ("no detail", replace(p, beta=0)),
    ]:
        scenario_rows.append([label, q.alpha, q.beta, q.d, communication(q.d, q.D0), efficiency(q), terminal_single(q)])
    save_csv(folder / "scenarios.csv", ["scenario", "alpha", "beta", "d_m", "C", "epsilon", "H_12h_kg"], scenario_rows)

    lines = [
        "SCUDEM 26103: TWO-SPIDER-MONKEY FORAGING MODEL",
        "All parameter values are illustrative, not field measurements.",
        "",
        f"C(d;D0) = {communication(p.d, p.D0):.6f}",
        f"omega = {p.beta * communication(p.d, p.D0):.6f}",
        f"epsilon = {efficiency(p):.6f}",
        f"A = h_max*epsilon = {A:.6f} kg/hour",
        f"alpha_critical = k2/k1 = {p.k2 / p.k1:.6f}",
        f"H(12 h) baseline = {baseline_H:.6f} kg",
        f"H(12 h) perfect accuracy = {perfect_H:.6f} kg",
        f"H(12 h) misleading accuracy 0.30 = {low_H:.6f} kg",
        f"H(12 h) independent = {independent_H:.6f} kg",
        f"F(12 h) baseline = {F[-1]:.6f} kg",
        f"F_star = {equilibrium:.6f} kg" if equilibrium is not None else "No positive finite equilibrium for A <= r",
        f"Max |F_numerical - F_analytical| = {analytic_error:.3e} kg",
        f"Max food conservation error = {balance_error:.3e} kg",
        "",
        "RELATIVE HARVEST SENSITIVITY AT BASELINE (dimensionless local elasticity):",
    ]
    for name, v, minus, plus, elast in sens:
        lines.append(f"  {name:>8}: baseline={v:8.3f}; elasticity={elast: .5f}; H(-10%)={minus:.3f}; H(+10%)={plus:.3f}")
    lines.extend(["", "Generated figures:"] + [str(x.name) for x in paths])
    summary_path = folder / "numerical_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
