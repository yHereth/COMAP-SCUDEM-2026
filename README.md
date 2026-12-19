### COMAP-SCUDEM-2026: Group Dynamics in Foraging

**SCUDEM XI 2026 — Problem B | Team 26103**
**Author:** Yashwinder Rajput (Truman State University, Kirksville, MO)
**Coach:** Dr. David Garth (Truman State University, Kirksville, MO)
**Designation:** **Outstanding Winner** (top-most tier)

### Overview
SCUDEM is a mathematical modeling challenge for teams of up to three students. Each team selects one of three problems and develops a solution using differential or difference equation models. I participated in the contest to form a differential equation to model group dynamics in 'foraging' food, specifically for Spider Monkeys. However, the underlying theme can be used to model group dynamics of other nature beyond spider monkeys or finding food. My solution was designated as Outstanding, highest rank among 71 total solutions for problem B in 2026. The model examines how **communication distance**, **message detail**, and **information accuracy** (including inaccurate or deceptive calls) interact to determine total food harvested over time, alongside the balance between distance and accuracy. I combined multiple probabilistic variables into the model while managing physical and dimensional validity of the model. 

### Mathematical Model

Let $F(t)$ represent unharvested food remaining (kg) and $H(t)$ represent cumulative food harvested (kg), with constant replenishment rate $r$ (kg/hour) and half-saturation constant $K$ (kg):

$$\frac{dH}{dt} = h_{\max}\epsilon\frac{F(t)}{K + F(t)}, \qquad \frac{dF}{dt} = r - h_{\max}\epsilon\frac{F(t)}{K + F(t)}$$

The dimensionless communication and efficiency terms are defined as follows:

- **Communication success by distance:** $C(d; D_0) = 1 - (d/D_0)^2$ for $0 \le d \le D_0$, and $0$ for $d \ge D_0$, where $D_0$ is the maximum communication range.
- **Overall communication weight:** $\omega(C; \beta) = C(d; D_0)\,\beta$, where $\beta \in [0, 1]$ is the level of detail in a message.
- **Effective foraging efficiency:** $\epsilon(\omega; \alpha) = k_1 \omega \alpha + k_2 (1 - \omega)$, where $\alpha$ is message accuracy, $k_1$ is group foraging efficiency, and $k_2$ is solitary foraging efficiency.

Setting $A = h_{\max}\epsilon$, the system yields three long-term regimes depending on whether $A > r$ (approaches stable equilibrium $F^* = \frac{rK}{A - r}$), $A = r$, or $A < r$. For $A > r$, the exact analytical solution is expressed via the Lambert $W$ function:

$$F(t) = F^{\ast} + (K + F^{\ast}) W_0\left(u_0 e^{u_0 - \frac{A - r}{K + F^{\ast}}t}\right), \qquad u_0 = \frac{F_0 - F^{\ast}}{K + F^{\ast}}$$

---

### Key Results

Using baseline parameters ($F_0 = 100\text{ kg}$, $h_{\max} = 10\text{ kg/hr}$, $K = 20\text{ kg}$, $r = 2\text{ kg/hr}$, $\alpha = 0.90$, $\beta = 0.80$, $d = 40\text{ m}$, $D_0 = 100\text{ m}$, $k_1 = 0.90$, $k_2 = 0.50$, over $12\text{ hours}$):

- **Equilibrium food stock:** $F^* \approx 7.87\text{ kg}$
- **Total food harvested:** $H(12) \approx 67.30\text{ kg}$
- **Accuracy threshold:** $\alpha^* = k_2 / k_1 \approx 0.556$ — when $\alpha > 0.556$, communication improves foraging efficiency; when $\alpha < 0.556$, sharing information actually reduces foraging success below independent foraging.

Numerical solutions via `scipy.integrate.solve_ivp` are cross-checked against the analytical Lambert $W$ solution in `spider_monkey_foraging.py`.

---

### Repository Contents

- **`Award and Judge's Comments/`** — Official competition results (`2026_SCUDEM_Problem_B_Results.pdf`), certificate (`26103.pdf`), and judge's feedback (`26103_SCUDEM_XI_2026_Feedback.pdf`).
- **`Model and Results/`** — Python simulation script (`spider_monkey_foraging.py`), numerical output summaries (`numerical_summary.txt`, `parameter_sensitivity.csv`, `scenarios.csv`), and generated figures.
- **`figures/`** — Visualization charts for time dynamics, parameter sensitivity, and equilibrium analysis:
  - `figures/01_time_dynamics_and_ode.png` — Trajectories of $H(t)$ and $F(t)$, ODE derivatives, and the phase line for $dF/dt$.
  - `figures/02_accuracy_and_detail_heatmaps.png` — Heatmaps and threshold analysis for accuracy ($\alpha$) versus message detail ($\beta$).
  - `figures/03_distance_range_accuracy.png` — Distance ($d$) and maximum communication range ($D_0$) versus accuracy.
  - `figures/04_replenishment_sensitivity.png` — Sensitivity to food replenishment rate ($r$).
- **`Slide Presentation/`** — Presentation slides detailing assumptions, derivations, sensitivity analysis, limitations, and references.

---

## Figures

![Time Dynamics and ODE](figures/01_time_dynamics_and_ode.png)

![Accuracy and Detail Heatmaps](figures/02_accuracy_and_detail_heatmaps.png)

![Distance, Range, and Accuracy](figures/03_distance_range_accuracy.png)

![Replenishment Sensitivity](figures/04_replenishment_sensitivity.png)

---

### Running the Simulation

Ensure Python is installed with `numpy`, `scipy`, and `matplotlib`, then execute:

```bash
python "Model and Results/spider_monkey_foraging.py"
```
