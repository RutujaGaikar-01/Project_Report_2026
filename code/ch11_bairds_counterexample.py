"""
Chapter 11 — Baird's Counterexample: The Deadly Triad, TDC & Emphatic-TD
Sutton & Barto Figures 11.2, 11.5 & 11.6 (Section 11.2)
Outputs: assets/images/ch11_bairds_counterexample.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

GAMMA = 0.99
INIT_W = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 1.0], dtype=np.float64)

# Feature matrix X of shape (7, 8):
#   States 1..6 (idx 0..5): v_hat(s) = 2*w_s + w_8
#   State  7    (idx 6)   : v_hat(7) = w_7 + 2*w_8
X = np.zeros((7, 8), dtype=np.float64)
for s in range(6):
    X[s, s] = 2.0
    X[s, 7] = 1.0
X[6, 6] = 1.0
X[6, 7] = 2.0

# Target policy transition matrix P_pi (always transitions to state 7, idx 6)
P_PI = np.zeros((7, 7), dtype=np.float64)
P_PI[:, 6] = 1.0

# Projection matrix Pi = X (X^T D X)^-1 X^T D under uniform D = (1/7) I
# Use pinv since X has 7 rows and 8 columns (rank 7 -> Pi = I_7)
PI_PROJ = X @ np.linalg.pinv(X)


def rms_ve(w: np.ndarray) -> float:
    """Root Mean Squared Value Error (true v_pi(s) = 0 for all states)."""
    v_hat = X @ w
    return float(np.sqrt(np.mean(v_hat ** 2)))


def rms_pbe(w: np.ndarray) -> float:
    """Root Mean Squared Projected Bellman Error."""
    v_hat = X @ w
    bellman_err = GAMMA * (P_PI @ v_hat) - v_hat
    proj_err = PI_PROJ @ bellman_err
    return float(np.sqrt(np.mean(proj_err ** 2)))


def run_semigradient_td0(n_steps: int = 1000, alpha: float = 0.01, seed: int = 42):
    """Figure 11.2 (Left): Off-policy Semi-Gradient TD(0) — diverges."""
    rng = random.Random(seed)
    w = INIT_W.copy()
    w_hist = np.zeros((n_steps + 1, 8), dtype=np.float64)
    w_hist[0] = w

    s = rng.randrange(7)
    for t in range(1, n_steps + 1):
        # Behavior policy b: 1/7 solid (-> state 6), 6/7 dashed (-> uniform 0..5)
        if rng.random() < (1.0 / 7.0):
            s_next = 6
            rho = 7.0
        else:
            s_next = rng.randrange(6)
            rho = 0.0

        if rho > 0.0:
            delta = GAMMA * float(np.dot(w, X[s_next])) - float(np.dot(w, X[s]))
            w += alpha * rho * delta * X[s]

        w_hist[t] = w
        s = s_next

    return w_hist


def run_semigradient_dp(n_sweeps: int = 1000, alpha: float = 0.01):
    """Figure 11.2 (Right): Synchronous Semi-Gradient DP — diverges without sampling noise."""
    w = INIT_W.copy()
    w_hist = np.zeros((n_sweeps + 1, 8), dtype=np.float64)
    w_hist[0] = w

    for t in range(1, n_sweeps + 1):
        v_hat = X @ w
        bellman_err = GAMMA * (P_PI @ v_hat) - v_hat  # shape (7,)
        w += alpha * (X.T @ bellman_err) / 7.0
        w_hist[t] = w

    return w_hist


def run_expected_tdc(n_sweeps: int = 1000, alpha: float = 0.005, beta: float = 0.05):
    """Figure 11.5: Expected TDC (Gradient-TD) — converges to sqrt(VE) = sqrt(PBE) = 0."""
    w = INIT_W.copy()
    v = np.zeros(8, dtype=np.float64)

    w_hist = np.zeros((n_sweeps + 1, 8), dtype=np.float64)
    ve_hist = np.zeros(n_sweeps + 1, dtype=np.float64)
    pbe_hist = np.zeros(n_sweeps + 1, dtype=np.float64)

    w_hist[0] = w
    ve_hist[0] = rms_ve(w)
    pbe_hist[0] = rms_pbe(w)

    x_next = X[6]  # Under pi, every state transitions to state 7 (idx 6)

    for t in range(1, n_sweeps + 1):
        v_hat = X @ w
        vx = X @ v
        deltas = GAMMA * v_hat[6] - v_hat  # shape (7,)

        # Expected TDC updates averaged over uniform state distribution mu(s) = 1/7
        dw = (X.T @ deltas - GAMMA * x_next * float(np.sum(vx))) / 7.0
        dv = (X.T @ (deltas - vx)) / 7.0

        w += alpha * dw
        v += beta * dv

        w_hist[t] = w
        ve_hist[t] = rms_ve(w)
        pbe_hist[t] = rms_pbe(w)

    return w_hist, ve_hist, pbe_hist


def run_expected_emphatic_td(n_sweeps: int = 1000, alpha: float = 0.03):
    """Figure 11.6: Expected Emphatic-TD — converges cleanly to sqrt(VE) = 0."""
    w = INIT_W.copy()

    # Exact steady-state emphasis weights M(s) for Baird's MDP (normalized)
    emphasis = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, (1.0 + 6.0 * GAMMA) / (1.0 - GAMMA)], dtype=np.float64)
    emphasis /= np.sum(emphasis)

    w_hist = np.zeros((n_sweeps + 1, 8), dtype=np.float64)
    ve_hist = np.zeros(n_sweeps + 1, dtype=np.float64)

    w_hist[0] = w
    ve_hist[0] = rms_ve(w)

    for t in range(1, n_sweeps + 1):
        v_hat = X @ w
        deltas = GAMMA * v_hat[6] - v_hat
        w += alpha * (X.T @ (emphasis * deltas))

        w_hist[t] = w
        ve_hist[t] = rms_ve(w)

    return w_hist, ve_hist


def plot_weights(ax, steps, w_hist, title, extra_curves=None, ylim=None):
    """Helper to plot w_1..w_8 with w_7 and w_8 highlighted."""
    for i in range(6):
        ax.plot(steps, w_hist[:, i], color="#94a3b8", linewidth=1.1, alpha=0.8,
                label=r"$w_1 \dots w_6$" if i == 0 else None)
    ax.plot(steps, w_hist[:, 6], color="#f59e0b", linewidth=2.0, label=r"$w_7$")
    ax.plot(steps, w_hist[:, 7], color="#dc2626", linewidth=2.2, label=r"$w_8$")

    if extra_curves:
        for lbl, y_vals, color, ls in extra_curves:
            ax.plot(steps, y_vals, color=color, linestyle=ls, linewidth=2.2, label=lbl)

    ax.set_title(title)
    ax.set_xlabel("Steps / Sweeps")
    ax.set_ylabel("Weight Value / Error")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)


def main():
    n_steps = 1000
    steps = np.arange(n_steps + 1)

    w_td0 = run_semigradient_td0(n_steps=n_steps, alpha=0.01)
    w_dp = run_semigradient_dp(n_sweeps=n_steps, alpha=0.01)
    w_tdc, ve_tdc, pbe_tdc = run_expected_tdc(n_sweeps=n_steps, alpha=0.005, beta=0.05)
    w_etd, ve_etd = run_expected_emphatic_td(n_sweeps=n_steps, alpha=0.03)

    print("=== Chapter 11: Baird's Counterexample Summary (@ Step/Sweep 1,000) ===")
    print(f"Semi-Gradient TD(0)  -> w8 = {w_td0[-1, 7]:10.2f} | sqrt(VE) = {rms_ve(w_td0[-1]):10.2f}  (DIVERGES)")
    print(f"Semi-Gradient DP     -> w8 = {w_dp[-1, 7]:10.2f} | sqrt(VE) = {rms_ve(w_dp[-1]):10.2f}  (DIVERGES)")
    print(f"Expected TDC         -> w8 = {w_tdc[-1, 7]:10.4f} | sqrt(VE) = {ve_tdc[-1]:10.4f} | sqrt(PBE) = {pbe_tdc[-1]:.4f}  (CONVERGES)")
    print(f"Expected Emphatic-TD -> w8 = {w_etd[-1, 7]:10.4f} | sqrt(VE) = {ve_etd[-1]:10.4f}  (CONVERGES)")

    # 2x2 Comparison Figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))

    plot_weights(axes[0, 0], steps, w_td0,
                 r"Fig. 11.2 (Left): Semi-Gradient TD(0) ($\alpha=0.01$) — Diverges")
    plot_weights(axes[0, 1], steps, w_dp,
                 r"Fig. 11.2 (Right): Semi-Gradient DP ($\alpha=0.01$) — Diverges")
    plot_weights(
        axes[1, 0], steps, w_tdc,
        r"Fig. 11.5: Expected TDC ($\alpha=0.005, \beta=0.05$) — Converges",
        extra_curves=[
            (r"$\sqrt{\overline{\mathrm{VE}}}$", ve_tdc, "#2563eb", "--"),
            (r"$\sqrt{\overline{\mathrm{PBE}}}$", pbe_tdc, "#16a34a", ":"),
        ],
        ylim=(-4, 11),
    )
    plot_weights(
        axes[1, 1], steps, w_etd,
        r"Fig. 11.6: Expected Emphatic-TD ($\alpha=0.03$) — Converges",
        extra_curves=[
            (r"$\sqrt{\overline{\mathrm{VE}}}$", ve_etd, "#2563eb", "--"),
        ],
        ylim=(-4, 11),
    )

    fig.suptitle("Chapter 11: Baird's Counterexample — Deadly Triad Divergence vs. TDC & Emphatic-TD",
                 fontsize=13, fontweight="bold")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch11_bairds_counterexample.png"
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
