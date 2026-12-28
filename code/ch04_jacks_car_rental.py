"""
Chapter 4 — Jack's Car Rental: Vectorized Policy Iteration
Sutton & Barto Example 4.2 (Figure 4.2) & Exercise 4.7
Outputs: assets/images/ch04_jacks_car_rental.png
"""

import math
import os
import numpy as np
import matplotlib.pyplot as plt

MAX_CARS = 20
MAX_MOVE = 5
RENTAL_REWARD = 10.0
MOVE_COST = 2.0
GAMMA = 0.9

# Poisson means: (requests, returns)
LOC1_REQ, LOC1_RET = 3.0, 3.0
LOC2_REQ, LOC2_RET = 4.0, 2.0
POISSON_UPPER = 16  # P(X > 16) < 1e-6 for lambda <= 4

# Set True to enable Exercise 4.7 (free 1-car shuttle 1->2 & $4 parking fee for >10 cars)
EXERCISE_4_7 = False


def poisson_pmf(lam: float, upper: int = POISSON_UPPER) -> np.ndarray:
    """Pure NumPy Poisson PMF normalized over 0..upper."""
    k = np.arange(upper + 1)
    fact = np.array([math.factorial(int(i)) for i in k], dtype=np.float64)
    pmf = np.exp(-lam) * (lam ** k) / fact
    return pmf / np.sum(pmf)


def build_location_dynamics(lam_req: float, lam_ret: float):
    """
    Precompute 1D transition matrix P[n, n_next] and expected rental reward R[n]
    for starting cars n in 0..MAX_CARS.
    """
    p_req = poisson_pmf(lam_req)
    p_ret = poisson_pmf(lam_ret)

    P = np.zeros((MAX_CARS + 1, MAX_CARS + 1), dtype=np.float64)
    R = np.zeros(MAX_CARS + 1, dtype=np.float64)

    for n in range(MAX_CARS + 1):
        for req in range(POISSON_UPPER + 1):
            rented = min(n, req)
            R[n] += p_req[req] * rented * RENTAL_REWARD
            rem = n - rented
            for ret in range(POISSON_UPPER + 1):
                n_next = min(MAX_CARS, rem + ret)
                P[n, n_next] += p_req[req] * p_ret[ret]

    return P, R


def action_cost(a: int, n1: int, n2: int, exercise_4_7: bool) -> float:
    """Compute overnight transfer cost (+ optional Exercise 4.7 shuttle & parking fee)."""
    if exercise_4_7:
        # 1 car moved from Loc 1 -> Loc 2 is ferried for free
        paid_moves = max(0, a - 1) if a > 0 else abs(a)
        cost = MOVE_COST * paid_moves
        if n1 > 10:
            cost += 4.0
        if n2 > 10:
            cost += 4.0
        return cost
    return MOVE_COST * abs(a)


def policy_iteration(exercise_4_7: bool = False, theta: float = 1e-4):
    """Run exact Policy Iteration using vectorized expectation backups."""
    P1, R1 = build_location_dynamics(LOC1_REQ, LOC1_RET)
    P2, R2 = build_location_dynamics(LOC2_REQ, LOC2_RET)

    V = np.zeros((MAX_CARS + 1, MAX_CARS + 1), dtype=np.float64)
    policy = np.zeros((MAX_CARS + 1, MAX_CARS + 1), dtype=np.int32)
    policy_history = [policy.copy()]

    iteration = 0
    while True:
        # 1. Policy Evaluation
        while True:
            expected_next_V = P1 @ V @ P2.T  # All 21x21 post-move expectations at once
            new_V = np.zeros_like(V)
            for s1 in range(MAX_CARS + 1):
                for s2 in range(MAX_CARS + 1):
                    a = policy[s1, s2]
                    n1 = min(MAX_CARS, s1 - a)
                    n2 = min(MAX_CARS, s2 + a)
                    r = R1[n1] + R2[n2] - action_cost(a, n1, n2, exercise_4_7)
                    new_V[s1, s2] = r + GAMMA * expected_next_V[n1, n2]
            delta = np.max(np.abs(new_V - V))
            V = new_V
            if delta < theta:
                break

        # 2. Policy Improvement
        expected_next_V = P1 @ V @ P2.T
        policy_stable = True
        new_policy = np.zeros_like(policy)

        for s1 in range(MAX_CARS + 1):
            for s2 in range(MAX_CARS + 1):
                old_a = policy[s1, s2]
                # Valid actions: cannot move more cars than available at source location
                a_min = max(-MAX_MOVE, -s2)
                a_max = min(MAX_MOVE, s1)
                best_val = -np.inf
                best_a = old_a

                for a in range(a_min, a_max + 1):
                    n1 = min(MAX_CARS, s1 - a)
                    n2 = min(MAX_CARS, s2 + a)
                    val = (
                        R1[n1]
                        + R2[n2]
                        - action_cost(a, n1, n2, exercise_4_7)
                        + GAMMA * expected_next_V[n1, n2]
                    )
                    if val > best_val + 1e-9:
                        best_val = val
                        best_a = a

                new_policy[s1, s2] = best_a
                if best_a != old_a:
                    policy_stable = False

        iteration += 1
        policy = new_policy
        policy_history.append(policy.copy())
        print(f"Policy Iteration {iteration}: max V = {np.max(V):.2f}, stable = {policy_stable}")

        if policy_stable:
            break

    return V, policy, policy_history


def main():
    mode_label = "Exercise 4.7 (Free Shuttle + $4 Parking)" if EXERCISE_4_7 else "Example 4.2 (Standard)"
    print(f"=== Jack's Car Rental — {mode_label} ===")
    V_star, pi_star, _ = policy_iteration(exercise_4_7=EXERCISE_4_7)

    print(f"\nConverged Optimal Values:")
    print(f"  v*(0, 0)   = {V_star[0, 0]:.2f}  |  pi*(0, 0)   = {pi_star[0, 0]}")
    print(f"  v*(10, 10) = {V_star[10, 10]:.2f} |  pi*(10, 10) = {pi_star[10, 10]}")
    print(f"  v*(20, 20) = {V_star[20, 20]:.2f} |  pi*(20, 20) = {pi_star[20, 20]}")

    # Side-by-side plot: Optimal Policy Contour Map & Optimal Value Function
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    grid = np.arange(MAX_CARS + 1)
    X, Y = np.meshgrid(grid, grid)

    # Left: Optimal Policy pi_*
    im0 = axes[0].imshow(pi_star, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    cs = axes[0].contour(X, Y, pi_star, levels=np.arange(-5, 6), colors="black", linewidths=0.7, alpha=0.6)
    axes[0].clabel(cs, inline=True, fontsize=8, fmt="%d")
    axes[0].set_title(r"Optimal Policy $\pi_*$ (Cars Moved: Loc 1 $\rightarrow$ Loc 2)")
    axes[0].set_xlabel("# of Cars at Location 2")
    axes[0].set_ylabel("# of Cars at Location 1")
    axes[0].set_xticks(range(0, 21, 5))
    axes[0].set_yticks(range(0, 21, 5))
    fig.colorbar(im0, ax=axes[0], label="Action a (-5 to +5)")

    # Right: Optimal Value Function v_*
    im1 = axes[1].imshow(V_star, origin="lower", cmap="viridis")
    axes[1].contour(X, Y, V_star, levels=10, colors="white", linewidths=0.7, alpha=0.65)
    axes[1].set_title(r"Optimal Value Function $v_*$ ($" + f"{mode_label}$)")
    axes[1].set_xlabel("# of Cars at Location 2")
    axes[1].set_ylabel("# of Cars at Location 1")
    axes[1].set_xticks(range(0, 21, 5))
    axes[1].set_yticks(range(0, 21, 5))
    fig.colorbar(im1, ax=axes[1], label="Expected Return ($)")

    os.makedirs("assets/images", exist_ok=True)
    out_path = "assets/images/ch04_jacks_car_rental.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
