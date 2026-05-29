import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PHASE 1 — TRAJECTORY GENERATION
# ============================================================

# Reproducibility
np.random.seed(42)

# Simulation Parameters
NUM_TRAJECTORIES = 200
X_MIN, X_MAX = -10, 10

# ------------------------------------------------------------
# Generate Linear Trajectories
# y = mx + b
# m ~ N(0, 0.5)
# b ~ N(0, 3)
# ------------------------------------------------------------

def generate_trajectories(num_trajectories):
    trajectories = []

    for _ in range(num_trajectories):
        m = np.random.normal(0, 0.5)
        b = np.random.normal(0, 3)

        trajectories.append((m, b))

    return trajectories


# ------------------------------------------------------------
# Plot Trajectories
# ------------------------------------------------------------

def plot_trajectories(trajectories):

    x = np.linspace(X_MIN, X_MAX, 200)

    plt.figure(figsize=(8, 8))

    for (m, b) in trajectories:
        y = m * x + b
        plt.plot(x, y, alpha=0.25)

    plt.xlim(X_MIN, X_MAX)
    plt.ylim(X_MIN, X_MAX)

    plt.title("Generated Stochastic Trajectories")
    plt.xlabel("X")
    plt.ylabel("Y")

    plt.grid(True)
    plt.axis("equal")

    plt.show()


# ============================================================
# MAIN
# ============================================================

trajectories = generate_trajectories(NUM_TRAJECTORIES)

plot_trajectories(trajectories)