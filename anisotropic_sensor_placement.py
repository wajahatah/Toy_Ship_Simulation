"""
anisotropic_sensor_placement.py

Small experimental script to compare isotropic (baseline) vs
anisotropic-aware sensor placement for detecting straight-line target
trajectories in 2D. This file generates stochastic line trajectories,
places a small number of sensors using greedy heuristics, evaluates
performance, and writes several diagnostic figures to the `results/`
directory.

How to run
- From the repository root run: `python anisotropic_sensor_placement.py`
- Requires: numpy, matplotlib

Outputs
- PNG figures saved to `results/` (created automatically).

Notes
- Many parameters (number of sensors/trajectories, grid bounds, etc.)
    are defined as top-level constants and can be tweaked for experiments.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Ensure output directory exists so figures can be saved without errors
os.makedirs("results", exist_ok=True)

np.random.seed(42)

NUM_TRAJECTORIES = 200   # number of random target trajectories to sample
NUM_SENSORS = 5          # number of sensors to place
X_MIN, X_MAX = -10, 10   # sampling bounds for candidate sensor locations
Y_MIN, Y_MAX = -10, 10
GRID_STEP = 1            # grid resolution for candidate locations
RHO = 0.95               # base detection reliability multiplier
SIGMA = 8                # distance decay parameter for detection probability
DETECTION_THRESHOLD = 0.7
R_MIN = 0.2              # minimum anisotropic reliability

# Candidate orientation angles to try for anisotropic sensors (radians)
PHI_CANDIDATES = np.linspace(0, np.pi, 7)[:-1]  # 6 candidate orientations

# ---- trajectory generation ----

def generate_trajectories(n):
    """Return a list of (slope m, intercept b) tuples representing
    noisy straight-line target trajectories sampled from simple normal
    distributions. The representation used elsewhere is y = m*x + b.
    """
    return [(np.random.normal(0, 0.5), np.random.normal(0, 3)) for _ in range(n)]

def generate_candidates():
    """Return a list of candidate sensor (x, y) locations on a regular grid.

    Note: grid includes both X_MIN and X_MAX (inclusive).
    """
    return [(x, y)
            for x in np.arange(X_MIN, X_MAX+1, GRID_STEP)
            for y in np.arange(Y_MIN, Y_MAX+1, GRID_STEP)]

# ---- geometry ----

def dist_point_line(sx, sy, m, b):
    """Compute shortest Euclidean distance from point (sx,sy) to the line
    defined by y = m*x + b.
    """
    return abs(m*sx - sy + b) / np.sqrt(m**2 + 1)

def aniso_reliability(m, phi, r_min=R_MIN):
    """Anisotropic reliability model r(psi) where psi is the relative
    angle between the sensor's preferred axis `phi` and the target's
    direction `theta = arctan(m)`. Returns a value in [r_min, 1].
    """
    theta = np.arctan(m)
    delta = abs(theta - phi)
    psi   = min(delta, np.pi - delta, np.pi/2)
    return r_min + (1.0 - r_min) * np.sin(psi)**2

# ---- detection probabilities ----

def p_iso(d):
    """Isotropic detection probability as a function of distance d.

    This simple model decays with squared distance scaled by SIGMA and
    is multiplied by RHO to cap the maximum reliability.
    """
    return RHO * np.exp(-(d**2)/SIGMA)

def p_aniso(d, m, phi, r_min=R_MIN):
    """Anisotropic detection probability combining directional
    reliability with distance decay.
    """
    return aniso_reliability(m, phi, r_min) * RHO * np.exp(-(d**2)/SIGMA)

# ---- objectives ----

def obj_iso(sensors, trajs):
    """Objective for isotropic sensors: expected number of detected
    trajectories (sum of detection probabilities across sampled trajs).
    """
    total = 0
    for m, b in trajs:
        miss = 1.0
        for sx, sy in sensors:
            miss *= (1 - p_iso(dist_point_line(sx, sy, m, b)))
        total += (1 - miss)
    return total

def obj_aniso(configs, trajs, r_min=R_MIN):
    """Objective for anisotropic sensors: same as `obj_iso` but each
    sensor has an orientation `phi` and uses `p_aniso`.
    """
    total = 0
    for m, b in trajs:
        miss = 1.0
        for sx, sy, phi in configs:
            miss *= (1 - p_aniso(dist_point_line(sx, sy, m, b), m, phi, r_min))
        total += (1 - miss)
    return total

# ---- greedy placement ----

def greedy_iso(trajs, candidates):
    """Greedy sensor placement for isotropic sensors.

    Iteratively pick the candidate that gives the largest increase in
    the isotropic objective until `NUM_SENSORS` are selected.
    """
    selected, remaining = [], candidates.copy()
    for k in range(NUM_SENSORS):
        best, best_c = -1, None
        for c in remaining:
            s = obj_iso(selected + [c], trajs)
            if s > best: best, best_c = s, c
        selected.append(best_c); remaining.remove(best_c)
        print(f"  [Baseline] S{k+1}: {best_c}")
    return selected

def greedy_aniso(trajs, candidates, r_min=R_MIN):
    """Greedy placement for anisotropic sensors.

    For each new sensor location, try a discrete set of orientations in
    `PHI_CANDIDATES` and keep the best (location, phi) pair.
    """
    selected, remaining = [], candidates.copy()
    for k in range(NUM_SENSORS):
        best, best_cfg = -1, None
        for c in remaining:
            for phi in PHI_CANDIDATES:
                s = obj_aniso(selected + [(c[0], c[1], phi)], trajs, r_min)
                if s > best: best, best_cfg = s, (c[0], c[1], phi)
        loc = (best_cfg[0], best_cfg[1])
        selected.append(best_cfg); remaining.remove(loc)
        print(f"  [Aniso] S{k+1}: loc={loc}, phi={np.degrees(best_cfg[2]):.0f} deg")
    return selected

# ---- evaluation ----

def eval_iso(sensors, trajs):
    """Evaluate isotropic sensor set: returns (mean detection prob,
    empirical detection rate above DETECTION_THRESHOLD).
    """
    probs = []
    for m, b in trajs:
        miss = 1.0
        for sx, sy in sensors: miss *= (1 - p_iso(dist_point_line(sx, sy, m, b)))
        probs.append(1 - miss)
    return np.mean(probs), np.mean([p > DETECTION_THRESHOLD for p in probs])

def eval_aniso(configs, trajs, r_min=R_MIN):
    """Evaluate anisotropic sensor set (configs are (x,y,phi) tuples).
    Returns (mean detection prob, detection rate above threshold).
    """
    probs = []
    for m, b in trajs:
        miss = 1.0
        for sx, sy, phi in configs: miss *= (1 - p_aniso(dist_point_line(sx, sy, m, b), m, phi, r_min))
        probs.append(1 - miss)
    return np.mean(probs), np.mean([p > DETECTION_THRESHOLD for p in probs])

# ============================================================
# MAIN
# ============================================================

trajs      = generate_trajectories(NUM_TRAJECTORIES)
candidates = generate_candidates()

print("Running baseline greedy...")
base_sensors  = greedy_iso(trajs, candidates)
print("Running anisotropic greedy...")
aniso_configs = greedy_aniso(trajs, candidates)

base_avg,  base_rate  = eval_iso(base_sensors, trajs)
aniso_avg, aniso_rate = eval_aniso(aniso_configs, trajs)

print(f"\n=== RESULTS ===")
print(f"Baseline : avg={base_avg:.4f}  rate={base_rate:.4f}")
print(f"Proposed : avg={aniso_avg:.4f}  rate={aniso_rate:.4f}")

# ============================================================
# SENSITIVITY: evaluate BOTH fixed placements under varying r_min
# (no re-optimisation — fast analytical sweep)
# ============================================================

def eval_aniso_rmin(configs, trajs, r_min):
    """Evaluate a fixed anisotropic configuration for a given r_min
    (used for sensitivity sweeps). Returns mean detection probability.
    """
    probs = []
    for m, b in trajs:
        miss = 1.0
        for sx, sy, phi in configs:
            miss *= (1 - p_aniso(dist_point_line(sx, sy, m, b), m, phi, r_min))
        probs.append(1 - miss)
    return np.mean(probs)

def eval_iso_as_aniso(sensors, trajs, r_min):
    # Evaluate baseline sensors as if anisotropic (worst-case phi=0 for all)
    probs = []
    for m, b in trajs:
        miss = 1.0
        for sx, sy in sensors:
            d = dist_point_line(sx, sy, m, b)
            r = aniso_reliability(m, phi=0.0, r_min=r_min)
            miss *= (1 - r * RHO * np.exp(-(d**2)/SIGMA))
        probs.append(1 - miss)
    return np.mean(probs)

r_min_vals   = np.linspace(0.0, 1.0, 11)
base_curve   = [eval_iso_as_aniso(base_sensors,  trajs, r) for r in r_min_vals]
aniso_curve  = [eval_aniso_rmin(aniso_configs,   trajs, r) for r in r_min_vals]

# ============================================================
# FIGURES
# ============================================================

x = np.linspace(X_MIN, X_MAX, 200)

# Fig 1 — trajectories
fig, ax = plt.subplots(figsize=(6, 6))
for m, b in trajs: ax.plot(x, m*x+b, alpha=0.12, lw=0.9, color='steelblue')
ax.set_title("Generated Stochastic Target Trajectories", fontsize=12)
ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Y_MIN, Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True, alpha=0.3); ax.set_aspect('equal')
plt.tight_layout(); plt.savefig("results/fig1_trajectories.png", dpi=180); plt.close()

# Fig 2 — baseline placement
fig, ax = plt.subplots(figsize=(6, 6))
for m, b in trajs: ax.plot(x, m*x+b, alpha=0.10, lw=0.9, color='steelblue')
ax.scatter([s[0] for s in base_sensors], [s[1] for s in base_sensors],
           s=140, color='royalblue', edgecolors='black', zorder=5)
for i, (sx, sy) in enumerate(base_sensors): ax.text(sx+0.2, sy+0.2, f"S{i+1}", fontsize=9)
ax.set_title("Baseline: Isotropic Placement\n(no orientation modelled)", fontsize=11)
ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Y_MIN, Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True, alpha=0.3); ax.set_aspect('equal')
plt.tight_layout(); plt.savefig("results/fig2_baseline.png", dpi=180); plt.close()

# Fig 3 — anisotropic placement with orientation arrows
fig, ax = plt.subplots(figsize=(6, 6))
for m, b in trajs: ax.plot(x, m*x+b, alpha=0.10, lw=0.9, color='steelblue')
L = 1.1
for i, (sx, sy, phi) in enumerate(aniso_configs):
    ax.scatter(sx, sy, s=140, color='tomato', edgecolors='black', zorder=5)
    dx, dy = L*np.cos(phi), L*np.sin(phi)
    ax.annotate("", xy=(sx+dx, sy+dy), xytext=(sx-dx, sy-dy),
                arrowprops=dict(arrowstyle="-|>", color='darkred', lw=1.3))
    ax.text(sx+0.2, sy+0.2, f"S{i+1}", fontsize=9)
ax.set_title("Proposed: Anisotropic-Aware Placement\n(arrows = optimised orientation axes)", fontsize=11)
ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Y_MIN, Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True, alpha=0.3); ax.set_aspect('equal')
plt.tight_layout(); plt.savefig("results/fig3_anisotropic.png", dpi=180); plt.close()

# Fig 4 — bar comparison
metrics = ["Avg Detection\nProbability", "Detection Rate"]
xpos, w = np.arange(2), 0.35
fig, ax = plt.subplots(figsize=(6, 5))
b1 = ax.bar(xpos-w/2, [base_avg,  base_rate],  w, label='Baseline',  color='royalblue', alpha=0.85)
b2 = ax.bar(xpos+w/2, [aniso_avg, aniso_rate], w, label='Proposed',  color='tomato',    alpha=0.85)
for bar in list(b1)+list(b2):
    h = bar.get_height()
    ax.text(bar.get_x()+bar.get_width()/2, h+0.004, f"{h:.4f}", ha='center', va='bottom', fontsize=8)
ax.set_xticks(xpos); ax.set_xticklabels(metrics); ax.set_ylim(0, 1.05)
ax.set_ylabel("Score"); ax.set_title("Performance Comparison")
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig("results/fig4_comparison.png", dpi=180); plt.close()

# Fig 5 — sensitivity sweep
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(r_min_vals, base_curve,  'o-', color='royalblue', label='Baseline (isotropic placement, aniso eval)')
ax.plot(r_min_vals, aniso_curve, 's-', color='tomato',    label='Proposed (anisotropic-aware placement)')
ax.fill_between(r_min_vals, base_curve, aniso_curve, alpha=0.12, color='green', label='Gain')
ax.set_xlabel("r_min   (0 = fully anisotropic  |  1 = isotropic)")
ax.set_ylabel("Average Detection Probability")
ax.set_title("Sensitivity Analysis: Performance vs Anisotropy Level (r_min)")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("results/fig5_sensitivity.png", dpi=180); plt.close()

# Fig 6 — r(psi) curves
psi_deg = np.linspace(0, 90, 200)
psi_rad = np.radians(psi_deg)
fig, ax = plt.subplots(figsize=(6, 4))
for r_min_v in [0.1, 0.3, 0.5, 0.7]:
    r_curve = r_min_v + (1-r_min_v)*np.sin(psi_rad)**2
    ax.plot(psi_deg, r_curve, label=f"r_min={r_min_v}")
ax.set_xlabel("Relative angle ψ (°)   [0° = parallel  |  90° = perpendicular]")
ax.set_ylabel("Reliability  r(ψ)")
ax.set_title("Anisotropic Reliability Function: r(ψ) = r_min + (1−r_min)·sin²(ψ)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("results/fig6_reliability_function.png", dpi=180); plt.close()

print("\nAll figures saved to results")
