import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

np.random.seed(42)

# ============================================================
# PARAMETERS
# ============================================================

NUM_TRAJECTORIES  = 200
NUM_SENSORS       = 5
X_MIN, X_MAX      = -10, 10
Y_MIN, Y_MAX      = -10, 10
GRID_STEP         = 1
RHO               = 0.95
SIGMA             = 8
DETECTION_THRESHOLD = 0.7
PLACEMENT_R_MIN   = 0.2          # anisotropy level used during greedy placement
PHI_DEFAULT       = np.pi / 2    # baseline orientation: 90° (vertical axis)
PHI_CANDIDATES    = np.linspace(0, np.pi, 13)[:-1]   # 0°,15°,...,165°

# ============================================================
# TRAJECTORY GENERATION  — BIMODAL TRAFFIC
# Group A: steep positive slope  m ~ N(+1.5, 0.2)
# Group B: steep negative slope  m ~ N(-1.5, 0.2)
# This models two crossing traffic lanes (e.g. a port junction)
# ============================================================

def generate_bimodal_trajectories(n):
    trajs = []
    for i in range(n):
        m = np.random.normal(+1.5, 0.2) if i % 2 == 0 else np.random.normal(-1.5, 0.2)
        b = np.random.normal(0, 2)
        trajs.append((m, b))
    return trajs

# ============================================================
# SENSOR CANDIDATE GRID
# ============================================================

def generate_candidates():
    return [(x, y)
            for x in np.arange(X_MIN, X_MAX + 1, GRID_STEP)
            for y in np.arange(Y_MIN, Y_MAX + 1, GRID_STEP)]

# ============================================================
# GEOMETRY
# ============================================================

def dist_point_line(sx, sy, m, b):
    """Perpendicular distance from sensor (sx,sy) to line y=mx+b."""
    return abs(m * sx - sy + b) / np.sqrt(m**2 + 1)

# ============================================================
# ANISOTROPIC RELIABILITY
#
#   r(psi) = r_min + (1 - r_min) * sin^2(psi)
#
#   psi = relative angle between trajectory and sensor axis
#   psi = 0   -> parallel   -> r = r_min  (worst)
#   psi = 90° -> perpendicular -> r = 1.0 (best)
# ============================================================

def aniso_reliability(m, phi, r_min):
    theta = np.arctan(m)               # trajectory angle w.r.t. horizontal
    delta = abs(theta - phi)
    psi   = min(delta, np.pi - delta, np.pi / 2)
    return r_min + (1.0 - r_min) * np.sin(psi) ** 2

# ============================================================
# DETECTION PROBABILITY
#   p(d, psi) = r(psi) * rho * exp(-d^2 / sigma)
# ============================================================

def p_detect(d, m, phi, r_min):
    return aniso_reliability(m, phi, r_min) * RHO * np.exp(-(d**2) / SIGMA)

# ============================================================
# OBJECTIVE  — cumulative detection across all trajectories
# ============================================================

def objective(configs, trajs, r_min):
    total = 0.0
    for m, b in trajs:
        miss = 1.0
        for sx, sy, phi in configs:
            miss *= (1 - p_detect(dist_point_line(sx, sy, m, b), m, phi, r_min))
        total += (1 - miss)
    return total

# ============================================================
# GREEDY BASELINE  — optimise location only, orientation fixed
# ============================================================

def greedy_baseline(trajs, candidates, phi_fixed, r_min):
    selected, remaining = [], candidates.copy()
    for k in range(NUM_SENSORS):
        best, best_loc = -1, None
        for c in remaining:
            s = objective(selected + [(c[0], c[1], phi_fixed)], trajs, r_min)
            if s > best:
                best, best_loc = s, c
        selected.append((best_loc[0], best_loc[1], phi_fixed))
        remaining.remove(best_loc)
        print(f"  [Baseline] S{k+1}: loc={best_loc}  phi={np.degrees(phi_fixed):.0f}° (fixed)")
    return selected

# ============================================================
# GREEDY PROPOSED  — jointly optimise location AND orientation
# ============================================================

def greedy_proposed(trajs, candidates, r_min):
    selected, remaining = [], candidates.copy()
    for k in range(NUM_SENSORS):
        best, best_cfg = -1, None
        for c in remaining:
            for phi in PHI_CANDIDATES:
                s = objective(selected + [(c[0], c[1], phi)], trajs, r_min)
                if s > best:
                    best, best_cfg = s, (c[0], c[1], phi)
        loc = (best_cfg[0], best_cfg[1])
        selected.append(best_cfg)
        remaining.remove(loc)
        print(f"  [Proposed] S{k+1}: loc={loc}  phi={np.degrees(best_cfg[2]):.0f}°")
    return selected

# ============================================================
# EVALUATION  — sweep r_min without re-optimising placements
# ============================================================

def evaluate_sweep(configs, trajs, r_min_vals):
    avgs, rates = [], []
    for r_min in r_min_vals:
        probs = []
        for m, b in trajs:
            miss = 1.0
            for sx, sy, phi in configs:
                miss *= (1 - p_detect(dist_point_line(sx, sy, m, b), m, phi, r_min))
            probs.append(1 - miss)
        avgs.append(np.mean(probs))
        rates.append(np.mean([p > DETECTION_THRESHOLD for p in probs]))
    return avgs, rates

# ============================================================
# MAIN
# ============================================================

trajs      = generate_bimodal_trajectories(NUM_TRAJECTORIES)
candidates = generate_candidates()

print(f"Placing sensors (r_min = {PLACEMENT_R_MIN}) ...\n")
print("Baseline:")
base_configs = greedy_baseline(trajs, candidates, PHI_DEFAULT, PLACEMENT_R_MIN)
print("\nProposed:")
prop_configs = greedy_proposed(trajs, candidates, PLACEMENT_R_MIN)

# Sensitivity sweep
r_min_vals              = np.linspace(0.0, 1.0, 11)
base_avgs, base_rates   = evaluate_sweep(base_configs, trajs, r_min_vals)
prop_avgs, prop_rates   = evaluate_sweep(prop_configs, trajs, r_min_vals)

print(f"\n{'r_min':>6} | {'Baseline avg':>13} | {'Proposed avg':>13} | {'Gain':>8}")
print("-" * 52)
for r, ba, aa in zip(r_min_vals, base_avgs, prop_avgs):
    print(f"{r:>6.2f} | {ba:>13.4f} | {aa:>13.4f} | {aa - ba:>+8.4f}")

# Single-point results at PLACEMENT_R_MIN
idx = int(round(PLACEMENT_R_MIN * 10))
print(f"\n=== RESULTS AT r_min = {PLACEMENT_R_MIN} ===")
print(f"Baseline : avg={base_avgs[idx]:.4f}  rate={base_rates[idx]:.4f}")
print(f"Proposed : avg={prop_avgs[idx]:.4f}  rate={prop_rates[idx]:.4f}")

# ============================================================
# FIGURES
# ============================================================

x = np.linspace(X_MIN, X_MAX, 200)
L = 1.1   # arrow length for orientation display

# ── Figure 1: Bimodal trajectories ──────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))
for i, (m, b) in enumerate(trajs):
    color = 'steelblue' if i % 2 == 0 else 'tomato'
    ax.plot(x, m*x + b, alpha=0.13, lw=0.9, color=color)
ax.legend(handles=[
    Line2D([0],[0], color='steelblue', label='Group A  m ~ N(+1.5, 0.2)'),
    Line2D([0],[0], color='tomato',    label='Group B  m ~ N(−1.5, 0.2)')
], fontsize=9)
ax.set_title("Bimodal Target Trajectories\n(two crossing traffic directions)", fontsize=11)
ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Y_MIN, Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y")
ax.grid(True, alpha=0.3); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig("figure1_trajectories.png", dpi=200)
plt.close()
print("\nSaved figure1_trajectories.png")

# ── Figure 2: Baseline placement ────────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))
for i, (m, b) in enumerate(trajs):
    ax.plot(x, m*x + b, alpha=0.10, lw=0.9,
            color='steelblue' if i % 2 == 0 else 'tomato')
for i, (sx, sy, phi) in enumerate(base_configs):
    ax.scatter(sx, sy, s=140, color='royalblue', edgecolors='black', zorder=5)
    dx, dy = L*np.cos(phi), L*np.sin(phi)
    ax.annotate("", xy=(sx+dx, sy+dy), xytext=(sx-dx, sy-dy),
                arrowprops=dict(arrowstyle="-|>", color='darkblue', lw=1.3))
    ax.text(sx + 0.2, sy + 0.2, f"S{i+1}", fontsize=9)
ax.set_title("Baseline: Location-Only Greedy\n(all sensors fixed at φ = 90°)", fontsize=11)
ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Y_MIN, Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y")
ax.grid(True, alpha=0.3); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig("figure2_baseline.png", dpi=200)
plt.close()
print("Saved figure2_baseline.png")

# ── Figure 3: Proposed placement ────────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))
for i, (m, b) in enumerate(trajs):
    ax.plot(x, m*x + b, alpha=0.10, lw=0.9,
            color='steelblue' if i % 2 == 0 else 'tomato')
for i, (sx, sy, phi) in enumerate(prop_configs):
    ax.scatter(sx, sy, s=140, color='tomato', edgecolors='black', zorder=5)
    dx, dy = L*np.cos(phi), L*np.sin(phi)
    ax.annotate("", xy=(sx+dx, sy+dy), xytext=(sx-dx, sy-dy),
                arrowprops=dict(arrowstyle="-|>", color='darkred', lw=1.3))
    ax.text(sx + 0.2, sy + 0.2, f"S{i+1}", fontsize=9)
ax.set_title("Proposed: Joint Location + Orientation Greedy\n"
             "(orientations adapt to bimodal traffic)", fontsize=11)
ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Y_MIN, Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y")
ax.grid(True, alpha=0.3); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig("figure3_proposed.png", dpi=200)
plt.close()
print("Saved figure3_proposed.png")

# ── Figure 4: Bar chart at PLACEMENT_R_MIN ──────────────────
ba   = base_avgs[idx];  br   = base_rates[idx]
aa   = prop_avgs[idx];  ar   = prop_rates[idx]
xpos = np.arange(2);    w    = 0.35
fig, ax = plt.subplots(figsize=(6, 5))
bars_b = ax.bar(xpos - w/2, [ba, br], w,
                label='Baseline (fixed orientation)', color='royalblue', alpha=0.85)
bars_p = ax.bar(xpos + w/2, [aa, ar], w,
                label='Proposed (optimised orientation)', color='tomato', alpha=0.85)
for bar in list(bars_b) + list(bars_p):
    h = float(bar.get_height())
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
            f"{h:.4f}", ha='center', va='bottom', fontsize=9)
ax.set_xticks(xpos)
ax.set_xticklabels(["Avg Detection\nProbability", "Detection Rate"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title(f"Performance Comparison at r_min = {PLACEMENT_R_MIN}\n(bimodal traffic)")
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("figure4_comparison.png", dpi=200)
plt.close()
print("Saved figure4_comparison.png")

# ── Figure 5: Sensitivity sweep ─────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(r_min_vals, base_avgs, 'o-', color='royalblue',
        label='Baseline (location-only, φ = 90° fixed)')
ax.plot(r_min_vals, prop_avgs, 's-', color='tomato',
        label='Proposed (joint location + orientation)')
ax.fill_between(r_min_vals, base_avgs, prop_avgs,
                alpha=0.13, color='green', label='Gain from proposed method')
ax.set_xlabel("r_min   (0 = fully anisotropic  |  1 = isotropic)")
ax.set_ylabel("Average Detection Probability")
ax.set_title("Sensitivity Analysis — Bimodal Traffic\n"
             "Proposed method maintains performance across anisotropy levels")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figure5_sensitivity.png", dpi=200)
plt.close()
print("Saved figure5_sensitivity.png")

# ── Figure 6: Reliability function r(psi) ───────────────────
psi_deg = np.linspace(0, 90, 200)
psi_rad = np.radians(psi_deg)
fig, ax = plt.subplots(figsize=(6, 4))
for r_min_v in [0.0, 0.2, 0.4, 0.6, 0.8]:
    r_curve = r_min_v + (1 - r_min_v) * np.sin(psi_rad)**2
    ax.plot(psi_deg, r_curve, label=f"r_min = {r_min_v}")
ax.set_xlabel("Relative angle ψ (°)   [0° = parallel  |  90° = perpendicular]")
ax.set_ylabel("Reliability  r(ψ)")
ax.set_title("Anisotropic Reliability Function\nr(ψ) = r_min + (1 − r_min) · sin²(ψ)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figure6_reliability_function.png", dpi=200)
plt.close()
print("Saved figure6_reliability_function.png")

print("\nDone. All 6 figures saved in the current directory.")