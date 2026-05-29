import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

NUM_TRAJECTORIES = 200
NUM_SENSORS = 5
X_MIN, X_MAX = -10, 10
Y_MIN, Y_MAX = -10, 10
GRID_STEP = 1
RHO = 0.95
SIGMA = 8
DETECTION_THRESHOLD = 0.7
PHI_CANDIDATES = np.linspace(0, np.pi, 13)[:-1]  # 15-degree steps

def generate_bimodal_trajectories(n):
    """
    Two traffic clusters:
      Group A (~half): steep positive slope  m ~ N(+1.5, 0.2)  (diagonal NE-SW)
      Group B (~half): steep negative slope  m ~ N(-1.5, 0.2)  (diagonal NW-SE)
    Intercept spreads them spatially.
    """
    trajs = []
    for i in range(n):
        if i % 2 == 0:
            m = np.random.normal(+1.5, 0.2)
        else:
            m = np.random.normal(-1.5, 0.2)
        b = np.random.normal(0, 2)
        trajs.append((m, b))
    return trajs

def generate_candidates():
    return [(x, y)
            for x in np.arange(X_MIN, X_MAX+1, GRID_STEP)
            for y in np.arange(Y_MIN, Y_MAX+1, GRID_STEP)]

def dist_point_line(sx, sy, m, b):
    return abs(m*sx - sy + b) / np.sqrt(m**2 + 1)

def aniso_reliability(m, phi, r_min):
    theta = np.arctan(m)
    delta = abs(theta - phi)
    psi   = min(delta, np.pi - delta, np.pi/2)
    return r_min + (1.0 - r_min) * np.sin(psi)**2

def p_aniso(d, m, phi, r_min):
    return aniso_reliability(m, phi, r_min) * RHO * np.exp(-(d**2)/SIGMA)

def obj_aniso(configs, trajs, r_min):
    total = 0
    for m, b in trajs:
        miss = 1.0
        for sx, sy, phi in configs:
            miss *= (1 - p_aniso(dist_point_line(sx, sy, m, b), m, phi, r_min))
        total += (1 - miss)
    return total

def greedy_aniso(trajs, candidates, r_min):
    """Optimise both location AND orientation."""
    selected, remaining = [], candidates.copy()
    for k in range(NUM_SENSORS):
        best, best_cfg = -1, None
        for c in remaining:
            for phi in PHI_CANDIDATES:
                s = obj_aniso(selected + [(c[0], c[1], phi)], trajs, r_min)
                if s > best:
                    best, best_cfg = s, (c[0], c[1], phi)
        loc = (best_cfg[0], best_cfg[1])
        selected.append(best_cfg)
        remaining.remove(loc)
        print(f"  S{k+1}: loc={loc}  phi={np.degrees(best_cfg[2]):.0f}°")
    return selected

def greedy_baseline(trajs, candidates, phi_fixed, r_min):
    """Optimise location only — orientation fixed at phi_fixed."""
    selected, remaining = [], candidates.copy()
    for k in range(NUM_SENSORS):
        best, best_loc = -1, None
        for c in remaining:
            cfg = selected + [(c[0], c[1], phi_fixed)]
            s = obj_aniso(cfg, trajs, r_min)
            if s > best:
                best, best_loc = s, c
        selected.append((best_loc[0], best_loc[1], phi_fixed))
        remaining.remove(best_loc)
        print(f"  S{k+1}: loc={best_loc}  phi={np.degrees(phi_fixed):.0f}° (fixed)")
    return selected

def evaluate_sweep(configs, trajs, r_min_vals):
    avgs, rates = [], []
    for r_min in r_min_vals:
        probs = []
        for m, b in trajs:
            miss = 1.0
            for sx, sy, phi in configs:
                miss *= (1 - p_aniso(dist_point_line(sx, sy, m, b), m, phi, r_min))
            probs.append(1 - miss)
        avgs.append(np.mean(probs))
        rates.append(np.mean([p > DETECTION_THRESHOLD for p in probs]))
    return avgs, rates

# ── MAIN ──
trajs      = generate_bimodal_trajectories(NUM_TRAJECTORIES)
candidates = generate_candidates()

PLACEMENT_R_MIN = 0.2   # anisotropy level used during placement
PHI_DEFAULT     = np.pi / 2  # baseline default: vertical — good for horizontal traffic
                              # but NOT well-matched to ±56° bimodal traffic

print("Baseline placement (fixed φ=90°, optimise location only):")
base_configs  = greedy_baseline(trajs, candidates, PHI_DEFAULT, PLACEMENT_R_MIN)

print("\nProposed placement (joint location + orientation):")
aniso_configs = greedy_aniso(trajs, candidates, PLACEMENT_R_MIN)

# ── Evaluation ──
r_min_vals = np.linspace(0.0, 1.0, 11)
base_avgs,  base_rates  = evaluate_sweep(base_configs,  trajs, r_min_vals)
aniso_avgs, aniso_rates = evaluate_sweep(aniso_configs, trajs, r_min_vals)

print(f"\n{'r_min':>6} | {'Baseline':>10} | {'Proposed':>10} | {'Gain':>8}")
print("-" * 44)
for r, ba, aa in zip(r_min_vals, base_avgs, aniso_avgs):
    print(f"{r:>6.2f} | {ba:>10.4f} | {aa:>10.4f} | {aa-ba:>+8.4f}")

# ── Figure 1: bimodal trajectories ──
x = np.linspace(X_MIN, X_MAX, 200)
fig, ax = plt.subplots(figsize=(6,6))
for i,(m,b) in enumerate(trajs):
    color = 'steelblue' if i%2==0 else 'tomato'
    ax.plot(x, m*x+b, alpha=0.13, lw=0.9, color=color)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0],color='steelblue',label='Group A  m~N(+1.5, 0.2)'),
                   Line2D([0],[0],color='tomato',   label='Group B  m~N(−1.5, 0.2)')],
          fontsize=9)
ax.set_title("Bimodal Target Trajectories\n(two crossing traffic directions)", fontsize=11)
ax.set_xlim(X_MIN,X_MAX); ax.set_ylim(Y_MIN,Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True,alpha=0.3); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig("results//bim_fig1_trajectories.png", dpi=180)
plt.close()

# ── Figure 2: baseline placement ──
fig, ax = plt.subplots(figsize=(6,6))
for i,(m,b) in enumerate(trajs):
    ax.plot(x, m*x+b, alpha=0.10, lw=0.9, color='steelblue' if i%2==0 else 'tomato')
L=1.1
for i,(sx,sy,phi) in enumerate(base_configs):
    ax.scatter(sx,sy,s=140,color='royalblue',edgecolors='black',zorder=5)
    dx,dy = L*np.cos(phi),L*np.sin(phi)
    ax.annotate("",xy=(sx+dx,sy+dy),xytext=(sx-dx,sy-dy),
                arrowprops=dict(arrowstyle="-|>",color='darkblue',lw=1.3))
    ax.text(sx+0.2,sy+0.2,f"S{i+1}",fontsize=9)
ax.set_title("Baseline: Location-Only Greedy\n(all sensors fixed at φ=90°)", fontsize=11)
ax.set_xlim(X_MIN,X_MAX); ax.set_ylim(Y_MIN,Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True,alpha=0.3); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig("results/bim_fig2_baseline.png", dpi=180)
plt.close()

# ── Figure 3: proposed placement ──
fig, ax = plt.subplots(figsize=(6,6))
for i,(m,b) in enumerate(trajs):
    ax.plot(x, m*x+b, alpha=0.10, lw=0.9, color='steelblue' if i%2==0 else 'tomato')
for i,(sx,sy,phi) in enumerate(aniso_configs):
    ax.scatter(sx,sy,s=140,color='tomato',edgecolors='black',zorder=5)
    dx,dy = L*np.cos(phi),L*np.sin(phi)
    ax.annotate("",xy=(sx+dx,sy+dy),xytext=(sx-dx,sy-dy),
                arrowprops=dict(arrowstyle="-|>",color='darkred',lw=1.3))
    ax.text(sx+0.2,sy+0.2,f"S{i+1}",fontsize=9)
ax.set_title("Proposed: Joint Location + Orientation Greedy\n(orientations adapt to bimodal traffic)", fontsize=11)
ax.set_xlim(X_MIN,X_MAX); ax.set_ylim(Y_MIN,Y_MAX)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True,alpha=0.3); ax.set_aspect('equal')
plt.tight_layout()
plt.savefig("results//bim_fig3_proposed.png", dpi=180)
plt.close()

# ── Figure 4: sensitivity sweep ──
fig, ax = plt.subplots(figsize=(7,4))
ax.plot(r_min_vals, base_avgs, 'o-', color='royalblue',
        label='Baseline (location-only, φ=90° fixed)')
ax.plot(r_min_vals, aniso_avgs,'s-', color='tomato',
        label='Proposed (joint location + orientation)')
ax.fill_between(r_min_vals, base_avgs, aniso_avgs,
                alpha=0.13, color='green', label='Gain from proposed method')
ax.set_xlabel("r_min   (0 = fully anisotropic  |  1 = isotropic)")
ax.set_ylabel("Average Detection Probability")
ax.set_title("Sensitivity Analysis — Bimodal Traffic\n"
             "Proposed method adapts orientations to crossing traffic directions")
ax.legend(fontsize=9); ax.grid(True,alpha=0.3)
plt.tight_layout()
plt.savefig("results//bim_fig4_sensitivity.png", dpi=180)
plt.close()

# ── Figure 5: bar chart at r_min = 0.2 ──
# r_eval = PLACEMENT_R_MIN
# ba,brate = [x for x in zip(*[evaluate_sweep(base_configs,  trajs,[r_eval])])][0][0], \
#            [x for x in zip(*[evaluate_sweep(base_configs,  trajs,[r_eval])])][1][0]
# aa,arate = [x for x in zip(*[evaluate_sweep(aniso_configs, trajs,[r_eval])])][0][0], \
#            [x for x in zip(*[evaluate_sweep(aniso_configs, trajs,[r_eval])])][1][0]

# fig,ax=plt.subplots(figsize=(6,5))
# xpos,w=np.arange(2),0.35
# b1=ax.bar(xpos-w/2,[ba,brate],w,label='Baseline',color='royalblue',alpha=0.85)
# b2=ax.bar(xpos+w/2,[aa,arate],w,label='Proposed',color='tomato',alpha=0.85)
# for bar in list(b1)+list(b2):
#     h=bar.get_height()
#     ax.text(bar.get_x()+bar.get_width()/2,h+0.005,f"{h:.4f}",ha='center',va='bottom',fontsize=9)
# ax.set_xticks(xpos); ax.set_xticklabels(["Avg Detection\nProbability","Detection Rate"])
# ax.set_ylim(0,1.05); ax.set_ylabel("Score")
# ax.set_title(f"Performance at r_min = {r_eval} (bimodal traffic)")
# ax.legend(); ax.grid(axis='y',alpha=0.3)
# plt.tight_layout()
# plt.savefig("results/bim_fig5_bar.png", dpi=180)
# plt.close()

print("\nAll figures saved.")