import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PARAMETERS
# ============================================================

np.random.seed(42)

NUM_TRAJECTORIES = 200
NUM_SENSORS = 5

X_MIN, X_MAX = -10, 10
Y_MIN, Y_MAX = -10, 10

GRID_STEP = 1

RHO = 0.95
SIGMA = 8

DETECTION_THRESHOLD = 0.7

# Reliability values for proposed method
# RELIABILITIES = [1.0, 0.9, 0.7, 0.5, 0.3]
# RELIABILITIES = [1.0, 0.8, 0.5, 0.2, 0.1]
RELIABILITIES = [1,0.99,0.95,1,0.98]

# ============================================================
# TRAJECTORY GENERATION
# ============================================================

def generate_trajectories(num_trajectories):

    trajectories = []

    for _ in range(num_trajectories):

        m = np.random.normal(0, 0.5)
        b = np.random.normal(0, 3)

        trajectories.append((m, b))

    return trajectories


# ============================================================
# SENSOR GRID
# ============================================================

def generate_sensor_candidates():

    xs = np.arange(X_MIN, X_MAX + 1, GRID_STEP)
    ys = np.arange(Y_MIN, Y_MAX + 1, GRID_STEP)

    candidates = []

    for x in xs:
        for y in ys:
            candidates.append((x, y))

    return candidates


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def point_to_line_distance(sensor_x, sensor_y, m, b):

    numerator = abs(m * sensor_x - sensor_y + b)

    denominator = np.sqrt(m**2 + 1)

    return numerator / denominator


# ============================================================
# DETECTION PROBABILITY
# ============================================================

def detection_probability(distance, reliability):

    probability = reliability * RHO * np.exp(-(distance**2) / SIGMA)

    return probability


# ============================================================
# COMPUTE TOTAL OBJECTIVE
# ============================================================

def compute_objective(sensor_positions,
                      trajectories,
                      reliabilities):

    total_detection = 0

    for (m, b) in trajectories:

        miss_probability = 1

        for idx, (sx, sy) in enumerate(sensor_positions):

            r = reliabilities[idx]

            d = point_to_line_distance(sx, sy, m, b)

            p = detection_probability(d, r)

            miss_probability *= (1 - p)

        detect_probability = 1 - miss_probability

        total_detection += detect_probability

    return total_detection


# ============================================================
# GREEDY SENSOR PLACEMENT
# ============================================================

def greedy_sensor_placement(trajectories,
                            candidates,
                            reliabilities):

    selected_sensors = []

    remaining_candidates = candidates.copy()

    for sensor_idx in range(NUM_SENSORS):

        best_score = -1
        best_candidate = None

        for candidate in remaining_candidates:

            temp_sensors = selected_sensors + [candidate]

            temp_reliabilities = reliabilities[:len(temp_sensors)]

            score = compute_objective(
                temp_sensors,
                trajectories,
                temp_reliabilities
            )

            if score > best_score:

                best_score = score
                best_candidate = candidate

        selected_sensors.append(best_candidate)

        remaining_candidates.remove(best_candidate)

        print(f"Selected Sensor {sensor_idx+1}: {best_candidate}")

    return selected_sensors


# ============================================================
# EVALUATION
# ============================================================

def evaluate(sensor_positions,
             trajectories,
             reliabilities):

    detection_probabilities = []

    detected_count = 0

    for (m, b) in trajectories:

        miss_probability = 1

        for idx, (sx, sy) in enumerate(sensor_positions):

            r = reliabilities[idx]

            d = point_to_line_distance(sx, sy, m, b)

            p = detection_probability(d, r)

            miss_probability *= (1 - p)

        detect_probability = 1 - miss_probability

        detection_probabilities.append(detect_probability)

        if detect_probability > DETECTION_THRESHOLD:
            detected_count += 1

    average_detection = np.mean(detection_probabilities)

    detection_rate = detected_count / len(trajectories)

    return average_detection, detection_rate


# ============================================================
# PLOTTING
# ============================================================

def plot_results(trajectories,
                 sensors,
                 title):

    x = np.linspace(X_MIN, X_MAX, 200)

    plt.figure(figsize=(8, 8))

    for (m, b) in trajectories:

        y = m * x + b

        plt.plot(x, y, alpha=0.15)

    sensor_xs = [s[0] for s in sensors]
    sensor_ys = [s[1] for s in sensors]

    plt.scatter(sensor_xs,
                sensor_ys,
                s=150,
                marker='o')

    plt.title(title)

    plt.xlim(X_MIN, X_MAX)
    plt.ylim(Y_MIN, Y_MAX)

    plt.grid(True)
    plt.axis("equal")

    plt.show()


# ============================================================
# MAIN
# ============================================================

# Generate trajectories
trajectories = generate_trajectories(NUM_TRAJECTORIES)

# Generate candidate locations
candidates = generate_sensor_candidates()

# ------------------------------------------------------------
# BASELINE METHOD
# ------------------------------------------------------------

baseline_reliabilities = [1.0] * NUM_SENSORS

baseline_sensors = greedy_sensor_placement(
    trajectories,
    candidates,
    baseline_reliabilities
)
test_reliabilities = [1.0, 0.8, 0.5, 0.2, 0.1]

baseline_avg_detection, baseline_rate = evaluate(
    baseline_sensors,
    trajectories,
    baseline_reliabilities
    # test_reliabilities
)

# ------------------------------------------------------------
# PROPOSED METHOD
# ------------------------------------------------------------

proposed_sensors = greedy_sensor_placement(
    trajectories,
    candidates,
    RELIABILITIES
)

proposed_avg_detection, proposed_rate = evaluate(
    proposed_sensors,
    trajectories,
    RELIABILITIES
    # test_reliabilities
)

# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------

print("\n========== RESULTS ==========")

print("\nBaseline Method")
print(f"Average Detection Probability: {baseline_avg_detection:.4f}")
print(f"Detection Rate: {baseline_rate:.4f}")

print("\nProposed Reliability-Aware Method")
print(f"Average Detection Probability: {proposed_avg_detection:.4f}")
print(f"Detection Rate: {proposed_rate:.4f}")

# ------------------------------------------------------------
# PLOTS
# ------------------------------------------------------------

plot_results(
    trajectories,
    baseline_sensors,
    "Baseline Sensor Placement"
)

plot_results(
    trajectories,
    proposed_sensors,
    "Reliability-Aware Sensor Placement"
)

# ============================================================
# FIGURE 1, 2, 3
# TRAJECTORIES + SENSOR PLACEMENTS
# ============================================================

def plot_sensor_placement(trajectories,
                          sensors,
                          title,
                          filename):

    x = np.linspace(X_MIN, X_MAX, 200)

    plt.figure(figsize=(8, 8))

    # Plot trajectories
    for (m, b) in trajectories:

        y = m * x + b

        plt.plot(x, y,
                 alpha=0.12,
                 linewidth=1)

    # Plot sensors
    sensor_xs = [s[0] for s in sensors]
    sensor_ys = [s[1] for s in sensors]

    plt.scatter(sensor_xs,
                sensor_ys,
                s=180,
                marker='o',
                edgecolors='black')

    # Label sensors
    for idx, (sx, sy) in enumerate(sensors):

        plt.text(sx + 0.2,
                 sy + 0.2,
                 f"S{idx+1}",
                 fontsize=10)

    plt.title(title, fontsize=14)

    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")

    plt.xlim(X_MIN, X_MAX)
    plt.ylim(Y_MIN, Y_MAX)

    plt.grid(True)
    plt.axis("equal")

    plt.tight_layout()

    plt.savefig(filename, dpi=300)

    plt.show()


# ============================================================
# FIGURE 4
# PERFORMANCE COMPARISON
# ============================================================

def plot_performance_comparison(
        baseline_avg,
        baseline_rate,
        proposed_avg,
        proposed_rate):

    metrics = [
        "Average Detection\nProbability",
        "Detection Rate"
    ]

    baseline_values = [
        baseline_avg,
        baseline_rate
    ]

    proposed_values = [
        proposed_avg,
        proposed_rate
    ]

    x = np.arange(len(metrics))

    width = 0.35

    plt.figure(figsize=(8, 6))

    plt.bar(x - width/2,
            baseline_values,
            width,
            label='Baseline')

    plt.bar(x + width/2,
            proposed_values,
            width,
            label='Proposed')

    plt.xticks(x, metrics)

    plt.ylim(0, 1.05)

    plt.ylabel("Score")

    plt.title("Performance Comparison Under Sensor Degradation")

    plt.legend()

    plt.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    plt.savefig("performance_comparison.png",
                dpi=300)

    plt.show()


# ============================================================
# ROBUSTNESS SCORE
# ============================================================

def compute_robustness_score(
        degraded_performance,
        ideal_performance):

    return degraded_performance / ideal_performance


# ============================================================
# IDEAL CONDITION EVALUATION
# ============================================================

ideal_reliabilities = [1.0] * NUM_SENSORS

# Baseline ideal
baseline_ideal_avg, baseline_ideal_rate = evaluate(
    baseline_sensors,
    trajectories,
    ideal_reliabilities
)

# Proposed ideal
proposed_ideal_avg, proposed_ideal_rate = evaluate(
    proposed_sensors,
    trajectories,
    ideal_reliabilities
)

# ============================================================
# ROBUSTNESS SCORES
# ============================================================

baseline_robustness = compute_robustness_score(
    baseline_avg_detection,
    baseline_ideal_avg
)

proposed_robustness = compute_robustness_score(
    proposed_avg_detection,
    proposed_ideal_avg
)

# ============================================================
# PRINT ROBUSTNESS RESULTS
# ============================================================

print("\n========== ROBUSTNESS ==========")

print(f"\nBaseline Robustness Score: "
      f"{baseline_robustness:.4f}")

print(f"Proposed Robustness Score: "
      f"{proposed_robustness:.4f}")

# ============================================================
# GENERATE FIGURES
# ============================================================

# Figure 1
plot_sensor_placement(
    trajectories,
    [],
    "Generated Stochastic Target Trajectories",
    "figure_1_trajectories.png"
)

# Figure 2
plot_sensor_placement(
    trajectories,
    baseline_sensors,
    "Baseline Sensor Placement Under Ideal Reliability Assumption",
    "figure_2_baseline.png"
)

# Figure 3
plot_sensor_placement(
    trajectories,
    proposed_sensors,
    "Reliability-Aware Sensor Placement Under Degraded Sensing",
    "figure_3_proposed.png"
)

# Figure 4
plot_performance_comparison(
    baseline_avg_detection,
    baseline_rate,
    proposed_avg_detection,
    proposed_rate
)