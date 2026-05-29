import numpy as np

# ============================================================
# PHASE 2 — DISTANCE + DETECTION FUNCTIONS
# ============================================================

# Detection Parameters
RHO = 0.95
SIGMA = 8

# ------------------------------------------------------------
# Point-to-Line Distance
#
# Line:
# y = mx + b
#
# Converted form:
# mx - y + b = 0
#
# Distance:
# d = |mx_s - y_s + b| / sqrt(m^2 + 1)
# ------------------------------------------------------------

def point_to_line_distance(sensor_x, sensor_y, m, b):

    numerator = abs(m * sensor_x - sensor_y + b)

    denominator = np.sqrt(m**2 + 1)

    distance = numerator / denominator

    return distance


# ------------------------------------------------------------
# Reliability-Aware Detection Probability
#
# gamma(d) = r_i * rho * exp(-d^2 / sigma)
# ------------------------------------------------------------

def detection_probability(distance, reliability,
                          rho=RHO,
                          sigma=SIGMA):

    probability = reliability * rho * np.exp(-(distance**2) / sigma)

    return probability


# ============================================================
# TEST THE FUNCTIONS
# ============================================================

# Example trajectory
m = 0.4
b = 1.5

# Example sensor
sensor_x = 2
sensor_y = 1

# Reliability
r = 1

# Compute distance
d = point_to_line_distance(sensor_x, sensor_y, m, b)

# Compute probability
p = detection_probability(d, r)

print(f"Distance to trajectory: {d:.4f}")
print(f"Detection probability: {p:.4f}")