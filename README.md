# Toy Ship Simulation

A small, educational 2D ship simulation demonstrating simple trajectory generation
and distance/obstacle detection logic. Useful as a learning project for control
and path-planning concepts, visualization, and sensor simulation.

## Requirements

- Python 3.8 or newer
- Recommended packages: `numpy`, `scipy`, `matplotlib`

You can install the essentials with:

```bash
python -m venv venv
venv\Scripts\activate    # Windows
pip install numpy scipy matplotlib
```

Or create a conda environment and install packages there.

## Usage

This repository contains several small scripts that each run related
experiments. There is no single `main.py` entry in this workspace. Use one
of the scripts below depending on the experiment you want to run.

Quick start (basic comparison):

```bash
python anisotropic_sensor_placement.py
```

Other example runs (see Files & Run section for details):

```bash
python anisotropic_2.py
python simulation_sensor_ainsotropic.py
python simulation_sensor_degradation.py
```

## Files & Run mapping

- [anisotropic_sensor_placement.py](anisotropic_sensor_placement.py): Basic
	comparison script that runs both the isotropic baseline and the
	anisotropic-aware greedy placement, evaluates performance, and writes
	diagnostic figures to `results/`.
- [anisotropic_2.py](anisotropic_2.py): Variant for bimodal/crossing traffic
	trajectories — joint location+orientation placement and sensitivity
	analysis; saves figures prefixed with `bim_`.
- [simulation_sensor_ainsotropic.py](simulation_sensor_ainsotropic.py): A
	self-contained, well-documented bimodal simulation (similar to
	`anisotropic_2.py`) that produces multiple example figures.
- [simulation_sensor_degradation.py](simulation_sensor_degradation.py): Demonstrates
	greedy placement under per-sensor reliability profiles (degradation
	experiments) and plotting utilities.
- [trajectory_generation.py](trajectory_generation.py): Utility functions for
	generating synthetic straight-line trajectories (used by some scripts).
- [distance_detection.py](distance_detection.py): Geometry and detection
	helper functions (distance-to-line, detection models) that can be
	imported into other scripts.

Which script to run for which technique

- Isotropic baseline vs anisotropic-aware comparison (default):
	`python anisotropic_sensor_placement.py`
- Bimodal / crossing-traffic experiments: `python anisotropic_2.py` or
	`python simulation_sensor_ainsotropic.py`
- Reliability / degradation experiments: `python simulation_sensor_degradation.py`

All scripts write figures to the working directory or the `results/`
subdirectory — ensure you have write permission in the project folder.

## Techniques

This repository compares two simple sensor-placement techniques implemented
in [anisotropic_sensor_placement.py](anisotropic_sensor_placement.py):

- **Baseline — Isotropic Placement**: A greedy placement that treats
	sensors as isotropic (no orientation). Candidate locations are sampled on
	a grid and the algorithm iteratively places sensors to maximize the
	expected detection probability under a simple distance-decay model
	(function `p_iso(d)` in the code). Use this as a simple reference.

- **Proposed — Anisotropic-Aware Placement**: Extends the baseline by
	modelling sensors with a preferred orientation and an anisotropic
	reliability function `r(ψ)` (implemented as `aniso_reliability`). For
	each candidate location the greedy search also tests a small discrete set
	of orientations (`PHI_CANDIDATES`) and keeps the best `(x,y,phi)` pair.
	Detection combines the directional reliability with distance decay via
	`p_aniso(d, m, phi)`.

Evaluation and outputs

- The scripts evaluate each placement by sampling many random line
	trajectories (y = m*x + b) and computing the mean detection probability
	and an empirical detection rate above a threshold.
- [anisotropic_sensor_placement.py](anisotropic_sensor_placement.py) saves a
	set of diagnostic figures to the `results/` directory: the sampled
	trajectories, placements (with orientation arrows), a bar comparison of
	metrics, a sensitivity sweep over the anisotropy parameter `r_min`, and
	plots of the reliability function.

See [anisotropic_sensor_placement.py](anisotropic_sensor_placement.py) for
implementation details, parameters, and how to tweak the experiments.

## Development

- There are no automated tests in this repository yet. To extend the project,
	consider adding unit tests for the trajectory and detection logic.
- Keep changes small and run `python main.py` to verify behavior.

## Contributing

Contributions are welcome — open an issue or a pull request describing the
change and rationale.

## License

This project is provided under the MIT License. See LICENSE for details.
