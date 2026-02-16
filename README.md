# Acoustic Positioning Simulator

A 2D simulation environment for estimating the position and heading of a
torpedo-style AUV (Autonomous Underwater Vehicle) using acoustic range
measurements from two hull-mounted modems to a surface ship.

## Problem

A small AUV has two acoustic modems (front and back, ~1 m apart) that
broadcast at fixed intervals.  A surface ship with two hydrophones (~20 m
apart) receives these broadcasts and computes time-of-arrival ranges.  The
goal is to estimate the AUV's position and heading in real time from these
noisy, intermittent range measurements.

Key challenges:
- **Range-only observations** -- no bearing information from a single range.
- **Short modem baseline** (1 m) provides weak heading information at typical
  operating ranges (hundreds of metres to kilometres).
- **Depth dimension** -- the AUV can be 0-3 km deep; slant range must be
  converted to horizontal range using a noisy depth sensor.
- **Realistic noise** -- packet drops, outliers, speed-of-sound bias, and
  depth-sensor noise all corrupt the measurements.

## Architecture

```
sim.py          Interactive pygame simulation (ship + AUV, controls, HUD)
vehicle.py      Vehicle dynamics (unicycle model, scripted trajectories)
acoustics.py    Acoustic channel model (broadcast/receive, 5-source noise)
estimator.py    EKF + Particle Filter estimators + heading disambiguator
analyze.py      Headless simulation + matplotlib analysis (--compare mode)
test_ekf.py     Convergence test suite + EKF vs PF head-to-head
```

### Estimators

Two filter backends with identical interfaces:

#### 1. EKF (Extended Kalman Filter)

Constant-velocity state `[x, y, vx, vy]` with White Noise on Acceleration
(WNOA) process noise.  The observation model measures range from the AUV
*center* to each ship hydrophone, deliberately ignoring the modem offset.
Fast (O(1) per measurement) and near-optimal in typical conditions.

#### 2. PF (Particle Filter)

Hybrid EKF-warmed bootstrap particle filter with 2000 particles.  The
internal EKF handles the first 40 measurements (localization), then spawns
particles from the converged posterior.  5% of particles are refreshed from
the running EKF on each resample to prevent long-term collapse.

**When to use which:**
- **EKF**: Best in typical conditions (moderate depth, standard noise).
- **PF**: Better in adversarial conditions (deep water, ship stopped, high
  noise).  Less likely to diverge catastrophically.

Both share the same **heading disambiguator**: a log-likelihood ratio test
comparing `atan2(vy, vx)` against the 180-degree-flipped alternative using
the front/back modem offset.

Heading output: `atan2(vy, vx)` + (180 degrees if disambiguator fires).

### Noise Model

| Source | Parameter | Default | Effect |
|--------|-----------|---------|--------|
| Range noise | `range_noise_std` | 0.3 m | Gaussian on slant range |
| Depth sensor | `depth_noise_std` | 1.0 m | Gaussian on reported depth |
| Speed-of-sound bias | `sos_bias` | 0.0 m/s | Multiplicative range error |
| Packet drops | `packet_drop_prob` | 0.05 | 5% of measurements lost |
| Outliers | `outlier_prob` / `outlier_scale` | 0.02 / 50 m | Large random range errors |

The EKF uses a Mahalanobis-distance innovation gate (default 5-sigma) to
reject outlier measurements before they corrupt the filter state.

## Requirements

- Python 3.10+
- `numpy`
- `pygame` (for the interactive simulation)
- `matplotlib` (for the end-screen summary and analysis plots)

Install with:

```bash
pip install numpy pygame matplotlib
```

## Usage

### Interactive Simulation

```bash
python sim.py
```

The window is **resizable** -- just drag the edges or corners.

**Controls:**

| Key / Mouse | Action |
|-------------|--------|
| W / S | AUV speed (forward / brake) |
| A / D | AUV turn (left / right) |
| E / X | AUV depth (ascend / descend) |
| Arrow keys | Ship (Up/Down = speed, Left/Right = turn) |
| Scroll wheel | Zoom in / out (centered on cursor) |
| Middle-drag / Shift+Left-drag | Pan camera |
| R | Reset camera to auto-track (keeps both vehicles in view) |
| Backspace | Reset simulation |
| T | Toggle filter (EKF / PF) |
| F1 | Toggle AUV autopilot |
| F2 | Toggle Ship autopilot |
| P | Cycle AUV autopilot pattern (figure8, circle, straight, lawnmower) |
| N | Toggle noise on/off |
| +/- | Adjust noise level |
| U | Toggle uncertainty ellipse |
| Space | Pause |
| Q / Escape | Quit (shows summary screen) |

Zooming or panning switches the camera to **manual mode** (shown in the HUD).
Press **R** to return to automatic tracking.

When you quit, a summary screen displays:
- True vs estimated AUV trajectories (top-down)
- Detailed overlay with error lines
- Position error over time
- Heading error over time

Press any key or click to dismiss the summary and exit.

### Convergence Tests

```bash
python test_ekf.py
```

Runs 7 scenarios for both EKF and PF (varying depth, noise level, ship
motion), followed by a 10-seed head-to-head comparison with smoothness
metrics.

### Headless Analysis

```bash
python analyze.py                        # EKF (default)
python analyze.py --filter PF            # Particle Filter
python analyze.py --compare              # Side-by-side EKF vs PF
python analyze.py --compare --seed 42    # Reproducible comparison
python analyze.py --depth 1000 --noise 1 # Custom scenario
```

Generates matplotlib plots of position error, heading error, trajectories,
and (in `--compare` mode) side-by-side filter performance.

## Key Findings

1. **Single receiver is fundamentally unobservable** for absolute position.
   Rotational symmetry around the receiver preserves all range measurements.
   Two receivers (on the same ship) break this symmetry.

2. **The CV + WNOA model is far superior to a unicycle EKF** for this
   geometry.  Estimating heading explicitly from 1 m modem separation at
   500 m+ range has SNR ~ 1.7 per measurement -- too weak.  The constant-
   velocity model avoids heading in the state entirely.

3. **Heading refinement from two broadcasters is limited by position
   uncertainty**, not range noise.  At 500 m range with 5 m position
   uncertainty and 0.5 m modem offset, the heading information per
   measurement is ~0.025 rad^-2 -- resulting in ~20 degree accuracy even
   after hundreds of measurements.

4. **Depth noise amplification** is the dominant error source at large
   depth-to-horizontal-distance ratios.  At 3 km depth with 500 m
   horizontal distance, 1 m depth noise amplifies to ~6 m horizontal error.

5. **Typical performance** (200 m depth, 0.3 m range noise, figure-8
   trajectory, 120 seconds):
   - Position error: 2-6 m
   - Heading error: 10-25 degrees
   - Position uncertainty (1-sigma): 2-3 m

## Typical Performance

Conditions: depth = 200 m, range noise = 0.3 m, ship moving, AUV figure-8,
120 seconds, 10-seed average.

| Metric | EKF | PF (50k particles) | PF wins |
|--------|-----|-----|---------|
| Position error (last 20) | **3.3 m** | 6.8 m | 1/10 seeds |
| Heading error (last 20) | **30 deg** | 47 deg | 4/10 seeds |
| Estimate jitter | **1.63** | 1.83 | **5/10 seeds** |
| Measurements accepted | ~600 | ~600 | — |

The EKF is better on average in typical conditions, but the PF wins on
smoothness in half the trials and provides a more robust safety net.

**Key insight**: Neither filter is strictly better.  Use EKF for typical
operations, PF when smoothness matters or when conditions are harsh.

## License

Research / educational use.
