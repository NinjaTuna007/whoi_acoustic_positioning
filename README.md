# WHOI Acoustic Positioning Simulator

A simulation and estimation framework for tracking a deep-sea AUV using
acoustic range measurements from hull-mounted modems to a single surface
ship hydrophone.  Developed in the context of WHOI's Sentry AUV, which
operates at depths of 2--6 km with two abort modems broadcasting
one-way travel time (OWTT) pings every 30 seconds.

## Problem

Sentry carries three WHOI Micro-Modems: one for telemetry (once per minute)
and two for emergency abort (every 30 s, staggered 15 s apart).  The ship
has a single hydrophone.  From these sparse, noisy, range-only measurements
we want to estimate the AUV's position, depth, heading, and velocity in
real time — without DVL, without USBL, and at slant ranges of 2--6 km
where the modem baseline (1.45 m) subtends < 0.03 degrees.

Key challenges:

- **Range-only observations** — no bearing from a single receiver.
- **Tiny modem baseline** (1.45 m) vs. slant range (2--6 km) makes heading
  nearly unobservable at depth.
- **Depth in state** — no depth telemetry in abort pings; depth must be
  estimated alongside position.
- **Realistic noise** — packet drops, outliers, speed-of-sound bias, and
  depth-sensor noise all corrupt measurements.

## System Pipeline

```mermaid
flowchart LR
  subgraph sim [Simulation Loop]
    V[Vehicle Dynamics] --> B[Acoustic Broadcast]
    B --> C[Channel Model]
    C -->|"noisy ranges"| F[UKF Filter]
    F -->|"state estimate"| HUD[Pygame HUD]
  end
  CFG[YAML Configs] --> sim
```

The simulation runs a physics loop at configurable speed (real-time or
fast-forward).  Each tick updates vehicle dynamics, fires acoustic
broadcasts on schedule, propagates them through the noisy channel, and
feeds any received measurements to the Unscented Kalman Filter.

## Filter Architecture

The primary estimator is a **6-state Unscented Kalman Filter** (UKF):

| Index | State | Description |
|-------|-------|-------------|
| 0 | px | Position x (metres) |
| 1 | py | Position y (metres) |
| 2 | d  | Depth (metres, positive down) |
| 3 | theta | Heading (radians) |
| 4 | vx | Ground-frame velocity x (m/s) |
| 5 | vy | Ground-frame velocity y (m/s) |

**Process model:** Constant velocity with White Noise on Acceleration (WNOA).
Position evolves as `px += vx*dt`, velocities persist with coupled
position-velocity process noise.  Depth and heading have independent small
diffusion noise.

**Observations:**

```mermaid
flowchart TB
  subgraph process [Process Model]
    X0["x_k"] -->|"constant velocity + WNOA noise"| X1["x_{k+1}"]
  end
  subgraph obs [Observation Model]
    X1 --> Slant["h(x) = slant range to receiver"]
    X1 --> TDOA["h_tdoa(x) = r_front - r_back"]
    X1 --> Heading["pseudo: theta = atan2(vy, vx)"]
  end
```

1. **Slant range** — 3D distance from each modem (placed at body-frame
   offset along heading) to the ship receiver.  Depth is part of the state,
   avoiding noise amplification from slant-to-horizontal conversion.
2. **Paired TDOA** — when both modems fire simultaneously, the range
   differential `r_front - r_back` provides a heading-sensitive measurement
   with no motion contamination.
3. **Heading-from-velocity pseudo-measurement** — soft constraint
   `theta ≈ atan2(vy, vx)`, tightening at higher speeds.

### Simultaneous Broadcast Mode

When configured with `stagger_delay: 0`, both modems fire at the same
instant.  The receiver gets two ranges from the same AUV pose, enabling a
clean TDOA measurement:

```mermaid
flowchart TB
  subgraph broadcast [Broadcast Scheduling]
    A["Modem A fires at t"] --> C[Both in flight]
    B["Modem B fires at t"] --> C
  end
  subgraph propagation [Acoustic Channel]
    C -->|"slant/c delay"| D["Receiver gets r_front, r_back"]
  end
  subgraph filter [UKF Updates]
    D --> E["update(front, r_front)"]
    D --> G["update_tdoa(r_front - r_back)"]
  end
  G -->|"constrains theta"| H["State: px, py, d, theta, vx, vy"]
  E -->|"constrains position"| H
```

To avoid information double-counting, only one individual range update
(not both) is processed alongside the TDOA for each simultaneous pair.

## Noise Pipeline

```mermaid
flowchart LR
  TrueRange["True Slant Range"] --> SOS["SoS Bias"]
  SOS --> Gauss["Gaussian Noise"]
  Gauss --> Drop{"Packet Drop?"}
  Drop -->|"yes"| Lost[Lost]
  Drop -->|"no"| Outlier{"Outlier?"}
  Outlier -->|"yes"| BigNoise["+ N(0, 50m)"]
  Outlier -->|"no"| Meas["Measured Range"]
  BigNoise --> Meas
```

| Source | Parameter | Default | Effect |
|--------|-----------|---------|--------|
| Range noise | `range_noise_std` | 0.3 m | Gaussian on slant range |
| Depth sensor | `depth_noise_std` | 2.0 m | Gaussian on reported depth |
| Speed-of-sound bias | `sos_bias` | 0.0 m/s | Multiplicative range error |
| Packet drops | `packet_drop_prob` | 0.05 | 5% of measurements lost |
| Outliers | `outlier_prob` / `outlier_scale` | 0.02 / 50 m | Large random errors |

Propagation delay is modelled: messages stay in-flight for `slant_range / c`
seconds before the receiver can process them.

## Repository Structure

```
whoi_acoustic_positioning/
├── whoi_ap/                    Core library (importable package)
│   ├── acoustics.py            Acoustic channel model
│   ├── config_loader.py        YAML config resolution
│   ├── estimator.py            EKF, PF, UnicycleEKF, UnicycleUKF, UnicyclePF
│   └── vehicle.py              Vehicle/Ship dynamics, scripted trajectories
├── scripts/                    Runnable entry points
│   ├── sim.py                  Interactive Pygame simulation
│   ├── analyze.py              Headless analysis with matplotlib
│   ├── test_ekf.py             Convergence test suite
│   └── tune_ukf.py             Automated UKF tuning (differential evolution)
├── config/                     All YAML configuration
│   ├── filter_params/          Filter tuning per receiver setup
│   │   ├── sentry_1rx.yaml     1 receiver, staggered 30s (tuned)
│   │   ├── sentry_1rx_simul.yaml  1 receiver, simultaneous 5s
│   │   ├── sentry_2rx.yaml     2 receivers, 400m spacing (tuned)
│   │   ├── 1_receiver.yaml     Generic 1-receiver
│   │   └── 2_receivers.yaml    Generic 2-receiver
│   ├── vehicle_params/         Vehicle physical properties
│   │   ├── generic_auv.yaml    Default AUV + ship params
│   │   └── sentry.yaml         Sentry-specific params
│   └── sim_ui.yaml             Display / UI settings
├── docs/
│   └── ProjectOverview.md      WHOI context and meeting notes
├── LOGS.md                     Development journal (34 entries)
├── README.md
├── pyproject.toml
└── requirements.txt
```

## Configuration

All parameters are externalised into YAML files under `config/`.

**Switch receiver setup:**

```bash
python scripts/sim.py --vehicle sentry --filter sentry_1rx        # 1 receiver
python scripts/sim.py --vehicle sentry --filter sentry_2rx        # 2 receivers
python scripts/sim.py --vehicle sentry --filter sentry_1rx_simul  # simultaneous TDOA
```

**Key config knobs** in `config/filter_params/*.yaml`:

```yaml
channel:
  broadcast_interval: 30.0    # seconds between broadcast cycles
  stagger_delay: null          # null = auto-stagger, 0 = simultaneous

unicycle_ukf:
  accel_noise: 0.193           # WNOA acceleration intensity (m/s^2)
  turn_noise: 0.800            # heading diffusion (rad/sqrt(s))
  depth_noise: 0.072           # depth diffusion (m/sqrt(s))
  gate_sigma: 8.26             # innovation gate (sigma)
  tdoa_noise_scale: 1.0        # inflate TDOA noise (>1 softens constraint)
  mission_depth: 2500.0        # assumed operating depth (m)
```

## Usage

### Interactive Simulation

```bash
python3 scripts/sim.py
python3 scripts/sim.py --vehicle sentry --config sentry_1rx
```

The window is resizable.  Zoom with scroll wheel, pan with middle-drag.

| Key | Action |
|-----|--------|
| W / S | AUV speed (forward / brake) |
| A / D | AUV turn (left / right) |
| E / X | AUV depth (ascend / descend) |
| Arrow keys | Ship (Up/Down = speed, Left/Right = turn) |
| Scroll wheel | Zoom in/out |
| Middle-drag | Pan camera |
| R | Reset camera to auto-track |
| T | Cycle filter mode |
| F1 / F2 | Toggle AUV / Ship autopilot |
| +/- | Sim speed multiplier |
| Q / Escape | Quit (shows summary) |

### Automated Tuning

```bash
python3 scripts/tune_ukf.py                                    # full run
python3 scripts/tune_ukf.py --quick                             # smoke test
python3 scripts/tune_ukf.py --filter-config sentry_1rx_simul    # tune for TDOA
```

Uses `scipy.optimize.differential_evolution` over headless Monte Carlo
trials to find optimal UKF noise parameters.

### Headless Analysis

```bash
python scripts/analyze.py --compare              # EKF vs PF side-by-side
python scripts/analyze.py --filter PF --depth 1000
```

## Key Results

| Configuration | Receivers | Broadcast | UKF RMSE | Divergence |
|---------------|-----------|-----------|----------|------------|
| `sentry_2rx` | 2 (400 m spacing) | Stagger 30 s | **16 m** | 0% |
| `sentry_1rx` | 1 (center) | Stagger 30 s | **173 m** | 3% |
| `sentry_1rx_simul` | 1 (center) | Simultaneous 5 s | ~280 m | 85% div |

The 11x gap between 1-receiver and 2-receiver performance reflects a
**fundamental geometric limitation**: a single range sensor constrains
only the radial direction, leaving tangential motion unobservable.  Two
receivers break this symmetry.

Simultaneous TDOA broadcasts add heading information via the range
differential, but at 2500 m depth the heading signal (0.54 m) is
comparable to measurement noise (0.42 m per TDOA), limiting practical
benefit.  See `LOGS.md` Entry 33--34 for detailed analysis.

## Installation

```bash
pip install -e .            # editable install (recommended)
# or
pip install -r requirements.txt
```

Requires Python 3.10+.

## License

Research / educational use.
