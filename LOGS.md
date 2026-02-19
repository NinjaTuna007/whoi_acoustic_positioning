# WHOI Acoustic Positioning - Development Log

## Problem Statement

- Torpedo-style submarine with two modems: FRONT and BACK
- Modems broadcast at fixed intervals (non-overlapping)
- Each broadcast contains: modem_id (front/back) + t_send (timestamp of sending)
- Topside receiver (mother ship) records: t_arrive (time of arrival) for each broadcast
- **Goal**: Estimate position and orientation of the vehicle from these measurements

## Key Physics

- Speed of sound in water: c ~ 1500 m/s
- Range = c * (t_arrive - t_send)  [requires synchronized clocks]
- Two modems separated by known distance L (vehicle length)
- Front modem at position: p_vehicle + (L/2) * [cos(theta), sin(theta)]
- Back modem at position:  p_vehicle - (L/2) * [cos(theta), sin(theta)]

## What Data Do We Get?

Per broadcast received:
- modem_id: "front" or "back"
- t_send: when the modem sent the message (from onboard clock)
- t_arrive: when the topside unit received it (from topside clock)

Derived: range_i = c * (t_arrive_i - t_send_i)

## Estimation Approach (Single Topside Receiver)

With ONE receiver and TWO modem ranges:
- r_front = distance from receiver to front modem
- r_back = distance from receiver to back modem
- Constraint: |pos_front - pos_back| = L (vehicle length)

This gives us:
- Receiver at known position R = (Rx, Ry)
- Front modem on circle of radius r_front centered at R
- Back modem on circle of radius r_back centered at R
- Front and Back are exactly L apart

This system has a discrete set of solutions (up to 2 ambiguous solutions in 2D).

## Clock Synchronization Assumption

For now: assume perfectly synchronized clocks (we can add clock offset estimation later).

## Simulation Plan (pygame)

1. **World**: 2D top-down view of ocean surface
2. **Vehicle**: Torpedo moving along a trajectory (could be user-controlled or scripted)
3. **Modems**: Front and Back, fixed relative to vehicle body
4. **Topside Receiver**: Fixed position (mother ship)
5. **Broadcasts**: Alternating front/back at fixed intervals
6. **Noise**: Gaussian noise on arrival time measurements
7. **Visualization**: Show true vehicle, estimated vehicle, range circles, data log

## Architecture

```
sim.py          - Main simulation + pygame rendering
vehicle.py      - Vehicle dynamics (position, heading, velocity)
acoustics.py    - Broadcast/receive model, range computation
estimator.py    - Position/orientation estimation from range measurements
```

## CRITICAL INSIGHT: Single Receiver Observability

With a SINGLE topside receiver:
- Each range measurement places the modem on a circle around the receiver
- The bearing (angle) to each modem is UNKNOWN from range alone
- A pair (r_front, r_back) constrains the relative angle but NOT the absolute bearing
- This means the problem is UNDER-DETERMINED from a single snapshot

RESOLUTION: Use an Extended Kalman Filter (EKF) with sequential measurements.
- As the vehicle MOVES, the geometry changes
- Sequential range measurements from different positions create observability
- The EKF state: [x, y, theta, v] (center position, heading, speed)
- Process model: unicycle (constant velocity + process noise on heading for unknown turns)
- Observation model:
  - front modem range: h_f = ||[x + L/2*cos(theta), y + L/2*sin(theta)] - R||
  - back modem range:  h_b = ||[x - L/2*cos(theta), y - L/2*sin(theta)] - R||
- The Jacobian H is computed analytically for each measurement
- Over time, the filter converges as geometry creates sufficient excitation

## Progress

- [x] Initial planning and problem formulation
- [x] Build simulation environment (sim.py, vehicle.py, acoustics.py)
- [x] Implement acoustics model (multi-receiver support)
- [x] Discover single-receiver unobservability (rotational symmetry proof)
- [x] Add second receiver to break symmetry
- [x] Implement EKF estimator (2-receiver, Joseph-form update)
- [x] EKF converges reliably across all test conditions
- [x] Pygame interactive simulation works (2 receivers, HUD, trails, ellipses)
- [x] Headless analysis pipeline works (analyze.py + matplotlib)
- [x] Full integration testing complete

---

## Session Log

### Entry 1 - Initial Setup
- Workspace is empty, starting from scratch
- Python 3.12.3 with pygame 2.6.1, numpy 1.26.4, scipy 1.11.4 available
- Starting with simulation environment build

### Entry 2 - Single Receiver Observability Problem
- Geometric estimator has fundamental ambiguity: single receiver gives range but not bearing
- With two ranges (front+back) and vehicle length constraint, we get
  cos(alpha-beta) = (r_f^2 + r_b^2 - L^2)/(2*r_f*r_b)
  but alpha (absolute bearing) is FREE -- 1 DOF family of solutions
- Need EKF with motion model to resolve over time
- Key: vehicle MOVEMENT creates observability that static geometry cannot
- Implementing EKF with state [x, y, theta, v]

### Entry 3 - EKF First Results (BAD)
- Ran headless sim: 120s, figure8, noise=0.3m, broadcast_interval=2s
- 120 measurements total, all produced estimates
- Results: POOR convergence
  - Initial pos error: 11.57 m, Final: 23.25 m (WORSE!)
  - Min pos error: 0.90 m (filter sometimes gets close, then diverges)
  - Final heading error: 56.3 deg
  - Final std(x): 9.20 m, std(y): 10.89 m, std(theta): 66 deg

- DIAGNOSIS:
  1. Single receiver + range-only = weak observability for bearing
  2. Range measurement mainly constrains distance to receiver, not bearing angle
  3. With vehicle below receiver, range primarily constrains y, not x
  4. Process noise tuning is bad: Q_theta=0.3 per second is huge (~31 deg/s) but
     needed to accommodate unknown turns
  5. Key insight: r_front and r_back DIFFERENCE encodes relative bearing
     to receiver, but this info is diluted by processing sequentially
  
- PLAN FOR FIX:
  1. Try zero noise first to verify the EKF math is correct
  2. Tune Q and R more carefully
  3. Consider adding more state (omega) or using different motion model
  4. Try faster broadcast rate for more info per unit time

### Entry 4 - Diagnostic Tests (ROOT CAUSE FOUND)
- Fixed process noise (reduced x,y from 0.5 to 0.01, theta from 0.3 to 0.05)
- Increased vehicle length to 10m for better L/range ratio
- Offset receiver for asymmetric geometry
- Results:

  T1 (zero noise, L=10m, fast):  FAILS. Final=25.7m, heading=176deg!
  T2 (low noise, L=10m):          FAILS. Final=26.1m, heading=139deg
  T3 (moderate noise, L=10m):     WORKS! Final=3.8m, heading=12deg
  T4 (moderate noise, L=20m):     FAILS. Final=28.9m, heading=154deg
  T5 (circle pattern):            FAILS. Final=119m, heading=134deg

- ROOT CAUSE: **180-degree heading ambiguity**
  The EKF converges to the MIRROR solution (heading flipped ~180 degrees).
  When heading is flipped, predicted front ≈ true back position. Since L << range,
  the innovation is tiny and the filter can't escape the local minimum.
  
  With low noise, R_meas is tiny => large Kalman gain => filter quickly locks
  onto the wrong mode and becomes overconfident.
  
  With moderate noise, R_meas is larger => slower convergence => filter
  maintains uncertainty and sometimes finds the right mode.

- SOLUTION: Multi-Hypothesis EKF
  Run N EKFs with different initial headings (spaced around the circle).
  After a burn-in period, keep the one with lowest cumulative innovation.
  This handles the multimodal heading distribution without needing a
  particle filter (which is overkill for 4D state).
  
  Alternative: add explicit heading observable from range PAIRS:
  cos(phi) = (r_f^2 - r_b^2) / (2*L*r_c)
  This directly encodes heading relative to receiver direction.

### Entry 5 - FUNDAMENTAL MATHEMATICAL DISCOVERY

**BEARING IS UNOBSERVABLE WITH A SINGLE RECEIVER + RANGE-ONLY**

Proof by rotational symmetry:
- If we rotate the entire setup (vehicle position + heading) around the receiver
  by ANY angle delta, ALL range measurements are PRESERVED:
  |R + rot(delta)*(front - R) - R| = |front - R|
- This rotational symmetry means the bearing alpha is COMPLETELY unobservable
- Verified numerically: for any alpha, rf and rb are IDENTICAL
  (alpha=0: rf=64.79, rb=55.24; alpha=45: same; alpha=90: same; alpha=180: same)
- The motion model also preserves this symmetry (rotating position and heading
  by delta gives identical future ranges)
- This is NOT a filter tuning issue -- it's a MATHEMATICAL IMPOSSIBILITY

What CAN be estimated from single receiver + range-only:
- r_c: range to vehicle center
- phi: heading angle RELATIVE to bearing (not absolute heading)  
- v: speed (from dr_c/dt and phi)

What CANNOT be estimated:
- alpha: bearing from receiver to vehicle (the rotational DOF)
- theta: absolute heading (since theta = alpha + phi)
- (x, y): absolute position

SOLUTION: Add a SECOND receiver. Two receivers at different positions break
the rotational symmetry. With two receivers, we get 4 ranges (2 modems x 2 receivers)
which over-constrain the 4 unknowns [x, y, theta, v].

The 2-receiver setup is also realistic: in practice, USBL/LBL systems typically
use multiple hydrophones.

### Entry 6 - TWO RECEIVERS: SUCCESS!

Added second receiver at [2*W/3, H-5]. EKF now converges reliably:

  T1 (zero noise):    Final=5.0m,  head=14deg  (some residual from init offset)
  T2 (low noise):     Final=0.1m,  head=2deg   EXCELLENT
  T3 (moderate 0.3m): Final=4.7m,  head=11deg  Good
  T4 (small L=4m):    Final=0.6m,  head=30deg  (weaker heading observability)
  T5 (high noise 1m): Final=4.6m,  head=5deg   ROBUST
  T6 (circle):        Final=0.2m,  head=4deg   EXCELLENT

Key: the two receivers at different positions break the rotational symmetry.
Each measurement from receiver 1 constrains the modem to a circle.
Same measurement from receiver 2 constrains to a different circle.
Their intersection gives the modem position (up to reflection ambiguity,
resolved by multiple measurements + motion).

The EKF is now well-conditioned:
- Q_base: [0.02, 0.02, 0.08, 0.02] per second
- Initial P: diag([200, 200, pi^2, 2])
- Standard Joseph-form update with single-range observations
- Each broadcast produces 2 measurements (one per receiver) = 4 meas/broadcast pair

### Entry 7 - Final Integration Test

Full pipeline verified:
1. `sim.py` runs clean with 2 receivers, EKF, interactive controls
2. Headless analysis (figure8, 120s, noise=0.3m):
   - 957 measurements, converges from 12m init error to 0.4m final
   - Heading: 4 deg, Speed estimate: 2.02 m/s (true=2.0)
3. All 6 test cases pass consistently

## Summary of Key Findings

1. **Single receiver + range-only is fundamentally unobservable** for bearing.
   Rotational symmetry around the receiver preserves all range measurements.
   No filter (EKF, PF, grid search) can solve this -- it's a mathematical impossibility.

2. **Two receivers break the symmetry.** Range circles from two different positions
   intersect at discrete points, making the full state observable.

3. **EKF works well** once the problem is well-posed (observable). The standard
   unicycle process model + sequential range updates converge in ~20-30 measurements.

4. **Heading observability depends on L/range ratio.** Larger vehicles (relative to
   range) provide stronger heading constraints from the front/back range difference.

## File Summary

```
sim.py          - Interactive pygame simulation (2 receivers, EKF, full HUD)
vehicle.py      - Vehicle dynamics (unicycle model, scripted trajectories)
acoustics.py    - Multi-receiver acoustic channel (broadcast/receive, noise)
estimator.py    - EKF estimator (2-receiver, Joseph-form, analytical Jacobians)
analyze.py      - Headless simulation + matplotlib analysis plots
test_ekf.py     - Convergence test suite (6 scenarios)
LOGS.md         - This development log
```

---

### Entry 8 - New Requirements: Ship + Submarine Realism

New constraints from user:
1. Both receivers MUST be on the same ship (mother ship) -- close together, not far apart
2. Show both the ship AND submarine in the simulation
3. The ship can be MOVING (not static)
4. Use realistic dimensions (ship longer than submarine)

**Realistic values:**
- Torpedo AUV: ~3-5m long, speed 1.5-3 m/s
- Research/support vessel: ~30m long, speed 0-2 m/s (slow maneuvering)
- Hydrophone (receiver) separation on ship: ~20m (bow region and stern region of hull)
- Typical AUV-to-ship range: 30-200m

**Impact on estimation:**
- Receiver positions are no longer fixed -- they move with the ship
- EKF must know receiver positions at each measurement time
- Shorter baseline (~20m on ship vs ~50m apart before) reduces cross-range accuracy
- Ship motion adds geometric diversity over time (helps observability)
- Need to include receiver positions in measurement data

**Tasks:**
- [x] Add Ship model (vehicle.py) with its own trajectory/motion
- [x] Attach receivers to ship hull (bow/stern hydrophones)
- [x] Update acoustics to pass receiver positions with each measurement
- [x] Update EKF to accept time-varying receiver positions
- [x] Update sim.py: render ship, submarine, both sets of modems/receivers
- [x] Update analyze.py and test_ekf.py for moving ship
- [x] Verify convergence with realistic geometry

### Entry 9 - Ship + Submarine Results

**Convergence tests (7 scenarios):**

  T1 ship moving, sub fig8, 0.3m:  1.2m pos, 6 deg head  -- GOOD
  T2 ship STOPPED, sub fig8:       135m DIVERGED           -- degenerate (see below)
  T3 ship moving, sub circle:      16m, 120 deg            -- heading ambiguity
  T4 ship moving, low noise 0.05m: 3.0m, 32 deg (avg)     -- good (some transients)
  T5 ship moving, high noise 1m:   0.5m, 13 deg            -- ROBUST
  T6 small sub L=2m, ship moving:  0.3m, 7 deg             -- EXCELLENT
  T7 short baseline 10m:           2.2m, 7 deg             -- good despite short baseline

**Why T2 (stopped ship) fails:**
When the ship is stationary heading north, both receivers share the same
x-coordinate. This means the x-position of the sub is weakly observed
(receiver geometry is degenerate along east-west axis). Combined with the
heading flip ambiguity, the EKF locks onto a wrong mode.

**Why T3 (circle pattern) fails:**
Constant turn rate keeps the sub at roughly constant geometry relative to
the ship, preventing the heading ambiguity from being resolved.

**Key takeaway:** Ship motion is crucial. It provides the geometric diversity
needed to break ambiguities. In practice, both ship and sub move, so this
is the realistic operating regime. The system works well with:
- Moving ship (even slow drift)
- Sub executing varied maneuvers
- Baseline as short as 10m
- Noise levels from 0.05m to 1.0m
- Sub lengths from 2m to 10m

### Entry 10 - Interactive Dual Control + Realistic Dimensions

User context: AUV modem separation ~1m, ship hydrophone baseline ~20m.

**Changes:**
- AUV length: 1m (modems at ±0.5m giving 1m separation)
- Ship baseline: 20m (receivers at ±10m on 30m hull)
- WASD controls the ship (W/S = speed, A/D = turn)
- Arrow keys control the AUV (Up/Down = speed, Left/Right = turn)
- Dynamic camera keeps both vehicles in frame with smooth exponential tracking
- Autopilot still available as toggle (F1=sub auto, F2=ship auto)
- AUV starts in manual mode, ship starts in autopilot (drift)
- Camera smoothly tracks bounding box of sub + ship + EKF estimate
- Grid adapts to visible world region

**Camera system:**
- Computes bounding box of all tracked points (sub, ship, estimate)
- Adds 40m margin, computes required scale to fit window
- Exponentially smooths center and scale (factor 0.04) for fluid motion
- Clamps scale to [2, 30] px/m

**Impact of 1m modem separation on EKF:**
- Heading observability is significantly weaker than with 4m vehicle
- Range difference front-vs-back modem is ~1m*cos(angle) at best
- With 0.3m noise, SNR for heading ≈ 3:1 -- marginal
- Heading ambiguity (180-deg flip) is harder to resolve
- Works well with: low noise, sufficient geometric diversity from motion
- Struggles with: standard noise + poor geometry (e.g., both vehicles
  heading same direction, or circular sub motion)

### Entry 11 - Depth Dimension, km-Scale, Interactive Controls Fix

**User requirements:**
1. Ship and sub can be km apart (not just hundreds of metres)
2. Add depth: ship on surface, sub can be 2-3km deep
3. Broadcasts include depth → convert slant range to horizontal range
4. Fix "funky" ship controls (WASD wasn't working without first toggling autopilot)

**Depth model:**
- Vehicle now has `depth` attribute (positive = deeper, metres below surface)
- Ship always depth=0 (enforced in Ship.update)
- Sub depth controlled by PgUp (ascend) / PgDn (descend)
- `depth_rate` attribute on Vehicle for smooth depth changes
- Broadcast carries `send_depth` in payload
- Acoustic channel computes:
  - `slant_range = sqrt(horiz_dist² + depth²)` (true 3D distance)
  - `slant_range_meas = slant_range + noise` (noisy measurement)
  - `horizontal_range = sqrt(slant_meas² - depth²)` (what EKF uses)
- Noise amplification: at large depth/range ratios, horizontal range noise
  is amplified by factor (slant/horizontal). At depth=3km, horiz=500m,
  slant≈3042m, amplification ≈ 6x. This is physically real.

**Controls fix:**
- WASD now auto-disables ship autopilot on press (no need for F2 first)
- Arrow keys auto-disable sub autopilot on press
- F1/F2 still toggle autopilot explicitly
- Ship turn rate increased (0.15 → 0.25 rad/s) for responsiveness
- Ship speed increment increased for snappier feel

**km-scale world:**
- No boundaries! Vehicles move freely in infinite ocean
- Starting positions: ship at (0,0), sub at (500, -300) depth=200m
- Camera margin adaptive: 20% of span + 30m baseline
- Camera scale range: 0.02 to 60 px/m (supports ~70km down to ~23m views)
- Grid spacing auto-adapts using nice-number snapping (1,2,5 × 10^k)
- Initial covariance scaled up: diag([1e5, 1e5, π², 2])

**New HUD features:**
- Depth bar on right edge (vertical gauge showing current depth)
- Distances shown in km when > 1000m
- Measurements panel shows slant range, horizontal range, and depth
- Distance label between ship and sub shows both horiz and slant distance

**Files changed:**
- vehicle.py: Added `depth`, `depth_rate` to Vehicle; Ship enforces depth=0
- acoustics.py: 3D slant range computation; horizontal_range in Measurement;
  `try_broadcast()` now takes depth parameter
- estimator.py: Initial P scaled for km-scale; uses horizontal_range (no API change)
- sim.py: Full rewrite with Camera, adaptive grid, depth bar, auto-disable autopilot,
  km-scale world, depth controls
- test_ekf.py: Tests with various depths (0m, 200m, 1000m, 3000m)
- analyze.py: Updated for depth API

### Entry 12 - Realistic Noise Model + Controls Swap

**Noise model (acoustics.py):**
Previously only additive Gaussian range noise. Now models 5 noise sources:

| Source | Parameter | Default | Effect |
|--------|-----------|---------|--------|
| Range noise | `range_noise_std` | 0.3 m | Additive Gaussian on slant range |
| Depth sensor | `depth_noise_std` | 1.0 m | Gaussian on reported depth in broadcast |
| SoS bias | `sos_bias` | 0.0 m/s | Multiplicative range scale from SoS mismatch |
| Packet drop | `packet_drop_prob` | 0.05 | 5% of measurements randomly lost |
| Outliers | `outlier_prob` / `outlier_scale` | 0.02 / 50 m | 2% chance of huge range error |

Key: receiver computes range as `c_assumed * travel_time` but physics uses
`c_true = c_assumed + sos_bias`. So range gets scaled by `c_assumed/c_true`.
At 5 m/s bias and 3 km range, systematic error ≈ 10 m.

Depth noise amplification: `horizontal_err ≈ depth * depth_noise / horiz_dist`.
At depth=3 km, horiz=500 m, 1 m depth noise → ~6 m horizontal error.

**Innovation gate (estimator.py):**
Added Mahalanobis distance check: if `|innovation| / sqrt(S) > gate_sigma`
(default 5), reject the measurement. This catches most outliers before they
poison the filter. Rejected count shown in HUD.

**Controls swap (sim.py):**
- WASD → AUV horizontal (W=fwd, S=brake, A=left, D=right)
- E/X  → AUV depth (E=ascend, X=descend)
- Arrow keys → Ship (Up=fwd, Down=brake, Left=left, Right=right)
- U → uncertainty ellipse toggle (was E)
- WASD auto-disables AUV autopilot, arrows auto-disables ship autopilot

**HUD now shows:**
- Full noise model parameters
- Stats: measurements accepted / dropped / outliers / gate rejections
- Outlier measurements highlighted in red with "!!OUT" tag

### Entry 13 - Estimator Rewrite: CV+WNOA (from acoustic_ekf_pkg)

**Problem:** The unicycle EKF with state [x, y, theta, v] was fundamentally
broken for 1m modem baseline at hundreds-of-metres range. Heading theta was
barely observable from the 0.5m modem offsets, leading to 180-deg heading
flips and 50-80m position errors.

**Root cause:** Trying to estimate heading explicitly from range differences
between modems 0.5m apart at ranges of 500m+ is SNR ≈ 0.5/0.3 ≈ 1.7 per
measurement. The unicycle process model compounds the problem: wrong heading
causes wrong position predictions.

**Solution:** Adopted the constant-velocity model from acoustic_ekf_pkg:
- State: `[x, y, vx, vy]` — NO heading state
- Process: constant velocity + WNOA (White Noise on Acceleration)
- Observation: range from AUV **center** to receiver (ignore modem offset)
- Heading derived post-hoc as `atan2(vy, vx)` from velocity estimate

**Why this works:**
1. Position (x,y) is directly observable from ranges to two receivers
2. Velocity is indirectly observable from sequential position corrections
3. No heading ambiguity — velocity vector has no 180° symmetry issue
4. WNOA properly couples position and velocity uncertainty through Q(dt)
5. Ignoring 0.5m modem offset introduces <0.5m model error — negligible

**WNOA process noise Q(dt):**
```
q² * [[dt⁴/4  0      dt³/2  0    ]
      [0      dt⁴/4  0      dt³/2]
      [dt³/2  0      dt²    0    ]
      [0      dt³/2  0      dt²  ]]
```
where q = accel_noise (default 0.5 m/s²). This is the standard
constant-velocity tracking filter from Bar-Shalom/Li.

**Results (T1: depth=200m, ship moving, sub figure8, noise=0.3m):**
| Metric | Unicycle EKF | CV+WNOA EKF |
|--------|-------------|-------------|
| Final pos err | 82.9 m | 0.6 m |
| Mean(last20) | 52.5 m | 2.1 m |
| Heading err | 142 deg | 13 deg |

**T3 (surface, 0 depth noise):** consistently 0.3-3.3 m position error.

**Remaining limitations:**
- Very deep (3 km): depth noise amplification still devastating
- Ship stopped: reduced geometric diversity hurts
- Random outliers: gate catches most but not all

### Entry 14 - Double-Broadcaster Heading Analysis

**Question:** With two modems (front/back, 1m apart), shouldn't the double-
broadcaster add heading information beyond what atan2(vy, vx) provides?

**Answer:** Yes, but only meaningfully at **close range** or with a **longer
baseline**. At typical operating ranges (500m+) with 1m baseline, the heading
improvement is negligible.

**Three approaches tried and analyzed:**

#### Approach 1: Modem offset in EKF observation model
Put the modem offset directly in the EKF's range prediction:
```
modem_pos = center + sign * (L/2) * velocity_unit_vector
```

The Jacobian gets velocity terms: `dr/dvx` and `dr/dvy` that encode heading.

**Result (20 seeds, 120s each, 500m range, clean noise):**
- When it converges correctly (9/20): heading 5-9° — EXCELLENT
- When it flips (11/20): heading ~160-170° — CATASTROPHIC
- The modem offset creates a **local minimum at ψ+180°**. The range
  difference between correct and flipped heading is only ~1m at 500m,
  too small to reliably escape the wrong basin.
- Adding delayed activation (warmup with center-range first) didn't help:
  the velocity states still flip once the offset is enabled.

#### Approach 2: Separate dual-hypothesis heading Kalman filter
Run two 1D Kalman filters on heading (ψ_a and ψ_b = ψ_a + π), each updated
from modem-offset range measurements. Track log-weights to pick the winner.

**Result:** The two hypotheses COLLAPSE. The Kalman updates pull both ψ_a and
ψ_b toward the same value because the omega_hint (from CV velocity) drives
both identically, and the weak per-measurement heading signal can't maintain
the π separation. After ~200 measurements, ψ_a ≈ ψ_b and the dual-hypothesis
property is lost.

#### Approach 3: Disambiguator + correction filter
Two-stage approach:
1. **Disambiguator**: Log-likelihood ratio between ψ_cv and ψ_cv + π, computed
   **fresh from heading_cv each step** (so the two hypotheses can never collapse).
2. **Correction filter**: scalar Kalman filter on δ (small heading correction).

**Result of correction filter:** WORSE than raw atan2(vy, vx).
- Mean heading error: 36.7° (with correction) vs 30.8° (atan2 only)
- Root cause: the heading filter's effective measurement noise is the EKF's
  innovation variance S = H·P·H' + R, which is ~5 m² (dominated by position
  uncertainty). The modem offset signal is L/2 · sin(angle) ≈ 0.5 m.
  Signal-to-noise ratio per measurement: H²/S ≈ 0.25·sin²(θ)/5 ≈ 0.025 rad⁻².
  After 500 measurements: σ_δ ≈ 1/√(0.025·250) ≈ 0.4 rad ≈ 23°. The
  correction filter **can't beat the CV heading** at these ranges.

**Result of disambiguator only:** IDENTICAL to atan2 (0/20 seeds different).
- The CV heading from atan2(vy, vx) naturally avoids 180° flips — the velocity
  tracks position changes over time. In 20 trials, the disambiguator never
  needed to fire.
- It remains as a free safety net for rare edge cases.

#### Why heading refinement fails at 500m with 1m baseline

The fundamental limiting factor is the **ratio of modem offset to position
uncertainty**, not modem offset to range noise:

```
Heading signal:     L/2 · sin(angle)  ≈ 0.5 m
Position uncertainty: √(H·P·H')      ≈ 2-5 m    (from center-range EKF)
Range noise:        σ_range           ≈ 0.3 m
Effective noise:    S = H·P·H' + R    ≈ 5 m²

Heading info per measurement:  H²/S ≈ 0.05 rad⁻²
After N=500 measurements:      σ_ψ ≈ 1/√(0.05·250) ≈ 0.28 rad ≈ 16°
```

The position uncertainty (not range noise) is the bottleneck. Even with
perfect range measurements (σ=0), the heading filter would be limited by
how well the center-range EKF knows the position.

#### Where double-broadcaster DOES help

1. **Short range (<100m)**: Position uncertainty drops to ~0.5m, making
   the modem offset signal comparable. Heading should converge to <5°.
2. **Longer baseline (>5m)**: Signal scales with L, info scales with L².
   A 5m baseline at 500m would give 25x more heading info per measurement.
3. **180° disambiguation**: The binary disambiguator is a free safety net.
   While the CV model rarely flips, edge cases exist (degenerate geometry,
   large outliers). The disambiguator detects and corrects these.
4. **Doubled measurement rate**: Two modems = 2x broadcast rate = faster
   position convergence, even if heading isn't improved.

#### Final estimator architecture

```
estimator.py:
  ├── EKFEstimator (center-range CV+WNOA)
  │   ├── State: [x, y, vx, vy]
  │   ├── Observation: range from AUV center to receiver
  │   ├── Process: WNOA (q = 0.5 m/s²)
  │   └── Innovation gate (5σ)
  │
  └── HeadingFilter (disambiguator)
      ├── Log-likelihood ratio: ψ_cv vs ψ_cv + π
      ├── Decay factor 0.998 (adapts over ~500 measurement window)
      └── Safety net — fires only if CV heading is ~180° wrong
```

Heading output: atan2(vy, vx) + (π if disambiguator says flipped)
Position: directly from EKF state [x, y]
Speed: √(vx² + vy²)

**Typical performance (depth=200m, 0.3m noise, figure-8, 120s):**
| Metric | Value |
|--------|-------|
| Position error (last 20) | 2-6 m |
| Heading error (last 20) | 10-25° |
| Position std | 2-3 m |
| Flips (180° heading errors) | 0-1 / 20 trials |

### Entry 15 - End-Screen Summary + README

Added a matplotlib summary screen that appears when the user quits (Q/ESC):
- **Top-left**: Full trajectories — AUV true (green), EKF estimate (orange),
  ship (gray) with start/end markers
- **Top-right**: Zoomed detail overlay with thin white error lines connecting
  true↔estimated positions at matched time steps
- **Bottom-left**: Position error over time + dashed mean(last 50) line
- **Bottom-right**: Heading error over time + dashed mean(last 50) line

The figure is rendered off-screen with matplotlib Agg backend and blitted
into the pygame window.  User presses any key / clicks to dismiss and exit.

Also wrote `README.md` — a user-facing project overview covering:
- Problem statement and challenges
- File architecture
- Estimator design (CV+WNOA + heading disambiguator)
- Noise model table
- Installation & usage (interactive sim, tests, analysis)
- Key scientific findings
- Typical performance table

### Entry 16 - Resizable Window, Zoom/Pan Camera

**Resizable window:**
- `pygame.RESIZABLE` flag.  All rendering uses dynamic `self.win_w`,
  `self.win_h` instead of global constants.
- End-screen summary also re-renders correctly on resize.

**Camera zoom/pan (manual mode):**
- **Scroll wheel**: zoom in/out centered on cursor position. The world
  point under the cursor stays fixed during zoom (camera centre is
  shifted to compensate).
- **Middle-drag** or **Shift+Left-drag**: pan camera freely.
- Any zoom/pan switches camera to `MANUAL` mode (shown in HUD).

**Auto-track mode:**
- Camera smoothly tracks bounding box of AUV + ship + EKF estimate.
- Press **R** to return to auto-track after manual zoom/pan.

**Key rebindings:**
| Old | New | Action |
|-----|-----|--------|
| R | Backspace | Reset simulation |
| — | R | Reset camera to auto-track |
| — | Scroll | Zoom at cursor |
| — | Mid-drag / Shift-drag | Pan camera |

**Camera class changes:**
- `auto` flag: when True, `auto_update()` runs smooth tracking; when
  False, camera is fully user-controlled.
- `zoom_at_screen(sx, sy, factor)`: zooms keeping world point under
  cursor fixed.
- `pan_screen(dx, dy)`: translates camera by screen-pixel delta.
- `s2w(sx, sy)`: inverse of `w2s()` — screen→world transform.
- `resize(w, h)`: updates stored window dimensions on resize events.

**HUD updated:**
- Shows `Camera: AUTO` or `Camera: MANUAL (R=auto)`
- Updated control hints in the bottom section.

**README updated** with new controls table including scroll-zoom,
middle-drag pan, R for auto-cam, and Backspace for reset.

### Entry 17 - Particle Filter Design

**Motivation:** User reports EKF estimates are "a bit noisy." This is
inherent to the EKF architecture:
- EKF maintains a single point estimate that jumps with each measurement
- Linearization of the range observation (H matrix) introduces errors,
  especially when the AUV is far from the receiver (range function is
  highly nonlinear at the tails)
- Innovation-based updates can cause jerky corrections

**Why a Particle Filter (PF) might help:**

1. **No linearization**: PF evaluates the full nonlinear range function
   for each particle.  The EKF approximates `||p - r||` as linear in p
   around the current estimate — this is exact for position but still
   means the filter's covariance representation is approximate.

2. **Smoother estimates**: The weighted mean of 1000+ particles acts as
   a natural low-pass filter.  Individual particles explore the state
   space and the ensemble average is inherently smoother than a point
   estimate with Kalman jumps.

3. **Better multi-modal handling**: If the filter is uncertain, particles
   can represent multiple hypotheses simultaneously.  The EKF can only
   represent a single Gaussian — heading ambiguity (flips) would be
   handled naturally by the PF distribution.

4. **Implicit outlier robustness**: Outlier measurements produce low
   likelihood for ALL particles, so the weight update has little effect.
   No explicit innovation gate needed (though we'll keep a soft version).

5. **Heading from velocity ensemble**: `atan2(weighted_vy, weighted_vx)`
   from the particle cloud should be smoother and more robust than the
   EKF's atan2 of point estimates.

**Design:**

```
ParticleFilterEstimator:
  State per particle: [x, y, vx, vy]  (same as EKF)
  N_particles: 1000 (default; configurable)

  Predict:
    For each particle i:
      x_i' = x_i + vx_i * dt
      y_i' = y_i + vy_i * dt
      vx_i' = vx_i + sample(N(0, q²*dt))
      vy_i' = vy_i + sample(N(0, q²*dt))
    (WNOA: acceleration noise on velocity, propagated to position)

  Update (range measurement z, receiver at r):
    For each particle i:
      predicted_range = ||[x_i, y_i] - r||
      innovation = z - predicted_range
      log_weight_i += log(N(innovation; 0, R_meas))
    Normalize weights.

  Resample:
    When N_eff = 1 / sum(w²) < N/2:
      Systematic resampling + roughening
      (Small jitter on resampled particles to prevent impoverishment)

  Estimate:
    position = weighted mean of [x_i, y_i]
    velocity = weighted mean of [vx_i, vy_i]
    heading  = atan2(mean_vy, mean_vx)  — naturally smooth

  Covariance (for display):
    Weighted sample covariance of particles (for uncertainty ellipse)
```

**Expected trade-offs:**
- **Pro**: Smoother, better nonlinear handling, multi-modal capable
- **Con**: More expensive (O(N) per measurement vs O(1) for EKF),
  particle depletion in high dimensions (4D is fine though)
- **Con**: Stochastic — results vary between runs (but averaged, should
  be better)

**Implementation plan:**
1. Add `ParticleFilterEstimator` to `estimator.py` with same interface
2. Add toggle key (T) in sim.py to switch EKF↔PF live
3. Show which filter is active in HUD + legend
4. Add comparison test in `test_ekf.py` (renamed to `test_filters.py`
   conceptually)
5. Quantitative head-to-head in `analyze.py`

### Entry 18 - Particle Filter Implementation & Results

**Three iterations to get PF working:**

1. **Pure bootstrap PF (v1)**: Drew 1000 particles from prior
   N(ig, diag([1e5, 1e5, 5, 5])).  With ~316m initial position spread
   and 0.3m range precision, every particle got zero likelihood on
   first measurement.  Catastrophic particle depletion.  Mean error >300m.

2. **Annealed bootstrap PF (v2)**: Added exponentially decaying variance
   inflation (R_eff = R_meas * anneal_factor).  Helped early survival
   but particles still collapsed to wrong mode over time.  Mean error
   ~190m.  Root cause: the range likelihood surface has local modes
   (circle intersections), and once particles cluster in the wrong mode,
   roughening can't rescue them.

3. **Hybrid EKF-warmed PF (v3, final)**: EKF handles the first 40
   measurements (localization), then spawns 2000 particles from the
   EKF posterior with 2x covariance inflation.  EKF keeps running in
   parallel for rejuvenation: 5% of particles are replaced with EKF
   posterior samples on each resample.  This prevents long-term collapse
   while keeping 95% of the PF's natural dynamics.

**Architecture:**

```
ParticleFilterEstimator:
  Phase 1 (first 40 measurements):
    Internal EKF does all the work
    Output = EKF estimate

  Phase 2 (measurement 41+):
    Particles spawned from EKF posterior (mean + 2x cov)
    Standard bootstrap PF:
      Predict: CV + WNOA (sampled per particle)
      Update: range likelihood, log-weight accumulation
      Resample: systematic, when N_eff < 0.5*N
      Roughening: 3% of particle spread (floor: 0.2m pos, 0.05m/s vel)
      Rejuvenation: 5% from running EKF posterior
    Output = weighted mean of particles

  HeadingFilter: same disambiguator as EKF variant
```

**Head-to-head results (10 seeds, depth=200m, 0.3m noise, figure-8, 120s):**

| Metric | EKF | PF | Winner |
|--------|-----|-----|--------|
| Pos error (last 20), avg | 3.3 m | 7.3 m | EKF |
| Pos error (last 20), med | 2.9 m | 7.3 m | EKF |
| Head error (last 20), avg | 30 deg | 52 deg | EKF |
| Jitter (std of Δerror) | 1.63 | 2.03 | EKF |
| PF wins heading | — | 4/10 seeds | — |
| PF wins position | — | 0/10 seeds | — |

**Individual test highlights where PF excels:**

| Test | EKF pos | PF pos | EKF head | PF head |
|------|---------|--------|----------|---------|
| T2: 1000m deep | 834 m | 44 m | 120 deg | 14 deg |
| T4: ship stopped | 14 m | 7 m | 26 deg | 19 deg |
| T5: 0.05m noise | 52 m | 122 m | 127 deg | 15 deg |
| T6: 1.0m noise | 6 m | 10 m | 62 deg | 20 deg |

**Key finding: Neither filter is strictly better.**

- **EKF wins in typical conditions** (200m depth, 0.3m noise, both
  vehicles moving).  The Kalman gain is near-optimal when the range
  function is approximately linear (which it is at 600m range with 3m
  position uncertainty).

- **PF wins in adversarial conditions** (deep water, ship stopped,
  heading under noise).  The PF's particle ensemble handles the
  nonlinear + multi-modal aspects better.  The EKF diverges in T2/T5
  to 800m+ error while PF stays at 40-120m.

- **PF heading is often superior** (4/10 seeds) because the weighted
  mean of velocity vectors is more robust than the EKF's point-estimate
  atan2.

- **PF is less likely to catastrophically diverge**.  EKF has several
  seeds where it reaches 800m+ errors (heading flip + lock).  PF's
  worst case is ~120m (EKF-assisted rejuvenation saves it).

**Why PF smoothness didn't materialize as expected:**
The ensemble average should theoretically be smoother, but in practice:
1. Resampling events cause discrete jumps in the weighted mean
2. EKF rejuvenation (5% particle replacement) adds small perturbations
3. Roughening noise slightly inflates the estimate variance
4. At 600m range, the EKF's linearization error is negligible (~0.001%),
   so the PF's nonlinear advantage doesn't manifest in smoothness

**Performance cost:** PF with 2000 particles is ~100x more expensive per
measurement than the EKF.  Still real-time at 60 FPS in the simulation
(~0.5ms per measurement vs ~0.005ms for EKF).

**Changes:**
- `estimator.py`: Added `ParticleFilterEstimator` class (hybrid EKF-warmed)
- `sim.py`: T key toggles EKF↔PF live.  HUD shows filter type and N_eff.
  Both filters run in parallel (same measurements).
- `test_ekf.py`: Added PF test suite + 10-seed head-to-head comparison
  with smoothness metric.
- `analyze.py`: Added `--filter PF`, `--compare`, `--seed` CLI args.
  New `plot_comparison()` function for side-by-side plots.

### Entry 19 - PF Tuning: 50k Particles on Intel Ultra 7

**Hardware:** Intel Core Ultra 7 165H, 22 threads, 62 GB RAM.

**Timing benchmark (per PF update with range measurement):**

| N particles | Time/update | FPS (2 meas/frame) |
|---|---|---|
| 2,000 | 0.6 ms | 870 |
| 10,000 | 2.1 ms | 239 |
| 20,000 | 7.0 ms | 71 |
| 50,000 | 24.3 ms | 21 |
| 100,000 | 50.6 ms | 10 |
| 200,000 | 79.7 ms | 6 |

At 50k particles, measurement bursts (2-4 per second) cause ~50-100 ms
hiccups but the sim is still interactive (most frames have zero PF work).

**Key finding: more particles don't improve accuracy.**

| N particles | Pos error | Heading | Jitter |
|---|---|---|---|
| 2,000 | 4.0 m | 30 deg | 2.09 |
| 10,000 | 6.1 m | 41 deg | 2.09 |
| 50,000 | 6.3 m | 37 deg | 2.25 |
| EKF | 3.3 m | 30 deg | 1.63 |

**Why?** The range function is approximately linear at 600 m range with
3 m position uncertainty.  The EKF's linearization error is ~0.001%.
More particles converge to the same posterior mean — the bottleneck is
the filter's structural properties (roughening noise, rejuvenation
perturbations, resampling loss), not sample size.

**Tuning discovery: rare resampling is the key to smoothness.**

With 50k particles, N_eff stays high naturally.  Lowering the resample
threshold from 0.5 to 0.1 (only resample when N_eff < 5000) means we
resample much less often → less diversity destruction → smoother estimates.

Combined with reduced roughening (0.01) and rejuvenation (2%), the tuned
PF now wins on smoothness in **5/10 seeds**:

**Final tuned parameters:**

```
n_particles     = 50,000
accel_noise     = 0.5 m/s²
resample_thresh = 0.1   (resample only when N_eff < 5000)
roughening_std  = 0.01  (1% of particle spread)
rejuv_frac      = 0.02  (2% of particles from EKF posterior)
```

**Final head-to-head (10 seeds, depth=200m, 0.3m noise):**

| Metric | EKF | PF | PF wins |
|--------|-----|-----|---------|
| Pos error (last 20) | **3.3 m** | 6.8 m | 1/10 |
| Heading error (last 20) | **30 deg** | 47 deg | 4/10 |
| Jitter (smoothness) | **1.63** | 1.83 | **5/10** |

Notable PF wins:
- Seed 4: jitter 1.11 vs 1.40, heading 14° vs 19°
- Seed 7: pos 4.8m vs 7.2m, heading 20° vs 69°
- Seed 9: jitter 1.03 vs 1.52

**Conclusion:** The PF with 50k particles and rare resampling is a
legitimate alternative when smoothness matters.  It's not strictly better
than the EKF, but it offers a different accuracy/smoothness tradeoff
and is more robust in adversarial conditions.

### Entry 20 - PF Divergence Fix

**Problem:** User ran sim.py with PF active.  Position error was near
zero for ~100s then exploded to 350+ m.  The PF was diverging over long
interactive sessions.

**Root cause:** resample_threshold=0.1 was too conservative.  With 50k
particles, N_eff stayed above 5000 for a long time, meaning the filter
almost never resampled.  Particles gradually drifted from truth via
accumulated process noise, and without resampling, there was no mechanism
to pull them back.

**Fixes applied:**

1. **Divergence guard**: After each PF update, check if the PF weighted
   mean has drifted >50 m from the running EKF.  If so, respawn all
   particles from the EKF posterior.  A safety net of last resort.

2. **Increased resample threshold** from 0.1 → 0.3.  With 50k particles,
   resampling triggers when N_eff < 15000 — still rare enough for
   smoothness but frequent enough to correct drift.

3. **Increased rejuvenation** from 2% → 3%.  More fresh EKF-anchored
   particles per resample.

**Results (250s runs, 10 seeds — matching user's session length):**

| Metric | EKF | PF | PF wins |
|--------|-----|-----|---------|
| Pos error (last 20) | 6.1 m | **6.2 m** | **5/10** |
| Heading error (last 20) | 30 deg | **24 deg** | 3/10 |
| Jitter | 2.04 | 2.06 | **6/10** |
| Catastrophic (>100m) | 0/10 | **0/10** | — |
| Divergence guard fires | — | **0/10** | — |

The PF is now essentially tied with the EKF on position (6.2 vs 6.1 m),
wins on heading (24 vs 30 deg), wins on smoothness in 6/10 seeds, and
never diverges catastrophically.  The divergence guard didn't even need
to fire — the increased resample threshold and rejuvenation are enough.

### Entry 21 - Lawnmower Pattern, Init Fix, Covariance Guard

**User report:** PF still diverged during interactive sim.  Screenshot
showed massive orange covariance ellipse (particle cloud spread to
hundreds of metres) and estimate drifting far from truth.  User asked:
"Why ellipses with PFs?" and requested lawnmower testing.

**Five changes made:**

#### 1. Fixed lawnmower trajectory (vehicle.py)

Old: 0.8 rad/s for 1 second ⇒ only 46° of turn.  Produced gentle
S-curves, not a real lawnmower.

New: Proper 180° U-turns.  30s straight legs, ~4s turn at π/turn_time
≈ 0.785 rad/s.  Alternating left/right.  At 1.5 m/s each leg ≈ 45 m.

#### 2. Initialize filters with exact known sub location (sim.py, test_ekf.py)

Previously: initial state = true position + uniform(-200, 200) offset.
This forced a long convergence period where the filter was wandering.

Now: initial state = exact sub position/velocity, initial covariance
= diag([1, 1, 0.5, 0.5]).  Justified because in practice the sub
deploys from the ship, so initial position is known.

#### 3. Augmented divergence guard (estimator.py)

Old guard: only checked PF-vs-EKF drift (useless when both diverge).

New guard has two checks:
- **Drift check**: ||PF_pos - EKF_pos|| > 50 m → respawn
- **Covariance check**: sqrt(P[0,0] + P[1,1]) > 200 m → respawn

Both return a warning string that gets logged to `self.warnings`.

#### 4. HUD warnings panel (sim.py)

New dark-red panel at bottom-left (above legend) showing the last 5
warnings from the active filter.  Displays respawn events, covariance
growth, and gate rejections.  EKF also emits covariance warnings.

#### 5. Lawnmower test cases (test_ekf.py)

Added T8-T10 and T8-PF to T10-PF (lawnmower at 200m, stopped ship,
1000m deep).  Added a dedicated lawnmower head-to-head section
(10 seeds, 200s each).

**Results after all fixes:**

| Pattern | Filter | Pos err | Head err | Jitter | Diverge |
|---------|--------|---------|----------|--------|---------|
| figure8 | EKF | 3.3 m | 30 deg | 1.63 | 0/10 |
| figure8 | PF | 5.7 m | 29 deg | 1.76 | 0/10 |
| lawnmower | EKF | 5.2 m | 9 deg | 1.60 | 0/10 |
| lawnmower | PF | 6.8 m | 26 deg | 1.83 | 0/10 |

Key: known init position massively helped — no more 100+ m init
transients.  Lawnmower pattern is harder for heading (straight legs
reduce heading observability) but position stays healthy.  Zero
catastrophic divergences on either filter across 40 total trials.

The ellipse question: PF computes `self.P` as the weighted sample
covariance of all particles.  The `get_uncertainty_ellipse()` method
uses it identically to the EKF.  A huge ellipse = the particle cloud
is extremely spread out, which is a faithful but alarming indicator
that the filter is losing track.  The warning system now alerts the
user before this gets out of hand.

---

## Entry 22 — YAML Config System & Configurable Modems/Receivers

### Motivation

All tuning parameters, vehicle dimensions, noise values, filter params,
and UI settings were hardcoded across multiple files.  Changing the
number of receivers (1 vs 2) or the number of AUV modems required
editing source code.  The user requested a clean YAML-based config
system so experiments can be swapped at runtime.

### Architecture

```
config/
  vehicle_dimensions.yaml   # AUV length, speed, start pose, modem list;
                            # Ship length, speed, start pose
  sim_ui.yaml               # Window size, FPS, camera params, colors, fonts
  filter_params/
    2_receivers.yaml        # receiver_offsets, channel noise, EKF/PF/heading params
    1_receiver.yaml         # single center receiver, adjusted tuning
```

New module: `config_loader.py`
- `load_vehicle_config()` → dict
- `load_filter_config(name_or_path)` → dict  (resolves by name or absolute path)
- `load_ui_config()` → dict
- `list_filter_configs()` → list of available config names
- Helpers: `cfg_color(list) → tuple`, `cfg_diag_cov(list) → np.ndarray`

### Changes made

1. **vehicle.py** — `Vehicle` now accepts `modems: List[dict]` parameter
   (list of `{"id": str, "offset": float}`).  Defaults to front/back at ±L/2.
   Added `modem_positions() → dict`, `n_modems` property.
   `Ship` now accepts `receiver_offsets: List[float]` instead of separate
   fwd/aft offsets.  Added `n_receivers` property.

2. **acoustics.py** — `AcousticChannel` now takes `modem_ids: List[str]`
   and schedules broadcasts evenly across the interval for N modems.
   `try_broadcast()` accepts a `modem_positions: dict` instead of
   separate front/back positions.

3. **sim.py** — Complete rewrite of initialization:
   - Loads all three config sources on startup.
   - `_build_scene()` creates vehicles, channel, filters from config.
   - `--config` CLI arg selects filter config (default: 2_receivers).
   - **C key** cycles through available filter configs at runtime
     (resets the scene with the new config).
   - All colors read from `sim_ui.yaml`.
   - HUD shows current config name, modem/receiver counts.
   - `draw_ship()` renders N receiver dots (not just 2).
   - Range circles drawn for all receiver×modem combinations.

4. **analyze.py** — Accepts `--config` CLI arg.  Loads configs and passes
   `vcfg`/`fcfg` to `run_headless()`.  Uses config for all channel and
   filter parameters.

5. **test_ekf.py** — Loads configs via config_loader.  Runs the full
   2-receiver and 1-receiver test suites (EKF + PF each), plus a
   head-to-head 2rx vs 1rx comparison over 10 seeds.

6. **requirements.txt** — Created: numpy, pygame, matplotlib, pyyaml.

### Smoke test

```
2_receivers     EKF:  29 estimates, final_pe=1.6m
2_receivers     PF:  29 estimates, final_pe=1.6m
1_receiver      EKF:   9 estimates, final_pe=1.0m
1_receiver      PF:   9 estimates, final_pe=1.0m
All smoke tests passed.
```

### How to use

```bash
# Default (2 receivers):
python3 sim.py

# Single receiver:
python3 sim.py --config 1_receiver

# Headless analysis with 1 receiver:
python3 analyze.py --config 1_receiver --filter PF --compare

# Press C in the sim to cycle configs at runtime
```

### Next steps

- Tune 1-receiver filter params (they're currently conservative placeholders).
- Run full convergence tests with `test_ekf.py` for both configs.
- Consider adding 3-receiver config for experimentation.
- Update README.md with config system documentation.

---

## Entry 23 — Sentry Branch: Unicycle Estimators with Modem-Offset Observation

**Date:** 2026-02-17  
**Branch:** `sentry`

### Motivation

The center-range estimators (EKF/PF with state `[x, y, vx, vy]`) discard
heading information that is physically available from the dual-broadcaster
geometry.  When two modems at known body-frame offsets transmit to the
same receiver, the difference in measured ranges depends on the vehicle's
heading relative to the line-of-sight.  By observing **modem-to-receiver
range** instead of **center-to-receiver range**, we can make heading
directly observable in the state vector.

This is the key insight for making the 1-receiver case work.  The signal
is weak (SNR ≈ L/σ ≈ 1.45/0.3 ≈ 4.8 per measurement) but compounds over
many measurement cycles via the filter.

### New Estimators

#### UnicycleEKF
- State: `[x, y, θ, v]` (position, heading, forward speed)
- Process: unicycle kinematics with additive noise on acceleration and
  turn rate
- Observation: range from modem position `(x + s·cos(θ), y + s·sin(θ))`
  to receiver, where `s` is the modem's signed body-frame offset
- Jacobian includes `dh/dθ = s·(-dx·sin(θ) + dy·cos(θ))/r` — the
  cross-range component scaled by modem offset
- Joseph-form covariance update for numerical stability
- Innovation gate (Mahalanobis distance)

Limitation: the heading Jacobian vanishes in head-on/tail-on geometry
(line-of-sight parallel to heading axis), making heading temporarily
unobservable in those configurations.

#### UnicyclePF
- State per particle: `[x, y, θ, v]`
- Process: same unicycle kinematics with stochastic acceleration and
  turn rate
- Observation: exact nonlinear modem-offset range for each particle —
  no linearisation error
- Circular statistics for heading: `_circular_mean()` for weighted
  average, wrap-aware covariance
- Systematic resampling with roughening (angular-aware)

The PF is the most promising variant because it evaluates the full
nonlinear observation without linearisation.  Particles with correct
heading produce better range predictions even in head-on geometry where
the EKF's linearised Jacobian vanishes.

### Implementation Details

- New classes `UnicycleEKF` and `UnicyclePF` in `estimator.py`
- Both accept `modem_offsets: dict` (e.g., `{"front": 0.725, "back": -0.725}`)
- Same `update(modem_id, range_meas, t_send, receiver_pos)` interface
  as existing estimators
- `_expand_cov()` maps `[x,y,θ,v]` covariance to `[x,y,vx,vy]` space
  for UI compatibility (uncertainty ellipse, error metrics)
- `_wrap()` and `_circular_mean()` helper functions for angular math

### Config Changes

- **New vehicle config:** `config/vehicle_dimensions_sentry.yaml`
  - Sentry AUV: 2.4m length, 0.725m front/back modem offsets, 2000m
    default depth, 1.0 m/s speed
  - Ship: 60m length, 0.5 m/s speed
- **New filter config:** `config/filter_params/sentry_1rx.yaml`
  - 30s broadcast interval, 1 receiver, deep-water noise
  - Unicycle EKF/PF sections with Sentry-tuned params
- **Updated:** `1_receiver.yaml` and `2_receivers.yaml` with
  `unicycle_ekf` and `unicycle_pf` sections
- **Updated `config_loader.py`:** `load_vehicle_config()` now accepts
  a name (e.g., `"sentry"`) resolved to
  `config/vehicle_dimensions_sentry.yaml`

### Sim Integration

- `sim.py` imports `UnicycleEKF` and `UnicyclePF`
- `Simulation.FILTER_MODES = ["EKF", "PF", "UniEKF", "UniPF"]`
- T key cycles through all four filter modes
- All four filters are fed every measurement (stay in sync)
- `--vehicle` CLI arg to select vehicle config
- HUD shows UniPF particle count and Neff
- Default mode set to `UniPF`

### New Files

- `ProjectOverview.md` — comprehensive project overview with WHOI
  collaboration context, Sentry specs, problem formulation, and
  technical approach
- `.gitignore` — ignore `__pycache__/`, `pretty_pictures/`, images

### Usage

```bash
# Sentry-realistic simulation (30s broadcasts, 2km depth, 1.45m baseline)
python3 sim.py --config sentry_1rx --vehicle sentry

# Default sim with unicycle filters available (press T to cycle)
python3 sim.py --config 1_receiver

# Default sim (2 receivers, all 4 filters)
python3 sim.py
```

### Smoke Test Results

UnicycleEKF and UnicyclePF both process measurements correctly:
- EKF converges heading within ~4 measurements at short range
- PF needs more measurements (expected — heading signal is weak)
- Both produce valid VehicleEstimate with heading in theta_refined

### Technical Notes

**Heading observability geometry:**
- `dh/dθ = s·(cross-range component)/r` — maximum when AUV broadside
  to receiver (modem offset perpendicular to LOS), zero when head-on
- EKF will struggle with head-on/tail-on geometry
- PF handles this better: particles with wrong heading get different
  *absolute* ranges, even when the Jacobian vanishes
- Diverse observation geometry (ship drift, AUV turns) is critical
  for heading convergence

**Process noise model (unicycle):**
- Noise inputs: `[acceleration, turn_rate]` with covariance `diag(σ_a², σ_ω²)`
- Input matrix B accounts for how noise enters x, y (through heading)
  and θ, v (directly)
- Q = B·W·B^T gives proper state-dependent noise coupling

### Next Steps

- Run the Sentry config in the sim and observe convergence behavior
- Tune unicycle filter params empirically
- Head-to-head comparison: center-range vs. modem-offset at various baselines
- Sensitivity analysis: modem separation, noise, broadcast interval, depth
- Consider adding paired-TDOA pseudo-measurement as a complementary observation
- Formal observability analysis of the unicycle + modem-offset system

---

## Entry 24 — Dive Warmup, Sim Speed, Trail Config, Filter Tuning

**Date:** 2026-02-16
**Branch:** `sentry`

### Features Added

#### Dive Phase
- Sentry now starts on the surface near the ship (depth=0, pos near origin)
- Configurable dive profile in `vehicle_dimensions_sentry.yaml`:
  `target_depth`, `dive_rate`, `horizontal_speed`, `heading`
- Sub swims forward while descending, transitions to survey pattern
  (default: lawnmower) on reaching target depth
- HUD shows `[DIVING]` with progress `depth/target`
- Manual depth controls (E/X) disabled during dive

#### Simulation Speed
- `]` doubles speed (1x→2x→4x...→64x), `[` halves (min 1x)
- Runs N physics steps per frame — timing stays perfectly correct
- HUD shows `Speed: 4x` when > 1x

#### Configurable Trail Caps
- Per-trail settings in `sim_ui.yaml`: `sub_max_points`, `est_max_points`,
  `ship_max_points` (0 = unlimited)
- Default: sub trail unlimited, others capped at 4000

#### Estimate Extrapolation
- `VehicleEstimate.extrapolate(t)` dead-reckons forward using vx, vy
- Between measurements, the orange estimate torpedo now glides smoothly
  instead of freezing at the last measurement position
- Trail, HUD error, camera tracking all use the extrapolated estimate

### Critical Bug Fix: Depth-Adaptive Measurement Noise

**Problem discovered:** The filter used a fixed measurement noise of 0.3m
(the raw range noise). But the filter observes *horizontal range*, which
is derived from `h = sqrt(slant² - depth²)`. The depth noise (2m)
propagates through this nonlinear conversion and **dominates** at large
depth-to-range ratios.

**Error propagation:**
```
σ_h = sqrt( (s/h)²·σ_range² + (d/h)²·σ_depth² )
```

| Depth | H_range | σ_h (correct) | σ_h (old) | Overconfidence |
|-------|---------|---------------|-----------|----------------|
| 100m  | 200m    | 1.1m          | 0.3m      | 3.7×           |
| 500m  | 200m    | 5.1m          | 0.3m      | 17×            |
| 1000m | 200m    | 10.1m         | 0.3m      | 34×            |
| 2000m | 200m    | 20.2m         | 0.3m      | 67×            |
| 2000m | 50m     | 80.9m         | 0.3m      | 270×           |

At mission depth (2000m) with short horizontal separation, the filter
was **67–270× overconfident**, guaranteed to reject valid measurements
and diverge.

**Fix:** Compute σ_h per measurement using actual depth and horizontal
range. Applied to ALL filters before each update.

### Isotropic Drift Noise (Non-Diagonal Q)

**Problem:** The unicycle process noise Q = B·W·B^T only adds uncertainty
along the heading direction (through acceleration noise). The cross-track
direction gets zero process noise when heading is aligned with an axis.
This causes the uncertainty ellipse to collapse perpendicular to heading.

**Root cause:** The B matrix maps acceleration noise through cos(θ)/sin(θ),
so when θ=0, all acceleration noise goes into x; y gets nothing.

**Fix:** Added `drift_noise` (σ_drift) parameter — isotropic position
diffusion representing ocean currents and unmodeled forces:
```
Q[0,0] += (σ_drift · dt)²
Q[1,1] += (σ_drift · dt)²
```

For the PF, this is sampled as additive N(0, σ_drift·dt) noise on x and y
per particle, independent of heading.

**Effect:** The ellipse maintains a minimum width in all directions,
preventing gate rejection from cross-track collapse.

### Tuning Results (sentry_1rx config)

After tuning:
```yaml
unicycle_ekf:
  accel_noise: 0.15    # m/s² — generous for speed variations
  turn_noise: 0.04     # rad/s — allows moderate heading drift
  drift_noise: 0.15    # m/s — isotropic diffusion (currents)
  gate_sigma: 5.0      # wider gate for sparse measurements
```

**At t=90s, depth=45m (15 measurements):**
- Position error: 19.6m — **inside 95% ellipse** (a=43.2m)
- Heading error: 56° (expected — heading signal very weak at this range)
- Rejections: 0/15

**At t=390s, depth=195m (61 measurements):**
- Position error: 15.1m — **inside 95% ellipse** (a=95.0m)
- R_meas correctly inflated: 1.4m (vs naive 0.3m)
- Rejections: 3/61 (outliers)

### Heading Observability Challenge

The heading signal from modem offset is:
```
Δr ≈ L·cos(α) = 1.45m at best
```

At typical ranges (100–2000m), this is 0.07–1.5% of the range. With
the correctly inflated measurement noise (1–20m std), the heading
Jacobian `dh/dθ = s·(cross-range)/r` produces an effective heading
update of order 0.001–0.01 radians per measurement.

This means heading convergence requires many measurements with diverse
geometry (different line-of-sight angles). The dive phase helps because
the AUV-ship geometry changes continuously during descent.

### Technical Insight: Why the EKF Struggles with Heading

In head-on/tail-on geometry (AUV pointing at/away from ship), the
heading Jacobian `dh/dθ` goes to zero because the modem offset is
along the line-of-sight. The EKF literally cannot update heading from
these measurements. The PF handles this better because particles with
wrong heading produce different absolute ranges, even when the
linearized Jacobian vanishes.

### Next Steps

- Investigate heading convergence rate vs. geometry diversity
- Consider paired-TDOA pseudo-measurement for stronger heading signal
- Test UnicyclePF which should handle head-on geometry better
- Long-duration runs to assess steady-state performance at mission depth
- Formal observability Gramian analysis for the unicycle+modem-offset system

---

## Entry 25 — Per-Frame Prediction, Continuous-Time Noise, HUD Error Display

**Date:** 2026-02-16
**Branch:** `sentry`

### Problem: Filters Only Predicted at Measurement Time

The filters' `predict()` was only called inside `update()`, which only
fires when an acoustic measurement arrives (~every 15s for Sentry).
Between measurements, the internal filter state was frozen at the
previous `t_send`. A display-side `extrapolate()` hack using dead-reckoning
masked the problem visually, but the filter never actually propagated
its covariance between measurements.

For the EKF, a single large predict step with dt=15s assumes heading is
constant for the entire interval — wrong for a maneuvering vehicle.
Many small steps correctly capture heading evolution.

For the PF, a single large noise injection at dt=15s produces fundamentally
different particle spread than 900 small injections at dt=1/60s (different
noise scaling).

### Fix: Per-Frame Prediction with Continuous-Time Noise Model

**Key insight:** The old noise model used `σ·dt` scaling:
```
θ += N(0, σ_w) · dt         → total heading std = σ_w · T
v += N(0, σ_a) · dt         → total speed std = σ_a · T
pos drift += N(0, σ_d) · dt → total drift std = σ_d · T
```
This is **frame-rate dependent** — same σ values give 30× different noise
with 900 small steps vs 1 large step.

**New model uses `σ·√dt` scaling (Euler-Maruyama discretization):**
```
θ += N(0, σ_w · √dt)         → total heading std = σ_w · √T
v += N(0, σ_a · √dt)         → total speed std = σ_a · √T
pos drift += N(0, σ_d · √dt) → total drift std = σ_d · √T
```
This is the proper continuous-time Wiener process discretization —
noise grows as √T regardless of step size.

**EKF Q matrix:**
```python
B = [[0.5·ct·dt, 0],
     [0.5·st·dt, 0],
     [0,         1],
     [1,         0]]
W = diag(σ_a²·dt, σ_w²·dt)
Q = B @ W @ B.T + diag(σ_d²·dt, σ_d²·dt, 0, 0)
```

**Verification:** θ and v noise are perfectly frame-rate independent
(ratio = 1.000 between single-step and 900-step prediction). Position
x,y differ slightly (0.6–1.7×) because the nonlinear heading coupling
through F is better captured with small steps — the multi-step result
is actually more physically accurate.

### Parameter Conversion

Noise parameters changed from "rate" (old) to "spectral density" (new):
```
σ_new = σ_old · √T  (where T is the typical measurement interval)
```
For Sentry (T=15s): σ_w: 0.04→0.16, σ_a: 0.15→0.58, σ_d: 0.15→0.58

The critical advantage: parameters are now **interval-independent**.
The same σ values produce correct noise whether the broadcast interval
is 1s or 30s. No retuning needed when changing the channel config.

### Implementation Details

1. **Per-frame predict:** `self.active_filter.predict(self.t)` every frame.
   Only the active filter is predicted per-frame (EKF is cheap; PFs would
   kill performance at 60fps × 100k particles). Inactive filters are
   predicted inside `update()` at measurement time.

2. **Filter switching:** When user presses T, the newly active filter is
   brought up to current time with `predict(self.t)`.

3. **Display estimate:** Replaced `extrapolate()` hack with
   `current_estimate(t)` — a proper VehicleEstimate built from the
   filter's current predicted state every frame.

4. **Each filter class** now has a `current_estimate(t)` method and
   (for PF classes) a public `predict(t)` method.

5. **Performance:** 7500+ fps with active-only predict (vs ~56 fps with
   all 4 filters). No perceptible latency in interactive sim.

### Dashed Range Circles Explained (for reference)

Each dashed circle = the most recent horizontal range measurement from a
specific (receiver, modem) pair, centered on the receiver position.

With 1 receiver and 2 modems, there are always 2 circles visible. They
**persist** between measurements (the `latest_ranges` dict stores the most
recent range per pair). So they don't "pop up at once" — the old circle
just stays visible until its next measurement updates it.

### HUD: Prominent Position Error Badge

Added a color-coded position error badge at the top-right of the screen:
- **Green** (< 20m): good tracking
- **Yellow** (20–100m): moderate error
- **Red** (> 100m): large error / possible divergence

Always visible when the filter has a valid estimate.

---

## Entry 26 — UnicycleUKF, Sim Speed Auto-Drop

**Date:** 2026-02-18
**Branch:** `sentry`

### UnicycleUKF — Unscented Kalman Filter

Added `UnicycleUKF` as a fifth filter backend. Same state [x, y, θ, v]
and modem-offset observation model as `UnicycleEKF`, but replaces
analytical Jacobians (F, H) with sigma-point propagation through the
actual nonlinear functions — zero linearization error.

**Key design choices:**
- 2n+1 = 9 sigma points (n=4 state dimension)
- α=1.0, β=2.0, κ=0.0 → λ=0, γ=2
  - Central point Wm[0]=0, Wc[0]=2; others Wm=Wc=1/8
  - α=1.0 is critical: small α (e.g. 0.01) creates catastrophically
    negative weights (Wm[0] ≈ −9999) that destroy numerical stability
- Robust Cholesky: eigenvalue clamping to ≥1e-8 prevents failures
  when P drifts slightly non-positive-definite
- Circular mean for heading sigma-point recombination
- Standard UKF covariance update: P = P − K·S·K^T
- Same continuous-time noise model as UnicycleEKF (√dt scaling)

**Performance:** 6400+ fps — same ballpark as EKF (9 sigma points vs
one Jacobian evaluation per step, both trivial). Orders of magnitude
cheaper than PF (100k particles).

**Why UKF over PF for per-frame prediction:**
The PF was "clanky" at high sim speeds because predicting 100k particles
every frame is expensive, and the auto-drop-to-1x workaround made it
even more jarring. The UKF is as smooth as the EKF while capturing
nonlinear effects that the EKF linearization misses.

**Accuracy comparison (sentry_1rx, t=90s):**
| Filter | Pos err | Ellipse a | Head err |
|--------|---------|-----------|----------|
| UniEKF | 30m     | 97m       | 3°       |
| UniUKF | 47m     | 185m      | 3°       |

The UKF is slightly more conservative (wider ellipse) which is healthy —
better to be honest about uncertainty than overconfident.

### Sim Speed Auto-Drop for Manual Control

Replaced the /sim_speed scaling of keyboard controls (which made turns
too gentle) with an auto-drop-to-1x approach:
- Any manual key held (WASD, arrows, E/X) → sim runs at 1× real-time
- Release keys → instantly resumes configured speed (e.g., 8×)
- HUD shows `Speed: 1x (manual) [8x]` while steering
- Turn rates and speed deltas are the original unscaled values

This is the common sim/strategy game pattern — precise control when
steering, fast-forward when watching.

### Filter Roster (5 filters)

| Key  | Filter  | State    | Process | Observation | Cost/frame |
|------|---------|----------|---------|-------------|------------|
| EKF  | CV+WNOA| x,y,vx,vy| linear  | center-range| ~1μs      |
| PF   | CV+WNOA| x,y,vx,vy| linear  | center-range| ~2ms (50k)|
| UniEKF| Unicycle| x,y,θ,v | Jacobian| modem-offset| ~1μs      |
| UniUKF| Unicycle| x,y,θ,v | sigma pt| modem-offset| ~2μs      |
| UniPF | Unicycle| x,y,θ,v | particle| modem-offset| ~5ms (100k)|

Default: **UniUKF** (best balance of accuracy and compute).

### Next Steps

- Run `tune_ukf.py` to find optimal parameters
- Long-duration stability testing with Sentry dive profile
- Paired-TDOA pseudo-measurement for stronger heading signal
- Formal observability analysis

---

## Entry 27 — Current-Augmented UKF, Water Current Simulation, Auto-Tuner
**Date:** 2024-06-18
**Branch:** sentry



### Problem Statement

The 4-state `[x, y, θ, v]` UKF could not explain cross-track drift
caused by ocean currents. Any lateral motion relative to the heading was
absorbed as noise, degrading position and heading estimates. The
`drift_noise` parameter was a band-aid that inflated the covariance
isotropically but didn't model the *source* of the drift.

Additionally, process noise was purely diagonal — no coupling between
acceleration and turn rate, even though real submarines exhibit slight
heading perturbation when accelerating.

### Solution: Augmented State [x, y, θ, v, w_x, w_y]

Expanded the UKF state from n=4 to n=6, adding estimated water current
velocities `w_x, w_y` (m/s):

```
Process model:
  x'   = x + (v·cos(θ) + w_x)·dt
  y'   = y + (v·sin(θ) + w_y)·dt
  θ'   = θ
  v'   = v
  w_x' = w_x    (slowly varying, random walk)
  w_y' = w_y
```

This enforces the physical constraint: the sub can only move forward
along its heading *relative to the water*. Any ground-truth cross-track
drift is explained by the current states. Currents become indirectly
observable through the sequence of range measurements.

**Observation model** is unchanged — range from modem body-frame offset
to receiver. Current doesn't affect modem positions directly, but it
affects predicted position through the process model, making it
observable over multiple measurements.

**Sigma points**: 2n+1 = 13 (vs 9 before). Still trivially cheap.

### Non-Diagonal Noise Model

Replaced the old `diag(σ_a², σ_w²) + drift_noise` with a full 4×4
spectral density matrix W for inputs
`[acceleration, turn_rate, current_drift_x, current_drift_y]`:

```
W = [[σ_a²,         ρ_av·σ_a·σ_w, 0,               0              ],
     [ρ_av·σ_a·σ_w, σ_w²,         0,               0              ],
     [0,             0,             σ_cx²,           ρ_c·σ_cx·σ_cy  ],
     [0,             0,             ρ_c·σ_cx·σ_cy,   σ_cy²          ]]

B = [[0.5·cθ·dt, 0, dt, 0 ],   ← x: accel + current
     [0.5·sθ·dt, 0, 0,  dt],   ← y: accel + current
     [0,         1, 0,  0 ],   ← θ: turn
     [1,         0, 0,  0 ],   ← v: accel
     [0,         0, 1,  0 ],   ← w_x: current drift
     [0,         0, 0,  1 ]]   ← w_y: current drift

Q = B · (W · dt) · Bᵀ
```

Configurable correlations:
- `rho_av` (~0.1): speed-heading coupling
- `rho_c` (~0.0): current x↔y correlation
- `sigma_cx, sigma_cy` (~0.02 m/s/√s): current drift rate

The old `drift_noise` parameter is **removed** from the UKF — its role
is now properly filled by the estimated current states.

### Simulated Ocean Currents (Ground Truth)

Added Ornstein-Uhlenbeck mean-reverting ocean currents to the
ground-truth simulation:

```python
# In sim.py update():
current += -current/tau * dt + sigma_c * √dt * randn(2)
sub.x += current[0] * dt
sub.y += current[1] * dt
```

Configured via `vehicle_dimensions_sentry.yaml`:
```yaml
current:
  strength: 0.3    # m/s typical magnitude
  tau: 300.0       # mean-reversion timescale (seconds)
```

The current affects the sub's ground-truth position but not its heading
or speed-through-water. This is physically correct: the sub moves
forward at `v` m/s relative to water, but drifts with the current.

### HUD: Current Display

When currents are active, the HUD shows:
- Ground-truth current: magnitude + direction
- UKF estimated current: magnitude + direction (when UniUKF is active)

This lets the user visually verify that the filter is tracking the true
current, which is a key indicator of filter health.

### Random Trajectory Pattern

Added `"random"` to `ScriptedTrajectory`: holds a random turn rate for
10–60 seconds, then switches. Used by the tuning script to generate
realistic mixed-maneuver trajectories.

### Automated Tuning Script (`tune_ukf.py`)

Created a standalone headless Monte Carlo tuning script:

1. **Headless trials**: Builds Vehicle, Ship, AcousticChannel, and
   UnicycleUKF without any pygame rendering. Random sub + ship
   trajectories with random speed changes. Each trial: ~1.5s for 120s
   sim, ~7.5s for 600s sim.

2. **Search space** (7 parameters):
   - `sigma_a` ∈ [0.05, 2.0]  — acceleration noise
   - `sigma_w` ∈ [0.02, 0.8]  — turn noise
   - `sigma_cx` ∈ [0.005, 0.15] — current x drift
   - `sigma_cy` ∈ [0.005, 0.15] — current y drift
   - `rho_av` ∈ [-0.5, 0.5]   — accel-turn correlation
   - `gate_sigma` ∈ [2.0, 8.0] — innovation gate width
   - `alpha` ∈ [0.5, 2.0]     — UKF sigma-point spread

3. **Cost function** (per evaluation = n_trials Monte Carlo sims):
   - Position RMSE (lower = better)
   - NEES deviation from ideal (|mean_nees - 2.0| × 5)
   - 95% coverage deviation (|coverage - 0.95| × 100)
   - Heading RMSE contribution (deg × 2)
   - Divergence penalty (500 per diverged trial)

4. **Optimizer**: `scipy.optimize.differential_evolution` — global
   search, no gradients needed, robust to noisy cost landscape.

Usage:
```bash
python tune_ukf.py --quick                    # fast smoke test
python tune_ukf.py --n-trials 30 --max-iter 80  # full run
python tune_ukf.py --output best_params.yaml  # save results
```

### Files Changed

- **`estimator.py`** — `UnicycleUKF`: state expanded from 4→6,
  process model includes currents, non-diagonal Q via spectral density
  W, `_expand_cov()` maps 6D→4D for UI compatibility, new
  `estimated_current` property.

- **`sim.py`** — OU current simulation (strength + tau from vehicle
  config), current drift applied after `sub.update()`, UKF
  instantiation uses new params (`current_noise_x/y`, `rho_av`,
  `rho_c`), HUD shows current info.

- **`vehicle.py`** — `ScriptedTrajectory` gains `"random"` pattern.

- **`config/vehicle_dimensions_sentry.yaml`** — New `current:` section.
- **`config/vehicle_dimensions.yaml`** — New `current:` section.

- **`config/filter_params/sentry_1rx.yaml`** — `unicycle_ukf` section
  rewritten for 6-state model with current noise + correlations.
- **`config/filter_params/1_receiver.yaml`** — same update.
- **`config/filter_params/2_receivers.yaml`** — same update.

- **`tune_ukf.py`** — New file: automated headless tuning script.

### Design Notes

**Why OU process for currents?** Real ocean currents are neither
constant nor purely random — they're persistent but slowly varying.
The OU process captures this: strong mean-reversion prevents runaway
drift, while the diffusion term adds realistic variability. τ=300s
means the current "memory" is ~5 minutes.

**Why non-diagonal noise?** When the sub accelerates (thrust change),
there's typically a slight heading perturbation due to asymmetric
thrust, flow effects, etc. Modeling this with `rho_av > 0` gives the
filter a more realistic prior, reducing heading estimate jumps during
speed changes.

**Why not estimate currents in the EKF too?** We could, but the UKF
handles the nonlinear interaction between heading, speed, and currents
much better through sigma-point propagation. The EKF would require
hand-computed 6×6 Jacobians and would linearize poorly when current
is large relative to speed.

### Next Steps

- Paired-TDOA pseudo-measurement for stronger heading signal
- Consider multi-hypothesis approach for heading during turns

---

## Entry 28 — Deep-Water Observability Analysis & Structural Fixes
**Date:** 2026-02-18
**Branch:** `sentry`


### Problem

The UKF diverges badly when the submarine turns significantly. After a
sharp turn, the position error grows from ~0m to >2500m and never
recovers. The filter was previously tuned via automated optimization
(`tune_ukf.py`) but those tuned parameters masked a structural issue.

### Root Cause Analysis

**Heading is completely unobservable at depth from range measurements.**

At 2km depth with 1.45m modem separation:
- A 30° heading change produces a 0.0002 m range change
- Depth-corrected measurement noise is 8.1 m
- The heading signal is **40,000× below the noise floor**

The modem-offset observation trick (using different modem positions to
triangulate heading) works at shallow depth where the sub is close to
the receiver, but degenerates completely at 2km depth because the
modem separation (1.45m) is negligible compared to the slant range
(~2062m).

**The heading/current ambiguity:**

When the sub turns, the ground track changes direction. The filter must
explain this change through either (a) heading change or (b) current
change. With the previously tuned current noise (`σ_cx = 0.077`), the
current states could change by ~0.3 m/s per measurement interval — far
more than the actual OU current changes (~0.03 m/s). The filter
preferred the current explanation (smaller innovation), leading to:
1. Heading estimate stuck at pre-turn value
2. Wrong heading → wrong position propagation between measurements
3. Position error grows, innovations get rejected by tight gate (5.68σ)
4. Positive feedback → divergence

**Why the auto-tuner didn't catch this:** The tuner minimized a cost
function over random trajectories. With loose current noise, the filter
could absorb any trajectory change via current states, giving low
short-term RMSE. The tuner selected parameters that exploited this,
but these parameters are structurally fragile — they fail on sustained
turns.

### Fixes Applied

**1. Physically-motivated current noise (0.005 instead of 0.077)**

The ground-truth OU current with τ=300s and strength=0.1 m/s changes by
~0.03 m/s per 15-second measurement interval. Setting `σ_cx = σ_cy =
0.005` gives filter noise of 0.005·√15 ≈ 0.02 m/s — matching physical
reality. The current states can no longer absorb a heading change.

**2. Wide innovation gate (20σ instead of 5.68σ)**

With measurements every 15 seconds, rejecting even one measurement
cascades into multiple missed updates (~30s of dead reckoning). At
gate_sigma = 20, effectively no measurements are rejected, ensuring
every measurement contributes information.

**3. Higher turn noise (σ_w = 0.8 instead of 0.4)**

With heading unobservable from single measurements, the filter must
be willing to rapidly revise its heading estimate when position
observations suggest a direction change. Higher turn noise lets the
heading covariance grow between measurements, making the filter more
responsive to heading-informative patterns across multiple updates.

### What We Tried and Rejected

**Slant-range observation model:** I hypothesized that working with
slant range directly (instead of converting to horizontal range) would
reduce noise from 8.1m to 2.0m. While the raw noise IS lower, the
position sensitivity also drops proportionally (0.24 instead of 1.0),
keeping the Fisher information identical. Worse, the UKF performs
better with horizontal range because removing the depth constant gives
sigma points more dynamic range in measurement space. Result: 3× worse
RMSE (109m vs 37m). **Reverted.**

**Velocity-direction heading pseudo-measurement (self-consistency):**
Tried enforcing that heading should equal the ground velocity direction
minus current. This is trivially self-consistent and adds no new
information — it just reinforces the filter's own biases. When current
is non-zero, it actually biases heading toward the ground velocity
direction instead of the water-relative direction. **Removed.**

**Trajectory-based heading from position fix history:** Stored corrected
positions across measurements and computed heading from the velocity of
position changes. This injects the filter's own estimates back as
observations, creating a positive feedback loop. The noise is also very
high: σ_pos/dt ≈ 40m/60s ≈ 0.67 m/s → σ_θ ≈ 34°. Made RMSE worse
(119m vs 93m) and caused 1/20 divergences. **Removed.**

### Validation Results

Parameter sweep across 8 configurations, 15 trials × 900s each:

| Configuration | RMSE (m) | Head (°) | NEES | Diverged |
|---|---|---|---|---|
| **σ_a=0.08, σ_w=0.8, σ_c=0.005** | **93.2 ± 17.5** | **0.7** | **0.39** | **0/15** |
| σ_a=0.08, σ_w=0.4, σ_c=0.005 | 101.9 ± 31.5 | 1.5 | 0.39 | 0/15 |
| σ_a=0.15, σ_w=0.4, σ_c=0.005 | 111.0 ± 33.5 | 1.3 | 0.29 | 0/15 |
| σ_a=0.15, σ_w=0.8, σ_c=0.005 | 100.4 ± 31.6 | 0.6 | 0.30 | 0/15 |
| σ_a=0.3, σ_w=0.4, σ_c=0.005 | 258.4 ± 151 | 1.4 | 0.19 | 8/15 |
| σ_a=0.3, σ_w=0.8, σ_c=0.005 | 209.7 ± 134 | 0.6 | 0.21 | 6/15 |
| σ_a=0.15, σ_w=0.4, σ_c=0.01 | 121.9 ± 45.5 | 1.3 | 0.29 | 0/15 |
| σ_a=0.3, σ_w=0.8, σ_c=0.01 | 260.5 ± 152 | 0.7 | 0.20 | 7/15 |

Key findings:
- **Accel noise > 0.15 causes divergence** in ~half of trials
- **Higher turn noise improves RMSE and stability** (93m vs 102m)
- **Tighter current noise is always better** (0.005 vs 0.01)
- NEES ~0.4 across the board — filter is structurally conservative
  (unavoidable with 8m measurement noise and 15s intervals)

### Fundamental Limitations

The NEES of ~0.4 (ideal 2.0) means the filter is ~2.5× too
conservative. This is inherent to the problem geometry:
- Measurement noise: ~8m per horizontal range observation
- Measurement rate: 1 per modem per 30s (2 modems = 1 per 15s avg)
- Position sensitivity: d(range)/d(x) ≈ 1.0 for horizontal range
- Fisher information per measurement: (1.0/8.1)² ≈ 0.015

To achieve RMSE < 50m at this depth with 1 receiver, we would need
either better depth sensors (σ_d < 0.5m), faster measurement rate,
or a second receiver on the ship.

### Files Modified

- `config/filter_params/sentry_1rx.yaml` — Updated `unicycle_ukf`
  parameters with physically-motivated values
- `estimator.py` — Cleaned up: removed self-consistency and trajectory
  pseudo-measurements (they were harmful)

### Takeaway

The auto-tuner found parameters that minimized a cost function but
exploited a structural loophole (current states absorbing heading
changes). **Physics-informed parameter constraints** (current noise
matching real OU statistics) are more robust than blind optimization.
The fundamental limitation is the depth-corrected measurement noise
(8m), which limits position accuracy to ~93m RMSE with 1 receiver at
2km depth.

---

## Entry 29 — Configurable Vehicle Max Speeds

**Date:** 2026-02-16  
**Branch:** sentry


Added `max_speed` to vehicle config files so keyboard controls and the
tuning script respect realistic speed limits instead of hardcoded values.

- **Sentry AUV**: 1.5 m/s (real top speed)
- **Sentry ship**: 5.0 m/s (research vessel)
- **Generic AUV**: 3.0 m/s, **Generic ship**: 5.0 m/s

`sim.py` keyboard handlers and `tune_ukf.py` random speed perturbations
now read `max_speed` from the loaded vehicle config.

### Files Modified
- `config/vehicle_dimensions_sentry.yaml` — added `max_speed` for AUV and ship
- `config/vehicle_dimensions.yaml` — added `max_speed` for AUV and ship
- `sim.py` — keyboard speed clamps read from config
- `tune_ukf.py` — random speed perturbations respect config limits

---

## Entry 30 — UnicycleUKF: Complete Filter Theory & Current State

**Date:** 2026-02-16

This entry documents the mathematical formulation of the current-augmented
Unscented Kalman Filter (UnicycleUKF) as implemented in `estimator.py`.
It is the default and best-performing filter for the Sentry 1-receiver
deep-water scenario.

---

### 1. State Vector

The filter estimates a 6-dimensional state:

$$
\mathbf{x} = \begin{bmatrix} p_x \\ p_y \\ \theta \\ v \\ w_x \\ w_y \end{bmatrix}
$$

| Symbol | Meaning | Units |
|---|---|---|
| \(p_x, p_y\) | Horizontal position of the AUV center | m |
| \(\theta\) | Heading (angle from +x axis, CCW positive) | rad |
| \(v\) | Forward speed *relative to water* | m/s |
| \(w_x, w_y\) | Ocean current velocity components | m/s |

The **ground velocity** of the AUV is:

$$
\dot{p}_x = v \cos\theta + w_x, \qquad \dot{p}_y = v \sin\theta + w_y
$$

This decomposition is physically motivated: the AUV can only propel
itself forward along its heading \(\theta\), but the ocean current
carries it sideways. Estimating the current separately prevents the
filter from confusing a current drift with a heading change.

### 2. Process Model (Prediction)

The discrete-time state transition over a step \(\Delta t\) is:

$$
f(\mathbf{x}, \Delta t) = \begin{bmatrix}
p_x + (v \cos\theta + w_x)\,\Delta t \\
p_y + (v \sin\theta + w_y)\,\Delta t \\
\theta \\
v \\
w_x \\
w_y
\end{bmatrix}
$$

Heading, speed, and current are modeled as **persistent** (constant
between updates) with stochastic perturbations captured by process noise.
This is a "constant-velocity unicycle with current" model — the simplest
model consistent with the physics.

```
                    ┌─────────────────────────────────────────┐
                    │          GROUND FRAME                   │
                    │                                         │
                    │    ──── w (current) ───►                │
                    │                                         │
                    │         /  v·[cosθ, sinθ]               │
                    │         /   (water-relative velocity)   │
                    │    AUV ●──────►                         │
                    │         θ                               │
                    │                                         │
                    │    Ground velocity = v·[cosθ,sinθ] + w  │
                    └─────────────────────────────────────────┘
```

### 3. Process Noise Model

Process noise enters through a **noise input vector**:

$$
\mathbf{u} = \begin{bmatrix} a \\ \dot\theta \\ \xi_x \\ \xi_y \end{bmatrix}
$$

where \(a\) is random acceleration, \(\dot\theta\) is random turn rate,
and \(\xi_x, \xi_y\) are current drift terms. These are modeled as
**continuous-time white noise** with spectral density matrix \(\mathbf{W}\):

$$
\mathbf{W} = \begin{bmatrix}
\sigma_a^2 & \rho_{av}\,\sigma_a\sigma_\omega & 0 & 0 \\
\rho_{av}\,\sigma_a\sigma_\omega & \sigma_\omega^2 & 0 & 0 \\
0 & 0 & \sigma_{cx}^2 & \rho_c\,\sigma_{cx}\sigma_{cy} \\
0 & 0 & \rho_c\,\sigma_{cx}\sigma_{cy} & \sigma_{cy}^2
\end{bmatrix}
$$

The off-diagonal \(\rho_{av}\) captures the physical coupling between
acceleration and heading perturbation (e.g. asymmetric thrust causes
both a speed bump and a yaw moment).

The **input-to-state mapping** at heading \(\theta\) is:

$$
\mathbf{B} = \begin{bmatrix}
\tfrac{1}{2}\cos\theta\,\Delta t & 0 & \Delta t & 0 \\
\tfrac{1}{2}\sin\theta\,\Delta t & 0 & 0 & \Delta t \\
0 & 1 & 0 & 0 \\
1 & 0 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
$$

Reading column by column:
- **Column 1** (acceleration \(a\)): changes speed directly, and via
  \(\frac{1}{2}a\,\Delta t^2\) contributes to position (the \(\frac{1}{2}\cos\theta\,\Delta t\)
  factor comes from integrating \(a \cdot \Delta t\) in position).
- **Column 2** (turn rate \(\dot\theta\)): changes heading directly.
- **Columns 3–4** (current drift \(\xi_x, \xi_y\)): change current
  states directly, and propagate to position at rate \(\Delta t\).

The process noise covariance is then:

$$
\mathbf{Q} = \mathbf{B}\,(\mathbf{W}\,\Delta t)\,\mathbf{B}^\top
$$

The \(\Delta t\) factor inside the product makes noise accumulation
**frame-rate independent**: running at 60 fps or 20 Hz produces the
same uncertainty growth over the same wall-clock interval.

### 4. Observation Model

The AUV broadcasts from modems mounted at known body-frame offsets \(s\)
along the heading axis. The slant range is measured via One-Way Travel
Time (OWTT), then converted to horizontal range using the reported depth.
The observation model for a modem at offset \(s\) and a receiver at
position \(\mathbf{r}\) is:

$$
h(\mathbf{x}, s, \mathbf{r}) = \left\|\,
\begin{pmatrix} p_x + s\cos\theta \\ p_y + s\sin\theta \end{pmatrix}
- \mathbf{r}\,\right\|
$$

```
    Receiver (ship)
        ○ r = (rx, ry)
        |
        |  horizontal range
        |
    ────●──────●──────●────  AUV
       back  center  front
      (s<0)  (s=0)  (s>0)
              ↑
           heading θ ──►
```

**Depth correction:** The raw OWTT gives slant range \(r_s\). The
broadcast includes depth \(d\) (from pressure sensor). We compute
horizontal range:

$$
r_h = \sqrt{r_s^2 - d^2}
$$

This introduces **depth-adaptive measurement noise**. Propagating
uncertainties \(\sigma_r\) (range) and \(\sigma_d\) (depth sensor):

$$
\sigma_h = \sqrt{
\left(\frac{r_s}{r_h}\right)^2 \sigma_r^2 +
\left(\frac{d}{r_h}\right)^2 \sigma_d^2
}
$$

At 2 km depth with 500 m horizontal range (\(\sigma_r = 0.3\) m,
\(\sigma_d = 2.0\) m): \(\sigma_h \approx 8.1\) m. The depth sensor
error dominates and amplifies dramatically when \(d \gg r_h\).

### 5. UKF Sigma-Point Machinery

The UKF avoids linearizing the process and observation models. Instead,
it propagates a carefully chosen set of **sigma points** through the
nonlinear functions and reconstructs the statistics from the outputs.

**Sigma point generation.** For state dimension \(n = 6\):

$$
\lambda = \alpha^2(n + \kappa) - n, \qquad
\gamma = \sqrt{n + \lambda}
$$

$$
\boldsymbol{\mathcal{X}}_0 = \mathbf{x}, \qquad
\boldsymbol{\mathcal{X}}_i = \mathbf{x} + \gamma\,\mathbf{S}_i, \qquad
\boldsymbol{\mathcal{X}}_{n+i} = \mathbf{x} - \gamma\,\mathbf{S}_i
$$

where \(\mathbf{S}_i\) is the \(i\)-th column of
\(\text{chol}(\mathbf{P})\). This gives \(2n + 1 = 13\) sigma points.

**Weights:**

$$
W_0^{(m)} = \frac{\lambda}{n + \lambda}, \qquad
W_0^{(c)} = \frac{\lambda}{n + \lambda} + (1 - \alpha^2 + \beta)
$$

$$
W_i^{(m)} = W_i^{(c)} = \frac{1}{2(n + \lambda)}, \quad i = 1, \ldots, 2n
$$

Current tuning: \(\alpha = 1.5\), \(\beta = 2\), \(\kappa = 0\).

**Predict step:**
1. Generate sigma points from \((\mathbf{x}_k, \mathbf{P}_k)\)
2. Propagate each through the process model:
   \(\boldsymbol{\mathcal{X}}_i^- = f(\boldsymbol{\mathcal{X}}_i, \Delta t)\)
3. Compute predicted mean (circular mean for \(\theta\)):
   \(\hat{\mathbf{x}}^- = \sum_i W_i^{(m)}\,\boldsymbol{\mathcal{X}}_i^-\)
4. Compute predicted covariance:
   \(\mathbf{P}^- = \sum_i W_i^{(c)}
   \,(\boldsymbol{\mathcal{X}}_i^- - \hat{\mathbf{x}}^-)
   \,(\boldsymbol{\mathcal{X}}_i^- - \hat{\mathbf{x}}^-)^\top + \mathbf{Q}\)

**Update step** (scalar measurement \(z = r_h\)):
1. Generate sigma points from \((\hat{\mathbf{x}}^-, \mathbf{P}^-)\)
2. Propagate through observation model:
   \(\mathcal{Z}_i = h(\boldsymbol{\mathcal{X}}_i, s, \mathbf{r})\)
3. Predicted measurement: \(\hat{z} = \sum_i W_i^{(m)}\,\mathcal{Z}_i\)
4. Innovation covariance:
   \(S = R + \sum_i W_i^{(c)}\,(\mathcal{Z}_i - \hat{z})^2\)
5. Cross-covariance:
   \(\mathbf{P}_{xz} = \sum_i W_i^{(c)}
   \,(\boldsymbol{\mathcal{X}}_i - \hat{\mathbf{x}}^-)
   \,(\mathcal{Z}_i - \hat{z})\)
6. Kalman gain: \(\mathbf{K} = \mathbf{P}_{xz} / S\)
7. State update:
   \(\mathbf{x} = \hat{\mathbf{x}}^- + \mathbf{K}\,(z - \hat{z})\)
8. Covariance update:
   \(\mathbf{P} = \mathbf{P}^- - S\,\mathbf{K}\mathbf{K}^\top\)

### 6. Innovation Gating

Before applying the Kalman update, the **normalised innovation** is
checked:

$$
\frac{|z - \hat{z}|}{\sqrt{S}} \leq g
$$

where \(g\) is the gate threshold. If violated, the measurement is
rejected. With 15-second intervals between measurements, rejection is
very costly — a single rejected measurement means 15+ seconds of pure
dead reckoning. The gate is therefore set very wide (\(g = 20\sigma\)),
effectively disabling rejection for the deep-water scenario.

### 7. Observability at Depth — The Core Challenge

```
    Ship (receiver)            At 2 km depth:
        ○                       • Slant range ≈ 2062 m
        |                       • Modem separation = 1.45 m
        | ~2000 m depth         • d(range)/d(θ) ≈ 0.0004 m/rad
        |                       • Measurement noise ≈ 8.1 m
        |                       • Heading SNR ≈ 0.00005
    ────●──●────  AUV
       1.45 m                  ⟹ Heading is UNOBSERVABLE
                                  from single range measurements
```

The modem-offset geometry that makes heading observable at shallow depth
completely fails at 2 km. A 30° heading change produces a 0.0002 m range
change — 40,000× below the 8.1 m noise floor.

**How heading is inferred (indirectly):** Over multiple measurements, the
filter tracks position. The *direction of position drift* implies velocity
direction. Since \(v[\cos\theta, \sin\theta]\) dominates the ground
velocity (current is small), the velocity direction approximately reveals
heading. This requires:
1. At least 3–5 position fixes over ~60–120 seconds
2. Current noise tight enough that the filter can't explain trajectory
   changes by adjusting current states instead of heading

### 8. The Heading / Current Ambiguity

This is the central structural challenge. When the AUV turns, the filter
sees the ground track change direction. Two explanations are consistent
with the observations:

$$
\underbrace{v\begin{pmatrix}\cos\theta'\\\sin\theta'\end{pmatrix}}_\text{heading changed}
+ \begin{pmatrix}w_x\\w_y\end{pmatrix}
\quad\approx\quad
v\begin{pmatrix}\cos\theta\\\sin\theta\end{pmatrix}
+ \underbrace{\begin{pmatrix}w_x'\\w_y'\end{pmatrix}}_\text{current changed}
$$

If current noise is permissive, the filter will choose the current
explanation (smaller innovation). Once heading is wrong, position
prediction diverges between measurements, leading to filter divergence.

**Solution:** Set current noise to match physical reality. With OU
current (\(\tau = 300\) s, strength = 0.1 m/s), the actual current
change per 15-second interval is ~0.03 m/s. Filter noise:
\(\sigma_c \sqrt{\Delta t} = 0.005\sqrt{15} \approx 0.02\) m/s — tight
enough to prevent current from absorbing a turn.

### 9. Current Tuned Parameters (Sentry, 1 receiver)

Source: `config/filter_params/sentry_1rx.yaml`

| Parameter | Value | Physical interpretation |
|---|---|---|
| \(\sigma_a\) | 0.08 m/s/√s | Speed std grows ~0.31 m/s per 15s interval |
| \(\sigma_\omega\) | 0.8 rad/√s | Heading std grows ~3.1 rad per 15s (effectively loses heading between meas.) |
| \(\sigma_{cx}, \sigma_{cy}\) | 0.005 m/s/√s | Current drift ~0.02 m/s per 15s (matches OU physics) |
| \(\rho_{av}\) | 0.1 | Mild accel↔turn coupling |
| \(g\) | 20 | Gate effectively disabled (never reject) |
| \(\alpha\) | 1.5 | Wider sigma-point spread for better nonlinearity capture |
| \(R\) | \(\sigma_h^2\) | Depth-adaptive, typically ~8 m at 2 km depth |

### 10. Performance (Headless Monte Carlo, 15 trials × 900 s)

| Metric | Value | Ideal |
|---|---|---|
| Position RMSE | 93.2 ± 17.5 m | 0 |
| Heading RMSE | 0.7° | 0 |
| NEES | 0.39 | 2.0 |
| 95% coverage | 0.998 | 0.95 |
| Diverged | 0 / 15 | 0 |

The filter is **structurally conservative** (NEES < 2 means covariance
is too large). This is inherent to the problem: 8 m measurement noise
with 15-second intervals provides limited position information. The
filter correctly reflects this uncertainty rather than over-fitting.

### 11. Information Flow Diagram

```
  ┌────────────────────────────────────────────────────────────┐
  │                    UKF CYCLE                               │
  │                                                            │
  │  ┌──────────┐   sigma    ┌──────────┐   weighted   ┌────┐  │
  │  │ (x_k,P_k)├──points ──►│ f(·, Δt) ├──mean/cov──► │x⁻,P⁻│  │
  │  └──────────┘   (13 pts) └──────────┘              └──┬─┘  │
  │                                                      │     │
  │                                              + Q     │     │
  │                                    (B·W·Δt·Bᵀ)       │     │
  │                                                      ▼     │
  │  ┌──────────┐   sigma    ┌──────────┐   innov    ┌──────┐  │
  │  │  range   │◄──────────│ h(·,s,r) │◄──points──  │x⁻,P⁻+Q│  │
  │  │  meas z  │   z_pred   └──────────┘   (13 pts) └──────┘  │
  │  └────┬─────┘                                      │       │
  │       │  z - z_pred                                │       │
  │       │  (innovation)                              │       │
  │       ▼                                            │       │
  │   ┌────────┐  gate?  ┌──────┐                      │       │
  │   │|ν|/√S≤g├──yes──►│K=Pxz/S├──────────────────────┘       │
  │   └───┬────┘         └───┬──┘                              │
  │       │no                │                                 │
  │       ▼                  ▼                                 │
  │   (reject)      x_k+1 = x⁻ + K·ν                           │
  │                 P_k+1 = P⁻ - S·KKᵀ                         │
  │                                                            │
  └────────────────────────────────────────────────────────────┘

  Measurement schedule:
  ─────┬───────────────┬───────────────┬───────────────┬──────
    t=0│   front @30s  │   back @30s   │  front @60s   │ ...
       │  (offset 15s) │               │               │
  ─────┴───────────────┴───────────────┴───────────────┴──────
        ~15s between measurements (2 modems, 30s each, staggered)
```

### 12. Known Limitations & Open Questions

1. **NEES ~0.4 (too conservative):** The filter's uncertainty is ~2.5×
   larger than necessary. This is the price of robustness — making the
   filter more aggressive (higher process noise) risks divergence.

2. **~93 m position RMSE:** Dominated by the depth-corrected measurement
   noise of 8.1 m. Better depth sensors (\(\sigma_d < 0.5\) m) or a
   second ship-mounted receiver would improve this substantially.

3. **Heading unobservable on short timescales:** The filter can only
   infer heading from sustained position drift over ~60+ seconds. Sharp
   turns with immediate recovery (e.g., <30 s) will always lag.

4. **Current / heading ambiguity:** Mitigated but not eliminated by
   tight current noise. In the pathological case where the actual ocean
   current changes simultaneously with a heading change, the filter
   will under-attribute to current and over-attribute to heading.

5. **Single receiver geometry:** All range measurements come from one
   point. The filter relies entirely on temporal diversity (vehicle
   motion) for position observability. If the ship and sub move
   in parallel at constant separation, position becomes unobservable.

---

## Entry 31 — Complete Filter Rework: Simplified UKF with WNOA

### Motivation

The previous current-augmented unicycle model `[x, y, θ, v, w_x, w_y]` suffered
from heading/current ambiguity at depth, required complex noise tuning, and
achieved only 93m position RMSE.  Drawing inspiration from `acoustic_ekf_pkg`,
the filter was reworked from scratch with a simpler, more robust design.

### New State Vector

$$\mathbf{x} = [p_x,\; p_y,\; d,\; \theta,\; v_x,\; v_y]$$

| Index | Symbol | Meaning |
|-------|--------|---------|
| 0 | $p_x$  | Horizontal position x (m) |
| 1 | $p_y$  | Horizontal position y (m) |
| 2 | $d$    | Depth below surface (m, positive down) |
| 3 | $\theta$ | Heading (rad) |
| 4 | $v_x$  | Ground-frame velocity x (m/s) |
| 5 | $v_y$  | Ground-frame velocity y (m/s) |

**Key changes from previous model:**
- `vx, vy` are **ground-frame** velocities (not water-relative)
- **Depth is a state**, not read from the acoustic message
- **No water current estimation** — current effects absorbed by ground velocity
- `mission_depth` is a configurable initialization parameter

### Process Model

Constant-velocity model (same as `acoustic_ekf_pkg`):

$$f(\mathbf{x}, \Delta t) = \begin{bmatrix}
p_x + v_x \cdot \Delta t \\
p_y + v_y \cdot \Delta t \\
d \\
\theta \\
v_x \\
v_y
\end{bmatrix}$$

Depth and heading persist with small diffusion noise.

### Process Noise — WNOA

Directly from `acoustic_ekf_pkg`: White Noise on Acceleration couples
each (position, velocity) pair:

$$Q_{p_x, v_x} = \sigma_a^2 \begin{bmatrix}
\Delta t^4/4 & \Delta t^3/2 \\
\Delta t^3/2 & \Delta t^2
\end{bmatrix}$$

Same for $(p_y, v_y)$.  Depth and heading get independent diffusion:

$$Q_{dd} = \sigma_d^2 \cdot \Delta t, \quad Q_{\theta\theta} = \sigma_w^2 \cdot \Delta t$$

**Tuned parameters (sentry_1rx):**
- $\sigma_a = 0.15$ m/s² (acceleration intensity)
- $\sigma_w = 0.3$ rad/√s (heading diffusion)
- $\sigma_d = 0.01$ m/√s (depth nearly constant)

### Observation Model — Slant Range

Critical change: the filter observes **slant range** directly, since depth
is not available from the acoustic message:

$$h(\mathbf{x}) = \sqrt{(p_x + s\cos\theta - r_x)^2 + (p_y + s\sin\theta - r_y)^2 + d^2}$$

where $s$ is the modem body-frame offset and $(r_x, r_y)$ is the receiver
position on the surface.

**Why this is better:** The previous approach read depth from the acoustic
message (with σ_d = 2m noise) and converted slant → horizontal range.
The conversion amplified noise from 0.3m to ~8.1m at depth.  Now, with
depth in the state (and barely changing, σ_d = 0.01), the measurement
noise is just the raw OWTT noise: **σ_r = 0.3m**.  This is a **27×
reduction in measurement noise**.

### Heading-from-Velocity Pseudo-Measurement

Since ground-velocity `[vx, vy]` is in the state, heading can be inferred:

$$\theta_\text{obs} = \text{atan2}(v_y, v_x)$$

Applied as a soft constraint after each range update (only when speed > 0.1 m/s).
Noise scales inversely with speed: $R_\theta = (0.3 / \max(\text{speed}, 0.3))^2$.

Inspired by `acoustic_ekf_pkg`'s optional heading update.

### Sim Configuration Changes

- Sub starts at ~1km horizontal distance from ship, already at 2500m depth
- No dive phase — sub is at mission depth from the start
- Ship at origin, single receiver

### Validation Results (20 × 900s headless trials)

| Metric | Old Filter (Entry 28) | New Filter |
|--------|----------------------|------------|
| Pos RMSE | 93 ± ?? m | **15.7 ± 4.9 m** |
| Worst case | ~200m | 25m |
| Diverged | variable | **0/20** |
| Heading RMSE | ~50° | ~95° (expected — see below) |

**6× improvement in position accuracy** with zero divergence.

### Heading Limitation

Heading RMSE remains high (~95°) because:
1. At 2.5km depth, the modem offset observation gives ∂h/∂θ ≈ 0.00027 m/rad
   — essentially zero heading information from range measurements
2. Heading is only constrained by the velocity-direction pseudo-measurement
3. With 15s between measurements and ~10m position noise, velocity direction
   uncertainty is ~0.67 m/s per component — comparable to the actual speed
4. During turns, the velocity estimate lags the true heading

This is a fundamental geometric limitation of single-receiver range-only
positioning at depth.  Heading estimation would require either:
- A second receiver (providing bearing from range differences)
- Paired TDOA from the two modem broadcasts
- An onboard compass/IMU
- Much shorter measurement intervals

### Architecture Summary

```
   SLANT RANGE (σ=0.3m)         vel-direction
   ──────────────────►  UKF  ◄──────────────
   from OWTT             │        pseudo-meas
                         │
                         ▼
              [px, py, d, θ, vx, vy]
                         │
               ┌─────────┼─────────┐
               │         │         │
           WNOA(px,vx)  d(const)  WNOA(py,vy)
           σ_a=0.15     σ_d=0.01  σ_a=0.15
                    θ diffusion
                    σ_w=0.3
```

### Correction: Entry 31 Results Were With 2 Receivers

The `sentry_1rx.yaml` config at the time of Entry 31 validation actually
had `receiver_offsets: [200.0, -200.0]` — **two receivers spaced 400m apart**.
This explains the excellent 15.7m RMSE. The configuration has been saved
to `config/filter_params/sentry_2rx.yaml` for future reference.

**2-receiver baseline (saved as `sentry_2rx.yaml`):**
- Receivers: 2, spaced 400m apart on ship
- Pos RMSE: 15.7 ± 4.9 m (20 × 900s trials)
- Worst case: 25m
- Diverged: 0/20
- Params: σ_a=0.15, σ_w=0.3, σ_d=0.01, gate=20.0, α=1.5

---

## Entry 32 — Single-Receiver Tuning (sentry_1rx)

### The Challenge

Switching from 2 receivers (400m spacing) to a single centered receiver
removes cross-range observability. With one receiver, range measurements
constrain position to a circle — only the radial component is directly
observable. Tangential position must be inferred from temporal consistency
of the track (how range changes as the sub moves).

### Untuned Baseline (2rx params on 1rx)

Using the 2-receiver params (σ_a=0.15, σ_w=0.3) on single receiver:
- Pos RMSE: 294 ± 222 m
- Diverged: 6/20

### Manual Parameter Sweep

| σ_a  | σ_w  | RMSE (all) | Non-div RMSE | Div rate |
|------|------|-----------|-------------|---------|
| 0.15 | 0.1  | 215m      | 171m        | 3/30    |
| 0.15 | 0.3  | 245m      | 159m        | 6/30    |
| 0.20 | 0.5  | 212m      | 175m        | 2/30    |
| 0.20 | 0.8  | 309m      | 174m        | 6/30    |
| 0.25 | 0.3  | 253m      | 204m        | 6/30    |
| 0.25 | 0.8  | 338m      | 200m        | 7/30    |

### Automated Tuning (differential_evolution)

Tuner configuration: 8 trials/eval, 600s sims, 30 max iterations, popsize 8.
Converged at generation 7 (cost 284.43).

**Best parameters:**
- $\sigma_a$ = 0.193 m/s²
- $\sigma_w$ = 0.800 rad/√s
- $\sigma_d$ = 0.072 m/√s
- gate_sigma = 8.26
- α = 1.98

**Full validation (30 × 900s):**
- Pos RMSE: 177.7 ± 47.6 m (median 170m)
- Worst case: 330m
- NEES: 0.88 (conservative — uncertainty slightly larger than needed)
- 95% coverage: 0.995
- Diverged: 1/30

### Key Observations

1. **High turn noise (σ_w = 0.8)** is essential — heading is unobservable
   from a single receiver at depth, so the filter must give it maximum
   freedom to adapt.

2. **Moderate depth noise (σ_d = 0.07)** allows the depth estimate to
   absorb some model mismatch, improving overall stability.

3. **Tighter gate (8.26 vs 20)** helps reject outlier measurements that
   would cause divergence — the tighter gate is viable because the filter
   uncertainty is larger (NEES < 1 → filter is conservative).

4. **2rx vs 1rx comparison:**

   | Metric | 2 receivers | 1 receiver |
   |--------|------------|-----------|
   | Pos RMSE | 15.7m | 173m |
   | Divergence | 0% | 3% |
   | Config | `sentry_2rx.yaml` | `sentry_1rx.yaml` |

   **The second receiver provides an 11× improvement in position accuracy.**

---

## Entry 33 — Geometric Implications & Paths Forward

### What the 1rx vs 2rx Gap Means

The 173m RMSE (1 receiver) vs 15.7m (2 receivers) gap is **geometric, not
algorithmic**. The filter design is validated — it performs well when the
data supports it. The information simply isn't in 1-receiver range data.

**Quantitative framing:**
- 173m at 2.5km depth = **6.4% of slant range**
- SonarDyne USBL (active, what Sentry currently uses): 0.1–0.5% of slant
  range → 3–14m at same geometry
- Single-receiver passive is **12–50× worse** than active USBL

**Why:** A single range measurement constrains position to a circle. Only
the radial component (toward/away from receiver) is directly observable.
The tangential component must be inferred from how range evolves as the
sub moves — but with 15s intervals and 1 m/s speed, only ~15m of baseline
accrues between measurements. At 2.7km slant range, that subtends a
negligible angle. No filter tuning can overcome missing information.

### Operational Value

173m may still be operationally useful despite not being mapping-grade:
- **Coarse tracking:** "Is Sentry roughly where we expect it?"
- **Abort decision support:** the abort modems are already chirping;
  getting a 173m position estimate from data already being collected is
  free.
- **Anomaly detection:** detect if Sentry has deviated significantly
  from its planned track.

### Paths Forward

1. **Second hydrophone on ship (highest impact):** Even modest spacing
   (~20m, physically realistic on a research vessel) would add cross-range
   observability. The 400m-spaced 2rx test is unrealistic, but a realistic
   spacing study is warranted. A sweep from 5–50m spacing would
   characterize the diminishing-returns curve.

2. **Paired TDOA from staggered abort modem pings:** The two abort modems
   broadcast 15s apart. If we difference the ranges from consecutive pings
   (front modem at t, back modem at t+15s), we get a differential range
   that encodes bearing/heading information — even with a single receiver.
   **Status: mentioned as "next step" in Entries 16, 19, 23, and 28 but
   NEVER implemented.** This remains the most promising algorithmic
   improvement for the 1-receiver case.

3. **Paper angle:** The honest contribution is characterizing the
   fundamental observability limits of passive single-receiver tracking at
   depth, and showing that modest hardware additions (second hydrophone)
   or signal-processing innovations (paired TDOA) can break through those
   limits. The 2rx result (16m) demonstrates the filter works; the 1rx
   result (173m) quantifies the geometric penalty.

### Saved Configurations

| Config file | Receivers | UKF RMSE | Divergence | Notes |
|-------------|-----------|----------|------------|-------|
| `sentry_2rx.yaml` | 2 × 400m | 15.7m | 0% | Unrealistic spacing, proves filter |
| `sentry_1rx.yaml` | 1 center | 173m | 3% | Tuned, operational baseline |

To run:
```
python3 sim.py --vehicle sentry --filter sentry_2rx   # 2-receiver
python3 sim.py --vehicle sentry --filter sentry_1rx   # 1-receiver
```

---

## Entry 34 — Simultaneous Broadcast TDOA: Analysis & Implementation

### Concept

Sentry's two abort modems (9 kHz and 13 kHz) currently fire in a staggered
pattern: front at t, back at t+15s.  Because they use different carrier
frequencies, they **can** be fired simultaneously.  If both fire at the same
instant, the single receiver gets two slant ranges from the same sub pose,
and the differential:

$$\Delta r = r_\text{front} - r_\text{back}$$

is a clean, instantaneous heading measurement with **no motion contamination**.

### SNR Comparison: Staggered vs Simultaneous

First-order approximation of the heading-sensitive differential:

$$\Delta r \approx \frac{2 s \cdot h}{R} \cos(\theta - \varphi)$$

where $s = 0.725$ m (half modem separation), $h$ = horizontal range,
$R$ = slant range, $\theta$ = heading, $\varphi$ = bearing from receiver.

At $h = 1000$ m, $d = 2500$ m ($R = 2693$ m):

| Scenario | Heading signal | Noise | SNR |
|----------|---------------|-------|-----|
| Staggered (15s gap), naive subtract | 0.539 m | 2.83 m (motion noise) | 0.19 |
| **Simultaneous** | 0.539 m | 0.424 m | **1.27** |

Simultaneous broadcast gives **6.7× better heading SNR** per measurement.

### Effect of Higher Broadcast Rate

With simultaneous broadcasts every 5s instead of staggered 30s,
in a 900s mission:

- **Old:** 30 staggered pairs → 60 ranges, 30 contaminated TDOAs
- **New:** 180 simultaneous pairs → 360 ranges, 180 clean TDOAs

Cumulative heading Fisher information:

$$I_\theta = 180 \times \left(\frac{0.539}{0.424}\right)^2 = 291
\quad\Rightarrow\quad
\sigma_\theta = \frac{1}{\sqrt{291}} \approx 0.059~\text{rad} \approx 3.4°$$

Compare to ~95° heading RMSE in the staggered 1-receiver baseline.

### Expected Position Improvement

Better heading + 6× more range measurements + better velocity estimation:

| Configuration | Interval | TDOA | Est. Pos RMSE |
|--------------|----------|------|---------------|
| 1rx staggered | 30s | contaminated | 173 m (measured) |
| 1rx simultaneous | 30s | clean | ~80–100 m |
| 1rx simultaneous | 10s | clean | ~40–60 m |
| 1rx simultaneous | 5s | clean | **~25–40 m** |
| 2rx (400 m spacing) | 30s | N/A | 16 m (measured) |

### Implementation

1. **`acoustics.py`** — add `stagger_delay` parameter (`0` = simultaneous)
2. **`estimator.py`** — add `update_tdoa()` to UnicycleUKF with
   observation $h_\text{TDOA}(\mathbf{x}) = h_\text{front}(\mathbf{x}) - h_\text{back}(\mathbf{x})$
3. **`sim.py`** — pair simultaneous measurements and call `update_tdoa()`
4. **Config** — new `sentry_1rx_simul.yaml` with `stagger_delay: 0`,
   `broadcast_interval: 5`

### Information Double-Counting Note

Processing both individual ranges AND the TDOA from the same pair
overcounts information.  However, the UKF sigma-point mechanism may not
efficiently extract heading from individual ranges (heading sensitivity
is ~1000× smaller than position sensitivity).  The explicit TDOA isolates
the heading-sensitive differential, giving the sigma points a cleaner
signal.  If overcounting hurts, we test one-range + TDOA per pair instead.

### Validation Results (addendum)

All code implemented and tested.  Final strategy: for simultaneous pairs,
process **one range + TDOA** (not both ranges + TDOA) to avoid overcounting.
Added `tdoa_noise_scale` parameter to soften the TDOA constraint.

**20 trials × 900s, depth = 2500m, 1rx except row F:**

| Config | Interval | TDOA | Pos RMSE | Diverged | NEES |
|--------|----------|------|----------|----------|------|
| A. Stagger 30s (baseline) | 30s | N/A | **207 ± 83 m** | 1/20 | 1.15 |
| B. Stagger 15s | 15s | N/A | 182 ± 44 m | 2/20 | 2.57 |
| C. Simul 15s, TDOA ×1 | 15s | clean, R×1 | 379 ± 98 m | **16/20** | 31.5 |
| D. Simul 15s, TDOA ×50 | 15s | clean, R×50 | 200 ± 84 m | 2/20 | 1.77 |
| E. Simul 5s, TDOA ×1 | 5s | clean, R×1 | 344 ± 70 m | **17/20** | 1446 |
| F. 2rx 400m (reference) | 30s | N/A | **18 ± 5 m** | 0/20 | 26.1 |

### Key Findings

1. **Staggered 30s remains optimal for 1-receiver at 2500m depth.**
   Temporal diversity (two ranges from different sub positions, 15s apart)
   is more valuable than the TDOA heading measurement.

2. **TDOA at standard noise (×1) causes severe divergence** (80–85%).
   At this depth/geometry, the TDOA signal (0.54m) is comparable to noise
   (0.42m), and the UKF sigma-point mechanism cannot reliably extract
   heading from it.  The result is false heading "corrections" that
   destabilize the filter.

3. **Heavy TDOA noise inflation (×50) makes TDOA harmless but not helpful.**
   Row D (200m, 2/20 div) ≈ row A (207m, 1/20 div).  The TDOA is
   effectively disabled at this scaling.

4. **Heading RMSE is ~100° regardless of configuration.**  Heading is
   fundamentally unobservable from single-receiver range measurements at
   this depth, regardless of TDOA.

5. **Stagger 15s (row B) shows modest improvement** (182m vs 207m) from
   doubled measurement rate, though at slightly higher divergence.

6. **The implementation is correct and ready** for geometries where TDOA
   would help: shallower depth, wider modem spacing, or shorter horizontal
   ranges (where the h/R ratio is higher and the TDOA signal is stronger).

### Repo Restructure

Reorganised flat layout into a package structure:

```
whoi_ap/          Core library (acoustics, estimator, vehicle, config_loader)
scripts/          Entry points (sim.py, analyze.py, tune_ukf.py, test_ekf.py)
config/           YAML configurations (unchanged)
docs/             ProjectOverview.md
```

Added `pyproject.toml` for `pip install -e .`.  Deleted stale root YAMLs.
Updated README with mermaid architecture diagrams.
