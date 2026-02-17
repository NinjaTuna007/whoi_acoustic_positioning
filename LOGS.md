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
