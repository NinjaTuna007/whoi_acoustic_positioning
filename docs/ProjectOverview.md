# Passive Acoustic Localization of an AUV Using Dual-Broadcaster Single-Receiver OWTT Ranging

## Context

This project is a collaboration between KTH Royal Institute of Technology
(SMaRC — Swedish Maritime Robotics Center) and the Woods Hole Oceanographic
Institution (WHOI), specifically the National Deep Submergence Facility
which operates the Sentry AUV.

The goal is to develop a passive localization method that estimates the
position **and heading** of an underwater vehicle using only:

- **Two acoustic broadcasters** mounted on the AUV (known body-frame offsets)
- **One passive hydrophone** on the surface ship (known GPS position)
- **One-Way Travel Time (OWTT)** range measurements
- **Depth** from the AUV's pressure sensor (transmitted in the broadcast)

This requires **zero additional hardware** — the abort modems on Sentry
already broadcast regardless, and the ship already has a hydrophone.

---

## The Platform: WHOI Sentry AUV

| Parameter | Value |
|-----------|-------|
| Overall length | ~240 cm |
| Abort modem separation | ~145 cm |
| Number of modems | 3 (2 abort + 1 comms) |
| Abort modem frequencies | 9 kHz and 13 kHz |
| Abort broadcast interval | Every 30 seconds (staggered) |
| Comms modem interval | Once per minute (telemetry, not for ranging) |
| Cruise speed | 1.0 m/s (±0.2 m/s) |
| Operating depth | 500 m to 6000 m |
| Dive duration | 12–24 hours |
| Current localization | SonarDyne Avtrack USBL (active, ship-mounted) |
| IMU drift | ~2% per minute (unacceptable without DVL) |
| Navigation | DVL-aided INS when DVL lock available |

### Modem Layout (body frame, origin at center, +x = bow)

```
  [Front abort modem, 9 kHz]     +0.725 m
              |
  [Comms modem]                  ~+0.7 m  (near front abort)
              |
         [Center]                 0.0 m
              |
  [Back abort modem, 13 kHz]     -0.725 m
```

Approximate offsets — Chris noted these are "quick estimates from drawings."

### Ship / Topside

- Ship GPS provides receiver position (updated continuously)
- Single hydrophone deployed from the ship
- Ship can be moving, drifting, or station-keeping
- Sound velocity profile (SVP) available from onboard sensor and ship casts
- OWTT computed on the surface from broadcast timestamp + arrival time

---

## The Problem

**Given:** A sequence of OWTT range measurements from two known modem
positions on the AUV body to a single hydrophone on the ship, plus the
AUV's reported depth, estimate the AUV's 2D horizontal position (x, y)
and heading (θ) over time.

### Why This Is Hard

1. **Single receiver** — no triangulation from receiver geometry. Each
   measurement constrains the AUV to a circle (after depth correction).

2. **Tiny baseline vs. range** — The modem separation (~1.45 m) is
   negligible compared to the slant range (1–6 km). The heading signal
   in the range difference is at most 1.45 m against ~0.42 m of noise
   (SNR ≈ 3.4).

3. **Sparse measurements** — One range every ~15 seconds (staggered
   modems). The AUV moves ~15 m between measurements.

4. **No velocity on topside** — Sentry's speed is approximately known
   from mission parameters but not measured at the surface.

5. **Ship motion** — The receiver moves between measurements.

### Why This Is Solvable

1. **Two broadcasters = synthetic bearing.** The range from the front
   modem and the range from the back modem to the same receiver differ
   by an amount that depends on the AUV's heading relative to the
   line-of-sight: Δr ≈ -L·cos(α). This is a weak but real heading signal.

2. **Temporal accumulation.** A proper state estimator accumulates
   heading information over many measurement cycles. Even with SNR ≈ 3.4
   per measurement, the information compounds.

3. **Changing geometry.** Ship drift and AUV motion rotate the
   line-of-sight angle, providing diverse observation geometries that
   break degeneracies.

4. **Known depth.** Reduces the 3D problem to 2D (horizontal plane)
   after slant-to-horizontal range conversion.

5. **Physical constraints.** The AUV follows unicycle-like dynamics with
   bounded speed and turn rate — strong priors for temporal filtering.

---

## Technical Approach

### Observation Model: Modem-Offset Ranges

Instead of reducing each measurement to a "center range" (discarding
heading information), we observe the **actual modem-to-receiver range**:

```
h(state, offset_s) = || modem_pos(x, y, θ, s) - receiver_pos ||
```

where `modem_pos = [x + s·cos(θ), y + s·sin(θ)]` and `s` is the modem's
signed offset along the body axis.

This makes heading θ directly observable from range measurements —
each modem at a different offset produces a different predicted range
for different headings.

### State Models

**Unicycle EKF:**
- State: `[x, y, θ, v]` (or `[x, y, θ, v, ω]`)
- Process: unicycle kinematics with WNOA on acceleration and turn rate
- Observation: modem-offset range with analytical Jacobian
- Augmented with observability-gated updates (suppress θ correction
  when geometry is unfavorable, i.e., AUV broadside to receiver)

**Unicycle PF:**
- Same state per particle: `[x, y, θ, v]`
- Evaluates exact nonlinear modem-offset range for each particle
- No linearization error — particles with correct heading naturally
  accumulate higher weight
- Most promising variant for this problem

### Paired-TDOA Pseudo-Measurement (Complementary)

When paired front/back measurements are available within a broadcast
cycle, we can also extract a direct bearing pseudo-measurement:

```
cos(α) = -(r_front - r_back) / L
```

This requires compensating for AUV motion between the staggered
broadcasts (predict state forward by ~15s). It provides a direct
angular constraint complementary to the modem-offset observation model.

### Baseline Comparison

The current estimator uses state `[x, y, vx, vy]` with center-range
observations and a separate heading disambiguator. This serves as the
baseline to beat.

---

## Validation Path

1. **Simulation** (this codebase): Pygame sim with configurable vehicles,
   acoustics, and filters. Test at Sentry-realistic parameters.

2. **Field data** (future): Sentry dive data with USBL ground truth.
   ROS bags contain sensor data; topside files contain ship GPS and
   USBL positions.

3. **Acoustic simulation** (future): Bellhop ray-tracing via arlpy for
   testing with realistic sound propagation over measured SVPs.

---

## Data Availability

- WHOI has shared a sample dataset (1 hour of a dive)
- Full archive: 500+ dives, several hundred GB each
- Access subject to embargo policies (manageable with collaboration)
- Relevant ROS topics: sensor bags, navigation (navagg), topside files
- Topside `.ACM` files contain all acoustic messages as recorded by
  the topside micromodem (text format)

---

## References

- WHOI Micromodems: https://acomms.whoi.edu/micro-modem/
- SonarDyne Avtrack USBL
- Bellhop acoustic ray-tracing (arlpy Python wrapper)
- Sentry AUV: https://ndsf.whoi.edu/sentry/

## Collaborators

- **Shekhar Devm Upadhyay** — KTH / SMaRC (lead developer)
- **Chris Thierauf, PhD** — WHOI / NDSF (data, platform access, domain expertise)
