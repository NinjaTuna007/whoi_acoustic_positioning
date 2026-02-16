#!/usr/bin/env python3
"""Convergence tests: EKF vs Particle Filter, moving ship + submarine with depth."""
import numpy as np
from vehicle import Vehicle, Ship, ScriptedTrajectory
from acoustics import AcousticChannel
from estimator import EKFEstimator, ParticleFilterEstimator


def run_test(duration=120.0, dt=0.01, sub_pattern="figure8", noise_std=0.3,
             broadcast_interval=1.0, sub_length=1.0, sub_speed=1.5,
             sub_depth=200.0,
             ship_speed=2.0, ship_moving=True, ship_length=30.0, baseline=20.0,
             filter_type="EKF", n_particles=1000, seed=None):

    if seed is not None:
        np.random.seed(seed)

    sub = Vehicle(x=500.0, y=-300.0, theta=0.3, speed=sub_speed,
                  length=sub_length, depth=sub_depth)
    ship = Ship(x=0.0, y=0.0, theta=0.0, speed=ship_speed,
                length=ship_length,
                fwd_receiver_offset=baseline/2,
                aft_receiver_offset=-baseline/2)

    channel = AcousticChannel(
        get_receiver_positions=lambda: ship.receiver_positions,
        n_receivers=2, broadcast_interval=broadcast_interval,
        range_noise_std=noise_std)

    vx0 = sub.speed * np.cos(sub.theta)
    vy0 = sub.speed * np.sin(sub.theta)
    ig = np.array([sub.x, sub.y, vx0, vy0])
    ic = np.diag([1.0, 1.0, 0.5, 0.5])

    if filter_type == "PF":
        estimator = ParticleFilterEstimator(
            vehicle_length=sub_length, initial_state=ig,
            initial_cov=ic.copy(), n_particles=n_particles)
    else:
        estimator = EKFEstimator(
            vehicle_length=sub_length, initial_state=ig, initial_cov=ic)
    estimator.set_measurement_noise(noise_std)

    sub_traj = ScriptedTrajectory(sub_pattern)
    ship_traj = ScriptedTrajectory("drift")
    pos_errors, head_errors = [], []
    sim_time = 0.0

    for _ in range(int(duration / dt)):
        sub.set_turn_rate(sub_traj.get_turn_rate(sim_time))
        sub.update(dt)

        if ship_moving:
            ship.set_turn_rate(ship_traj.get_turn_rate(sim_time))
            ship.update(dt)

        channel.try_broadcast(sim_time, sub.front_modem_pos,
                              sub.back_modem_pos, depth=sub.depth)
        for m in channel.try_receive(sim_time):
            est = estimator.update(m.modem_id, m.horizontal_range,
                                   m.t_send, m.receiver_pos)
            if est and est.valid:
                pe = np.linalg.norm(sub.position - est.position)
                he = abs(sub.theta - est.theta)
                he = min(he, 2 * np.pi - he)
                pos_errors.append(pe)
                head_errors.append(he)
        sim_time += dt

    return pos_errors, head_errors, estimator


def test(label, **kwargs):
    pe, he, est = run_test(**kwargs)
    if not pe:
        print(f"{label}: NO ESTIMATES"); return
    print(f"{label}:")
    print(f"  Meas={len(pe)}, Init={pe[0]:.1f}m, Final={pe[-1]:.1f}m, "
          f"Min={min(pe):.2f}m, Mean(last20)={np.mean(pe[-20:]):.1f}m")
    print(f"  HeadErr: final={np.degrees(he[-1]):.0f}deg, "
          f"mean(last20)={np.degrees(np.mean(he[-20:])):.0f}deg")
    if est.prev_estimate and est.prev_estimate.covariance is not None:
        P = est.prev_estimate.covariance
        print(f"  Std: x={np.sqrt(P[0,0]):.1f} y={np.sqrt(P[1,1]):.1f} "
              f"vx={np.sqrt(P[2,2]):.2f} vy={np.sqrt(P[3,3]):.2f} m/s")
    print()


# ======================================================================
# Standard convergence tests (EKF)
# ======================================================================
print("=" * 60)
print("EKF CONVERGENCE -- SHIP + SUBMARINE (with depth)")
print("=" * 60, "\n")

test("T1: depth=200m, ship moving, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=200.0)
test("T2: depth=1000m (deep), ship moving, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=1000.0)
test("T3: depth=0m (surface), ship moving, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=0.0)
test("T4: depth=200m, ship STOPPED, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=False, sub_depth=200.0)
test("T5: depth=200m, low noise 0.05m",
     noise_std=0.05, sub_pattern="figure8", ship_moving=True, sub_depth=200.0)
test("T6: depth=200m, high noise 1m",
     noise_std=1.0, sub_pattern="figure8", ship_moving=True, sub_depth=200.0)
test("T7: depth=3000m (very deep), ship moving",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=3000.0)
test("T8: lawnmower, depth=200m, ship moving",
     noise_std=0.3, sub_pattern="lawnmower", ship_moving=True, sub_depth=200.0)
test("T9: lawnmower, depth=200m, ship STOPPED",
     noise_std=0.3, sub_pattern="lawnmower", ship_moving=False, sub_depth=200.0)
test("T10: lawnmower, depth=1000m (deep), ship moving",
     noise_std=0.3, sub_pattern="lawnmower", ship_moving=True, sub_depth=1000.0)

# ======================================================================
# PF convergence tests
# ======================================================================
print("\n" + "=" * 60)
print("PARTICLE FILTER CONVERGENCE -- SHIP + SUBMARINE (with depth)")
print("=" * 60, "\n")

test("T1-PF: depth=200m, ship moving, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=200.0,
     filter_type="PF")
test("T2-PF: depth=1000m (deep), ship moving, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=1000.0,
     filter_type="PF")
test("T3-PF: depth=0m (surface), ship moving, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=0.0,
     filter_type="PF")
test("T4-PF: depth=200m, ship STOPPED, sub figure8",
     noise_std=0.3, sub_pattern="figure8", ship_moving=False, sub_depth=200.0,
     filter_type="PF")
test("T5-PF: depth=200m, low noise 0.05m",
     noise_std=0.05, sub_pattern="figure8", ship_moving=True, sub_depth=200.0,
     filter_type="PF")
test("T6-PF: depth=200m, high noise 1m",
     noise_std=1.0, sub_pattern="figure8", ship_moving=True, sub_depth=200.0,
     filter_type="PF")
test("T7-PF: depth=3000m (very deep), ship moving",
     noise_std=0.3, sub_pattern="figure8", ship_moving=True, sub_depth=3000.0,
     filter_type="PF")
test("T8-PF: lawnmower, depth=200m, ship moving",
     noise_std=0.3, sub_pattern="lawnmower", ship_moving=True, sub_depth=200.0,
     filter_type="PF")
test("T9-PF: lawnmower, depth=200m, ship STOPPED",
     noise_std=0.3, sub_pattern="lawnmower", ship_moving=False, sub_depth=200.0,
     filter_type="PF")
test("T10-PF: lawnmower, depth=1000m (deep), ship moving",
     noise_std=0.3, sub_pattern="lawnmower", ship_moving=True, sub_depth=1000.0,
     filter_type="PF")

# ======================================================================
# Head-to-head: same seed, same measurements, different filter
# ======================================================================
print("\n" + "=" * 60)
print("HEAD-TO-HEAD: EKF vs PF (same seed, 5 trials)")
print("=" * 60, "\n")

def smoothness(errors):
    """Jitter metric: std of successive error deltas.  Lower = smoother."""
    if len(errors) < 3:
        return float('nan')
    arr = np.array(errors)
    deltas = np.diff(arr)
    return float(np.std(deltas))


ekf_pe_all, pf_pe_all = [], []
ekf_he_all, pf_he_all = [], []
ekf_sm_all, pf_sm_all = [], []

N_SEEDS = 10
for seed in range(N_SEEDS):
    pe_ekf, he_ekf, _ = run_test(
        noise_std=0.3, sub_depth=200.0, filter_type="EKF", seed=seed)
    pe_pf, he_pf, _ = run_test(
        noise_std=0.3, sub_depth=200.0, filter_type="PF", seed=seed)

    ekf_last = np.mean(pe_ekf[-20:]) if pe_ekf else float('nan')
    pf_last = np.mean(pe_pf[-20:]) if pe_pf else float('nan')
    ekf_he = np.degrees(np.mean(he_ekf[-20:])) if he_ekf else float('nan')
    pf_he = np.degrees(np.mean(he_pf[-20:])) if he_pf else float('nan')
    ekf_sm = smoothness(pe_ekf[-100:])
    pf_sm = smoothness(pe_pf[-100:])

    ekf_pe_all.append(ekf_last)
    pf_pe_all.append(pf_last)
    ekf_he_all.append(ekf_he)
    pf_he_all.append(pf_he)
    ekf_sm_all.append(ekf_sm)
    pf_sm_all.append(pf_sm)

    print(f"  Seed {seed:2d}: EKF pos={ekf_last:6.1f}m head={ekf_he:5.0f}deg "
          f"jitter={ekf_sm:.2f}  |  "
          f"PF pos={pf_last:6.1f}m head={pf_he:5.0f}deg jitter={pf_sm:.2f}")

print(f"\n  SUMMARY ({N_SEEDS} seeds):")
print(f"    {'Metric':<20s} {'EKF':>10s} {'PF':>10s}  {'Winner':>8s}")
print(f"    {'-'*52}")
empe = np.nanmean(ekf_pe_all)
pmpe = np.nanmean(pf_pe_all)
emhe = np.nanmean(ekf_he_all)
pmhe = np.nanmean(pf_he_all)
emsm = np.nanmean(ekf_sm_all)
pmsm = np.nanmean(pf_sm_all)
print(f"    {'Pos err (last20)':<20s} {empe:>9.1f}m {pmpe:>9.1f}m "
      f" {'PF' if pmpe < empe else 'EKF':>8s}")
print(f"    {'Head err (last20)':<20s} {emhe:>8.0f}deg {pmhe:>8.0f}deg "
      f" {'PF' if pmhe < emhe else 'EKF':>8s}")
print(f"    {'Jitter (last100)':<20s} {emsm:>10.2f} {pmsm:>10.2f} "
      f" {'PF' if pmsm < emsm else 'EKF':>8s}")
print(f"\n    Jitter = std of successive position error deltas. Lower = smoother.")

# ======================================================================
# Head-to-head: LAWNMOWER pattern
# ======================================================================
print("\n" + "=" * 60)
print("HEAD-TO-HEAD: LAWNMOWER (EKF vs PF, same seed, 10 trials)")
print("=" * 60, "\n")

ekf_pe_lm, pf_pe_lm = [], []
ekf_he_lm, pf_he_lm = [], []
ekf_sm_lm, pf_sm_lm = [], []

for seed in range(N_SEEDS):
    pe_ekf, he_ekf, _ = run_test(
        duration=200.0, noise_std=0.3, sub_depth=200.0,
        sub_pattern="lawnmower", filter_type="EKF", seed=seed)
    pe_pf, he_pf, est_pf = run_test(
        duration=200.0, noise_std=0.3, sub_depth=200.0,
        sub_pattern="lawnmower", filter_type="PF", seed=seed)

    ekf_last = np.mean(pe_ekf[-20:]) if pe_ekf else float('nan')
    pf_last = np.mean(pe_pf[-20:]) if pe_pf else float('nan')
    ekf_he_v = np.degrees(np.mean(he_ekf[-20:])) if he_ekf else float('nan')
    pf_he_v = np.degrees(np.mean(he_pf[-20:])) if he_pf else float('nan')
    ekf_sm_v = smoothness(pe_ekf[-100:])
    pf_sm_v = smoothness(pe_pf[-100:])

    ekf_pe_lm.append(ekf_last)
    pf_pe_lm.append(pf_last)
    ekf_he_lm.append(ekf_he_v)
    pf_he_lm.append(pf_he_v)
    ekf_sm_lm.append(ekf_sm_v)
    pf_sm_lm.append(pf_sm_v)

    resp = est_pf.respawn_count if hasattr(est_pf, 'respawn_count') else '?'
    print(f"  Seed {seed:2d}: EKF pos={ekf_last:6.1f}m head={ekf_he_v:5.0f}deg "
          f"jitter={ekf_sm_v:.2f}  |  "
          f"PF pos={pf_last:6.1f}m head={pf_he_v:5.0f}deg "
          f"jitter={pf_sm_v:.2f} resp={resp}")

print(f"\n  LAWNMOWER SUMMARY ({N_SEEDS} seeds):")
print(f"    {'Metric':<20s} {'EKF':>10s} {'PF':>10s}  {'Winner':>8s}")
print(f"    {'-'*52}")
empe_l = np.nanmean(ekf_pe_lm)
pmpe_l = np.nanmean(pf_pe_lm)
emhe_l = np.nanmean(ekf_he_lm)
pmhe_l = np.nanmean(pf_he_lm)
emsm_l = np.nanmean(ekf_sm_lm)
pmsm_l = np.nanmean(pf_sm_lm)
print(f"    {'Pos err (last20)':<20s} {empe_l:>9.1f}m {pmpe_l:>9.1f}m "
      f" {'PF' if pmpe_l < empe_l else 'EKF':>8s}")
print(f"    {'Head err (last20)':<20s} {emhe_l:>8.0f}deg {pmhe_l:>8.0f}deg "
      f" {'PF' if pmhe_l < emhe_l else 'EKF':>8s}")
print(f"    {'Jitter (last100)':<20s} {emsm_l:>10.2f} {pmsm_l:>10.2f} "
      f" {'PF' if pmsm_l < emsm_l else 'EKF':>8s}")
pf_divg = sum(1 for p in pf_pe_lm if p > 100)
ekf_divg = sum(1 for e in ekf_pe_lm if e > 100)
print(f"    Catastrophic (>100m): EKF {ekf_divg}/{N_SEEDS}, PF {pf_divg}/{N_SEEDS}")
