#!/usr/bin/env python3
"""Convergence tests: EKF vs Particle Filter, configurable receiver counts."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import numpy as np
from whoi_ap.vehicle import Vehicle, Ship, ScriptedTrajectory
from whoi_ap.acoustics import AcousticChannel
from whoi_ap.estimator import EKFEstimator, ParticleFilterEstimator
from whoi_ap.config_loader import load_vehicle_config, load_filter_config, cfg_diag_cov


def run_test(duration=120.0, dt=0.01, sub_pattern="figure8",
             ship_moving=True, filter_type="EKF", seed=None,
             vcfg=None, fcfg=None):

    if seed is not None:
        np.random.seed(seed)

    if vcfg is None:
        vcfg = load_vehicle_config()
    if fcfg is None:
        fcfg = load_filter_config("2_receivers")

    auv_cfg = vcfg.get("auv", {})
    shp_cfg = vcfg.get("ship", {})
    ch_cfg = fcfg.get("channel", {})

    modem_list = auv_cfg.get("modems", [
        {"id": "front", "offset": auv_cfg.get("length", 1.0) / 2},
        {"id": "back", "offset": -auv_cfg.get("length", 1.0) / 2},
    ])

    sub = Vehicle(
        x=auv_cfg.get("start_x", 500.0),
        y=auv_cfg.get("start_y", -300.0),
        theta=0.3,
        speed=auv_cfg.get("default_speed", 1.5),
        length=auv_cfg.get("length", 1.0),
        depth=auv_cfg.get("default_depth", 200.0),
        modems=modem_list,
    )

    receiver_offsets = fcfg.get("receiver_offsets", [10.0, -10.0])
    ship_speed = shp_cfg.get("default_speed", 2.0) if ship_moving else 0.0
    ship = Ship(
        x=shp_cfg.get("start_x", 0.0),
        y=shp_cfg.get("start_y", 0.0),
        theta=0.0,
        speed=ship_speed,
        length=shp_cfg.get("length", 30.0),
        receiver_offsets=receiver_offsets,
    )

    noise_std = ch_cfg.get("range_noise_std", 0.3)
    modem_ids = [m["id"] for m in sub.modems]
    channel = AcousticChannel(
        get_receiver_positions=lambda: ship.receiver_positions,
        n_receivers=ship.n_receivers,
        modem_ids=modem_ids,
        broadcast_interval=ch_cfg.get("broadcast_interval", 1.0),
        stagger_delay=ch_cfg.get("stagger_delay", None),
        range_noise_std=noise_std,
        depth_noise_std=ch_cfg.get("depth_noise_std", 1.0),
        packet_drop_prob=ch_cfg.get("packet_drop_prob", 0.05),
        outlier_prob=ch_cfg.get("outlier_prob", 0.02),
        outlier_scale=ch_cfg.get("outlier_scale", 50.0),
    )

    vx0 = sub.speed * np.cos(sub.theta)
    vy0 = sub.speed * np.sin(sub.theta)
    ig = np.array([sub.x, sub.y, vx0, vy0])

    if filter_type == "PF":
        pf_cfg = fcfg.get("pf", {})
        ic = cfg_diag_cov(pf_cfg.get("initial_cov_diag", [1, 1, 0.5, 0.5]))
        estimator = ParticleFilterEstimator(
            vehicle_length=sub.L, initial_state=ig.copy(), initial_cov=ic,
            accel_noise=pf_cfg.get("accel_noise", 0.5),
            n_particles=pf_cfg.get("n_particles", 50000),
            resample_threshold=pf_cfg.get("resample_threshold", 0.3),
            roughening_std=pf_cfg.get("roughening_std", 0.01),
            rejuvenation_frac=pf_cfg.get("rejuvenation_frac", 0.03),
            divergence_guard=pf_cfg.get("divergence_guard", 50.0),
            gate_sigma=pf_cfg.get("gate_sigma", 5.0),
            warmup_meas=pf_cfg.get("warmup_meas", 40),
        )
    else:
        ekf_cfg = fcfg.get("ekf", {})
        ic = cfg_diag_cov(ekf_cfg.get("initial_cov_diag", [1, 1, 0.5, 0.5]))
        estimator = EKFEstimator(
            vehicle_length=sub.L, initial_state=ig.copy(), initial_cov=ic,
            accel_noise=ekf_cfg.get("accel_noise", 0.5),
            gate_sigma=ekf_cfg.get("gate_sigma", 5.0),
        )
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

        channel.try_broadcast(sim_time, sub.modem_positions(), depth=sub.depth)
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


def smoothness(errors):
    """Jitter metric: std of successive error deltas.  Lower = smoother."""
    if len(errors) < 3:
        return float('nan')
    arr = np.array(errors)
    deltas = np.diff(arr)
    return float(np.std(deltas))


# ======================================================================
# Load configs
# ======================================================================
vcfg = load_vehicle_config()
fcfg_2rx = load_filter_config("2_receivers")
fcfg_1rx = load_filter_config("1_receiver")

# ======================================================================
# 2-RECEIVER EKF
# ======================================================================
print("=" * 60)
print("EKF CONVERGENCE -- 2 RECEIVERS")
print("=" * 60, "\n")

test("T1: figure8, ship moving",
     sub_pattern="figure8", ship_moving=True, vcfg=vcfg, fcfg=fcfg_2rx)
test("T2: figure8, ship STOPPED",
     sub_pattern="figure8", ship_moving=False, vcfg=vcfg, fcfg=fcfg_2rx)
test("T3: lawnmower, ship moving",
     sub_pattern="lawnmower", ship_moving=True, vcfg=vcfg, fcfg=fcfg_2rx)
test("T4: lawnmower, ship STOPPED",
     sub_pattern="lawnmower", ship_moving=False, vcfg=vcfg, fcfg=fcfg_2rx)

# ======================================================================
# 2-RECEIVER PF
# ======================================================================
print("\n" + "=" * 60)
print("PF CONVERGENCE -- 2 RECEIVERS")
print("=" * 60, "\n")

test("T1-PF: figure8, ship moving",
     sub_pattern="figure8", ship_moving=True, filter_type="PF",
     vcfg=vcfg, fcfg=fcfg_2rx)
test("T2-PF: figure8, ship STOPPED",
     sub_pattern="figure8", ship_moving=False, filter_type="PF",
     vcfg=vcfg, fcfg=fcfg_2rx)
test("T3-PF: lawnmower, ship moving",
     sub_pattern="lawnmower", ship_moving=True, filter_type="PF",
     vcfg=vcfg, fcfg=fcfg_2rx)
test("T4-PF: lawnmower, ship STOPPED",
     sub_pattern="lawnmower", ship_moving=False, filter_type="PF",
     vcfg=vcfg, fcfg=fcfg_2rx)

# ======================================================================
# 1-RECEIVER EKF
# ======================================================================
print("\n" + "=" * 60)
print("EKF CONVERGENCE -- 1 RECEIVER")
print("=" * 60, "\n")

test("T1-1RX: figure8, ship moving",
     sub_pattern="figure8", ship_moving=True, vcfg=vcfg, fcfg=fcfg_1rx)
test("T2-1RX: figure8, ship STOPPED",
     sub_pattern="figure8", ship_moving=False, vcfg=vcfg, fcfg=fcfg_1rx)
test("T3-1RX: lawnmower, ship moving",
     sub_pattern="lawnmower", ship_moving=True, vcfg=vcfg, fcfg=fcfg_1rx)

# ======================================================================
# 1-RECEIVER PF
# ======================================================================
print("\n" + "=" * 60)
print("PF CONVERGENCE -- 1 RECEIVER")
print("=" * 60, "\n")

test("T1-1RX-PF: figure8, ship moving",
     sub_pattern="figure8", ship_moving=True, filter_type="PF",
     vcfg=vcfg, fcfg=fcfg_1rx)
test("T2-1RX-PF: figure8, ship STOPPED",
     sub_pattern="figure8", ship_moving=False, filter_type="PF",
     vcfg=vcfg, fcfg=fcfg_1rx)
test("T3-1RX-PF: lawnmower, ship moving",
     sub_pattern="lawnmower", ship_moving=True, filter_type="PF",
     vcfg=vcfg, fcfg=fcfg_1rx)

# ======================================================================
# Head-to-head: 2rx vs 1rx, EKF, 10 seeds
# ======================================================================
print("\n" + "=" * 60)
print("HEAD-TO-HEAD: 2RX vs 1RX (EKF, 10 seeds)")
print("=" * 60, "\n")

N_SEEDS = 10
r2_pe, r1_pe, r2_he, r1_he = [], [], [], []
for seed in range(N_SEEDS):
    pe2, he2, _ = run_test(filter_type="EKF", seed=seed, vcfg=vcfg, fcfg=fcfg_2rx)
    pe1, he1, _ = run_test(filter_type="EKF", seed=seed, vcfg=vcfg, fcfg=fcfg_1rx)
    r2_last = np.mean(pe2[-20:]) if pe2 else float('nan')
    r1_last = np.mean(pe1[-20:]) if pe1 else float('nan')
    r2_h = np.degrees(np.mean(he2[-20:])) if he2 else float('nan')
    r1_h = np.degrees(np.mean(he1[-20:])) if he1 else float('nan')
    r2_pe.append(r2_last); r1_pe.append(r1_last)
    r2_he.append(r2_h); r1_he.append(r1_h)
    print(f"  Seed {seed:2d}: 2rx pos={r2_last:6.1f}m head={r2_h:5.0f}deg  |  "
          f"1rx pos={r1_last:6.1f}m head={r1_h:5.0f}deg")

print(f"\n  SUMMARY ({N_SEEDS} seeds):")
print(f"    {'Metric':<20s} {'2rx':>10s} {'1rx':>10s}")
print(f"    {'-'*44}")
print(f"    {'Pos err (last20)':<20s} {np.nanmean(r2_pe):>9.1f}m {np.nanmean(r1_pe):>9.1f}m")
print(f"    {'Head err (last20)':<20s} {np.nanmean(r2_he):>8.0f}deg {np.nanmean(r1_he):>8.0f}deg")
