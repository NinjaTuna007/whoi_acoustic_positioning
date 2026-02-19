#!/usr/bin/env python3
"""
Automated UKF parameter tuning via headless Monte Carlo simulation.

Runs many short simulated missions with random trajectories for both the
AUV and the ship, collects position/heading error and filter consistency
metrics, and uses scipy.optimize.differential_evolution to find optimal
noise parameters for the current-augmented UnicycleUKF.

Usage:
    python tune_ukf.py                          # defaults: sentry config
    python tune_ukf.py --filter-config sentry_1rx --vehicle-config sentry
    python tune_ukf.py --n-trials 10 --sim-duration 400
    python tune_ukf.py --output tuned_params.yaml
    python tune_ukf.py --quick                  # fast smoke test
"""

import argparse
import sys
import os
import time
import numpy as np
import yaml
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from whoi_ap.vehicle import Vehicle, Ship, ScriptedTrajectory
from whoi_ap.acoustics import AcousticChannel
from whoi_ap.estimator import UnicycleUKF
from whoi_ap.config_loader import (load_vehicle_config, load_filter_config,
                                   cfg_diag_cov)


# ---------------------------------------------------------------------------
# Headless trial
# ---------------------------------------------------------------------------
def run_trial(
    params: dict,
    vcfg: dict,
    fcfg: dict,
    duration: float = 400.0,
    dt: float = 0.05,
    seed: Optional[int] = None,
) -> dict:
    """
    Run a single headless simulation trial and return error metrics.

    Uses dt=0.05 (20 Hz) by default — much faster than the 60 fps display
    loop, and the continuous-time noise model is frame-rate independent so
    filter behaviour is essentially identical.
    """
    if seed is not None:
        np.random.seed(seed)

    auv = vcfg.get("auv", {})
    shp = vcfg.get("ship", {})
    ch = fcfg.get("channel", {})

    modem_list = auv.get("modems", [
        {"id": "front", "offset": auv.get("length", 1.0) / 2},
        {"id": "back", "offset": -auv.get("length", 1.0) / 2},
    ])

    dive_cfg = auv.get("dive", None)
    start_heading = auv.get("start_theta", 0.5)

    if dive_cfg:
        sub = Vehicle(
            x=auv.get("start_x", 50.0),
            y=auv.get("start_y", 0.0),
            theta=dive_cfg.get("heading", start_heading),
            speed=dive_cfg.get("horizontal_speed", 1.0),
            length=auv.get("length", 1.0),
            depth=0.0,
            modems=modem_list,
        )
        dive_phase = True
        dive_target = dive_cfg.get("target_depth", 2000.0)
        dive_rate = dive_cfg.get("dive_rate", 0.5)
        sub.depth_rate = dive_rate
        sub_traj = ScriptedTrajectory("straight")
    else:
        sub = Vehicle(
            x=auv.get("start_x", 500.0),
            y=auv.get("start_y", -300.0),
            theta=start_heading,
            speed=auv.get("default_speed", 1.5),
            length=auv.get("length", 1.0),
            depth=auv.get("default_depth", 200.0),
            modems=modem_list,
        )
        dive_phase = False
        dive_target = 0.0
        dive_rate = 0.0
        sub_traj = ScriptedTrajectory("random")

    receiver_offsets = fcfg.get("receiver_offsets", [0.0])
    ship = Ship(
        x=shp.get("start_x", 0.0),
        y=shp.get("start_y", 0.0),
        theta=shp.get("start_theta", 0.0),
        speed=shp.get("default_speed", 2.0),
        length=shp.get("length", 30.0),
        receiver_offsets=receiver_offsets,
    )
    ship_traj = ScriptedTrajectory("random")

    modem_ids = [m["id"] for m in sub.modems]
    channel = AcousticChannel(
        get_receiver_positions=lambda: ship.receiver_positions,
        n_receivers=ship.n_receivers,
        modem_ids=modem_ids,
        broadcast_interval=ch.get("broadcast_interval", 1.0),
        stagger_delay=ch.get("stagger_delay", None),
        range_noise_std=ch.get("range_noise_std", 0.3),
        depth_noise_std=ch.get("depth_noise_std", 1.0),
        packet_drop_prob=ch.get("packet_drop_prob", 0.05),
        outlier_prob=ch.get("outlier_prob", 0.02),
        outlier_scale=ch.get("outlier_scale", 50.0),
    )

    modem_offsets = {m["id"]: m["offset"] for m in sub.modems}
    uukf_base = fcfg.get("unicycle_ukf", {})
    mission_depth = uukf_base.get("mission_depth", sub.depth)
    vx0 = sub.speed * np.cos(sub.theta)
    vy0 = sub.speed * np.sin(sub.theta)
    ig = np.array([sub.x, sub.y, mission_depth, sub.theta, vx0, vy0])
    ic = cfg_diag_cov(uukf_base.get(
        "initial_cov_diag", [100.0, 100.0, 1.0, 0.5, 0.5, 0.5]))

    ukf = UnicycleUKF(
        modem_offsets=modem_offsets,
        initial_state=ig.copy(),
        initial_cov=ic,
        accel_noise=params["sigma_a"],
        turn_noise=params["sigma_w"],
        depth_noise=params.get("sigma_d", 0.01),
        gate_sigma=params["gate_sigma"],
        alpha=params.get("alpha", 1.5),
        beta=params.get("beta", 2.0),
        kappa=params.get("kappa", 0.0),
        mission_depth=mission_depth,
        tdoa_noise_scale=params.get("tdoa_noise_scale",
                                    uukf_base.get("tdoa_noise_scale", 1.0)),
    )
    ukf.initialized = True

    # Ocean current (OU process) — strength = stationary std per component
    cur_cfg = vcfg.get("current", {})
    current = np.zeros(2)
    current_strength = cur_cfg.get("strength", 0.0)
    current_tau = max(cur_cfg.get("tau", 300.0), 1.0)
    current_sigma = current_strength * np.sqrt(2.0 / current_tau)

    # Pre-compute step counters for speed-change intervals
    speed_change_steps = max(int(30.0 / dt), 1)
    ship_speed_steps = max(int(45.0 / dt), 1)

    # Metrics accumulators
    pos_errors = []
    heading_errors = []
    nees_values = []
    inside_ellipse = 0
    total_meas = 0

    t = 0.0
    step = 0
    n_steps = int(duration / dt)

    while step < n_steps:
        # Dive transition
        if dive_phase and sub.depth >= dive_target:
            dive_phase = False
            sub.depth = dive_target
            sub.depth_rate = 0.0
            sub_traj = ScriptedTrajectory("random")

        sub.set_turn_rate(sub_traj.get_turn_rate(t))

        # Random speed perturbations
        if step % speed_change_steps == 0:
            sub_max = auv.get("max_speed", 1.5)
            sub.speed = np.clip(sub.speed + np.random.uniform(-0.3, 0.3),
                                0.3, sub_max)

        sub.update(dt)

        # Current drift
        if current_strength > 0:
            sdt = np.sqrt(dt)
            current += (-current / current_tau * dt
                        + current_sigma * sdt * np.random.randn(2))
            sub.x += current[0] * dt
            sub.y += current[1] * dt

        # Ship
        ship.set_turn_rate(ship_traj.get_turn_rate(t))
        if step % ship_speed_steps == 0:
            ship_max = shp.get("max_speed", 5.0)
            ship.speed = np.clip(ship.speed + np.random.uniform(-0.2, 0.2),
                                 0.0, ship_max)
        ship.update(dt)

        # Broadcast & receive
        channel.try_broadcast(t, sub.modem_positions(), depth=sub.depth)
        ukf.predict(t)

        received = channel.try_receive(t)

        # Detect simultaneous pairs for TDOA
        from collections import defaultdict
        tdoa_groups = defaultdict(dict)
        for m in received:
            tdoa_groups[(m.t_send, m.receiver_id)][m.modem_id] = m
        modem_id_list = [md["id"] for md in sub.modems]
        paired_set = set()
        tdoa_pairs = []
        if len(modem_id_list) >= 2:
            mid_a, mid_b = modem_id_list[0], modem_id_list[1]
            for key, group in tdoa_groups.items():
                if mid_a in group and mid_b in group:
                    tdoa_pairs.append((group[mid_a], group[mid_b]))
                    paired_set.add(id(group[mid_a]))
                    paired_set.add(id(group[mid_b]))

        def _record(est):
            nonlocal total_meas, inside_ellipse
            if est and est.valid:
                total_meas += 1
                true_pos = np.array([sub.x, sub.y])
                est_pos = np.array([est.x, est.y])
                pe = np.linalg.norm(true_pos - est_pos)
                pos_errors.append(pe)
                he = abs(((sub.theta - est.theta) + np.pi) % (2*np.pi) - np.pi)
                heading_errors.append(he)
                dx = true_pos - est_pos
                P_pos = ukf.P[:2, :2]
                try:
                    P_inv = np.linalg.inv(P_pos)
                    nees = float(dx @ P_inv @ dx)
                    nees_values.append(nees)
                    if nees < 5.991:
                        inside_ellipse += 1
                except np.linalg.LinAlgError:
                    pass

        for m in received:
            if id(m) in paired_set:
                continue
            ukf.set_measurement_noise(channel.range_noise_std)
            est = ukf.update(m.modem_id, m.slant_range_meas,
                             m.t_send, m.receiver_pos)
            _record(est)

        for ma, mb in tdoa_pairs:
            ukf.set_measurement_noise(channel.range_noise_std)
            est = ukf.update(ma.modem_id, ma.slant_range_meas,
                             ma.t_send, ma.receiver_pos)
            est = ukf.update_tdoa(
                ma.slant_range_meas, mb.slant_range_meas,
                modem_id_list[0], modem_id_list[1],
                ma.t_send, ma.receiver_pos)
            _record(est)

        t += dt
        step += 1

    if len(pos_errors) == 0:
        return {"pos_rmse": 1e6, "heading_rmse": np.pi,
                "nees_mean": 1e6, "coverage_95": 0.0,
                "n_measurements": 0, "diverged": True}

    pe_arr = np.array(pos_errors)
    he_arr = np.array(heading_errors)
    nees_arr = np.array(nees_values) if nees_values else np.array([1e6])

    tail = pe_arr[int(0.9 * len(pe_arr)):]
    diverged = bool(np.median(tail) > 500.0)

    return {
        "pos_rmse": float(np.sqrt(np.mean(pe_arr**2))),
        "heading_rmse": float(np.sqrt(np.mean(he_arr**2))),
        "nees_mean": float(np.mean(nees_arr)),
        "coverage_95": float(inside_ellipse / max(len(nees_values), 1)),
        "n_measurements": total_meas,
        "diverged": diverged,
    }


# ---------------------------------------------------------------------------
# Cost function for optimizer
# ---------------------------------------------------------------------------
def cost_function(
    x: np.ndarray,
    vcfg: dict,
    fcfg: dict,
    n_trials: int = 10,
    duration: float = 400.0,
) -> float:
    """
    Run n_trials Monte Carlo sims with given parameters and return cost.

    x = [sigma_a, sigma_w, sigma_d, gate_sigma, alpha]
    """
    sigma_a, sigma_w, sigma_d, gate_sigma, alpha = x

    params = {
        "sigma_a": sigma_a,
        "sigma_w": sigma_w,
        "sigma_d": sigma_d,
        "gate_sigma": gate_sigma,
        "alpha": alpha,
    }

    metrics = []
    for i in range(n_trials):
        m = run_trial(params, vcfg, fcfg, duration=duration,
                      seed=1000 + i)
        metrics.append(m)

    avg_rmse = np.mean([m["pos_rmse"] for m in metrics])
    avg_he = np.mean([m["heading_rmse"] for m in metrics])
    avg_nees = np.mean([m["nees_mean"] for m in metrics])
    avg_cov = np.mean([m["coverage_95"] for m in metrics])
    n_div = sum(m["diverged"] for m in metrics)

    cost = avg_rmse
    nees_penalty = abs(avg_nees - 2.0) * 5.0
    cost += nees_penalty
    cov_penalty = abs(avg_cov - 0.95) * 100.0
    cost += cov_penalty
    cost += np.degrees(avg_he) * 2.0
    cost += n_div * 500.0

    return cost


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Auto-tune UnicycleUKF noise parameters")
    parser.add_argument("--filter-config", default="sentry_1rx",
                        help="Filter config name (default: sentry_1rx)")
    parser.add_argument("--vehicle-config", default="sentry",
                        help="Vehicle config name (default: sentry)")
    parser.add_argument("--n-trials", type=int, default=10,
                        help="Monte Carlo trials per evaluation (default: 10)")
    parser.add_argument("--sim-duration", type=float, default=400.0,
                        help="Sim duration per trial in seconds (default: 400)")
    parser.add_argument("--max-iter", type=int, default=50,
                        help="Max optimizer iterations (default: 50)")
    parser.add_argument("--pop-size", type=int, default=10,
                        help="DE population size multiplier (default: 10)")
    parser.add_argument("--output", default=None,
                        help="Output YAML file for best params")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer trials, shorter sims")
    args = parser.parse_args()

    if args.quick:
        args.n_trials = min(args.n_trials, 5)
        args.sim_duration = min(args.sim_duration, 200.0)
        args.max_iter = min(args.max_iter, 20)
        args.pop_size = min(args.pop_size, 8)

    vcfg = load_vehicle_config(args.vehicle_config)
    fcfg = load_filter_config(args.filter_config)

    print("=" * 60)
    print("UnicycleUKF Parameter Tuning")
    print("=" * 60)
    print(f"Filter config : {args.filter_config}")
    print(f"Vehicle config: {args.vehicle_config}")
    print(f"Trials/eval   : {args.n_trials}")
    print(f"Sim duration  : {args.sim_duration}s")
    print(f"Max iterations: {args.max_iter}")
    n_params = 5
    print(f"Population    : {args.pop_size} (total = {args.pop_size * n_params})")
    print()

    print("Benchmarking single evaluation...")
    bench_params = [0.15, 0.3, 0.01, 20.0, 1.5]
    t_bench = time.time()
    _ = cost_function(bench_params, vcfg, fcfg,
                      n_trials=args.n_trials, duration=args.sim_duration)
    eval_time = time.time() - t_bench
    pop_total = args.pop_size * n_params
    est_gen = eval_time * pop_total
    print(f"  1 eval = {eval_time:.1f}s  "
          f"→ 1 generation ≈ {est_gen:.0f}s ({est_gen/60:.1f}min)")
    print()

    bounds = [
        (0.05, 2.0),    # sigma_a
        (0.02, 1.0),    # sigma_w
        (0.001, 0.5),   # sigma_d
        (5.0, 30.0),    # gate_sigma
        (0.5, 2.0),     # alpha
    ]

    param_names = ["sigma_a", "sigma_w", "sigma_d",
                   "gate_sigma", "alpha"]

    gen_count = [0]
    t0 = time.time()

    def callback(xk, convergence=0):
        gen_count[0] += 1
        elapsed = time.time() - t0
        print(f"  gen {gen_count[0]:3d}  "
              f"convergence={convergence:.4f}  "
              f"elapsed={elapsed:.0f}s ({elapsed/60:.1f}min)  "
              f"best=[{', '.join(f'{v:.4f}' for v in xk)}]")
        sys.stdout.flush()

    print("Starting differential evolution...")
    print(f"  Parameters: {param_names}")
    print(f"  Bounds: {bounds}")
    print()
    sys.stdout.flush()

    try:
        from scipy.optimize import differential_evolution

        result = differential_evolution(
            cost_function,
            bounds,
            args=(vcfg, fcfg, args.n_trials, args.sim_duration),
            maxiter=args.max_iter,
            popsize=args.pop_size,
            tol=0.3,
            seed=42,
            callback=callback,
            disp=True,
            workers=1,
            updating='deferred',
        )
    except ImportError:
        print("ERROR: scipy is required. Install with: pip install scipy")
        sys.exit(1)

    print()
    print("=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Best cost: {result.fun:.4f}")
    print(f"Converged: {result.success}")
    print(f"Iterations: {result.nit}")
    print()

    best = {}
    for name, val in zip(param_names, result.x):
        best[name] = round(float(val), 6)
        print(f"  {name:15s} = {val:.6f}")

    print()
    print("Running validation (30 trials, 400s each)...")
    sys.stdout.flush()
    final_params = {
        "sigma_a": best["sigma_a"],
        "sigma_w": best["sigma_w"],
        "sigma_d": best["sigma_d"],
        "gate_sigma": best["gate_sigma"],
        "alpha": best["alpha"],
    }
    val_metrics = []
    for i in range(30):
        m = run_trial(final_params, vcfg, fcfg,
                      duration=400.0, seed=5000 + i)
        val_metrics.append(m)

    avg_rmse = np.mean([m["pos_rmse"] for m in val_metrics])
    avg_he = np.mean([m["heading_rmse"] for m in val_metrics])
    avg_nees = np.mean([m["nees_mean"] for m in val_metrics])
    avg_cov = np.mean([m["coverage_95"] for m in val_metrics])
    n_div = sum(m["diverged"] for m in val_metrics)

    print(f"  Pos RMSE   : {avg_rmse:.2f} m")
    print(f"  Head RMSE  : {np.degrees(avg_he):.2f} deg")
    print(f"  NEES mean  : {avg_nees:.3f}  (ideal: 2.0)")
    print(f"  95% cov    : {avg_cov:.3f}  (ideal: 0.95)")
    print(f"  Diverged   : {n_div}/30")

    output_data = {
        "unicycle_ukf_tuned": {
            "accel_noise": best["sigma_a"],
            "turn_noise": best["sigma_w"],
            "depth_noise": best["sigma_d"],
            "gate_sigma": best["gate_sigma"],
            "alpha": best["alpha"],
            "beta": 2.0,
            "kappa": 0.0,
        },
        "validation": {
            "pos_rmse_m": round(float(avg_rmse), 2),
            "heading_rmse_deg": round(float(np.degrees(avg_he)), 2),
            "nees_mean": round(float(avg_nees), 3),
            "coverage_95": round(float(avg_cov), 3),
            "diverged_fraction": round(float(n_div / 30), 3),
            "n_trials": 30,
            "sim_duration_s": 400.0,
        }
    }

    outfile = args.output or "tuned_ukf_params.yaml"
    with open(outfile, "w") as f:
        yaml.dump(output_data, f, default_flow_style=False, sort_keys=False)
    print(f"\nResults written to {outfile}")


if __name__ == "__main__":
    main()
