#!/usr/bin/env python3
"""Headless simulation + analysis: ship + submarine with depth.

Supports both EKF and Particle Filter estimators via --filter flag.
Run with --compare for a side-by-side EKF vs PF analysis."""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from vehicle import Vehicle, Ship, ScriptedTrajectory
from acoustics import AcousticChannel
from estimator import EKFEstimator, ParticleFilterEstimator


def run_headless(
    duration: float = 120.0, dt: float = 0.01,
    sub_pattern: str = "figure8", noise_std: float = 0.3,
    broadcast_interval: float = 1.0, sub_length: float = 1.0,
    sub_speed: float = 1.5, sub_depth: float = 200.0,
    ship_speed: float = 2.0, ship_length: float = 30.0, baseline: float = 20.0,
    filter_type: str = "EKF", seed: int = None,
):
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
    ig = np.array([sub.x + 100.0, sub.y - 80.0,
                   vx0 + 0.5, vy0 - 0.3])

    if filter_type == "PF":
        estimator = ParticleFilterEstimator(
            vehicle_length=sub_length, initial_state=ig)
    else:
        estimator = EKFEstimator(vehicle_length=sub_length, initial_state=ig)
    estimator.set_measurement_noise(noise_std)

    sub_traj = ScriptedTrajectory(sub_pattern)
    ship_traj = ScriptedTrajectory("drift")

    times, true_x, true_y, true_theta = [], [], [], []
    ship_x_hist, ship_y_hist = [], []
    est_x, est_y, est_theta, est_v = [], [], [], []
    pos_errors, heading_errors = [], []
    cov_xx, cov_yy, cov_tt = [], [], []
    meas_times = []
    meas_slant_true: list[float] = []
    meas_slant_noisy: list[float] = []
    meas_horiz: list[float] = []
    meas_ids: list[str] = []

    sim_time = 0.0
    for step in range(int(duration / dt)):
        sub.set_turn_rate(sub_traj.get_turn_rate(sim_time))
        sub.update(dt)

        ship.set_turn_rate(ship_traj.get_turn_rate(sim_time))
        ship.update(dt)

        channel.try_broadcast(sim_time, sub.front_modem_pos,
                              sub.back_modem_pos, depth=sub.depth)
        for m in channel.try_receive(sim_time):
            meas_times.append(m.t_send)
            meas_slant_true.append(m.slant_range_true)
            meas_slant_noisy.append(m.slant_range_meas)
            meas_horiz.append(m.horizontal_range)
            meas_ids.append(m.modem_id)
            est = estimator.update(m.modem_id, m.horizontal_range,
                                   m.t_send, m.receiver_pos)
            if est and est.valid:
                est_x.append(est.x); est_y.append(est.y)
                est_theta.append(est.theta); est_v.append(est.v)
                pos_errors.append(np.linalg.norm(sub.position - est.position))
                he = abs(sub.theta - est.theta)
                heading_errors.append(min(he, 2*np.pi - he))
                cov_xx.append(est.covariance[0,0])
                cov_yy.append(est.covariance[1,1])
                cov_tt.append(est.covariance[2,2])

        if step % 10 == 0:
            times.append(sim_time)
            true_x.append(sub.x); true_y.append(sub.y)
            true_theta.append(sub.theta)
            ship_x_hist.append(ship.x); ship_y_hist.append(ship.y)
        sim_time += dt

    return {k: np.array(v) if isinstance(v, list) and v and isinstance(v[0], (int, float)) else v
            for k, v in locals().items()
            if k in ("times", "true_x", "true_y", "true_theta",
                      "ship_x_hist", "ship_y_hist",
                      "est_x", "est_y", "est_theta", "est_v",
                      "pos_errors", "heading_errors",
                      "cov_xx", "cov_yy", "cov_tt",
                      "meas_times", "meas_slant_true", "meas_slant_noisy",
                      "meas_horiz", "meas_ids")}


def plot_results(data, save_path="analysis_results.png", title_suffix=""):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Acoustic Positioning — Ship & Submarine{title_suffix}",
                 fontsize=16, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(data["true_x"], data["true_y"], "g-", lw=1, alpha=0.7, label="Sub (true)")
    ax.plot(data["est_x"], data["est_y"], "orange", lw=1, alpha=0.7, label="Sub (est)")
    ax.plot(data["ship_x_hist"], data["ship_y_hist"], "silver", lw=1.5, alpha=0.5, label="Ship")
    ax.plot(data["true_x"][0], data["true_y"][0], "go", ms=8, label="Sub start")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title("Trajectories"); ax.legend(fontsize=8); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

    n = len(data["pos_errors"])
    ax = axes[0, 1]
    ax.plot(range(n), data["pos_errors"], "r-", lw=0.8, alpha=0.7)
    if n > 10:
        w = min(20, n // 3)
        r = np.convolve(data["pos_errors"], np.ones(w)/w, mode="valid")
        ax.plot(np.arange(len(r))+w//2, r, "b-", lw=2, label=f"Rolling({w})")
    ax.set_xlabel("Meas #"); ax.set_ylabel("Pos Error (m)")
    ax.set_title("Position Error"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(range(n), np.degrees(data["heading_errors"]), "m-", lw=0.8, alpha=0.7)
    if n > 10:
        w = min(20, n // 3)
        r = np.convolve(np.degrees(data["heading_errors"]), np.ones(w)/w, mode="valid")
        ax.plot(np.arange(len(r))+w//2, r, "b-", lw=2, label=f"Rolling({w})")
    ax.set_xlabel("Meas #"); ax.set_ylabel("Head Error (deg)")
    ax.set_title("Heading Error"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.semilogy(range(n), np.sqrt(data["cov_xx"]), "r-", lw=1, label="std(x)")
    ax.semilogy(range(n), np.sqrt(data["cov_yy"]), "b-", lw=1, label="std(y)")
    ax.semilogy(range(n), np.degrees(np.sqrt(data["cov_tt"])), "m-", lw=1, label="std(vx) [m/s]")
    ax.set_xlabel("Meas #"); ax.set_ylabel("Std Dev")
    ax.set_title("Covariance"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    slant_err = data["meas_slant_noisy"] - data["meas_slant_true"]
    fm = np.array([m == "front" for m in data["meas_ids"]])
    ax.scatter(data["meas_times"][fm], slant_err[fm], c="red", s=10, alpha=0.5, label="Front")
    ax.scatter(data["meas_times"][~fm], slant_err[~fm], c="blue", s=10, alpha=0.5, label="Back")
    ax.axhline(0, color="white", lw=0.5, alpha=0.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Slant Range Error (m)")
    ax.set_title("Meas Noise"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.plot(range(n), data["est_v"], "orange", lw=1, alpha=0.7, label="Estimated")
    ax.axhline(1.5, color="green", lw=2, ls="--", label="True (1.5 m/s)")
    ax.set_xlabel("Meas #"); ax.set_ylabel("Speed (m/s)")
    ax.set_title("Speed"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {save_path}")
    plt.show()


def plot_comparison(ekf_data, pf_data, save_path="comparison_results.png"):
    """Side-by-side EKF vs PF comparison plot."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    fig.suptitle("EKF vs Particle Filter Comparison",
                 fontsize=16, fontweight="bold")

    # Trajectories
    ax = axes[0, 0]
    ax.plot(ekf_data["true_x"], ekf_data["true_y"], "g-", lw=1.5,
            alpha=0.7, label="True")
    ax.plot(ekf_data["est_x"], ekf_data["est_y"], color="orange", lw=1,
            alpha=0.7, label="EKF")
    ax.plot(pf_data["est_x"], pf_data["est_y"], color="cyan", lw=1,
            alpha=0.7, label="PF")
    ax.plot(ekf_data["ship_x_hist"], ekf_data["ship_y_hist"], "silver",
            lw=0.8, alpha=0.4, label="Ship")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title("Trajectories"); ax.legend(fontsize=8)
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

    # Position error overlay
    ax = axes[0, 1]
    ne, np_ = len(ekf_data["pos_errors"]), len(pf_data["pos_errors"])
    ax.plot(range(ne), ekf_data["pos_errors"], color="orange", lw=0.6,
            alpha=0.5, label="EKF")
    ax.plot(range(np_), pf_data["pos_errors"], color="cyan", lw=0.6,
            alpha=0.5, label="PF")
    if ne > 20:
        w = min(20, ne // 3)
        r = np.convolve(ekf_data["pos_errors"], np.ones(w)/w, mode="valid")
        ax.plot(np.arange(len(r))+w//2, r, color="orange", lw=2)
    if np_ > 20:
        w = min(20, np_ // 3)
        r = np.convolve(pf_data["pos_errors"], np.ones(w)/w, mode="valid")
        ax.plot(np.arange(len(r))+w//2, r, color="cyan", lw=2)
    ax.set_xlabel("Meas #"); ax.set_ylabel("Pos Error (m)")
    ax.set_title("Position Error"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Heading error overlay
    ax = axes[0, 2]
    ax.plot(range(ne), np.degrees(ekf_data["heading_errors"]),
            color="orange", lw=0.6, alpha=0.5, label="EKF")
    ax.plot(range(np_), np.degrees(pf_data["heading_errors"]),
            color="cyan", lw=0.6, alpha=0.5, label="PF")
    if ne > 20:
        w = min(20, ne // 3)
        r = np.convolve(np.degrees(ekf_data["heading_errors"]),
                        np.ones(w)/w, mode="valid")
        ax.plot(np.arange(len(r))+w//2, r, color="orange", lw=2)
    if np_ > 20:
        w = min(20, np_ // 3)
        r = np.convolve(np.degrees(pf_data["heading_errors"]),
                        np.ones(w)/w, mode="valid")
        ax.plot(np.arange(len(r))+w//2, r, color="cyan", lw=2)
    ax.set_xlabel("Meas #"); ax.set_ylabel("Head Error (deg)")
    ax.set_title("Heading Error"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Covariance overlay
    ax = axes[1, 0]
    ax.semilogy(range(ne), np.sqrt(ekf_data["cov_xx"]),
                color="orange", lw=1, label="EKF std(x)")
    ax.semilogy(range(np_), np.sqrt(pf_data["cov_xx"]),
                color="cyan", lw=1, label="PF std(x)")
    ax.set_xlabel("Meas #"); ax.set_ylabel("Std Dev (m)")
    ax.set_title("Position Uncertainty"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Speed comparison
    ax = axes[1, 1]
    ax.plot(range(ne), ekf_data["est_v"], color="orange", lw=0.8,
            alpha=0.7, label="EKF")
    ax.plot(range(np_), pf_data["est_v"], color="cyan", lw=0.8,
            alpha=0.7, label="PF")
    ax.axhline(1.5, color="green", lw=2, ls="--", label="True (1.5 m/s)")
    ax.set_xlabel("Meas #"); ax.set_ylabel("Speed (m/s)")
    ax.set_title("Speed Estimate"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Summary statistics
    ax = axes[1, 2]
    ax.axis("off")
    stats = []
    for label, d in [("EKF", ekf_data), ("PF", pf_data)]:
        pe = d["pos_errors"]
        he = d["heading_errors"]
        n = len(pe)
        if n > 20:
            stats.append({
                "label": label,
                "final_pe": pe[-1],
                "mean20_pe": np.mean(pe[-20:]),
                "mean_pe": np.mean(pe[n//2:]),
                "final_he": np.degrees(he[-1]),
                "mean20_he": np.degrees(np.mean(he[-20:])),
                "n": n,
            })
    if stats:
        txt = "SUMMARY\n" + "=" * 40 + "\n"
        txt += f"{'Metric':<22s} {'EKF':>8s} {'PF':>8s}\n"
        txt += "-" * 40 + "\n"
        for key, fmt, label in [
            ("mean20_pe", "{:.1f}m", "Pos err (last 20)"),
            ("mean_pe", "{:.1f}m", "Pos err (2nd half)"),
            ("mean20_he", "{:.0f}°", "Head err (last 20)"),
            ("n", "{:d}", "Estimates"),
        ]:
            vals = [fmt.format(s[key]) for s in stats]
            txt += f"{label:<22s} {vals[0]:>8s} {vals[1]:>8s}\n"
        ax.text(0.1, 0.5, txt, fontsize=12, fontfamily="monospace",
                verticalalignment="center", transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {save_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Headless analysis")
    parser.add_argument("--filter", choices=["EKF", "PF"], default="EKF",
                        help="Filter type (default: EKF)")
    parser.add_argument("--compare", action="store_true",
                        help="Run both EKF and PF and show comparison")
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--noise", type=float, default=0.3)
    parser.add_argument("--depth", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.compare:
        print("Running EKF vs PF comparison...")
        print("  EKF...", end=" ", flush=True)
        ekf_data = run_headless(duration=args.duration, noise_std=args.noise,
                                sub_depth=args.depth, filter_type="EKF",
                                seed=args.seed)
        ne = len(ekf_data["pos_errors"])
        print(f"{ne} estimates, "
              f"final={ekf_data['pos_errors'][-1]:.1f}m" if ne else "no estimates")

        print("  PF...", end=" ", flush=True)
        pf_data = run_headless(duration=args.duration, noise_std=args.noise,
                               sub_depth=args.depth, filter_type="PF",
                               seed=args.seed)
        np_ = len(pf_data["pos_errors"])
        print(f"{np_} estimates, "
              f"final={pf_data['pos_errors'][-1]:.1f}m" if np_ else "no estimates")

        print("\nPlotting comparison...")
        plot_comparison(ekf_data, pf_data, "comparison_results.png")
    else:
        ft = args.filter
        print(f"Running: {ft}, ship + sub (figure8, depth={args.depth}m), "
              f"{args.duration}s, noise={args.noise}m ...")
        data = run_headless(duration=args.duration, noise_std=args.noise,
                            sub_depth=args.depth, filter_type=ft,
                            seed=args.seed)
        n = len(data["pos_errors"])
        print(f"  Measurements: {len(data['meas_times'])}")
        print(f"  Estimates: {n}")
        if n:
            print(f"  Final pos error: {data['pos_errors'][-1]:.2f} m")
            print(f"  Mean pos err (last20): "
                  f"{np.mean(data['pos_errors'][-20:]):.2f} m")
            print(f"  Final head error: "
                  f"{np.degrees(data['heading_errors'][-1]):.1f} deg")
        print(f"\nPlotting ({ft})...")
        suffix = f" — {ft}" + (" (with depth)" if args.depth > 0 else "")
        plot_results(data, f"analysis_{ft.lower()}.png", suffix)
