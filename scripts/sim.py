#!/usr/bin/env python3
"""
Acoustic Positioning Simulation -- Ship & Submarine with Depth

Top-down view.  Ship on the surface, AUV at depth.
Broadcasts include depth so slant range is converted to horizontal range.

Controls:
  WASD       : AUV horizontal  (W/S = speed, A/D = turn)
  E / X      : AUV depth       (E = ascend, X = descend)
  Arrows     : Ship            (Up/Down = speed, Left/Right = turn)

  Scroll     : zoom in / out (at cursor)
  Middle-drag / Shift+Left-drag : pan camera
  R          : reset camera to auto-track (keeps both vehicles in view)
  Backspace  : reset simulation

  F1 : toggle AUV autopilot      F2 : toggle ship autopilot
  T  : toggle filter (EKF / PF)
  C  : cycle receiver config
  P  : cycle AUV autopilot pattern
  N  : toggle noise               +/- : noise level
  U  : toggle uncertainty ellipse  [/] : sim speed (1x..64x)
  SPACE : pause                    Q/ESC : quit (shows summary)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import argparse
import numpy as np
import pygame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from whoi_ap.vehicle import Vehicle, Ship, ScriptedTrajectory
from whoi_ap.acoustics import AcousticChannel, Measurement
from whoi_ap.estimator import (EKFEstimator, ParticleFilterEstimator, VehicleEstimate,
                       UnicycleEKF, UnicycleUKF, UnicyclePF)
from whoi_ap.config_loader import (load_vehicle_config, load_filter_config,
                           load_ui_config, list_filter_configs,
                           cfg_color, cfg_diag_cov)


def _nice_grid_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    exp = np.floor(np.log10(raw))
    base = 10 ** exp
    frac = raw / base
    if frac < 1.5:
        return base
    elif frac < 3.5:
        return 2 * base
    elif frac < 7.5:
        return 5 * base
    else:
        return 10 * base


def _fmt_dist(d: float) -> str:
    if abs(d) >= 1000:
        return f"{d/1000:.2f}km"
    return f"{d:.0f}m"


# ============================================================================
# Camera
# ============================================================================
class Camera:
    def __init__(self, win_w: int, win_h: int, ui_cfg: dict):
        cam = ui_cfg.get("camera", {})
        self.MIN_SCALE = cam.get("min_scale", 0.002)
        self.MAX_SCALE = cam.get("max_scale", 200.0)
        self.SMOOTH = cam.get("smooth", 0.04)
        self.win_w = win_w
        self.win_h = win_h
        self.cx = 0.0
        self.cy = 0.0
        self.scale = 1.0
        self.auto = True

    def resize(self, w: int, h: int):
        self.win_w = w
        self.win_h = h

    def auto_update(self, points: list[np.ndarray]):
        if not self.auto or not points:
            return
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        margin = max(span_x, span_y, 50.0) * 0.20 + 30.0
        lo_x, hi_x = min(xs) - margin, max(xs) + margin
        lo_y, hi_y = min(ys) - margin, max(ys) + margin

        tcx = (lo_x + hi_x) / 2.0
        tcy = (lo_y + hi_y) / 2.0
        sx = self.win_w / max(hi_x - lo_x, 1.0)
        sy = self.win_h / max(hi_y - lo_y, 1.0)
        tsc = np.clip(min(sx, sy), self.MIN_SCALE, self.MAX_SCALE)

        s = self.SMOOTH
        self.cx += s * (tcx - self.cx)
        self.cy += s * (tcy - self.cy)
        self.scale += s * (tsc - self.scale)

    def zoom_at_screen(self, sx: int, sy: int, factor: float):
        self.auto = False
        wx, wy = self.s2w(sx, sy)
        self.scale = np.clip(self.scale * factor, self.MIN_SCALE, self.MAX_SCALE)
        new_sx = self.win_w / 2 + (wx - self.cx) * self.scale
        new_sy = self.win_h / 2 - (wy - self.cy) * self.scale
        self.cx += (new_sx - sx) / self.scale
        self.cy -= (new_sy - sy) / self.scale

    def pan_screen(self, dx: int, dy: int):
        self.auto = False
        self.cx -= dx / self.scale
        self.cy += dy / self.scale

    def reset_auto(self):
        self.auto = True

    def w2s(self, wx: float, wy: float) -> tuple[int, int]:
        return (int(self.win_w / 2 + (wx - self.cx) * self.scale),
                int(self.win_h / 2 - (wy - self.cy) * self.scale))

    def s2w(self, sx: int, sy: int) -> tuple[float, float]:
        wx = self.cx + (sx - self.win_w / 2) / self.scale
        wy = self.cy - (sy - self.win_h / 2) / self.scale
        return wx, wy

    def visible_rect(self) -> tuple[float, float, float, float]:
        hw = self.win_w / 2 / self.scale
        hh = self.win_h / 2 / self.scale
        return (self.cx - hw, self.cy - hh, self.cx + hw, self.cy + hh)


# ============================================================================
# Drawing helpers
# ============================================================================
def _rot(points, ct, st, cx, cy):
    return [(cx + int(px * ct + py * st),
             cy + int(-(px * st - py * ct))) for px, py in points]


def draw_torpedo(surf, cam, pos, theta, L, color, modem_cols=None):
    cx, cy = cam.w2s(pos[0], pos[1])
    hl = max(L / 2.0 * cam.scale, 5)
    hw = max(0.3 * cam.scale, 2)
    ct, st = np.cos(theta), np.sin(theta)
    body = [
        (hl*1.3, 0), (hl*0.6, hw), (-hl*0.8, hw),
        (-hl, hw*0.6), (-hl, -hw*0.6), (-hl*0.8, -hw), (hl*0.6, -hw),
    ]
    pts = _rot(body, ct, st, cx, cy)
    pygame.draw.polygon(surf, color, pts)
    pygame.draw.polygon(surf, (255, 255, 255), pts, 1)
    if modem_cols:
        r = max(int(cam.scale * 0.25), 3)
        pygame.draw.circle(surf, modem_cols[0],
                           (cx + int(hl*ct), cy - int(hl*st)), r)
        if len(modem_cols) > 1:
            pygame.draw.circle(surf, modem_cols[1],
                               (cx - int(hl*ct), cy + int(hl*st)), r)


def draw_ship(surf, cam, ship, colors):
    hull_col = cfg_color(colors.get("hull", [120, 135, 160]))
    ship_col = cfg_color(colors.get("ship", [180, 190, 210]))
    fwd_r_col = cfg_color(colors.get("fwd_receiver", [255, 230, 80]))
    aft_r_col = cfg_color(colors.get("aft_receiver", [80, 255, 200]))

    cx, cy = cam.w2s(ship.x, ship.y)
    hl = max(ship.L / 2.0 * cam.scale, 8)
    hw = max(1.8 * cam.scale, 5)
    ct, st = np.cos(ship.theta), np.sin(ship.theta)
    hull = [
        (hl*1.1, 0), (hl*0.7, hw*0.7), (hl*0.3, hw),
        (-hl*0.85, hw), (-hl, hw*0.5),
        (-hl, -hw*0.5), (-hl*0.85, -hw),
        (hl*0.3, -hw), (hl*0.7, -hw*0.7),
    ]
    pts = _rot(hull, ct, st, cx, cy)
    pygame.draw.polygon(surf, hull_col, pts)
    pygame.draw.polygon(surf, ship_col, pts, 2)
    bo = -ship.L * 0.15 * cam.scale
    bw, bh = 2.5 * cam.scale, 1.2 * cam.scale
    br = [(bo-bw/2, -bh/2), (bo+bw/2, -bh/2),
          (bo+bw/2, bh/2), (bo-bw/2, bh/2)]
    bpts = _rot(br, ct, st, cx, cy)
    pygame.draw.polygon(surf, (160, 170, 190), bpts)
    pygame.draw.polygon(surf, ship_col, bpts, 1)

    # Draw all receiver dots
    recv_cols = [fwd_r_col, aft_r_col]
    for i, pos2d in enumerate(ship.receiver_positions):
        col = recv_cols[i % len(recv_cols)]
        sx, sy = cam.w2s(pos2d[0], pos2d[1])
        r = max(int(cam.scale * 0.4), 3)
        pygame.draw.circle(surf, col, (sx, sy), r)
        pygame.draw.circle(surf, (255, 255, 255), (sx, sy), r, 1)


def draw_dashed_circle(surf, color, center, radius, width=1):
    if radius < 2:
        return
    n = max(12, int(2 * np.pi * radius / 16))
    for i in range(0, n, 2):
        a0 = 2 * np.pi * i / n
        a1 = 2 * np.pi * (i + 1) / n
        pts = [(int(center[0] + radius * np.cos(t)),
                int(center[1] + radius * np.sin(t)))
               for t in np.linspace(a0, a1, max(4, int(radius * (a1-a0) / 8)))]
        if len(pts) > 1:
            pygame.draw.lines(surf, color, False, pts, width)


def draw_ellipse(surf, cam, est, estimator, est_col):
    if not est.valid or est.covariance is None:
        return
    a, b, angle = estimator.get_uncertainty_ellipse()
    a_px = a * cam.scale
    b_px = b * cam.scale
    if a_px < 2 or b_px < 2:
        return
    cx, cy = cam.w2s(est.x, est.y)
    max_r = max(a_px, b_px)
    if (cx + max_r < 0 or cx - max_r > cam.win_w or
            cy + max_r < 0 or cy - max_r > cam.win_h):
        return
    pts = []
    ca, sa = np.cos(angle), np.sin(angle)
    LIM = 30000
    for i in range(48):
        t = 2 * np.pi * i / 48
        ex, ey = a_px * np.cos(t), b_px * np.sin(t)
        px = cx + ex * ca + ey * sa
        py = cy - (ex * sa - ey * ca)
        pts.append((max(-LIM, min(LIM, int(px))),
                     max(-LIM, min(LIM, int(py)))))
    if len(pts) > 2:
        es = pygame.Surface((cam.win_w, cam.win_h), pygame.SRCALPHA)
        pygame.draw.polygon(es, est_col + (30,), pts)
        pygame.draw.polygon(es, est_col + (90,), pts, 2)
        surf.blit(es, (0, 0))


# ============================================================================
# Simulation
# ============================================================================
class Simulation:
    FILTER_MODES = ["EKF", "PF", "UniEKF", "UniUKF", "UniPF"]

    def __init__(self, filter_config_name: str = "2_receivers",
                 vehicle_config_name: str = None):
        # ---- load configs ----
        self.vcfg = load_vehicle_config(vehicle_config_name)
        self.ui = load_ui_config()
        self.filter_config_name = filter_config_name
        self.fcfg = load_filter_config(filter_config_name)

        self._available_configs = list_filter_configs()

        # ---- unpack UI config ----
        win = self.ui.get("window", {})
        colors = self.ui.get("colors", {})
        fonts = self.ui.get("fonts", {})

        self.C = {k: cfg_color(v) for k, v in colors.items()}
        self.zoom_factor = self.ui.get("camera", {}).get("zoom_factor", 1.15)
        self.fps = win.get("fps", 60)
        self.sim_dt = 1.0 / self.fps
        self.sim_speed = 1  # multiplier: how many update steps per frame
        self._manual_active = False  # keyboard held → drop to 1x

        # ---- pygame init ----
        pygame.init()
        self.win_w = win.get("width", 1400)
        self.win_h = win.get("height", 900)
        self.screen = pygame.display.set_mode(
            (self.win_w, self.win_h), pygame.RESIZABLE)
        pygame.display.set_caption("Acoustic Positioning — Ship & AUV (depth)")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(
            fonts.get("family", "monospace"), fonts.get("size", 13))
        self.bfont = pygame.font.SysFont(
            fonts.get("family", "monospace"), fonts.get("bold_size", 15),
            bold=True)

        # ---- build scene from config ----
        self._build_scene()

    def _build_scene(self):
        """Create vehicles, channel, filters from current configs."""
        auv = self.vcfg.get("auv", {})
        shp = self.vcfg.get("ship", {})
        ch = self.fcfg.get("channel", {})

        # Modem config from vehicle_params
        modem_list = auv.get("modems", [
            {"id": "front", "offset": auv.get("length", 1.0) / 2},
            {"id": "back", "offset": -auv.get("length", 1.0) / 2},
        ])

        dive_cfg = auv.get("dive", None)
        start_heading = auv.get("start_theta", 0.5)

        if dive_cfg:
            dive_heading = dive_cfg.get("heading", start_heading)
            self.sub = Vehicle(
                x=auv.get("start_x", 50.0),
                y=auv.get("start_y", 0.0),
                theta=dive_heading,
                speed=dive_cfg.get("horizontal_speed", 1.0),
                length=auv.get("length", 1.0),
                depth=0.0,
                modems=modem_list,
            )
            self.dive_phase = True
            self.dive_target_depth = dive_cfg.get("target_depth", 2000.0)
            self.dive_rate = dive_cfg.get("dive_rate", 0.5)
            self.sub.depth_rate = self.dive_rate
            self.sub_auto = True
            self.sub_traj = ScriptedTrajectory("straight")
            self._survey_pattern = auv.get("survey_pattern", "lawnmower")
        else:
            self.sub = Vehicle(
                x=auv.get("start_x", 500.0),
                y=auv.get("start_y", -300.0),
                theta=start_heading,
                speed=auv.get("default_speed", 1.5),
                length=auv.get("length", 1.0),
                depth=auv.get("default_depth", 200.0),
                modems=modem_list,
            )
            self.dive_phase = False
            self.dive_target_depth = 0.0
            self.dive_rate = 0.0
            self.sub_auto = False
            self.sub_traj = ScriptedTrajectory(
                auv.get("survey_pattern", "figure8"))
            self._survey_pattern = auv.get("survey_pattern", "figure8")

        self.sub_max_speed = auv.get("max_speed", 1.5)
        self.sub_pat_i = 0
        self.sub_pats = ["figure8", "circle", "straight", "lawnmower"]

        receiver_offsets = self.fcfg.get("receiver_offsets", [10.0, -10.0])
        self.ship = Ship(
            x=shp.get("start_x", 0.0),
            y=shp.get("start_y", 0.0),
            theta=shp.get("start_theta", 0.0),
            speed=shp.get("default_speed", 2.0),
            length=shp.get("length", 30.0),
            receiver_offsets=receiver_offsets,
        )
        self.ship_max_speed = shp.get("max_speed", 5.0)
        self.ship_auto = True
        self.ship_traj = ScriptedTrajectory("drift")

        modem_ids = [m["id"] for m in self.sub.modems]
        self.channel = AcousticChannel(
            get_receiver_positions=lambda: self.ship.receiver_positions,
            n_receivers=self.ship.n_receivers,
            modem_ids=modem_ids,
            broadcast_interval=ch.get("broadcast_interval", 1.0),
            stagger_delay=ch.get("stagger_delay", None),
            range_noise_std=ch.get("range_noise_std", 0.3),
            depth_noise_std=ch.get("depth_noise_std", 1.0),
            packet_drop_prob=ch.get("packet_drop_prob", 0.05),
            outlier_prob=ch.get("outlier_prob", 0.02),
            outlier_scale=ch.get("outlier_scale", 50.0),
        )

        self.filter_mode = "UniUKF"
        self._init_filters()

        self.cam = Camera(self.win_w, self.win_h, self.ui)
        self.cam.cx = (self.sub.x + self.ship.x) / 2
        self.cam.cy = (self.sub.y + self.ship.y) / 2
        self.cam.scale = 0.5

        self.t = 0.0
        self.paused = False
        self.running = True
        self.show_ell = True
        self._dragging = False
        self._display_est = None

        # Ocean current (Ornstein-Uhlenbeck ground truth)
        # 'strength' = desired stationary std of each current component (m/s).
        # Diffusion coeff σ_diff = strength · √(2/τ) so that Var = σ_diff²·τ/2 = strength².
        cur_cfg = self.vcfg.get("current", {})
        self.current = np.zeros(2)
        self.current_strength = cur_cfg.get("strength", 0.0)
        self.current_tau = max(cur_cfg.get("tau", 300.0), 1.0)
        self._current_sigma = (self.current_strength
                               * np.sqrt(2.0 / self.current_tau))

        # Ship-velocity current measurement config
        cur_meas = self.fcfg.get("current_measurement", {})
        self._current_meas_enabled = cur_meas.get("enabled", False)
        self._current_meas_interval = cur_meas.get("interval", 10.0)
        self._current_meas_noise = cur_meas.get("noise_std", 0.05)
        self._last_current_meas_t = -self._current_meas_interval

        trail_cfg = self.ui.get("trail", {})
        self.sub_trail_max = trail_cfg.get("sub_max_points", 0)
        self.est_trail_max = trail_cfg.get("est_max_points", 4000)
        self.ship_trail_max = trail_cfg.get("ship_max_points", 4000)
        self.sub_trail: list[tuple[float, float]] = []
        self.est_trail: list[tuple[float, float]] = []
        self.ship_trail: list[tuple[float, float]] = []

        self.recent: list[Measurement] = []
        self.pe_buf: list[float] = []
        self.he_buf: list[float] = []

        self.hist_sub_xy: list[tuple[float, float]] = []
        self.hist_est_xy: list[tuple[float, float]] = []
        self.hist_ship_xy: list[tuple[float, float]] = []
        self.hist_pe: list[tuple[float, float]] = []
        self.hist_he: list[tuple[float, float]] = []

    # ---------- helpers ----------
    def _init_filters(self):
        vx0 = self.sub.speed * np.cos(self.sub.theta)
        vy0 = self.sub.speed * np.sin(self.sub.theta)
        ig = np.array([self.sub.x, self.sub.y, vx0, vy0])

        ekf_cfg = self.fcfg.get("ekf", {})
        pf_cfg = self.fcfg.get("pf", {})
        head_cfg = self.fcfg.get("heading", {})

        ic_ekf = cfg_diag_cov(ekf_cfg.get("initial_cov_diag", [1, 1, 0.5, 0.5]))
        ic_pf = cfg_diag_cov(pf_cfg.get("initial_cov_diag", [1, 1, 0.5, 0.5]))

        self.ekf = EKFEstimator(
            vehicle_length=self.sub.L,
            initial_state=ig.copy(),
            initial_cov=ic_ekf,
            accel_noise=ekf_cfg.get("accel_noise", 0.5),
            gate_sigma=ekf_cfg.get("gate_sigma", 5.0),
        )
        self.pf = ParticleFilterEstimator(
            vehicle_length=self.sub.L,
            initial_state=ig.copy(),
            initial_cov=ic_pf,
            accel_noise=pf_cfg.get("accel_noise", 0.5),
            n_particles=pf_cfg.get("n_particles", 50000),
            resample_threshold=pf_cfg.get("resample_threshold", 0.3),
            roughening_std=pf_cfg.get("roughening_std", 0.01),
            rejuvenation_frac=pf_cfg.get("rejuvenation_frac", 0.03),
            divergence_guard=pf_cfg.get("divergence_guard", 50.0),
            gate_sigma=pf_cfg.get("gate_sigma", 5.0),
            warmup_meas=pf_cfg.get("warmup_meas", 40),
        )

        # Unicycle estimators (modem-offset observation model)
        modem_offsets = {m["id"]: m["offset"] for m in self.sub.modems}
        ig_uni = np.array([self.sub.x, self.sub.y, self.sub.theta,
                           self.sub.speed])

        uekf_cfg = self.fcfg.get("unicycle_ekf", {})
        ic_uekf = cfg_diag_cov(uekf_cfg.get(
            "initial_cov_diag", [4, 4, 0.1, 0.2]))
        self.uni_ekf = UnicycleEKF(
            modem_offsets=modem_offsets,
            initial_state=ig_uni.copy(),
            initial_cov=ic_uekf,
            accel_noise=uekf_cfg.get("accel_noise", 0.1),
            turn_noise=uekf_cfg.get("turn_noise", 0.05),
            current_noise_x=uekf_cfg.get("current_noise_x", 0.02),
            current_noise_y=uekf_cfg.get("current_noise_y", 0.02),
            gate_sigma=uekf_cfg.get("gate_sigma", 4.0),
        )

        uukf_cfg = self.fcfg.get("unicycle_ukf", uekf_cfg)
        ic_uukf = cfg_diag_cov(uukf_cfg.get(
            "initial_cov_diag", [100, 100, 1.0, 0.5, 0.5, 0.5]))
        mission_depth = uukf_cfg.get("mission_depth", self.sub.depth)
        vx0 = self.sub.speed * np.cos(self.sub.theta)
        vy0 = self.sub.speed * np.sin(self.sub.theta)
        ig_ukf = np.array([self.sub.x, self.sub.y, mission_depth,
                           self.sub.theta, vx0, vy0])
        self.uni_ukf = UnicycleUKF(
            modem_offsets=modem_offsets,
            initial_state=ig_ukf,
            initial_cov=ic_uukf,
            accel_noise=uukf_cfg.get("accel_noise", 0.12),
            turn_noise=uukf_cfg.get("turn_noise", 0.3),
            depth_noise=uukf_cfg.get("depth_noise", 0.01),
            gate_sigma=uukf_cfg.get("gate_sigma", 20.0),
            alpha=uukf_cfg.get("alpha", 1.5),
            beta=uukf_cfg.get("beta", 2.0),
            kappa=uukf_cfg.get("kappa", 0.0),
            mission_depth=mission_depth,
            tdoa_noise_scale=uukf_cfg.get("tdoa_noise_scale", 1.0),
        )

        upf_cfg = self.fcfg.get("unicycle_pf", {})
        ic_upf = cfg_diag_cov(upf_cfg.get(
            "initial_cov_diag", [4, 4, 0.1, 0.2]))
        self.uni_pf = UnicyclePF(
            modem_offsets=modem_offsets,
            initial_state=ig_uni.copy(),
            initial_cov=ic_upf,
            accel_noise=upf_cfg.get("accel_noise", 0.1),
            turn_noise=upf_cfg.get("turn_noise", 0.05),
            current_noise_x=upf_cfg.get("current_noise_x", 0.02),
            current_noise_y=upf_cfg.get("current_noise_y", 0.02),
            n_particles=upf_cfg.get("n_particles", 100000),
            resample_threshold=upf_cfg.get("resample_threshold", 0.3),
            roughening_std=upf_cfg.get("roughening_std", 0.005),
            gate_sigma=upf_cfg.get("gate_sigma", 4.0),
        )

    @property
    def active_filter(self):
        return {"EKF": self.ekf, "PF": self.pf,
                "UniEKF": self.uni_ekf, "UniUKF": self.uni_ukf,
                "UniPF": self.uni_pf
                }[self.filter_mode]

    @property
    def _all_filters(self):
        return [self.ekf, self.pf, self.uni_ekf, self.uni_ukf, self.uni_pf]

    def _reset(self):
        self._build_scene()

    def _cycle_config(self):
        if not self._available_configs:
            return
        try:
            idx = self._available_configs.index(self.filter_config_name)
        except ValueError:
            idx = -1
        idx = (idx + 1) % len(self._available_configs)
        self.filter_config_name = self._available_configs[idx]
        self.fcfg = load_filter_config(self.filter_config_name)
        self._build_scene()

    # ---------- input ----------
    def handle_events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False

            elif ev.type == pygame.VIDEORESIZE:
                self.win_w = max(ev.w, 400)
                self.win_h = max(ev.h, 300)
                self.screen = pygame.display.set_mode(
                    (self.win_w, self.win_h), pygame.RESIZABLE)
                self.cam.resize(self.win_w, self.win_h)

            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k in (pygame.K_q, pygame.K_ESCAPE):
                    self.running = False
                elif k == pygame.K_SPACE:
                    self.paused = not self.paused
                elif k == pygame.K_F1:
                    self.sub_auto = not self.sub_auto
                elif k == pygame.K_F2:
                    self.ship_auto = not self.ship_auto
                elif k == pygame.K_p:
                    self.sub_pat_i = (self.sub_pat_i + 1) % len(self.sub_pats)
                    self.sub_traj = ScriptedTrajectory(self.sub_pats[self.sub_pat_i])
                elif k == pygame.K_r:
                    self.cam.reset_auto()
                elif k == pygame.K_BACKSPACE:
                    self._reset()
                elif k == pygame.K_t:
                    modes = self.FILTER_MODES
                    idx = modes.index(self.filter_mode) if self.filter_mode in modes else -1
                    self.filter_mode = modes[(idx + 1) % len(modes)]
                    # Bring newly active filter up to current time
                    self.active_filter.predict(self.t)
                elif k == pygame.K_c:
                    self._cycle_config()
                elif k == pygame.K_u:
                    self.show_ell = not self.show_ell
                elif k == pygame.K_n:
                    self.channel.range_noise_std = (
                        0.0 if self.channel.range_noise_std > 0 else 0.3)
                elif k in (pygame.K_EQUALS, pygame.K_PLUS):
                    self.channel.range_noise_std = min(
                        10.0, self.channel.range_noise_std + 0.1)
                elif k == pygame.K_MINUS:
                    self.channel.range_noise_std = max(
                        0.0, self.channel.range_noise_std - 0.1)
                elif k == pygame.K_RIGHTBRACKET:
                    self.sim_speed = min(self.sim_speed * 2, 64)
                elif k == pygame.K_LEFTBRACKET:
                    self.sim_speed = max(self.sim_speed // 2, 1)

            elif ev.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if ev.y > 0:
                    self.cam.zoom_at_screen(mx, my, self.zoom_factor)
                elif ev.y < 0:
                    self.cam.zoom_at_screen(mx, my, 1.0 / self.zoom_factor)

            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if ev.button == 2:
                    self._dragging = True
                elif ev.button == 1 and (pygame.key.get_mods() & pygame.KMOD_SHIFT):
                    self._dragging = True

            elif ev.type == pygame.MOUSEBUTTONUP:
                if ev.button in (1, 2):
                    self._dragging = False

            elif ev.type == pygame.MOUSEMOTION:
                if self._dragging:
                    self.cam.pan_screen(ev.rel[0], ev.rel[1])

        keys = pygame.key.get_pressed()

        sub_input = (keys[pygame.K_w] or keys[pygame.K_a] or
                     keys[pygame.K_s] or keys[pygame.K_d])
        ship_input = (keys[pygame.K_UP] or keys[pygame.K_DOWN] or
                      keys[pygame.K_LEFT] or keys[pygame.K_RIGHT])
        depth_input = (keys[pygame.K_e] or keys[pygame.K_x])
        if sub_input:
            self.sub_auto = False
        if ship_input:
            self.ship_auto = False

        # Auto-drop to 1x while any manual key is held for precise control,
        # then resume the configured speed on release.
        self._manual_active = sub_input or ship_input or depth_input

        if not self.sub_auto:
            omega = 0.0
            if keys[pygame.K_a]:
                omega = 0.8
            elif keys[pygame.K_d]:
                omega = -0.8
            self.sub.set_turn_rate(omega)
            if keys[pygame.K_w]:
                self.sub.speed = min(self.sub_max_speed, self.sub.speed + 0.05)
            elif keys[pygame.K_s]:
                self.sub.speed = max(0.0, self.sub.speed - 0.05)

        if not self.dive_phase:
            if keys[pygame.K_e]:
                self.sub.depth_rate = -3.0
            elif keys[pygame.K_x]:
                self.sub.depth_rate = 3.0
            else:
                self.sub.depth_rate = 0.0

        if not self.ship_auto:
            omega = 0.0
            if keys[pygame.K_LEFT]:
                omega = 0.25
            elif keys[pygame.K_RIGHT]:
                omega = -0.25
            self.ship.set_turn_rate(omega)
            if keys[pygame.K_UP]:
                self.ship.speed = min(self.ship_max_speed, self.ship.speed + 0.04)
            elif keys[pygame.K_DOWN]:
                self.ship.speed = max(0.0, self.ship.speed - 0.04)

    # ---------- physics ----------
    def update(self):
        if self.paused:
            return

        # Dive-to-survey transition
        if self.dive_phase and self.sub.depth >= self.dive_target_depth:
            self.dive_phase = False
            self.sub.depth = self.dive_target_depth
            self.sub.depth_rate = 0.0
            self.sub_traj = ScriptedTrajectory(self._survey_pattern)
            self.sub_auto = True

        if self.sub_auto:
            self.sub.set_turn_rate(self.sub_traj.get_turn_rate(self.t))
        self.sub.update(self.sim_dt)

        # Evolve ground-truth ocean current (OU process) and apply drift
        if self.current_strength > 0:
            dt = self.sim_dt
            sdt = np.sqrt(dt)
            self.current += (-self.current / self.current_tau * dt
                             + self._current_sigma * sdt
                             * np.random.randn(2))
            self.sub.x += self.current[0] * dt
            self.sub.y += self.current[1] * dt

        if self.ship_auto:
            self.ship.set_turn_rate(self.ship_traj.get_turn_rate(self.t))
        self.ship.update(self.sim_dt)

        self.channel.try_broadcast(
            self.t, self.sub.modem_positions(), depth=self.sub.depth)

        # Predict active filter to current time every frame.
        # Inactive filters are predicted inside update() at measurement time.
        self.active_filter.predict(self.t)

        # Feed ship-velocity current measurement to unicycle filters
        if (self._current_meas_enabled and self.current_strength > 0
                and self.t - self._last_current_meas_t
                >= self._current_meas_interval):
            noise = self._current_meas_noise
            z_cur = self.current + np.random.randn(2) * noise
            R_cur = noise ** 2
            for f in [self.uni_ekf, self.uni_ukf, self.uni_pf]:
                f.update_current(z_cur, R_cur)
            self._last_current_meas_t = self.t

        received = self.channel.try_receive(self.t)

        # Detect simultaneous pairs for TDOA
        from collections import defaultdict
        tdoa_groups = defaultdict(dict)
        for m in received:
            tdoa_groups[(m.t_send, m.receiver_id)][m.modem_id] = m
        modem_list = [md["id"] for md in self.sub.modems]
        paired_set = set()
        tdoa_pairs = []
        if len(modem_list) >= 2:
            mid_a, mid_b = modem_list[0], modem_list[1]
            for key, group in tdoa_groups.items():
                if mid_a in group and mid_b in group:
                    tdoa_pairs.append((group[mid_a], group[mid_b]))
                    paired_set.add(id(group[mid_a]))
                    paired_set.add(id(group[mid_b]))

        def _record_est(est):
            if est and est.valid:
                pe = np.linalg.norm(self.sub.position - est.position)
                he_raw = (self.sub.theta - est.theta + np.pi) % (2*np.pi) - np.pi
                he = abs(he_raw)
                self.pe_buf.append(pe); self.he_buf.append(he)
                if len(self.pe_buf) > 500:
                    self.pe_buf.pop(0); self.he_buf.pop(0)
                self.hist_est_xy.append((est.x, est.y))
                self.hist_pe.append((self.t, pe))
                self.hist_he.append((self.t, np.degrees(he)))

        sigma_r = self.channel.range_noise_std

        for m in received:
            self.recent.append(m)
            if len(self.recent) > 20:
                self.recent.pop(0)

            sigma_d = self.channel.depth_noise_std
            h = max(m.horizontal_range, 1.0)
            s = np.sqrt(h**2 + m.send_depth**2)
            sigma_h = np.sqrt((s/h)**2 * sigma_r**2
                              + (m.send_depth/h)**2 * sigma_d**2)

            is_paired = id(m) in paired_set

            for mode, f in zip(self.FILTER_MODES, self._all_filters):
                if mode == "UniUKF":
                    if is_paired:
                        continue
                    f.set_measurement_noise(sigma_r)
                    est_ukf = f.update(
                        m.modem_id, m.slant_range_meas, m.t_send,
                        m.receiver_pos)
                else:
                    f.set_measurement_noise(sigma_h)
                    f.update(
                        m.modem_id, m.horizontal_range, m.t_send,
                        m.receiver_pos)

        for ma, mb in tdoa_pairs:
            for mode, f in zip(self.FILTER_MODES, self._all_filters):
                if mode != "UniUKF":
                    continue
                f.set_measurement_noise(sigma_r)
                f.update(ma.modem_id, ma.slant_range_meas,
                         ma.t_send, ma.receiver_pos)
                est_ukf = f.update_tdoa(
                    ma.slant_range_meas, mb.slant_range_meas,
                    modem_list[0], modem_list[1],
                    ma.t_send, ma.receiver_pos)

        est = None
        for mode, f in zip(self.FILTER_MODES, self._all_filters):
            if mode == self.filter_mode:
                est = f.prev_estimate
                break
        _record_est(est)

        self.sub_trail.append((self.sub.x, self.sub.y))
        self.ship_trail.append((self.ship.x, self.ship.y))
        if self.sub_trail_max > 0 and len(self.sub_trail) > self.sub_trail_max:
            self.sub_trail.pop(0)
        if self.ship_trail_max > 0 and len(self.ship_trail) > self.ship_trail_max:
            self.ship_trail.pop(0)
        self.hist_sub_xy.append((self.sub.x, self.sub.y))
        self.hist_ship_xy.append((self.ship.x, self.ship.y))

        # Build display estimate from filter's current predicted state
        af = self.active_filter
        est = af.current_estimate(self.t)
        if est and est.valid:
            self._display_est = est
            self.est_trail.append((est.x, est.y))
            if self.est_trail_max > 0 and len(self.est_trail) > self.est_trail_max:
                self.est_trail.pop(0)
        else:
            self._display_est = None

        pts = [self.sub.position, self.ship.position]
        if self._display_est:
            pts.append(self._display_est.position)
        self.cam.auto_update(pts)

        self.t += self.sim_dt

    # ---------- rendering ----------
    def _draw_grid(self):
        x0, y0, x1, y1 = self.cam.visible_rect()
        target_px = 80
        raw = target_px / max(self.cam.scale, 0.001)
        step = _nice_grid_step(raw)
        major = step * 5

        gx0 = int(np.floor(x0 / step)) * step
        gy0 = int(np.floor(y0 / step)) * step

        gx = gx0
        while gx <= x1:
            sx0, sy0 = self.cam.w2s(gx, y0)
            sx1, sy1 = self.cam.w2s(gx, y1)
            is_major = (abs(gx) < step * 0.01) or (abs(gx % major) < step * 0.01)
            c = self.C.get("grid_major", (35, 52, 78)) if is_major else self.C.get("grid_minor", (22, 34, 55))
            pygame.draw.line(self.screen, c, (sx0, sy0), (sx1, sy1))
            gx += step

        gy = gy0
        while gy <= y1:
            sx0, sy0 = self.cam.w2s(x0, gy)
            sx1, sy1 = self.cam.w2s(x1, gy)
            is_major = (abs(gy) < step * 0.01) or (abs(gy % major) < step * 0.01)
            c = self.C.get("grid_major", (35, 52, 78)) if is_major else self.C.get("grid_minor", (22, 34, 55))
            pygame.draw.line(self.screen, c, (sx0, sy0), (sx1, sy1))
            gy += step

    def _trail(self, trail, color, w=1):
        if len(trail) < 2:
            return
        pts = [self.cam.w2s(x, y) for x, y in trail]
        pygame.draw.lines(self.screen, color, False, pts, w)

    def draw(self):
        bg = self.C.get("background", (12, 22, 42))
        sub_col = self.C.get("sub", (50, 220, 120))
        est_col = self.C.get("estimate", (255, 165, 0))
        ship_col = self.C.get("ship", (180, 190, 210))
        front_m = self.C.get("front_modem", (255, 80, 80))
        back_m = self.C.get("back_modem", (80, 130, 255))
        fwd_r = self.C.get("fwd_receiver", (255, 230, 80))
        aft_r = self.C.get("aft_receiver", (80, 255, 200))

        self.screen.fill(bg)
        self._draw_grid()

        # Range circles for each receiver × modem combination
        recv_cols = [fwd_r, aft_r]
        modem_cols_map = {m["id"]: front_m if i == 0 else back_m
                         for i, m in enumerate(self.sub.modems)}
        for rid in range(self.ship.n_receivers):
            rp = self.ship.receiver_positions[rid]
            rx, ry = self.cam.w2s(rp[0], rp[1])
            rc = recv_cols[rid % len(recv_cols)]
            for mid in [m["id"] for m in self.sub.modems]:
                mc = modem_cols_map.get(mid, front_m)
                key = (rid, mid)
                if key in self.channel.latest_ranges:
                    r_px = int(self.channel.latest_ranges[key] * self.cam.scale)
                    if 2 < r_px < 3000:
                        mixed = tuple((a+b)//2 for a, b in zip(rc, mc))
                        draw_dashed_circle(self.screen, mixed, (rx, ry), r_px)

        self._trail(self.ship_trail, (45, 50, 65))
        self._trail(self.sub_trail, sub_col)
        self._trail(self.est_trail, est_col)

        filt = self.active_filter
        est = self._display_est  # extrapolated to current sim time
        if self.show_ell and est and est.valid:
            draw_ellipse(self.screen, self.cam, est, filt, est_col)

        draw_ship(self.screen, self.cam, self.ship, self.ui.get("colors", {}))

        modem_draw_cols = [front_m] + [back_m] * (self.sub.n_modems - 1)
        draw_torpedo(self.screen, self.cam, self.sub.position,
                     self.sub.theta, self.sub.L, sub_col,
                     modem_draw_cols if self.sub.n_modems > 0 else None)

        if est and est.valid:
            draw_torpedo(self.screen, self.cam, est.position,
                         est.theta, self.sub.L, est_col, None)
            s1 = self.cam.w2s(self.sub.x, self.sub.y)
            s2 = self.cam.w2s(est.x, est.y)
            pygame.draw.line(self.screen, (255, 255, 255), s1, s2, 1)

        hdist = np.linalg.norm(self.sub.position - self.ship.position)
        slant = np.sqrt(hdist**2 + self.sub.depth**2)
        mid = (self.sub.position + self.ship.position) / 2
        mx, my = self.cam.w2s(mid[0], mid[1])
        dtxt = self.font.render(
            f"horiz {_fmt_dist(hdist)}  slant {_fmt_dist(slant)}",
            True, (140, 150, 170))
        self.screen.blit(dtxt, (mx - dtxt.get_width()//2, my - 8))

        self._draw_hud()
        self._draw_depth_bar()

    # ---------- HUD ----------
    def _draw_hud(self):
        W, H = self.win_w, self.win_h
        txt_col = self.C.get("text", (200, 210, 230))
        sub_col = self.C.get("sub", (50, 220, 120))
        est_col = self.C.get("estimate", (255, 165, 0))
        ship_col = self.C.get("ship", (180, 190, 210))

        filt = self.active_filter
        est = self._display_est  # extrapolated estimate

        cam_mode = "AUTO" if self.cam.auto else "MANUAL (R=auto)"
        filt_label = self.filter_mode
        if self.filter_mode == "PF":
            neff = self.pf.n_eff
            resp = self.pf.respawn_count
            filt_label = f"PF (N={self.pf.N}, Neff={neff:.0f}, resp={resp})"
        elif self.filter_mode == "UniPF":
            neff = self.uni_pf.n_eff
            filt_label = f"UniPF (N={self.uni_pf.N}, Neff={neff:.0f})"
        elif self.filter_mode == "UniEKF":
            filt_label = "UniEKF (modem-offset)"
        elif self.filter_mode == "UniUKF":
            filt_label = "UniUKF (modem-offset, unscented)"

        n_rx = self.ship.n_receivers
        n_tx = self.sub.n_modems
        cfg_label = f"{self.filter_config_name} ({n_tx}tx/{n_rx}rx)"

        if self.sim_speed > 1 and self._manual_active:
            spd_tag = f"  Speed: 1x (manual) [{self.sim_speed}x]"
        elif self.sim_speed > 1:
            spd_tag = f"  Speed: {self.sim_speed}x"
        else:
            spd_tag = ""
        L = [
            "=== SHIP & AUV ===",
            f"Time: {self.t:.1f}s{spd_tag}   Scale: {self.cam.scale:.2f} px/m",
            f"Camera: {cam_mode}  ([/]=sim speed)",
            f"Config: {cfg_label}  (C=cycle)",
            f"Filter: {filt_label}  (T=toggle)",
            "",
            f"--- AUV {'[DIVING]' if self.dive_phase else '[AUTO]' if self.sub_auto else '[MANUAL: WASD]'} ---",
            f"Pos: ({_fmt_dist(self.sub.x)}, {_fmt_dist(self.sub.y)})",
            f"Depth: {self.sub.depth:.0f}/{self.dive_target_depth:.0f}m   Spd: {self.sub.speed:.1f} m/s" if self.dive_phase else
            f"Depth: {self.sub.depth:.0f}m   Spd: {self.sub.speed:.1f} m/s",
            f"Head: {np.degrees(self.sub.theta):.0f}deg",
        ]
        if est and est.valid:
            pe = np.linalg.norm(self.sub.position - est.position)
            he = min(abs(self.sub.theta - est.theta),
                     2*np.pi - abs(self.sub.theta - est.theta))
            L += [
                f"Est: ({_fmt_dist(est.x)}, {_fmt_dist(est.y)})",
                f"Pos Err: {_fmt_dist(pe)}  Head Err: {np.degrees(he):.0f}deg",
            ]
            if len(self.pe_buf) > 10:
                L.append(f"Avg(50): {_fmt_dist(np.mean(self.pe_buf[-50:]))}")
            if est.covariance is not None:
                sx = np.sqrt(est.covariance[0, 0])
                sy = np.sqrt(est.covariance[1, 1])
                sv = np.sqrt(est.covariance[2, 2] + est.covariance[3, 3])
                L.append(f"Std: {_fmt_dist(sx)} {_fmt_dist(sy)} v={sv:.2f}m/s")

        # Receiver baseline info
        offsets = self.ship.receiver_offsets
        if len(offsets) >= 2:
            baseline = abs(offsets[0] - offsets[-1])
            bl_str = f"Baseline: {baseline:.0f}m"
        else:
            bl_str = f"Receivers: {len(offsets)} (single)"

        # Current info (ground truth + estimate)
        if self.current_strength > 0:
            c_mag = np.linalg.norm(self.current)
            c_dir = np.degrees(np.arctan2(self.current[1], self.current[0]))
            L.append(f"Current: {c_mag:.2f} m/s @ {c_dir:.0f}deg")
            if hasattr(filt, 'estimated_current'):
                ec = filt.estimated_current
                ec_mag = np.linalg.norm(ec)
                ec_dir = np.degrees(np.arctan2(ec[1], ec[0]))
                L.append(f"Est Cur: {ec_mag:.2f} m/s @ {ec_dir:.0f}deg")

        L += [
            "",
            f"--- SHIP {'[AUTO]' if self.ship_auto else '[MANUAL: arrows]'} ---",
            f"Pos: ({_fmt_dist(self.ship.x)}, {_fmt_dist(self.ship.y)})",
            f"Head: {np.degrees(self.ship.theta):.0f}deg  "
            f"Spd: {self.ship.speed:.1f} m/s",
            bl_str,
            "",
            "--- NOISE MODEL ---",
            f"Range: {self.channel.range_noise_std:.2f}m  "
            f"Depth: {self.channel.depth_noise_std:.1f}m",
            f"SoS bias: {self.channel.sos_bias:+.1f} m/s  "
            f"Drop: {self.channel.packet_drop_prob:.0%}",
            f"Outlier: {self.channel.outlier_prob:.0%} "
            f"({self.channel.outlier_scale:.0f}m)",
            f"Meas: {filt.measurement_count}  "
            f"Drop: {self.channel.total_dropped}  "
            f"Out: {self.channel.total_outliers}  "
            f"Gate: {filt.rejected_count}",
            "",
            "Scroll:zoom  Mid-drag/Shift-drag:pan",
            "R:auto-cam  Backspace:reset  T:filter  C:config",
            "F1:AUV auto  F2:Ship auto  P:pattern",
            "WASD:AUV  Arrows:Ship  E/X:depth",
            "N:noise  +/-:lvl  U:ellipse",
        ]
        if self.sub_auto:
            L.append(f"Pattern: {self.sub_pats[self.sub_pat_i]}")
        if self.paused:
            L.insert(0, "*** PAUSED ***")

        pw, lh = 360, 15
        ph = len(L) * lh + 8
        panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 175))
        self.screen.blit(panel, (4, 4))

        y = 8
        for line in L:
            if line.startswith("===") or line.startswith("---"):
                s = self.bfont.render(line, True, (100, 200, 255))
            elif "Err" in line or "Std" in line or "Avg" in line:
                s = self.font.render(line, True, (255, 200, 100))
            else:
                s = self.font.render(line, True, txt_col)
            self.screen.blit(s, (8, y)); y += lh

        # Measurements panel (bottom-right)
        front_m = self.C.get("front_modem", (255, 80, 80))
        back_m = self.C.get("back_modem", (80, 130, 255))
        if self.recent:
            ns = min(len(self.recent), 8)
            mx = W - 520
            my = H - 14 - ns * 15
            p2 = pygame.Surface((510, ns * 15 + 20), pygame.SRCALPHA)
            p2.fill((0, 0, 0, 175))
            self.screen.blit(p2, (mx - 4, my - 4))
            self.screen.blit(
                self.bfont.render("--- MEASUREMENTS ---", True,
                                  (100, 200, 255)), (mx, my))
            my += 17
            for m in self.recent[-ns:]:
                mc = front_m if m.modem_id == "front" else back_m
                rn = f"R{m.receiver_id}"
                flag = " !!OUT" if m.is_outlier else ""
                txt = (f"{rn}<-{m.modem_id:5s} "
                       f"slant={_fmt_dist(m.slant_range_meas):>8s} "
                       f"horiz={_fmt_dist(m.horizontal_range):>8s} "
                       f"d={m.send_depth:.0f}m{flag}")
                col = (255, 60, 60) if m.is_outlier else mc
                self.screen.blit(self.font.render(txt, True, col), (mx, my))
                my += 15

        # Warnings panel (bottom-left, above legend)
        filt_warnings = filt.warnings[-5:] if hasattr(filt, 'warnings') else []
        if filt_warnings:
            warn_n = len(filt_warnings)
            wlh = 15
            wpw = 460
            wph = warn_n * wlh + 22
            wx, wy0 = 8, H - 58 - wph
            wp = pygame.Surface((wpw, wph), pygame.SRCALPHA)
            wp.fill((60, 0, 0, 180))
            self.screen.blit(wp, (wx, wy0))
            self.screen.blit(
                self.bfont.render("--- WARNINGS ---", True, (255, 80, 80)),
                (wx + 4, wy0 + 2))
            wy = wy0 + 18
            for w in filt_warnings:
                s = self.font.render(w, True, (255, 160, 100))
                self.screen.blit(s, (wx + 4, wy))
                wy += wlh

        # Legend
        lx, ly = 8, H - 52
        lp = pygame.Surface((195, 50), pygame.SRCALPHA)
        lp.fill((0, 0, 0, 140))
        self.screen.blit(lp, (lx - 2, ly - 4))
        est_label = f"{self.filter_mode} estimate"
        for i, (col, lab) in enumerate([
            (sub_col, "AUV (true)"), (est_col, est_label),
            (ship_col, "Ship"),
        ]):
            yy = ly + i * 16
            pygame.draw.line(self.screen, col, (lx, yy), (lx+20, yy), 2)
            self.screen.blit(self.font.render(lab, True, col), (lx+25, yy-5))

        # Prominent position-error badge (top-right)
        if est and est.valid:
            pe = np.linalg.norm(self.sub.position - est.position)
            if pe < 20:
                pe_col = (80, 255, 80)
            elif pe < 100:
                pe_col = (255, 220, 60)
            else:
                pe_col = (255, 80, 80)
            pe_txt = f"Pos err: {_fmt_dist(pe)}"
            pe_surf = self.bfont.render(pe_txt, True, pe_col)
            pe_rect = pe_surf.get_rect()
            pe_bg = pygame.Surface((pe_rect.width + 12, pe_rect.height + 8),
                                   pygame.SRCALPHA)
            pe_bg.fill((0, 0, 0, 180))
            self.screen.blit(pe_bg, (W - pe_rect.width - 16, 4))
            self.screen.blit(pe_surf, (W - pe_rect.width - 10, 8))

    def _draw_depth_bar(self):
        W, H = self.win_w, self.win_h
        txt_col = self.C.get("text", (200, 210, 230))
        depth_col = self.C.get("depth_bar", (40, 80, 160))
        bar_x = W - 30
        bar_y0 = 60
        bar_h = H - 120
        bar_w = 16
        max_depth = max(self.sub.depth + 200, 500.0)

        bg_surf = pygame.Surface((bar_w + 20, bar_h + 30), pygame.SRCALPHA)
        bg_surf.fill((0, 0, 0, 140))
        self.screen.blit(bg_surf, (bar_x - 10, bar_y0 - 15))

        pygame.draw.rect(self.screen, depth_col,
                         (bar_x, bar_y0, bar_w, bar_h), 1)

        frac = min(self.sub.depth / max_depth, 1.0)
        fill_h = int(frac * bar_h)
        if fill_h > 0:
            pygame.draw.rect(self.screen, (30, 90, 200),
                             (bar_x + 1, bar_y0 + 1, bar_w - 2, fill_h))

        self.screen.blit(
            self.font.render("0m", True, txt_col), (bar_x - 8, bar_y0 - 14))
        self.screen.blit(
            self.font.render(f"{max_depth:.0f}m", True, txt_col),
            (bar_x - 12, bar_y0 + bar_h + 2))

        marker_y = bar_y0 + fill_h
        pygame.draw.polygon(self.screen, (255, 100, 100), [
            (bar_x - 6, marker_y), (bar_x, marker_y - 4),
            (bar_x, marker_y + 4)])
        self.screen.blit(
            self.font.render(f"{self.sub.depth:.0f}m", True, (255, 100, 100)),
            (bar_x - 55, marker_y - 7))

    # ---------- end screen ----------
    def _build_end_figure(self) -> pygame.Surface:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=100,
                                 facecolor="#0c162a")
        for ax in axes.flat:
            ax.set_facecolor("#141e33")
            ax.tick_params(colors="#b0bec5")
            for spine in ax.spines.values():
                spine.set_color("#364965")
            ax.xaxis.label.set_color("#b0bec5")
            ax.yaxis.label.set_color("#b0bec5")
            ax.title.set_color("#64c8ff")

        sub_xy = np.array(self.hist_sub_xy) if self.hist_sub_xy else np.zeros((1, 2))
        est_xy = np.array(self.hist_est_xy) if self.hist_est_xy else np.zeros((1, 2))
        ship_xy = np.array(self.hist_ship_xy) if self.hist_ship_xy else np.zeros((1, 2))

        ax = axes[0, 0]
        ax.plot(sub_xy[:, 0], sub_xy[:, 1], color="#32dc78", lw=1.2,
                label="AUV (true)", alpha=0.9)
        ax.plot(est_xy[:, 0], est_xy[:, 1], color="#ffa500", lw=1.2,
                label=f"{self.filter_mode} estimate", alpha=0.9)
        ax.plot(ship_xy[:, 0], ship_xy[:, 1], color="#b4bee2", lw=0.8,
                label="Ship", alpha=0.6)
        ax.plot(sub_xy[0, 0], sub_xy[0, 1], "o", color="#32dc78", ms=7, zorder=5)
        ax.plot(sub_xy[-1, 0], sub_xy[-1, 1], "s", color="#32dc78", ms=7, zorder=5)
        if len(est_xy) > 1:
            ax.plot(est_xy[0, 0], est_xy[0, 1], "o", color="#ffa500", ms=7, zorder=5)
            ax.plot(est_xy[-1, 0], est_xy[-1, 1], "s", color="#ffa500", ms=7, zorder=5)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_title(f"Trajectories — {self.filter_mode} [{self.filter_config_name}]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=9, facecolor="#1a2740", edgecolor="#364965",
                  labelcolor="#b0bec5")

        ax = axes[0, 1]
        if len(est_xy) > 10:
            N = min(len(sub_xy), len(est_xy))
            step = max(1, N // 200)
            sub_s = sub_xy[::step][:N//step]
            est_s = est_xy[::step][:N//step]
            for i in range(len(est_s)):
                ax.plot([sub_s[i, 0], est_s[i, 0]], [sub_s[i, 1], est_s[i, 1]],
                        color="#ffffff", alpha=0.08, lw=0.5)
            ax.plot(sub_s[:, 0], sub_s[:, 1], color="#32dc78", lw=1.4, alpha=0.9,
                    label="True")
            ax.plot(est_s[:, 0], est_s[:, 1], color="#ffa500", lw=1.4, alpha=0.9,
                    label=f"{self.filter_mode}")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_title("True vs Estimated (detail)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=9, facecolor="#1a2740", edgecolor="#364965",
                  labelcolor="#b0bec5")

        ax = axes[1, 0]
        if self.hist_pe:
            ts, errs = zip(*self.hist_pe)
            ax.plot(ts, errs, color="#ffa500", lw=0.8, alpha=0.8)
            ax.axhline(np.mean(errs[-min(50, len(errs)):]), color="#ff6666",
                       ls="--", lw=1, label=f"mean(last50)={np.mean(errs[-50:]):.1f}m")
            ax.legend(fontsize=9, facecolor="#1a2740", edgecolor="#364965",
                      labelcolor="#b0bec5")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Position error (m)")
        ax.set_title("Position Error")

        ax = axes[1, 1]
        if self.hist_he:
            ts, herrs = zip(*self.hist_he)
            ax.plot(ts, herrs, color="#64c8ff", lw=0.8, alpha=0.8)
            ax.axhline(np.mean(herrs[-min(50, len(herrs)):]), color="#ff6666",
                       ls="--", lw=1,
                       label=f"mean(last50)={np.mean(herrs[-50:]):.0f}\u00b0")
            ax.legend(fontsize=9, facecolor="#1a2740", edgecolor="#364965",
                      labelcolor="#b0bec5")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Heading error (deg)")
        ax.set_title("Heading Error")

        fig.tight_layout(pad=1.5)

        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        raw = canvas.get_renderer().tostring_rgb()
        size = canvas.get_width_height()
        surf = pygame.image.fromstring(raw, size, "RGB")
        plt.close(fig)
        return surf

    def _show_end_screen(self):
        fig_surf = self._build_end_figure()
        fig_surf = pygame.transform.smoothscale(
            fig_surf, (self.win_w, self.win_h))

        waiting = True
        while waiting:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    waiting = False
                elif ev.type == pygame.VIDEORESIZE:
                    self.win_w = max(ev.w, 400)
                    self.win_h = max(ev.h, 300)
                    self.screen = pygame.display.set_mode(
                        (self.win_w, self.win_h), pygame.RESIZABLE)
                    fig_surf = pygame.transform.smoothscale(
                        self._build_end_figure(), (self.win_w, self.win_h))
                elif ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_q, pygame.K_ESCAPE,
                                  pygame.K_RETURN, pygame.K_SPACE):
                        waiting = False
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    waiting = False

            self.screen.blit(fig_surf, (0, 0))
            hint = self.bfont.render(
                "Press ESC / Q / ENTER / SPACE / click to exit", True,
                (200, 210, 230))
            bg_surf = pygame.Surface(
                (hint.get_width() + 16, hint.get_height() + 8), pygame.SRCALPHA)
            bg_surf.fill((0, 0, 0, 180))
            self.screen.blit(bg_surf,
                             (self.win_w // 2 - hint.get_width() // 2 - 8,
                              self.win_h - 40))
            self.screen.blit(hint,
                             (self.win_w // 2 - hint.get_width() // 2,
                              self.win_h - 36))
            pygame.display.flip()
            self.clock.tick(30)

    # ---------- main loop ----------
    def run(self):
        while self.running:
            self.handle_events()
            steps = 1 if self._manual_active else self.sim_speed
            for _ in range(steps):
                self.update()
            self.draw()
            pygame.display.flip()
            self.clock.tick(self.fps)
        self._show_end_screen()
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Acoustic Positioning Sim")
    parser.add_argument("--config", default="2_receivers",
                        help="Filter config name (e.g. 2_receivers, 1_receiver, sentry_1rx)")
    parser.add_argument("--vehicle", default=None,
                        help="Vehicle config name (e.g. sentry) or path")
    args = parser.parse_args()
    Simulation(filter_config_name=args.config,
               vehicle_config_name=args.vehicle).run()
