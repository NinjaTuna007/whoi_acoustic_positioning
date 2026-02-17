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
  U  : toggle uncertainty ellipse
  SPACE : pause                    Q/ESC : quit (shows summary)
"""

import sys
import argparse
import numpy as np
import pygame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from vehicle import Vehicle, Ship, ScriptedTrajectory
from acoustics import AcousticChannel, Measurement
from estimator import EKFEstimator, ParticleFilterEstimator, VehicleEstimate
from config_loader import (load_vehicle_config, load_filter_config,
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
    a_px = min(a * cam.scale, 500)
    b_px = min(b * cam.scale, 500)
    if a_px < 2 or b_px < 2:
        return
    cx, cy = cam.w2s(est.x, est.y)
    pts = []
    ca, sa = np.cos(angle), np.sin(angle)
    for i in range(48):
        t = 2 * np.pi * i / 48
        ex, ey = a_px * np.cos(t), b_px * np.sin(t)
        pts.append((cx + int(ex*ca + ey*sa), cy + int(-(ex*sa - ey*ca))))
    if len(pts) > 2:
        es = pygame.Surface((cam.win_w, cam.win_h), pygame.SRCALPHA)
        pygame.draw.polygon(es, est_col + (30,), pts)
        pygame.draw.polygon(es, est_col + (90,), pts, 2)
        surf.blit(es, (0, 0))


# ============================================================================
# Simulation
# ============================================================================
class Simulation:
    def __init__(self, filter_config_name: str = "2_receivers"):
        # ---- load configs ----
        self.vcfg = load_vehicle_config()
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

        # Modem config from vehicle_dimensions
        modem_list = auv.get("modems", [
            {"id": "front", "offset": auv.get("length", 1.0) / 2},
            {"id": "back", "offset": -auv.get("length", 1.0) / 2},
        ])

        self.sub = Vehicle(
            x=auv.get("start_x", 500.0),
            y=auv.get("start_y", -300.0),
            theta=auv.get("start_theta", 0.5),
            speed=auv.get("default_speed", 1.5),
            length=auv.get("length", 1.0),
            depth=auv.get("default_depth", 200.0),
            modems=modem_list,
        )
        self.sub_auto = False
        self.sub_traj = ScriptedTrajectory("figure8")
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
        self.ship_auto = True
        self.ship_traj = ScriptedTrajectory("drift")

        modem_ids = [m["id"] for m in self.sub.modems]
        self.channel = AcousticChannel(
            get_receiver_positions=lambda: self.ship.receiver_positions,
            n_receivers=self.ship.n_receivers,
            modem_ids=modem_ids,
            broadcast_interval=ch.get("broadcast_interval", 1.0),
            range_noise_std=ch.get("range_noise_std", 0.3),
            depth_noise_std=ch.get("depth_noise_std", 1.0),
            packet_drop_prob=ch.get("packet_drop_prob", 0.05),
            outlier_prob=ch.get("outlier_prob", 0.02),
            outlier_scale=ch.get("outlier_scale", 50.0),
        )

        self.filter_mode = "PF"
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

        trail_max = self.ui.get("trail", {}).get("max_points", 4000)
        self.max_trail = trail_max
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

    @property
    def active_filter(self):
        return self.pf if self.filter_mode == "PF" else self.ekf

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
                    self.filter_mode = "PF" if self.filter_mode == "EKF" else "EKF"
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
        if sub_input:
            self.sub_auto = False
        if ship_input:
            self.ship_auto = False

        if not self.sub_auto:
            omega = 0.0
            if keys[pygame.K_a]:
                omega = 0.8
            elif keys[pygame.K_d]:
                omega = -0.8
            self.sub.set_turn_rate(omega)
            if keys[pygame.K_w]:
                self.sub.speed = min(4.0, self.sub.speed + 0.05)
            elif keys[pygame.K_s]:
                self.sub.speed = max(0.0, self.sub.speed - 0.05)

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
                self.ship.speed = min(5.0, self.ship.speed + 0.04)
            elif keys[pygame.K_DOWN]:
                self.ship.speed = max(0.0, self.ship.speed - 0.04)

    # ---------- physics ----------
    def update(self):
        if self.paused:
            return

        if self.sub_auto:
            self.sub.set_turn_rate(self.sub_traj.get_turn_rate(self.t))
        self.sub.update(self.sim_dt)

        if self.ship_auto:
            self.ship.set_turn_rate(self.ship_traj.get_turn_rate(self.t))
        self.ship.update(self.sim_dt)

        self.channel.try_broadcast(
            self.t, self.sub.modem_positions(), depth=self.sub.depth)
        self.ekf.set_measurement_noise(self.channel.range_noise_std)
        self.pf.set_measurement_noise(self.channel.range_noise_std)

        for m in self.channel.try_receive(self.t):
            self.recent.append(m)
            if len(self.recent) > 20:
                self.recent.pop(0)
            est_ekf = self.ekf.update(
                m.modem_id, m.horizontal_range, m.t_send, m.receiver_pos)
            est_pf = self.pf.update(
                m.modem_id, m.horizontal_range, m.t_send, m.receiver_pos)
            est = est_pf if self.filter_mode == "PF" else est_ekf
            if est and est.valid:
                self.est_trail.append((est.x, est.y))
                if len(self.est_trail) > self.max_trail:
                    self.est_trail.pop(0)
                pe = np.linalg.norm(self.sub.position - est.position)
                he_raw = (self.sub.theta - est.theta + np.pi) % (2*np.pi) - np.pi
                he = abs(he_raw)
                self.pe_buf.append(pe); self.he_buf.append(he)
                if len(self.pe_buf) > 500:
                    self.pe_buf.pop(0); self.he_buf.pop(0)
                self.hist_est_xy.append((est.x, est.y))
                self.hist_pe.append((self.t, pe))
                self.hist_he.append((self.t, np.degrees(he)))

        self.sub_trail.append((self.sub.x, self.sub.y))
        self.ship_trail.append((self.ship.x, self.ship.y))
        if len(self.sub_trail) > self.max_trail:
            self.sub_trail.pop(0)
        if len(self.ship_trail) > self.max_trail:
            self.ship_trail.pop(0)
        self.hist_sub_xy.append((self.sub.x, self.sub.y))
        self.hist_ship_xy.append((self.ship.x, self.ship.y))

        pts = [self.sub.position, self.ship.position]
        active_est = self.active_filter.prev_estimate
        if active_est and active_est.valid:
            pts.append(active_est.position)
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
        est = filt.prev_estimate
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
        est = filt.prev_estimate

        cam_mode = "AUTO" if self.cam.auto else "MANUAL (R=auto)"
        filt_label = self.filter_mode
        if self.filter_mode == "PF":
            neff = self.pf.n_eff
            resp = self.pf.respawn_count
            filt_label = f"PF (N={self.pf.N}, Neff={neff:.0f}, resp={resp})"

        n_rx = self.ship.n_receivers
        n_tx = self.sub.n_modems
        cfg_label = f"{self.filter_config_name} ({n_tx}tx/{n_rx}rx)"

        L = [
            "=== SHIP & AUV ===",
            f"Time: {self.t:.1f}s   Scale: {self.cam.scale:.2f} px/m",
            f"Camera: {cam_mode}",
            f"Config: {cfg_label}  (C=cycle)",
            f"Filter: {filt_label}  (T=toggle)",
            "",
            f"--- AUV {'[AUTO]' if self.sub_auto else '[MANUAL: WASD]'} ---",
            f"Pos: ({_fmt_dist(self.sub.x)}, {_fmt_dist(self.sub.y)})",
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
            self.update()
            self.draw()
            pygame.display.flip()
            self.clock.tick(self.fps)
        self._show_end_screen()
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Acoustic Positioning Sim")
    parser.add_argument("--config", default="2_receivers",
                        help="Filter config name (e.g. 2_receivers, 1_receiver)")
    args = parser.parse_args()
    Simulation(filter_config_name=args.config).run()
