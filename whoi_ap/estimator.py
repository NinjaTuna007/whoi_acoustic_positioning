"""
Position estimator for the torpedo AUV.

Four estimator backends with identical interfaces:

  1. **EKFEstimator** — CV + WNOA Extended Kalman Filter.
     State [x, y, vx, vy].  Observation: range from AUV center to receiver.

  2. **ParticleFilterEstimator** — Sequential Monte Carlo (bootstrap PF).
     State [x, y, vx, vy] per particle.  Same CV + WNOA process model.

  3. **UnicycleEKF** — Current-augmented Unicycle EKF.
     State [x, y, theta, v, w_x, w_y].  Observation: range from *modem
     position* (including body-frame offset) to receiver.  Heading and
     ocean current are directly in the state.  Ship-velocity current
     updates via update_current().

  4. **UnicyclePF** — Current-augmented Unicycle PF.
     State [x, y, theta, v, w_x, w_y] per particle.  Evaluates exact
     nonlinear modem-to-receiver range for each particle.  No linearisation
     error.  Ship-velocity current updates via update_current().

Estimators 1-2 use a HeadingFilter (disambiguator) for 180° heading
resolution.  Estimators 3-5 have heading directly in the state.
Estimators 3-5 also estimate ocean current [w_x, w_y] and support
ship-velocity current updates.
"""

import numpy as np
from typing import Optional, List
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# VehicleEstimate
# ---------------------------------------------------------------------------
@dataclass
class VehicleEstimate:
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    theta_refined: float = 0.0
    heading_confidence: float = 0.0   # |log_odds|: large = confident
    timestamp: float = 0.0
    valid: bool = False
    covariance: Optional[np.ndarray] = None

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])

    @property
    def theta(self) -> float:
        return self.theta_refined

    def extrapolate(self, t: float) -> "VehicleEstimate":
        """Dead-reckon forward to time *t* using estimated velocity."""
        dt = t - self.timestamp
        if dt <= 0:
            return self
        return VehicleEstimate(
            x=self.x + self.vx * dt,
            y=self.y + self.vy * dt,
            vx=self.vx, vy=self.vy,
            theta_refined=self.theta_refined,
            heading_confidence=self.heading_confidence,
            timestamp=t, valid=self.valid,
            covariance=self.covariance,
        )

    @property
    def v(self) -> float:
        return np.sqrt(self.vx**2 + self.vy**2)


# ---------------------------------------------------------------------------
# HeadingFilter — disambiguator + correction
# ---------------------------------------------------------------------------
class HeadingFilter:
    """
    Two-stage heading refinement using dual-broadcaster range information.

    Stage 1 — **Disambiguator**: Binary hypothesis test.  At each range
    measurement, compute the predicted range under heading ψ_cv and ψ_cv+π.
    Accumulate the log-likelihood ratio (with exponential decay so it can
    adapt if the CV heading drifts past 90°).  The hypotheses are computed
    *fresh from ψ_cv each time* so they can never collapse together.

    Together: heading_out = ψ_cv  + (π if flipped)
    """

    def __init__(self, vehicle_length: float,
                 decay: float = 0.998):
        self.half_L = vehicle_length / 2.0

        # Disambiguator: log-odds > 0 ⇒ ψ_cv correct, < 0 ⇒ flipped
        self.log_odds = 0.0
        self.decay = decay

        self.n_updates = 0

    # helpers
    @staticmethod
    def _modem_range(cx, cy, sign, half_L, psi, rx, ry):
        mx = cx + sign * half_L * np.cos(psi)
        my = cy + sign * half_L * np.sin(psi)
        return np.sqrt((mx - rx)**2 + (my - ry)**2)

    def update(self, modem_id: str, range_meas: float, R_eff: float,
               center_pos: np.ndarray, heading_cv: float,
               receiver_pos: np.ndarray, t: float):
        """
        Update disambiguator with one range measurement.

        R_eff should be the EKF's S (innovation variance) to properly
        account for position uncertainty.
        """
        sign = 1.0 if modem_id == "front" else -1.0
        cx, cy = center_pos[0], center_pos[1]
        rx, ry = receiver_pos[0], receiver_pos[1]

        # Predicted range under each hypothesis (computed fresh from heading_cv)
        r_fwd = self._modem_range(cx, cy, sign, self.half_L, heading_cv, rx, ry)
        r_rev = self._modem_range(cx, cy, sign, self.half_L, heading_cv + np.pi, rx, ry)

        innov_fwd = range_meas - r_fwd
        innov_rev = range_meas - r_rev

        # Log-likelihood ratio:  positive ⇒ heading_cv correct
        llr = -0.5 * (innov_fwd**2 - innov_rev**2) / max(R_eff, 1e-6)
        self.log_odds = self.decay * self.log_odds + llr

        self.n_updates += 1

    def get_heading(self, heading_cv: float) -> float:
        if self.log_odds < 0:
            return heading_cv + np.pi
        return heading_cv

    @property
    def is_flipped(self) -> bool:
        return self.log_odds < 0

    @property
    def confidence(self) -> float:
        return abs(self.log_odds)


# ---------------------------------------------------------------------------
# EKFEstimator — center-range CV + WNOA  +  heading filter
# ---------------------------------------------------------------------------
class EKFEstimator:
    """
    Constant-velocity EKF for submarine tracking from acoustic ranges.

    State: [x, y, vx, vy]
    Process noise: WNOA
    Observation: range from AUV *center* to hydrophone (no modem offset)

    Heading is refined separately by HeadingFilter (disambiguator + correction)
    that exploits the front/back modem offset.
    """

    WARMUP = 20   # heading filter activates after this many updates

    def __init__(
        self,
        vehicle_length: float = 1.0,
        initial_state: Optional[np.ndarray] = None,
        initial_cov: Optional[np.ndarray] = None,
        accel_noise: float = 0.5,
        gate_sigma: float = 5.0,
        **kwargs,
    ):
        self.L = vehicle_length
        self.accel_noise = accel_noise
        self.gate_sigma = gate_sigma
        self.rejected_count = 0

        if initial_state is not None:
            self.x = initial_state.astype(np.float64).copy()
        else:
            self.x = np.array([0.0, 0.0, 0.0, 0.0])

        if initial_cov is not None:
            self.P = initial_cov.astype(np.float64).copy()
        else:
            self.P = np.diag([1e5, 1e5, 5.0, 5.0])

        self.R_meas = 0.3**2

        self.last_predict_time: Optional[float] = None
        self.measurement_count = 0
        self.initialized = False
        self.estimates: List[VehicleEstimate] = []
        self.prev_estimate: Optional[VehicleEstimate] = None

        # Warning log (recent warnings for HUD display)
        self.warnings: List[str] = []
        self._max_warnings = 5

        # Heading filter — created once after warmup
        self._heading_filter: Optional[HeadingFilter] = None

    # ---- WNOA ----
    @staticmethod
    def _wnoa_Q(q: float, dt: float) -> np.ndarray:
        dt = max(dt, 1e-6)
        q2 = q * q
        dt2, dt3, dt4 = dt**2, dt**3, dt**4
        return q2 * np.array([
            [dt4/4, 0,     dt3/2, 0    ],
            [0,     dt4/4, 0,     dt3/2],
            [dt3/2, 0,     dt2,   0    ],
            [0,     dt3/2, 0,     dt2  ],
        ])

    def set_measurement_noise(self, range_noise_std: float):
        self.R_meas = max(range_noise_std, 0.05) ** 2

    # ---- predict ----
    def predict(self, t: float):
        if self.last_predict_time is None:
            self.last_predict_time = t
            return
        dt = t - self.last_predict_time
        if dt <= 0:
            return
        self.last_predict_time = t

        px, py, vx, vy = self.x
        self.x = np.array([px + vx*dt, py + vy*dt, vx, vy])

        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ])
        self.P = F @ self.P @ F.T + self._wnoa_Q(self.accel_noise, dt)

    # ---- update ----
    def update(self, modem_id: str, range_meas: float, t_send: float,
               receiver_pos: np.ndarray) -> Optional[VehicleEstimate]:
        """EKF update with a horizontal range measurement."""
        self.predict(t_send)

        px, py = self.x[0], self.x[1]
        dx = px - receiver_pos[0]
        dy = py - receiver_pos[1]
        r_hat = np.sqrt(dx**2 + dy**2)
        if r_hat < 1e-6:
            return None

        innovation = range_meas - r_hat

        # Jacobian: d(center_range)/d[x, y, vx, vy]
        H = np.array([[dx / r_hat, dy / r_hat, 0.0, 0.0]])

        S = (H @ self.P @ H.T)[0, 0] + self.R_meas
        if S < 1e-10:
            return None

        # Innovation gate
        if abs(innovation) / np.sqrt(S) > self.gate_sigma:
            self.rejected_count += 1
            return self.prev_estimate

        K = (self.P @ H.T) / S
        self.x = self.x + (K * innovation).flatten()

        # Joseph-form covariance
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + (K * self.R_meas) @ K.T
        self.P = (self.P + self.P.T) / 2.0

        self.measurement_count += 1
        self.initialized = True

        # Covariance health check
        pos_std = np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0))
        if pos_std > 200.0:
            warn = f"EKF covariance growing: pos_std={pos_std:.0f}m"
            self.warnings.append(warn)
            if len(self.warnings) > self._max_warnings:
                self.warnings.pop(0)

        # ---- heading filter ----
        vx, vy = self.x[2], self.x[3]
        spd = np.sqrt(vx**2 + vy**2)
        heading_cv = np.arctan2(vy, vx) if spd > 0.05 else 0.0

        if self.measurement_count == self.WARMUP and self.L > 0.01:
            self._heading_filter = HeadingFilter(vehicle_length=self.L)
            self._heading_filter.last_t = t_send

        if self._heading_filter is not None and self.measurement_count >= self.WARMUP:
            # S_ekf already includes position uncertainty + range noise.
            # The heading filter must use it (not raw R_meas) because the
            # modem-range prediction depends on the uncertain center position.
            self._heading_filter.update(
                modem_id, range_meas, S,
                center_pos=self.x[:2],
                heading_cv=heading_cv,
                receiver_pos=receiver_pos,
                t=t_send,
            )

        # ---- build estimate ----
        if (self._heading_filter is not None
                and self._heading_filter.n_updates > 10
                and spd > 0.05):
            theta_out = self._heading_filter.get_heading(heading_cv)
            h_conf = self._heading_filter.confidence
        elif spd > 0.05:
            theta_out = heading_cv
            h_conf = 0.0
        else:
            theta_out = 0.0
            h_conf = 0.0

        est = VehicleEstimate(
            x=self.x[0], y=self.x[1],
            vx=self.x[2], vy=self.x[3],
            theta_refined=theta_out,
            heading_confidence=h_conf,
            timestamp=t_send, valid=True,
            covariance=self.P.copy(),
        )
        self.prev_estimate = est
        self.estimates.append(est)
        return est

    # ---- helpers ----
    def get_modem_positions(self) -> tuple:
        x, y = self.x[0], self.x[1]
        vx, vy = self.x[2], self.x[3]
        spd = np.sqrt(vx**2 + vy**2)

        if self._heading_filter is not None and self._heading_filter.n_updates > 10 and spd > 0.05:
            heading_cv = np.arctan2(vy, vx)
            psi = self._heading_filter.get_heading(heading_cv)
            ux, uy = np.cos(psi), np.sin(psi)
        elif spd > 0.05:
            ux, uy = vx / spd, vy / spd
        else:
            ux, uy = 1.0, 0.0

        off = self.L / 2.0
        front = np.array([x + off * ux, y + off * uy])
        back  = np.array([x - off * ux, y - off * uy])
        return front, back

    def get_uncertainty_ellipse(self) -> tuple:
        P_pos = self.P[:2, :2]
        eigenvalues, eigenvectors = np.linalg.eigh(P_pos)
        scale = np.sqrt(5.991)
        a = scale * np.sqrt(max(eigenvalues[1], 0))
        b = scale * np.sqrt(max(eigenvalues[0], 0))
        angle = np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])
        return a, b, angle

    def current_estimate(self, t: float) -> Optional[VehicleEstimate]:
        """Build VehicleEstimate from the current predicted state."""
        if not self.initialized:
            return None
        vx, vy = self.x[2], self.x[3]
        theta = np.arctan2(vy, vx) if np.hypot(vx, vy) > 0.05 else 0.0
        return VehicleEstimate(
            x=self.x[0], y=self.x[1], vx=vx, vy=vy,
            theta_refined=theta,
            timestamp=t, valid=True, covariance=self.P.copy(),
        )


# ---------------------------------------------------------------------------
# ParticleFilterEstimator — bootstrap PF with systematic resampling
# ---------------------------------------------------------------------------
class ParticleFilterEstimator:
    """
    Hybrid EKF-warmed Particle Filter for submarine tracking.

    Architecture:
      Phase 1 (warm-up, first `warmup_meas` measurements):
        An internal EKF handles the initial convergence — it has no
        trouble with large initial uncertainty because the Kalman gain
        naturally limits its step size.

      Phase 2 (steady-state, after warm-up):
        Particles are spawned from the converged EKF posterior
        (mean + inflated covariance).  The PF then runs a standard
        bootstrap filter with systematic resampling and roughening.

    Why hybrid?  A pure bootstrap PF with 2000 particles and ~316 m
    initial position uncertainty collapses immediately: the 0.3 m
    measurement precision creates a likelihood surface far too peaked
    for the particle cloud to survive.  The EKF warm-up solves this
    by localising the state before the PF takes over.

    Once running, the PF provides:
      - Smoother estimates (ensemble average vs single-point EKF jumps)
      - Better nonlinear range function handling (no linearisation)
      - Implicit outlier robustness (bad measurements shift all particles
        equally little)

    State per particle: [x, y, vx, vy]
    Process: CV + WNOA  |  Observation: center range to hydrophone
    Heading: HeadingFilter disambiguator (same as EKF variant)
    """

    HEADING_WARMUP = 20

    def __init__(
        self,
        vehicle_length: float = 1.0,
        initial_state: Optional[np.ndarray] = None,
        initial_cov: Optional[np.ndarray] = None,
        accel_noise: float = 0.5,
        n_particles: int = 50000,
        resample_threshold: float = 0.3,
        roughening_std: float = 0.01,
        rejuvenation_frac: float = 0.03,
        divergence_guard: float = 50.0,
        gate_sigma: float = 5.0,
        warmup_meas: int = 40,
        **kwargs,
    ):
        self.L = vehicle_length
        self.accel_noise = accel_noise
        self.N = n_particles
        self.resample_frac = resample_threshold
        self.roughening_std = roughening_std
        self.rejuv_frac = rejuvenation_frac
        self.divergence_guard = divergence_guard
        self.gate_sigma = gate_sigma
        self.rejected_count = 0
        self.respawn_count = 0
        self.warmup_meas = warmup_meas

        # Phase 1: internal EKF for warm-up
        self._ekf = EKFEstimator(
            vehicle_length=vehicle_length,
            initial_state=initial_state,
            initial_cov=initial_cov,
            accel_noise=accel_noise,
            gate_sigma=gate_sigma,
        )

        # Phase 2: particles (created after warm-up)
        self.particles: Optional[np.ndarray] = None
        self.log_weights: Optional[np.ndarray] = None
        self._pf_active = False

        self.R_meas = 0.3**2

        self.last_predict_time: Optional[float] = None
        self.measurement_count = 0
        self.initialized = False
        self.estimates: List[VehicleEstimate] = []
        self.prev_estimate: Optional[VehicleEstimate] = None

        self._heading_filter: Optional[HeadingFilter] = None

        # Warning log (recent warnings for HUD display)
        self.warnings: List[str] = []
        self._max_warnings = 5

        # Cached weighted state
        if initial_state is not None:
            self.x = initial_state.astype(np.float64).copy()
        else:
            self.x = np.array([0.0, 0.0, 0.0, 0.0])
        if initial_cov is not None:
            self.P = initial_cov.astype(np.float64).copy()
        else:
            self.P = np.diag([1e5, 1e5, 5.0, 5.0])

    def set_measurement_noise(self, range_noise_std: float):
        self.R_meas = max(range_noise_std, 0.05) ** 2
        self._ekf.set_measurement_noise(range_noise_std)

    def _spawn_particles(self):
        """Create particle cloud from converged EKF posterior."""
        mean = self._ekf.x.copy()
        cov = self._ekf.P.copy()
        cov_inflated = cov * 2.0
        self.particles = np.random.multivariate_normal(
            mean, cov_inflated, size=self.N)
        self.log_weights = np.full(self.N, -np.log(self.N))
        self.last_predict_time = self._ekf.last_predict_time
        self._pf_active = True

    def _check_divergence(self) -> str:
        """Respawn particles if PF has drifted too far or spread too wide.

        Returns a warning string if a respawn was triggered, else empty.
        """
        if self.divergence_guard <= 0:
            return ""

        # Check 1: PF vs EKF drift
        drift = np.linalg.norm(self.x[:2] - self._ekf.x[:2])
        if drift > self.divergence_guard:
            self._spawn_particles()
            self._compute_weighted_stats()
            self.respawn_count += 1
            return f"PF respawn: drift {drift:.0f}m > {self.divergence_guard:.0f}m guard"

        # Check 2: particle cloud spread (covariance trace)
        pos_std = np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0))
        cov_limit = max(self.divergence_guard * 4, 200.0)
        if pos_std > cov_limit:
            self._spawn_particles()
            self._compute_weighted_stats()
            self.respawn_count += 1
            return f"PF respawn: spread {pos_std:.0f}m > {cov_limit:.0f}m limit"

        return ""

    def _compute_weighted_stats(self):
        """Compute weighted mean and covariance from particles."""
        w = np.exp(self.log_weights - np.max(self.log_weights))
        w /= w.sum()
        self.x = np.average(self.particles, axis=0, weights=w)
        diff = self.particles - self.x
        self.P = np.einsum('i,ij,ik->jk', w, diff, diff)

    @property
    def n_eff(self) -> float:
        """Effective sample size."""
        if not self._pf_active:
            return 0.0
        w = np.exp(self.log_weights - np.max(self.log_weights))
        w /= w.sum()
        return 1.0 / np.sum(w**2)

    # ---- predict (PF phase only) ----
    def _pf_predict(self, t: float):
        if self.last_predict_time is None:
            self.last_predict_time = t
            return
        dt = t - self.last_predict_time
        if dt <= 0:
            return
        self.last_predict_time = t

        self.particles[:, 0] += self.particles[:, 2] * dt
        self.particles[:, 1] += self.particles[:, 3] * dt

        # Continuous-time noise (frame-rate independent, √dt scaling).
        q = self.accel_noise
        sdt = np.sqrt(dt)
        ax = np.random.normal(0, q * sdt, self.N)
        ay = np.random.normal(0, q * sdt, self.N)
        self.particles[:, 2] += ax
        self.particles[:, 3] += ay
        self.particles[:, 0] += 0.5 * ax * dt
        self.particles[:, 1] += 0.5 * ay * dt

    def predict(self, t: float):
        """Public predict — advance EKF (and PF if active) to time t."""
        self._ekf.predict(t)
        if self._pf_active:
            self._pf_predict(t)
            self._compute_weighted_stats()
        else:
            self.x = self._ekf.x.copy()
            self.P = self._ekf.P.copy()

    # ---- systematic resampling with EKF-assisted rejuvenation ----
    def _systematic_resample(self):
        w = np.exp(self.log_weights - np.max(self.log_weights))
        w /= w.sum()

        positions = (np.arange(self.N) + np.random.uniform()) / self.N
        cumsum = np.cumsum(w)
        indices = np.searchsorted(cumsum, positions)
        indices = np.clip(indices, 0, self.N - 1)

        self.particles = self.particles[indices].copy()
        self.log_weights = np.full(self.N, -np.log(self.N))

        # Roughening: tiny jitter to prevent identical particles.
        # With 50k particles, very little is needed.
        spread = np.std(self.particles, axis=0)
        floor = np.array([0.05, 0.05, 0.01, 0.01])
        jitter_scale = self.roughening_std * np.maximum(spread, floor)
        self.particles += np.random.normal(
            0, 1, self.particles.shape) * jitter_scale

        # EKF-assisted rejuvenation: replace a small fraction of particles
        # with fresh samples from the internal EKF's current posterior.
        n_rejuv = max(1, int(self.rejuv_frac * self.N))
        ekf_cov = self._ekf.P * 1.5
        fresh = np.random.multivariate_normal(
            self._ekf.x, ekf_cov, size=n_rejuv)
        replace_idx = np.random.choice(self.N, n_rejuv, replace=False)
        self.particles[replace_idx] = fresh

    # ---- update ----
    def update(self, modem_id: str, range_meas: float, t_send: float,
               receiver_pos: np.ndarray) -> Optional[VehicleEstimate]:
        """Update: routes to internal EKF during warm-up, PF after."""

        # Always feed the internal EKF (keeps it alive for reference)
        ekf_est = self._ekf.update(modem_id, range_meas, t_send, receiver_pos)

        self.measurement_count += 1

        # Phase 1: warm-up — use EKF output
        if not self._pf_active:
            if self.measurement_count >= self.warmup_meas:
                self._spawn_particles()
            # During warm-up, mirror EKF state
            self.x = self._ekf.x.copy()
            self.P = self._ekf.P.copy()
            self.initialized = self._ekf.initialized
            self.rejected_count = self._ekf.rejected_count
            self.prev_estimate = ekf_est
            if ekf_est:
                self.estimates.append(ekf_est)
            return ekf_est

        # Phase 2: PF active
        self._pf_predict(t_send)

        dx = self.particles[:, 0] - receiver_pos[0]
        dy = self.particles[:, 1] - receiver_pos[1]
        r_pred = np.sqrt(dx**2 + dy**2)
        r_pred = np.maximum(r_pred, 1e-6)

        innovation = range_meas - r_pred

        # Soft innovation gate
        w_temp = np.exp(self.log_weights - np.max(self.log_weights))
        w_temp /= w_temp.sum()
        r_mean = np.dot(w_temp, r_pred)
        innov_mean = range_meas - r_mean
        r_var = np.dot(w_temp, (r_pred - r_mean)**2) + self.R_meas
        innov_sigma = abs(innov_mean) / np.sqrt(max(r_var, 1e-6))
        if innov_sigma > self.gate_sigma:
            self.rejected_count += 1
            self._compute_weighted_stats()
            return self.prev_estimate

        # Log-likelihood update
        log_lik = -0.5 * innovation**2 / self.R_meas
        self.log_weights += log_lik

        # Normalize (log-sum-exp)
        max_lw = np.max(self.log_weights)
        self.log_weights -= max_lw + np.log(
            np.sum(np.exp(self.log_weights - max_lw)))

        # Resample if N_eff drops
        if self.n_eff < self.resample_frac * self.N:
            self._systematic_resample()

        self._compute_weighted_stats()
        warn = self._check_divergence()
        if warn:
            self.warnings.append(warn)
            if len(self.warnings) > self._max_warnings:
                self.warnings.pop(0)
        self.initialized = True

        # ---- heading filter ----
        vx, vy = self.x[2], self.x[3]
        spd = np.sqrt(vx**2 + vy**2)
        heading_cv = np.arctan2(vy, vx) if spd > 0.05 else 0.0

        if (self.measurement_count == self.HEADING_WARMUP + self.warmup_meas
                and self.L > 0.01):
            self._heading_filter = HeadingFilter(vehicle_length=self.L)

        if (self._heading_filter is not None
                and self._heading_filter.n_updates
                < self.measurement_count - self.warmup_meas):
            S_eff = r_var
            self._heading_filter.update(
                modem_id, range_meas, S_eff,
                center_pos=self.x[:2],
                heading_cv=heading_cv,
                receiver_pos=receiver_pos,
                t=t_send,
            )

        # ---- build estimate ----
        if (self._heading_filter is not None
                and self._heading_filter.n_updates > 10
                and spd > 0.05):
            theta_out = self._heading_filter.get_heading(heading_cv)
            h_conf = self._heading_filter.confidence
        elif spd > 0.05:
            theta_out = heading_cv
            h_conf = 0.0
        else:
            theta_out = 0.0
            h_conf = 0.0

        est = VehicleEstimate(
            x=self.x[0], y=self.x[1],
            vx=self.x[2], vy=self.x[3],
            theta_refined=theta_out,
            heading_confidence=h_conf,
            timestamp=t_send, valid=True,
            covariance=self.P.copy(),
        )
        self.prev_estimate = est
        self.estimates.append(est)
        return est

    # ---- helpers (same interface as EKF) ----
    def get_modem_positions(self) -> tuple:
        x, y = self.x[0], self.x[1]
        vx, vy = self.x[2], self.x[3]
        spd = np.sqrt(vx**2 + vy**2)

        if (self._heading_filter is not None
                and self._heading_filter.n_updates > 10 and spd > 0.05):
            heading_cv = np.arctan2(vy, vx)
            psi = self._heading_filter.get_heading(heading_cv)
            ux, uy = np.cos(psi), np.sin(psi)
        elif spd > 0.05:
            ux, uy = vx / spd, vy / spd
        else:
            ux, uy = 1.0, 0.0

        off = self.L / 2.0
        front = np.array([x + off * ux, y + off * uy])
        back  = np.array([x - off * ux, y - off * uy])
        return front, back

    def get_uncertainty_ellipse(self) -> tuple:
        P_pos = self.P[:2, :2]
        eigenvalues, eigenvectors = np.linalg.eigh(P_pos)
        scale = np.sqrt(5.991)
        a = scale * np.sqrt(max(eigenvalues[1], 0))
        b = scale * np.sqrt(max(eigenvalues[0], 0))
        angle = np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])
        return a, b, angle

    def current_estimate(self, t: float) -> Optional[VehicleEstimate]:
        """Build VehicleEstimate from the current predicted state."""
        if not self.initialized:
            return None
        vx, vy = self.x[2], self.x[3]
        theta = np.arctan2(vy, vx) if np.hypot(vx, vy) > 0.05 else 0.0
        return VehicleEstimate(
            x=self.x[0], y=self.x[1], vx=vx, vy=vy,
            theta_refined=theta,
            timestamp=t, valid=True, covariance=self.P.copy(),
        )


# ===================================================================
# UNICYCLE ESTIMATORS — modem-offset observation model
# ===================================================================

def _wrap(a):
    """Wrap angle to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def _circular_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    """Weighted circular mean of angles."""
    s = np.sum(weights * np.sin(angles))
    c = np.sum(weights * np.cos(angles))
    return np.arctan2(s, c)


class UnicycleEKF:
    """
    Current-augmented Unicycle EKF with modem-offset observation model.

    State: [x, y, θ, v, w_x, w_y]   (n=6)
      x, y   — horizontal position (m)
      θ      — heading (rad)
      v      — forward speed relative to water (m/s)
      w_x, w_y — ocean current velocity (m/s)

    Ground velocity = v·[cos θ, sin θ] + [w_x, w_y].

    Observation: range from modem (body-frame offset along heading) to
    receiver.  Heading is directly observable from offset-dependent range.

    Supports ship-velocity current updates via update_current().
    """

    _N = 6  # state dimension

    def __init__(
        self,
        modem_offsets: dict,
        initial_state: Optional[np.ndarray] = None,
        initial_cov: Optional[np.ndarray] = None,
        accel_noise: float = 0.1,
        turn_noise: float = 0.05,
        current_noise_x: float = 0.02,
        current_noise_y: float = 0.02,
        gate_sigma: float = 4.0,
        **kwargs,
    ):
        self.modem_offsets = modem_offsets   # {"front": 0.725, ...}
        self.sigma_a = accel_noise
        self.sigma_w = turn_noise
        self.sigma_cx = current_noise_x
        self.sigma_cy = current_noise_y
        self.gate_sigma = gate_sigma
        self.rejected_count = 0

        if initial_state is not None:
            s0 = initial_state.astype(np.float64)
            if len(s0) == 4:
                s0 = np.append(s0, [0.0, 0.0])
            self.x = s0.copy()
        else:
            self.x = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

        if initial_cov is not None:
            c0 = initial_cov.astype(np.float64)
            if c0.shape == (4, 4):
                P6 = np.zeros((6, 6))
                P6[:4, :4] = c0
                P6[4, 4] = 0.5**2
                P6[5, 5] = 0.5**2
                c0 = P6
            self.P = c0.copy()
        else:
            self.P = np.diag([1e4, 1e4, np.pi**2, 1.0, 0.25, 0.25])

        self.R_meas = 0.3**2
        self.last_predict_time: Optional[float] = None
        self.measurement_count = 0
        self.initialized = False
        self.estimates: List[VehicleEstimate] = []
        self.prev_estimate: Optional[VehicleEstimate] = None
        self.warnings: List[str] = []
        self._max_warnings = 5

    def set_measurement_noise(self, std: float):
        self.R_meas = max(std, 0.05) ** 2

    # ---- predict ----
    def predict(self, t: float):
        if self.last_predict_time is None:
            self.last_predict_time = t
            return
        dt = t - self.last_predict_time
        if dt <= 0:
            return
        self.last_predict_time = t

        px, py, theta, v, wx, wy = self.x
        ct, st = np.cos(theta), np.sin(theta)

        self.x = np.array([
            px + (v*ct + wx)*dt,
            py + (v*st + wy)*dt,
            _wrap(theta), v, wx, wy,
        ])

        F = np.array([
            [1, 0, -v*st*dt, ct*dt, dt, 0],
            [0, 1,  v*ct*dt, st*dt, 0, dt],
            [0, 0,  1,       0,     0, 0],
            [0, 0,  0,       1,     0, 0],
            [0, 0,  0,       0,     1, 0],
            [0, 0,  0,       0,     0, 1],
        ])
        # Continuous-time process noise (frame-rate independent).
        # Inputs: [acceleration, turn_rate, current_drift_x, current_drift_y]
        B = np.array([
            [0.5*ct*dt, 0, dt, 0],
            [0.5*st*dt, 0, 0,  dt],
            [0,         1, 0,  0],
            [1,         0, 0,  0],
            [0,         0, 1,  0],
            [0,         0, 0,  1],
        ])
        W = np.diag([self.sigma_a**2 * dt, self.sigma_w**2 * dt,
                     self.sigma_cx**2 * dt, self.sigma_cy**2 * dt])
        Q = B @ W @ B.T

        self.P = F @ self.P @ F.T + Q
        self.P = (self.P + self.P.T) / 2

    # ---- range update ----
    def update(self, modem_id: str, range_meas: float, t_send: float,
               receiver_pos: np.ndarray) -> Optional[VehicleEstimate]:
        self.predict(t_send)

        s = self.modem_offsets.get(modem_id, 0.0)
        px, py, theta = self.x[0], self.x[1], self.x[2]
        ct, st = np.cos(theta), np.sin(theta)

        mx, my = px + s*ct, py + s*st
        dx, dy = mx - receiver_pos[0], my - receiver_pos[1]
        r_hat = np.sqrt(dx**2 + dy**2)
        if r_hat < 1e-6:
            return None

        innov = range_meas - r_hat

        # Jacobian H = dh/d[x, y, θ, v, w_x, w_y]
        H = np.array([[dx/r_hat, dy/r_hat,
                        s*(-dx*st + dy*ct)/r_hat, 0.0, 0.0, 0.0]])

        S = float(H @ self.P @ H.T) + self.R_meas
        if S < 1e-10:
            return None

        if abs(innov) / np.sqrt(S) > self.gate_sigma:
            self.rejected_count += 1
            return self.prev_estimate

        K = (self.P @ H.T) / S
        self.x = self.x + (K * innov).flatten()
        self.x[2] = _wrap(self.x[2])
        self.x[3] = max(self.x[3], 0.0)

        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + (K * self.R_meas) @ K.T
        self.P = (self.P + self.P.T) / 2

        self.measurement_count += 1
        self.initialized = True

        pos_std = np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0))
        if pos_std > 500:
            self.warnings.append(f"UniEKF cov: {pos_std:.0f}m")
            if len(self.warnings) > self._max_warnings:
                self.warnings.pop(0)

        est = self._make_estimate(t_send)
        self.prev_estimate = est
        self.estimates.append(est)
        return est

    # ---- current update (ship velocity) ----
    def update_current(self, current_vel: np.ndarray, R_current: float):
        """
        Fuse a ship-velocity current measurement.

        current_vel : [vx, vy] estimated ocean current (m/s)
        R_current   : measurement noise variance per component (m/s)²
        """
        H = np.zeros((2, 6))
        H[0, 4] = 1.0
        H[1, 5] = 1.0
        R = np.eye(2) * R_current

        innov = np.asarray(current_vel[:2]) - self.x[4:6]

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ innov
        self.x[2] = _wrap(self.x[2])
        self.x[3] = max(self.x[3], 0.0)

        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = (self.P + self.P.T) / 2

    # ---- output helpers ----
    def _make_estimate(self, t: float) -> VehicleEstimate:
        px, py, theta, v, wx, wy = self.x
        ct, st = np.cos(theta), np.sin(theta)
        return VehicleEstimate(
            x=px, y=py,
            vx=v*ct + wx, vy=v*st + wy,
            theta_refined=theta,
            heading_confidence=1.0/max(np.sqrt(max(self.P[2, 2], 0)), 1e-6),
            timestamp=t, valid=True,
            covariance=self._expand_cov())

    def _expand_cov(self) -> np.ndarray:
        """4×4 cov in [x,y,vx,vy] space for UI compatibility."""
        theta, v = self.x[2], self.x[3]
        ct, st = np.cos(theta), np.sin(theta)
        J = np.array([
            [1, 0, 0,      0,  0, 0],
            [0, 1, 0,      0,  0, 0],
            [0, 0, -v*st,  ct, 1, 0],
            [0, 0,  v*ct,  st, 0, 1],
        ])
        return J @ self.P @ J.T

    @property
    def estimated_current(self) -> np.ndarray:
        """Return estimated current [w_x, w_y]."""
        return self.x[4:6].copy()

    def get_modem_positions(self) -> tuple:
        px, py, theta = self.x[0], self.x[1], self.x[2]
        ct, st = np.cos(theta), np.sin(theta)
        offsets = sorted(self.modem_offsets.values())
        return (np.array([px+max(offsets)*ct, py+max(offsets)*st]),
                np.array([px+min(offsets)*ct, py+min(offsets)*st]))

    def get_uncertainty_ellipse(self) -> tuple:
        ev, V = np.linalg.eigh(self.P[:2, :2])
        sc = np.sqrt(5.991)
        return sc*np.sqrt(max(ev[1],0)), sc*np.sqrt(max(ev[0],0)), \
               np.arctan2(V[1,1], V[0,1])

    def current_estimate(self, t: float) -> Optional[VehicleEstimate]:
        """Build VehicleEstimate from the current predicted state."""
        if not self.initialized:
            return None
        return self._make_estimate(t)


# ---------------------------------------------------------------------------
class UnicycleUKF:
    """
    Current-augmented Unscented Kalman Filter.

    State: [px, py, d, θ, vx, vy]   (n=6)
      px, py — horizontal position (m)
      d      — depth below surface (m, positive down)
      θ      — heading (rad)
      vx, vy — ground-frame velocity (m/s)

    Inspired by acoustic_ekf_pkg: constant-velocity model with WNOA
    process noise.  No water-current estimation — ground velocity
    absorbs any current effects.

    Observation: SLANT RANGE from modem (body-frame offset) to a surface
    receiver.  Depth is part of the state so no external depth sensor
    reading is needed in the acoustic message.

    Process noise uses the WNOA (White Noise on Acceleration) structure
    from acoustic_ekf_pkg, coupling position and velocity naturally.
    Heading and depth have independent diffusion terms.
    """

    _N = 6  # state dimension: [px, py, d, θ, vx, vy]

    # State indices for readability
    PX, PY, D, TH, VX, VY = range(6)

    def __init__(
        self,
        modem_offsets: dict,
        initial_state: Optional[np.ndarray] = None,
        initial_cov: Optional[np.ndarray] = None,
        accel_noise: float = 0.1,
        turn_noise: float = 0.05,
        depth_noise: float = 0.01,
        gate_sigma: float = 20.0,
        alpha: float = 1.5,
        beta: float = 2.0,
        kappa: float = 0.0,
        mission_depth: float = 2500.0,
        tdoa_noise_scale: float = 1.0,
        **kwargs,
    ):
        self.modem_offsets = modem_offsets
        self.sigma_a = accel_noise
        self.sigma_w = turn_noise
        self.sigma_d = depth_noise
        self.gate_sigma = gate_sigma
        self.tdoa_noise_scale = tdoa_noise_scale
        self.rejected_count = 0

        if initial_state is not None:
            s0 = np.asarray(initial_state, dtype=np.float64)
            if len(s0) < self._N:
                s0 = np.concatenate([s0, np.zeros(self._N - len(s0))])
            self.x = s0[:self._N].copy()
        else:
            self.x = np.array([0.0, 0.0, mission_depth, 0.0, 1.0, 0.0])

        if initial_cov is not None:
            c0 = np.asarray(initial_cov, dtype=np.float64)
            if c0.ndim == 1:
                c0 = np.diag(c0[:self._N])
            if c0.shape[0] < self._N:
                P = np.eye(self._N) * 1.0
                P[:c0.shape[0], :c0.shape[1]] = c0
                c0 = P
            self.P = c0[:self._N, :self._N].copy()
        else:
            self.P = np.diag([1e4, 1e4, 1.0, np.pi**2, 1.0, 1.0])

        self.R_meas = 0.3**2
        self.last_predict_time: Optional[float] = None
        self.measurement_count = 0
        self.initialized = False
        self.estimates: List[VehicleEstimate] = []
        self.prev_estimate: Optional[VehicleEstimate] = None
        self.warnings: List[str] = []
        self._max_warnings = 5

        n = self._N
        self._alpha = alpha
        self._beta = beta
        self._kappa = kappa
        lam = alpha**2 * (n + kappa) - n
        self._lam = lam
        self._gamma = np.sqrt(n + lam)

        self._Wm = np.full(2*n + 1, 1.0 / (2*(n + lam)))
        self._Wc = np.full(2*n + 1, 1.0 / (2*(n + lam)))
        self._Wm[0] = lam / (n + lam)
        self._Wc[0] = lam / (n + lam) + (1 - alpha**2 + beta)

    def set_measurement_noise(self, std: float):
        self.R_meas = max(std, 0.05) ** 2

    # ---- sigma points ----
    def _sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        n = self._N
        P_sym = (P + P.T) / 2
        eig, V = np.linalg.eigh(P_sym)
        eig = np.maximum(eig, 1e-8)
        S = np.linalg.cholesky(V @ np.diag(eig) @ V.T)

        pts = np.zeros((2*n + 1, n))
        pts[0] = x
        for i in range(n):
            pts[i + 1]     = x + self._gamma * S[:, i]
            pts[n + i + 1] = x - self._gamma * S[:, i]
        pts[:, self.TH] = _wrap(pts[:, self.TH])
        return pts

    # ---- process model ----
    @staticmethod
    def _f(state: np.ndarray, dt: float) -> np.ndarray:
        px, py, d, theta, vx, vy = state
        return np.array([
            px + vx * dt,
            py + vy * dt,
            d,
            theta,
            vx,
            vy,
        ])

    # ---- observation model (slant range) ----
    @staticmethod
    def _h(state: np.ndarray, modem_offset: float,
           receiver_pos: np.ndarray) -> float:
        px, py, d, theta = state[0], state[1], state[2], state[3]
        ct, st = np.cos(theta), np.sin(theta)
        mx = px + modem_offset * ct
        my = py + modem_offset * st
        dx = mx - receiver_pos[0]
        dy = my - receiver_pos[1]
        return np.sqrt(dx**2 + dy**2 + d**2)

    # ---- WNOA process noise ----
    def _build_Q(self, dt: float) -> np.ndarray:
        """WNOA process noise inspired by acoustic_ekf_pkg.

        Couples (px,vx) and (py,vy) via the standard WNOA block:
            σ_a² × [[dt⁴/4, dt³/2],
                     [dt³/2, dt²  ]]
        Depth and heading get independent diffusion.
        """
        sa2 = self.sigma_a ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        Q = np.zeros((self._N, self._N))

        # (px, vx) WNOA block
        Q[self.PX, self.PX] = sa2 * dt4 / 4
        Q[self.PX, self.VX] = sa2 * dt3 / 2
        Q[self.VX, self.PX] = sa2 * dt3 / 2
        Q[self.VX, self.VX] = sa2 * dt2

        # (py, vy) WNOA block
        Q[self.PY, self.PY] = sa2 * dt4 / 4
        Q[self.PY, self.VY] = sa2 * dt3 / 2
        Q[self.VY, self.PY] = sa2 * dt3 / 2
        Q[self.VY, self.VY] = sa2 * dt2

        # Depth diffusion (very small — depth is nearly constant)
        Q[self.D, self.D] = self.sigma_d**2 * dt

        # Heading diffusion
        Q[self.TH, self.TH] = self.sigma_w**2 * dt

        return Q

    # ---- predict ----
    def predict(self, t: float):
        if self.last_predict_time is None:
            self.last_predict_time = t
            return
        dt = t - self.last_predict_time
        if dt <= 0:
            return
        self.last_predict_time = t

        n = self._N
        sigmas = self._sigma_points(self.x, self.P)

        sigmas_f = np.zeros_like(sigmas)
        for i in range(2*n + 1):
            sigmas_f[i] = self._f(sigmas[i], dt)

        x_pred = np.zeros(n)
        for j in range(n):
            if j == self.TH:
                x_pred[j] = _circular_mean(sigmas_f[:, j], self._Wm)
            else:
                x_pred[j] = np.dot(self._Wm, sigmas_f[:, j])

        P_pred = np.zeros((n, n))
        for i in range(2*n + 1):
            diff = sigmas_f[i] - x_pred
            diff[self.TH] = _wrap(diff[self.TH])
            P_pred += self._Wc[i] * np.outer(diff, diff)

        Q = self._build_Q(dt)

        self.x = x_pred
        self.x[self.TH] = _wrap(self.x[self.TH])
        self.P = P_pred + Q
        self.P = (self.P + self.P.T) / 2

    # ---- update (slant range measurement) ----
    def update(self, modem_id: str, range_meas: float, t_send: float,
               receiver_pos: np.ndarray) -> Optional[VehicleEstimate]:
        self.predict(t_send)

        s = self.modem_offsets.get(modem_id, 0.0)
        n = self._N

        sigmas = self._sigma_points(self.x, self.P)

        z_sigmas = np.array([self._h(sigmas[i], s, receiver_pos)
                             for i in range(2*n + 1)])

        z_pred = np.dot(self._Wm, z_sigmas)
        S = self.R_meas
        Pxz = np.zeros(n)
        for i in range(2*n + 1):
            dz = z_sigmas[i] - z_pred
            S += self._Wc[i] * dz**2
            dx = sigmas[i] - self.x
            dx[self.TH] = _wrap(dx[self.TH])
            Pxz += self._Wc[i] * dx * dz

        if S < 1e-10:
            return None

        innov = range_meas - z_pred

        if abs(innov) / np.sqrt(S) > self.gate_sigma:
            self.rejected_count += 1
            return self.prev_estimate

        K = Pxz / S
        self.x = self.x + K * innov
        self.x[self.TH] = _wrap(self.x[self.TH])
        self.x[self.D] = max(self.x[self.D], 0.0)

        self.P = self.P - S * np.outer(K, K)
        self.P = (self.P + self.P.T) / 2

        self.measurement_count += 1
        self.initialized = True

        pos_std = np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0))
        if pos_std > 500:
            self.warnings.append(f"UniUKF cov: {pos_std:.0f}m")
            if len(self.warnings) > self._max_warnings:
                self.warnings.pop(0)

        # Heading-from-velocity pseudo-measurement (acoustic_ekf_pkg style):
        # θ_obs = atan2(vy, vx).  Only useful when speed > threshold.
        self._fuse_heading_from_velocity()

        est = self._make_estimate(t_send)
        self.prev_estimate = est
        self.estimates.append(est)

        return est

    def _fuse_heading_from_velocity(self):
        """Soft constraint: heading ≈ atan2(vy, vx).

        Inspired by acoustic_ekf_pkg heading update.  The measurement
        noise grows when speed is low (direction is ambiguous at rest).
        Uses a linear Kalman update on the θ state.
        """
        vx, vy = self.x[self.VX], self.x[self.VY]
        spd = np.sqrt(vx**2 + vy**2)
        if spd < 0.1:
            return

        theta_obs = np.arctan2(vy, vx)
        innov = _wrap(theta_obs - self.x[self.TH])

        # Noise: tighter at high speed, looser at low speed
        R_theta = (0.3 / max(spd, 0.3))**2

        S = self.P[self.TH, self.TH] + R_theta
        if S < 1e-10:
            return

        K = self.P[:, self.TH] / S
        self.x = self.x + K * innov
        self.x[self.TH] = _wrap(self.x[self.TH])
        self.x[self.D] = max(self.x[self.D], 0.0)

        self.P = self.P - np.outer(K, K) * S
        self.P = (self.P + self.P.T) / 2

    # ---- TDOA update (simultaneous broadcast differential) ----
    def update_tdoa(self, range_front: float, range_back: float,
                    modem_id_front: str, modem_id_back: str,
                    t_send: float,
                    receiver_pos: np.ndarray) -> Optional[VehicleEstimate]:
        """Fuse a paired TDOA observation: Δr = r_front - r_back.

        Both modems must have fired simultaneously so the differential
        is a clean heading measurement with no motion contamination.
        """
        self.predict(t_send)

        s_front = self.modem_offsets.get(modem_id_front, 0.0)
        s_back = self.modem_offsets.get(modem_id_back, 0.0)
        n = self._N

        sigmas = self._sigma_points(self.x, self.P)

        z_sigmas = np.array([
            self._h(sigmas[i], s_front, receiver_pos)
            - self._h(sigmas[i], s_back, receiver_pos)
            for i in range(2*n + 1)
        ])

        z_pred = np.dot(self._Wm, z_sigmas)

        # R_tdoa = (σ_front² + σ_back²) × scale
        # scale > 1 softens the TDOA constraint (useful at deep depth where
        # the heading signal is weak relative to range noise)
        R_tdoa = 2.0 * self.R_meas * self.tdoa_noise_scale
        S = R_tdoa
        Pxz = np.zeros(n)
        for i in range(2*n + 1):
            dz = z_sigmas[i] - z_pred
            S += self._Wc[i] * dz**2
            dx = sigmas[i] - self.x
            dx[self.TH] = _wrap(dx[self.TH])
            Pxz += self._Wc[i] * dx * dz

        if S < 1e-10:
            return self.prev_estimate

        innov = (range_front - range_back) - z_pred

        if abs(innov) / np.sqrt(S) > self.gate_sigma:
            self.rejected_count += 1
            return self.prev_estimate

        K = Pxz / S
        self.x = self.x + K * innov
        self.x[self.TH] = _wrap(self.x[self.TH])
        self.x[self.D] = max(self.x[self.D], 0.0)

        self.P = self.P - S * np.outer(K, K)
        self.P = (self.P + self.P.T) / 2

        est = self._make_estimate(t_send)
        self.prev_estimate = est
        return est

    # ---- no-op for API compatibility ----
    def update_current(self, current_vel: np.ndarray, R_current: float):
        pass

    # ---- output helpers ----
    def _make_estimate(self, t: float) -> VehicleEstimate:
        px, py, d, theta, vx, vy = self.x
        return VehicleEstimate(
            x=px, y=py,
            vx=vx, vy=vy,
            theta_refined=theta,
            heading_confidence=1.0/max(np.sqrt(max(self.P[self.TH, self.TH], 0)), 1e-6),
            timestamp=t, valid=True,
            covariance=self._expand_cov())

    def _expand_cov(self) -> np.ndarray:
        """4×4 cov in [x,y,vx,vy] space for UI compatibility."""
        # Direct extraction — states are already in ground frame
        idx = [self.PX, self.PY, self.VX, self.VY]
        return self.P[np.ix_(idx, idx)]

    @property
    def estimated_current(self) -> np.ndarray:
        """No current estimation — return zeros."""
        return np.zeros(2)

    def get_modem_positions(self) -> tuple:
        px, py, theta = self.x[self.PX], self.x[self.PY], self.x[self.TH]
        ct, st = np.cos(theta), np.sin(theta)
        offsets = sorted(self.modem_offsets.values())
        return (np.array([px+max(offsets)*ct, py+max(offsets)*st]),
                np.array([px+min(offsets)*ct, py+min(offsets)*st]))

    def get_uncertainty_ellipse(self) -> tuple:
        ev, V = np.linalg.eigh(self.P[:2, :2])
        sc = np.sqrt(5.991)
        return sc*np.sqrt(max(ev[1],0)), sc*np.sqrt(max(ev[0],0)), \
               np.arctan2(V[1,1], V[0,1])

    def current_estimate(self, t: float) -> Optional[VehicleEstimate]:
        if not self.initialized:
            return None
        return self._make_estimate(t)


# ---------------------------------------------------------------------------
class UnicyclePF:
    """
    Current-augmented Unicycle PF with modem-offset likelihood.

    State per particle: [x, y, θ, v, w_x, w_y]   (n=6)
      x, y   — horizontal position (m)
      θ      — heading (rad)
      v      — forward speed relative to water (m/s)
      w_x, w_y — ocean current velocity (m/s)

    Ground velocity = v·[cos θ, sin θ] + [w_x, w_y].

    Each particle evaluates the exact nonlinear modem-to-receiver range.
    No linearisation error → most promising for single-receiver.

    Supports ship-velocity current updates via update_current().
    """

    _N = 6  # state dimension

    def __init__(
        self,
        modem_offsets: dict,
        initial_state: Optional[np.ndarray] = None,
        initial_cov: Optional[np.ndarray] = None,
        accel_noise: float = 0.1,
        turn_noise: float = 0.05,
        current_noise_x: float = 0.02,
        current_noise_y: float = 0.02,
        n_particles: int = 100000,
        resample_threshold: float = 0.3,
        roughening_std: float = 0.005,
        gate_sigma: float = 4.0,
        **kwargs,
    ):
        self.modem_offsets = modem_offsets
        self.sigma_a = accel_noise
        self.sigma_w = turn_noise
        self.sigma_cx = current_noise_x
        self.sigma_cy = current_noise_y
        self.N = n_particles
        self.resample_frac = resample_threshold
        self.roughening_std = roughening_std
        self.gate_sigma = gate_sigma
        self.rejected_count = 0
        self.respawn_count = 0
        self.R_meas = 0.3**2

        if initial_state is not None:
            s0 = initial_state.astype(np.float64)
            if len(s0) == 4:
                s0 = np.append(s0, [0.0, 0.0])
            mean = s0
        else:
            mean = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])

        if initial_cov is not None:
            c0 = initial_cov.astype(np.float64)
            if c0.shape == (4, 4):
                P6 = np.zeros((6, 6))
                P6[:4, :4] = c0
                P6[4, 4] = 0.5**2
                P6[5, 5] = 0.5**2
                c0 = P6
            cov = c0
        else:
            cov = np.diag([1e4, 1e4, np.pi**2, 1.0, 0.25, 0.25])

        self.particles = np.random.multivariate_normal(mean, cov, size=self.N)
        self.particles[:, 2] = _wrap(self.particles[:, 2])
        self.particles[:, 3] = np.maximum(self.particles[:, 3], 0.0)
        self.log_weights = np.full(self.N, -np.log(self.N))

        self.last_predict_time: Optional[float] = None
        self.measurement_count = 0
        self.initialized = False
        self.estimates: List[VehicleEstimate] = []
        self.prev_estimate: Optional[VehicleEstimate] = None
        self.warnings: List[str] = []
        self._max_warnings = 5

        self.x = mean.copy()
        self.P = cov.copy()

    def set_measurement_noise(self, std: float):
        self.R_meas = max(std, 0.05) ** 2

    @property
    def n_eff(self) -> float:
        w = np.exp(self.log_weights - np.max(self.log_weights))
        w /= w.sum()
        return 1.0 / np.sum(w**2)

    # ---- predict ----
    def _predict(self, t: float):
        if self.last_predict_time is None:
            self.last_predict_time = t
            return
        dt = t - self.last_predict_time
        if dt <= 0:
            return
        self.last_predict_time = t

        theta = self.particles[:, 2]
        v = self.particles[:, 3]
        wx = self.particles[:, 4]
        wy = self.particles[:, 5]
        ct, st = np.cos(theta), np.sin(theta)

        sdt = np.sqrt(dt)
        a_n = np.random.normal(0, self.sigma_a * sdt, self.N)
        w_n = np.random.normal(0, self.sigma_w * sdt, self.N)

        # Position update includes current
        self.particles[:, 0] += (v*ct + wx)*dt + 0.5*a_n*ct*dt
        self.particles[:, 1] += (v*st + wy)*dt + 0.5*a_n*st*dt
        self.particles[:, 2] += w_n
        self.particles[:, 3] += a_n

        # Current noise
        self.particles[:, 4] += np.random.normal(0, self.sigma_cx * sdt, self.N)
        self.particles[:, 5] += np.random.normal(0, self.sigma_cy * sdt, self.N)

        self.particles[:, 2] = _wrap(self.particles[:, 2])
        self.particles[:, 3] = np.maximum(self.particles[:, 3], 0.0)

    def predict(self, t: float):
        """Public predict — propagate particles and update stats."""
        self._predict(t)
        self._compute_weighted_stats()

    # ---- stats ----
    def _compute_weighted_stats(self):
        w = np.exp(self.log_weights - np.max(self.log_weights))
        w /= w.sum()
        self.x[0] = np.average(self.particles[:, 0], weights=w)
        self.x[1] = np.average(self.particles[:, 1], weights=w)
        self.x[3] = np.average(self.particles[:, 3], weights=w)
        self.x[2] = _circular_mean(self.particles[:, 2], w)
        self.x[4] = np.average(self.particles[:, 4], weights=w)
        self.x[5] = np.average(self.particles[:, 5], weights=w)

        diff = self.particles.copy()
        diff[:, 0] -= self.x[0]
        diff[:, 1] -= self.x[1]
        diff[:, 2] = _wrap(self.particles[:, 2] - self.x[2])
        diff[:, 3] -= self.x[3]
        diff[:, 4] -= self.x[4]
        diff[:, 5] -= self.x[5]
        self.P = np.einsum('i,ij,ik->jk', w, diff, diff)

    # ---- resample ----
    def _systematic_resample(self):
        w = np.exp(self.log_weights - np.max(self.log_weights))
        w /= w.sum()
        pos = (np.arange(self.N) + np.random.uniform()) / self.N
        idx = np.clip(np.searchsorted(np.cumsum(w), pos), 0, self.N-1)
        self.particles = self.particles[idx].copy()
        self.log_weights = np.full(self.N, -np.log(self.N))

        spread = np.std(self.particles, axis=0)
        floor = np.array([0.1, 0.1, 0.01, 0.01, 0.005, 0.005])
        self.particles += np.random.normal(0, 1, self.particles.shape) * \
            self.roughening_std * np.maximum(spread, floor)
        self.particles[:, 2] = _wrap(self.particles[:, 2])
        self.particles[:, 3] = np.maximum(self.particles[:, 3], 0.0)

    # ---- update ----
    def update(self, modem_id: str, range_meas: float, t_send: float,
               receiver_pos: np.ndarray) -> Optional[VehicleEstimate]:
        self._predict(t_send)

        s = self.modem_offsets.get(modem_id, 0.0)
        theta = self.particles[:, 2]
        mx = self.particles[:, 0] + s*np.cos(theta)
        my = self.particles[:, 1] + s*np.sin(theta)
        r_pred = np.maximum(np.sqrt(
            (mx - receiver_pos[0])**2 + (my - receiver_pos[1])**2), 1e-6)

        innov = range_meas - r_pred

        # Soft gate
        w_t = np.exp(self.log_weights - np.max(self.log_weights))
        w_t /= w_t.sum()
        r_mu = np.dot(w_t, r_pred)
        r_var = np.dot(w_t, (r_pred - r_mu)**2) + self.R_meas
        if abs(range_meas - r_mu)/np.sqrt(max(r_var, 1e-6)) > self.gate_sigma:
            self.rejected_count += 1
            self._compute_weighted_stats()
            return self.prev_estimate

        self.log_weights += -0.5 * innov**2 / self.R_meas
        mx_lw = np.max(self.log_weights)
        self.log_weights -= mx_lw + np.log(
            np.sum(np.exp(self.log_weights - mx_lw)))

        if self.n_eff < self.resample_frac * self.N:
            self._systematic_resample()

        self.measurement_count += 1
        self._compute_weighted_stats()
        self.initialized = True

        pos_std = np.sqrt(max(self.P[0, 0] + self.P[1, 1], 0))
        if pos_std > 500:
            self.warnings.append(f"UniPF spread: {pos_std:.0f}m")
            if len(self.warnings) > self._max_warnings:
                self.warnings.pop(0)

        est = self._make_estimate(t_send)
        self.prev_estimate = est
        self.estimates.append(est)
        return est

    # ---- current update (ship velocity) ----
    def update_current(self, current_vel: np.ndarray, R_current: float):
        """
        Reweight particles using a ship-velocity current measurement.

        current_vel : [vx, vy] estimated ocean current (m/s)
        R_current   : measurement noise variance per component (m/s)²
        """
        z = np.asarray(current_vel[:2])
        d_wx = z[0] - self.particles[:, 4]
        d_wy = z[1] - self.particles[:, 5]

        log_lik = -0.5 * (d_wx**2 + d_wy**2) / max(R_current, 1e-6)
        self.log_weights += log_lik

        mx_lw = np.max(self.log_weights)
        self.log_weights -= mx_lw + np.log(
            np.sum(np.exp(self.log_weights - mx_lw)))

        if self.n_eff < self.resample_frac * self.N:
            self._systematic_resample()

        self._compute_weighted_stats()

    # ---- output helpers ----
    def _make_estimate(self, t: float) -> VehicleEstimate:
        px, py, theta, v, wx, wy = self.x
        ct, st = np.cos(theta), np.sin(theta)
        return VehicleEstimate(
            x=px, y=py,
            vx=v*ct + wx, vy=v*st + wy,
            theta_refined=theta,
            heading_confidence=1.0/max(np.sqrt(max(self.P[2, 2], 0)), 1e-6),
            timestamp=t, valid=True,
            covariance=self._expand_cov())

    def _expand_cov(self) -> np.ndarray:
        """4×4 cov in [x,y,vx,vy] space for UI compatibility."""
        theta, v = self.x[2], self.x[3]
        ct, st = np.cos(theta), np.sin(theta)
        J = np.array([
            [1, 0, 0,      0,  0, 0],
            [0, 1, 0,      0,  0, 0],
            [0, 0, -v*st,  ct, 1, 0],
            [0, 0,  v*ct,  st, 0, 1],
        ])
        return J @ self.P @ J.T

    @property
    def estimated_current(self) -> np.ndarray:
        """Return estimated current [w_x, w_y]."""
        return self.x[4:6].copy()

    def get_modem_positions(self) -> tuple:
        px, py, theta = self.x[0], self.x[1], self.x[2]
        ct, st = np.cos(theta), np.sin(theta)
        offsets = sorted(self.modem_offsets.values())
        return (np.array([px+max(offsets)*ct, py+max(offsets)*st]),
                np.array([px+min(offsets)*ct, py+min(offsets)*st]))

    def get_uncertainty_ellipse(self) -> tuple:
        ev, V = np.linalg.eigh(self.P[:2, :2])
        sc = np.sqrt(5.991)
        return sc*np.sqrt(max(ev[1],0)), sc*np.sqrt(max(ev[0],0)), \
               np.arctan2(V[1,1], V[0,1])

    def current_estimate(self, t: float) -> Optional[VehicleEstimate]:
        """Build VehicleEstimate from the current predicted state."""
        if not self.initialized:
            return None
        return self._make_estimate(t)
