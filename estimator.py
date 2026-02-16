"""
Position estimator for the torpedo AUV.

Two estimator backends with identical interfaces:

  1. **EKFEstimator** — CV + WNOA Extended Kalman Filter.
     State [x, y, vx, vy].  Observation: range from AUV center to receiver.
     Fast (O(1) per measurement) but linearizes the range function.

  2. **ParticleFilterEstimator** — Sequential Monte Carlo (bootstrap PF).
     State [x, y, vx, vy] per particle.  Same CV + WNOA process model.
     Evaluates the full nonlinear range function for each particle.
     Smoother estimates (ensemble average) and implicit outlier robustness.

Both use a HeadingFilter (disambiguator) for 180° heading resolution
from the dual-broadcaster modem offset.

Output heading = atan2(vy, vx) + (π if disambiguator fires).
Position/velocity come from the chosen filter backend.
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
        pos_std = np.sqrt(self.P[0, 0] + self.P[1, 1])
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
        pos_std = np.sqrt(self.P[0, 0] + self.P[1, 1])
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

        q = self.accel_noise
        ax = np.random.normal(0, q, self.N)
        ay = np.random.normal(0, q, self.N)
        self.particles[:, 2] += ax * dt
        self.particles[:, 3] += ay * dt
        self.particles[:, 0] += 0.5 * ax * dt**2
        self.particles[:, 1] += 0.5 * ay * dt**2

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
