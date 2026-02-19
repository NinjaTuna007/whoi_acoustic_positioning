"""
Vehicle models for the acoustic positioning simulation.

Two rigid bodies in 2D horizontal plane:
  1. Submarine (torpedo AUV): configurable modems along hull, can dive to km depth
  2. Ship (mother ship): configurable hydrophone receivers, surface only

Both use the unicycle model for horizontal motion: (x, y, theta, speed, omega).
Depth is a separate scalar attribute (positive = deeper).
"""

import numpy as np
from typing import List, Optional


class Vehicle:
    """Generic rigid body with 2D horizontal motion + depth + configurable modems."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        speed: float = 1.5,
        length: float = 1.0,
        depth: float = 0.0,
        modems: Optional[List[dict]] = None,
    ):
        self.x = x
        self.y = y
        self.theta = theta
        self.speed = speed
        self.omega = 0.0
        self.L = length
        self.depth = depth          # metres below surface (positive down)
        self.depth_rate = 0.0       # m/s  (positive = diving)

        # Modem configuration: list of {"id": str, "offset": float}
        # Default: front (+L/2) and back (-L/2) if not specified
        if modems is not None:
            self.modems = modems
        else:
            self.modems = [
                {"id": "front", "offset": length / 2.0},
                {"id": "back",  "offset": -length / 2.0},
            ]

    @property
    def position(self) -> np.ndarray:
        """Horizontal position (2D)."""
        return np.array([self.x, self.y])

    @property
    def heading_vector(self) -> np.ndarray:
        return np.array([np.cos(self.theta), np.sin(self.theta)])

    def point_at_offset(self, offset: float) -> np.ndarray:
        """2D position of a point at signed offset along the heading axis."""
        return self.position + offset * self.heading_vector

    @property
    def bow_pos(self) -> np.ndarray:
        return self.point_at_offset(self.L / 2.0)

    @property
    def stern_pos(self) -> np.ndarray:
        return self.point_at_offset(-self.L / 2.0)

    def modem_positions(self) -> dict:
        """Return {modem_id: world_position_2d} for all modems."""
        return {m["id"]: self.point_at_offset(m["offset"]) for m in self.modems}

    @property
    def front_modem_pos(self) -> np.ndarray:
        """Convenience: position of the first modem (typically 'front')."""
        return self.point_at_offset(self.modems[0]["offset"])

    @property
    def back_modem_pos(self) -> np.ndarray:
        """Convenience: position of the last modem (typically 'back')."""
        return self.point_at_offset(self.modems[-1]["offset"])

    @property
    def n_modems(self) -> int:
        return len(self.modems)

    def update(self, dt: float):
        """Advance state by dt seconds (unicycle + depth)."""
        self.theta += self.omega * dt
        self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi
        self.x += self.speed * np.cos(self.theta) * dt
        self.y += self.speed * np.sin(self.theta) * dt
        self.depth = max(0.0, self.depth + self.depth_rate * dt)

    def set_turn_rate(self, omega: float):
        self.omega = omega


class Ship(Vehicle):
    """
    Mother ship with configurable hydrophone receivers mounted on the hull.
    Always at the surface (depth=0).
    """

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        speed: float = 0.5,
        length: float = 30.0,
        receiver_offsets: Optional[List[float]] = None,
    ):
        super().__init__(x=x, y=y, theta=theta, speed=speed, length=length, depth=0.0)
        self.receiver_offsets = receiver_offsets if receiver_offsets is not None else [10.0, -10.0]

    def update(self, dt: float):
        super().update(dt)
        self.depth = 0.0  # always surface

    @property
    def n_receivers(self) -> int:
        return len(self.receiver_offsets)

    @property
    def receiver_positions(self) -> List[np.ndarray]:
        """Current world positions of all hydrophone receivers (2D)."""
        return [self.point_at_offset(o) for o in self.receiver_offsets]

    @property
    def fwd_receiver_pos(self) -> np.ndarray:
        """Convenience: first receiver position."""
        return self.point_at_offset(self.receiver_offsets[0])

    @property
    def aft_receiver_pos(self) -> np.ndarray:
        """Convenience: last receiver position."""
        return self.point_at_offset(self.receiver_offsets[-1])


class ScriptedTrajectory:
    """Scripted turn-rate profiles for autopilot."""

    def __init__(self, pattern: str = "figure8"):
        self.pattern = pattern
        # State for 'random' pattern
        self._rng = np.random.RandomState()
        self._rand_omega = 0.0
        self._rand_switch_t = 0.0
        self._rand_hold = 0.0

    def get_turn_rate(self, t: float) -> float:
        if self.pattern == "figure8":
            return 0.15 * np.sin(0.1 * t)
        elif self.pattern == "circle":
            return 0.1
        elif self.pattern == "straight":
            return 0.0
        elif self.pattern == "lawnmower":
            leg_time = 30.0
            turn_time = 4.0
            cycle = leg_time + turn_time
            full_cycle = 2 * cycle
            phase = t % full_cycle
            turn_rate = np.pi / turn_time
            if leg_time <= phase < leg_time + turn_time:
                return turn_rate
            elif leg_time + cycle <= phase < full_cycle:
                return -turn_rate
            return 0.0
        elif self.pattern == "slow_circle":
            return 0.03
        elif self.pattern == "drift":
            return 0.02 * np.sin(0.03 * t)
        elif self.pattern == "random":
            if t >= self._rand_switch_t:
                self._rand_omega = self._rng.uniform(-0.3, 0.3)
                self._rand_hold = self._rng.uniform(10.0, 60.0)
                self._rand_switch_t = t + self._rand_hold
            return self._rand_omega
        else:
            return 0.0
