"""
Vehicle models for the acoustic positioning simulation.

Two rigid bodies in 2D horizontal plane:
  1. Submarine (torpedo AUV): ~1m long, modems at bow and stern, can dive to km depth
  2. Ship (mother ship): ~30m long, hydrophone receivers at bow and stern, surface only

Both use the unicycle model for horizontal motion: (x, y, theta, speed, omega).
Depth is a separate scalar attribute (positive = deeper).
"""

import numpy as np
from typing import List


class Vehicle:
    """Generic rigid body with 2D horizontal motion + depth."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        speed: float = 1.5,
        length: float = 1.0,
        depth: float = 0.0,
    ):
        self.x = x
        self.y = y
        self.theta = theta
        self.speed = speed
        self.omega = 0.0
        self.L = length
        self.depth = depth          # metres below surface (positive down)
        self.depth_rate = 0.0       # m/s  (positive = diving)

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

    @property
    def front_modem_pos(self) -> np.ndarray:
        return self.bow_pos

    @property
    def back_modem_pos(self) -> np.ndarray:
        return self.stern_pos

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
    Mother ship with two hydrophone receivers mounted on the hull.
    Always at the surface (depth=0).

    Typical: 30m ship, receivers at +10m and -10m = 20m baseline.
    """

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        speed: float = 0.5,
        length: float = 30.0,
        fwd_receiver_offset: float = 10.0,
        aft_receiver_offset: float = -10.0,
    ):
        super().__init__(x=x, y=y, theta=theta, speed=speed, length=length, depth=0.0)
        self.fwd_receiver_offset = fwd_receiver_offset
        self.aft_receiver_offset = aft_receiver_offset

    def update(self, dt: float):
        super().update(dt)
        self.depth = 0.0  # always surface

    @property
    def receiver_positions(self) -> List[np.ndarray]:
        """Current world positions of both hydrophone receivers (2D)."""
        return [
            self.point_at_offset(self.fwd_receiver_offset),
            self.point_at_offset(self.aft_receiver_offset),
        ]

    @property
    def fwd_receiver_pos(self) -> np.ndarray:
        return self.point_at_offset(self.fwd_receiver_offset)

    @property
    def aft_receiver_pos(self) -> np.ndarray:
        return self.point_at_offset(self.aft_receiver_offset)


class ScriptedTrajectory:
    """Scripted turn-rate profiles for autopilot."""

    def __init__(self, pattern: str = "figure8"):
        self.pattern = pattern

    def get_turn_rate(self, t: float) -> float:
        if self.pattern == "figure8":
            return 0.15 * np.sin(0.1 * t)
        elif self.pattern == "circle":
            return 0.1
        elif self.pattern == "straight":
            return 0.0
        elif self.pattern == "lawnmower":
            # Realistic lawnmower: 30s straight legs, ~4s 180-degree turns
            # alternating left/right.  At speed 1.5 m/s, each leg ≈ 45 m.
            leg_time = 30.0
            turn_time = 4.0              # π rad at π/turn_time ≈ 0.785 rad/s
            cycle = leg_time + turn_time  # one leg + one U-turn
            full_cycle = 2 * cycle        # two legs = one left turn + one right turn
            phase = t % full_cycle
            turn_rate = np.pi / turn_time  # ≈ 0.785 rad/s → 180° in turn_time
            if leg_time <= phase < leg_time + turn_time:
                return turn_rate           # left U-turn
            elif leg_time + cycle <= phase < full_cycle:
                return -turn_rate          # right U-turn
            return 0.0                     # straight leg
        elif self.pattern == "slow_circle":
            return 0.03
        elif self.pattern == "drift":
            return 0.02 * np.sin(0.03 * t)
        else:
            return 0.0
