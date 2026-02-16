"""
Acoustic broadcast/receive model with depth and realistic noise.

Noise sources modelled:
  1. Range noise        – additive Gaussian on slant range  (default 0.3 m)
  2. Depth sensor noise – additive Gaussian on reported depth (default 1.0 m)
  3. Speed-of-sound bias – multiplicative range error from SoS mismatch
                           (default 0 m/s; set e.g. +5 m/s for 0.3% bias)
  4. Packet drop         – probability a given broadcast is lost (default 0.05)
  5. Outliers            – probability of a large range error  (default 0.02)
                           drawn from N(0, outlier_scale²)    (default 50 m)

The measurement carries:
  - slant_range_true / slant_range_meas  (3D range before/after noise)
  - horizontal_range   (derived from noisy slant & noisy depth → what EKF uses)
  - send_depth         (noisy depth from broadcast payload)
  - receiver_pos       (2D horizontal, from ship)
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Callable

SPEED_OF_SOUND = 1500.0   # assumed by receiver


@dataclass
class Broadcast:
    modem_id: str
    t_send: float
    send_pos: np.ndarray      # 2D horizontal
    send_depth: float         # true depth


@dataclass
class Measurement:
    modem_id: str             # "front" or "back"
    receiver_id: int          # 0 = fwd, 1 = aft hydrophone
    t_send: float
    t_arrive: float
    slant_range_true: float
    slant_range_meas: float   # noisy slant range
    horizontal_range: float   # sqrt(slant_meas² – reported_depth²) → EKF input
    send_depth: float         # noisy depth from broadcast
    true_depth: float         # ground-truth depth (for analysis)
    is_outlier: bool          # flagged for analysis
    send_pos_true: np.ndarray
    receiver_pos: np.ndarray


class AcousticChannel:
    """
    Acoustic channel with realistic noise model.
    """

    def __init__(
        self,
        get_receiver_positions: Callable[[], List[np.ndarray]],
        n_receivers: int = 2,
        broadcast_interval: float = 1.0,
        range_noise_std: float = 0.3,
        depth_noise_std: float = 1.0,
        sos_bias: float = 0.0,
        packet_drop_prob: float = 0.05,
        outlier_prob: float = 0.02,
        outlier_scale: float = 50.0,
        speed_of_sound: float = SPEED_OF_SOUND,
    ):
        self.get_receiver_positions = get_receiver_positions
        self.n_receivers = n_receivers
        self.broadcast_interval = broadcast_interval
        self.range_noise_std = range_noise_std
        self.depth_noise_std = depth_noise_std
        self.sos_bias = sos_bias
        self.packet_drop_prob = packet_drop_prob
        self.outlier_prob = outlier_prob
        self.outlier_scale = outlier_scale
        self.c_assumed = speed_of_sound
        self.c_true = speed_of_sound + sos_bias

        self.half_interval = broadcast_interval / 2.0
        self.next_front_time = 0.0
        self.next_back_time = self.half_interval

        self.in_flight: List[Broadcast] = []
        self.measurements: List[Measurement] = []
        self.latest_ranges: dict = {}

        # Stats
        self.total_sent = 0
        self.total_dropped = 0
        self.total_outliers = 0

    def try_broadcast(self, sim_time: float,
                      front_pos: np.ndarray, back_pos: np.ndarray,
                      depth: float = 0.0):
        if sim_time >= self.next_front_time:
            self.in_flight.append(
                Broadcast("front", sim_time, front_pos.copy(), depth))
            self.next_front_time += self.broadcast_interval
            self.total_sent += 1

        if sim_time >= self.next_back_time:
            self.in_flight.append(
                Broadcast("back", sim_time, back_pos.copy(), depth))
            self.next_back_time += self.broadcast_interval
            self.total_sent += 1

    def try_receive(self, sim_time: float) -> List[Measurement]:
        receiver_positions = self.get_receiver_positions()
        new_measurements = []
        still_in_flight = []

        for bc in self.in_flight:
            all_arrived = True
            for recv_id in range(self.n_receivers):
                recv_pos = receiver_positions[recv_id]
                horiz_dist = np.linalg.norm(bc.send_pos - recv_pos)

                # True 3D slant range (physics uses true SoS & true depth)
                true_slant = np.sqrt(horiz_dist**2 + bc.send_depth**2)
                travel_time = true_slant / self.c_true
                arrival_time = bc.t_send + travel_time

                if sim_time < arrival_time:
                    all_arrived = False
                    continue

                # --- Packet drop ---
                if np.random.random() < self.packet_drop_prob:
                    self.total_dropped += 1
                    continue

                # --- Range noise ---
                is_outlier = False
                if np.random.random() < self.outlier_prob:
                    noise = np.random.normal(0, self.outlier_scale)
                    is_outlier = True
                    self.total_outliers += 1
                else:
                    noise = np.random.normal(0, self.range_noise_std)

                # Receiver computes range from travel time using ASSUMED SoS
                # range_meas = c_assumed * (t_arrive - t_send) + noise
                # = c_assumed * true_slant / c_true + noise
                # = true_slant * (c_assumed / c_true) + noise
                sos_factor = self.c_assumed / self.c_true
                slant_meas = true_slant * sos_factor + noise

                # --- Depth noise (from sub's pressure sensor in broadcast) ---
                reported_depth = bc.send_depth + np.random.normal(
                    0, self.depth_noise_std)
                reported_depth = max(reported_depth, 0.0)

                # --- Horizontal range (what the estimator sees) ---
                horiz_meas = np.sqrt(
                    max(slant_meas**2 - reported_depth**2, 0.0))

                meas = Measurement(
                    modem_id=bc.modem_id,
                    receiver_id=recv_id,
                    t_send=bc.t_send,
                    t_arrive=arrival_time + noise / self.c_assumed,
                    slant_range_true=true_slant,
                    slant_range_meas=slant_meas,
                    horizontal_range=horiz_meas,
                    send_depth=reported_depth,
                    true_depth=bc.send_depth,
                    is_outlier=is_outlier,
                    send_pos_true=bc.send_pos,
                    receiver_pos=recv_pos.copy(),
                )
                new_measurements.append(meas)
                self.measurements.append(meas)
                self.latest_ranges[(recv_id, bc.modem_id)] = horiz_meas

            if not all_arrived:
                still_in_flight.append(bc)

        self.in_flight = still_in_flight
        return new_measurements
