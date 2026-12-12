"""Single source of truth for the classifier input features.

Every feature of a message is computed from that message and from earlier
messages of the same sender seen by the same receiver. Absolute map position,
trust scores and post-hoc attack counters are deliberately excluded.
"""

FEATURES = [
    'speed',                  # reported speed (m/s)
    'acceleration',           # change of reported speed / time since previous message (m/s^2)
    'beacon_interval',        # time since previous message from this sender (s)
    'packet_drop_ratio',      # 1 - received / expected beacons since first message (1 Hz)
    'reception_delay_ms',     # rcvTime - sendTime (ms)
    'signal_strength',        # RSSI (dBm)
    'claimed_distance',       # distance between claimed position and receiver position (m)
    'displacement_residual',  # | |dPos| - mean speed * dt | (m)
    'heading_motion_diff',    # angle between reported heading and direction of movement (deg)
    'has_previous',           # 1 if an earlier message from this sender was seen
]

LABEL = 'is_malicious'
GROUP_COLUMN = 'trajectory_id'   # physical vehicle trajectory (traffic slice + sender id)

FORBIDDEN = [
    'position_x', 'position_y', 'direction',
    'trust_score', 'neighbor_trust_score_avg', 'historical_trust_score',
    'false_packet_injection', 'blackhole_attack_attempts',
    'sybil_attack_attempts', 'denial_of_service',
    'attack_name', 'attack_config', 'attacker_probability',
]
