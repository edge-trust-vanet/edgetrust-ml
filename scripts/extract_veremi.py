"""Extract per-message RSU-observable features from the public VeReMi v1.0 archives.

Every feature of a message is computed only from that message and from earlier
messages of the same sender received by the same observer. Labels come from the
VeReMi ground-truth file and are never used to compute a feature.

Archives: https://github.com/VeReMi-dataset/VeReMi/releases/tag/v1.0
Place the .tgz files in data/raw_veremi/ (or pass --raw-dir).
"""

import argparse
import glob
import json
import math
import os
import re
import tarfile

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw_veremi')
DEFAULT_OUT = os.path.join(BASE_DIR, 'data', 'veremi_extracted.csv')

ATTACK_NAMES = {
    0: 'Normal',
    1: 'Type 1 (Constant Position)',
    2: 'Type 2 (Constant Offset)',
    4: 'Type 4 (Random Position)',
    8: 'Type 8 (Random Offset)',
    16: 'Type 16 (Eventual Stop)',
}
DENSITY = {3: 'low', 5: 'medium', 7: 'high'}
SCA_RE = re.compile(r'AttackerType(\d+)-start=(\d+),([0-9.]+)-#(\d+)\.sca$')
BEACON_INTERVAL_S = 1.0  # VeReMi omnetpp.ini: beaconInterval = 1s


def parse_config(names):
    for n in names:
        m = SCA_RE.search(n)
        if m:
            return int(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4))
    raise ValueError('no .sca file with run configuration found in archive')


def angle_diff(a, b):
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def stream_features(msgs, own_track):
    """msgs: list of type-3 dicts from one sender at one observer, sorted by rcvTime.
    own_track: (times, positions) of the observer from its type-2 GPS entries."""
    t_own, p_own = own_track
    rows = []
    prev = None
    first_t = msgs[0]['rcvTime']
    for k, m in enumerate(msgs):
        t = m['rcvTime']
        pos = np.asarray(m['pos'][:2], dtype=float)
        spd = np.asarray(m['spd'][:2], dtype=float)
        speed = float(np.hypot(*spd))
        heading = float(math.degrees(math.atan2(spd[1], spd[0])) % 360.0)
        j = max(0, int(np.searchsorted(t_own, t, side='right')) - 1)
        claimed_distance = float(np.linalg.norm(pos - p_own[j])) if len(t_own) else 0.0
        rssi_dbm = float(10.0 * math.log10(max(m.get('RSSI', 1e-13), 1e-13) * 1000.0))
        delay_ms = float((t - m['sendTime']) * 1000.0)
        expected = int(round((t - first_t) / BEACON_INTERVAL_S)) + 1
        drop_ratio = float(np.clip(1.0 - (k + 1) / max(expected, 1), 0.0, 1.0))
        if prev is None:
            dt = 0.0
            accel = 0.0
            disp_residual = 0.0
            heading_motion = 0.0
            has_prev = 0
        else:
            dt = float(t - prev['t'])
            step = float(np.linalg.norm(pos - prev['pos']))
            if dt > 1e-6:
                accel = (speed - prev['speed']) / dt
                disp_residual = abs(step - 0.5 * (speed + prev['speed']) * dt)
            else:
                accel, disp_residual = 0.0, step
            if step > 1.0:
                bearing = math.degrees(math.atan2(pos[1] - prev['pos'][1], pos[0] - prev['pos'][0])) % 360.0
                heading_motion = angle_diff(heading, bearing)
            else:
                heading_motion = 0.0
            has_prev = 1
        rows.append({
            'rcv_time': round(t, 4),
            'message_id': m['messageID'],
            'speed': round(speed, 4),
            'acceleration': round(float(accel), 4),
            'beacon_interval': round(dt, 4),
            'packet_drop_ratio': round(drop_ratio, 4),
            'reception_delay_ms': round(delay_ms, 5),
            'signal_strength': round(rssi_dbm, 3),
            'claimed_distance': round(claimed_distance, 3),
            'displacement_residual': round(float(disp_residual), 4),
            'heading_motion_diff': round(float(heading_motion), 3),
            'has_previous': has_prev,
        })
        prev = {'t': t, 'pos': pos, 'speed': speed}
    return rows


def process_archive(path):
    with tarfile.open(path, 'r:gz') as tar:
        names = tar.getnames()
        attack_cfg, start, attacker_prob, rep = parse_config(names)
        gt_name = next(n for n in names if 'GroundTruth' in n)
        gt = {}
        for line in tar.extractfile(gt_name):
            o = json.loads(line)
            gt[o['messageID']] = o['attackerType']
        streams = {}   # (sender, observer) -> list of msgs
        tracks = {}    # observer -> (times, positions)
        for n in names:
            base = os.path.basename(n)
            if not base.startswith('JSONlog-'):
                continue
            observer = base[len('JSONlog-'):].split('-')[1]
            own_t, own_p = [], []
            for line in tar.extractfile(n):
                o = json.loads(line)
                if o['type'] == 2:
                    own_t.append(o['rcvTime'])
                    own_p.append(o['pos'][:2])
                elif o['type'] == 3:
                    streams.setdefault((o['sender'], observer), []).append(o)
            tracks[observer] = (np.asarray(own_t), np.asarray(own_p, dtype=float))
    # One observer per sender: the one that received the most messages from it.
    best = {}
    for (sender, observer), msgs in streams.items():
        if sender not in best or len(msgs) > len(streams[(sender, best[sender])]):
            best[sender] = observer
    sim_id = f'type{attack_cfg}_start{start}_p{attacker_prob}_rep{rep}'
    out = []
    for sender, observer in best.items():
        msgs = sorted(streams[(sender, observer)], key=lambda m: m['rcvTime'])
        for r in stream_features(msgs, tracks[observer]):
            at = gt.get(r['message_id'])
            if at is None:
                continue
            r.update({
                'source_dataset': 'VeReMi',
                'simulation_id': sim_id,
                'attack_config': attack_cfg,
                'traffic_density': DENSITY.get(start, str(start)),
                'attacker_probability': attacker_prob,
                'repetition': rep,
                'node_id': f'{sim_id}_s{sender}',
                'trajectory_id': f'start{start}_s{sender}',
                'observer_id': observer,
                'attack_name': ATTACK_NAMES.get(at, f'Type {at}'),
                'is_malicious': int(at > 0),
            })
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-dir', default=DEFAULT_RAW_DIR)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--repetitions', default='0',
                    help='comma-separated VeReMi repetition indices to keep (default: 0)')
    args = ap.parse_args()
    keep = {int(x) for x in args.repetitions.split(',')}
    archives = sorted(glob.glob(os.path.join(args.raw_dir, '*.tgz')))
    print(f'Found {len(archives)} archives in {args.raw_dir}')
    frames = []
    for a in archives:
        with tarfile.open(a, 'r:gz') as tar:
            _, _, _, rep = parse_config(tar.getnames())
        if rep not in keep:
            continue
        rows = process_archive(a)
        print(f'  {os.path.basename(a)}: {len(rows)} messages')
        frames.append(pd.DataFrame(rows))
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(['simulation_id', 'node_id', 'rcv_time']).reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f'Saved {len(df)} rows, {df.node_id.nunique()} sender streams, '
          f'{df.simulation_id.nunique()} simulations -> {args.out}')
    print(df.groupby('attack_name').size())


if __name__ == '__main__':
    main()
