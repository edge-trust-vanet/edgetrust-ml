"""Extract per-message receiver-observable features from VeReMi Extension traces.

Source: https://github.com/josephkamel/VeReMi-Dataset (MEGA folder linked there; the
MixAll_0024 archive contains all 19 attack types). Unzip an archive and pass the folder.
Streams are keyed by (receiver, senderPseudo), i.e. by what a receiver can observe; the label
is the attacker type of the real sender vehicle, read from that vehicle's own trace file name
(traceJSON-<vehicle>-<module>-A<type>-<start>-<run>.json). VeReMi Extension logs no RSSI, so
signal_strength is not available and is left empty.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from extract_veremi import stream_features

ATTACKS = {0: 'Genuine', 1: 'ConstPos', 2: 'ConstPosOffset', 3: 'RandomPos', 4: 'RandomPosOffset',
           5: 'ConstSpeed', 6: 'ConstSpeedOffset', 7: 'RandomSpeed', 8: 'RandomSpeedOffset',
           9: 'EventualStop', 10: 'Disruptive', 11: 'DataReplay', 12: 'DelayedMessages', 13: 'DoS',
           14: 'DoSRandom', 15: 'DoSDisruptive', 16: 'GridSybil', 17: 'DataReplaySybil',
           18: 'DoSRandomSybil', 19: 'DoSDisruptiveSybil'}
NAME_RE = re.compile(r'traceJSON-(\d+)-(\d+)-A(\d+)-(\d+)-(\d+)\.json$')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.folder, 'traceJSON-*.json')))
    attacker = {int(NAME_RE.search(f).group(1)): int(NAME_RE.search(f).group(3)) for f in files}
    rows = []
    for f in files:
        receiver = NAME_RE.search(f).group(1)
        own_t, own_p, streams = [], [], {}
        for line in open(f):
            o = json.loads(line)
            if o['type'] == 2:
                own_t.append(o['rcvTime']); own_p.append(o['pos'][:2])
            elif o['type'] == 3:
                streams.setdefault(o['senderPseudo'], []).append(o)
        track = (np.asarray(own_t), np.asarray(own_p, dtype=float))
        for pseudo, msgs in streams.items():
            msgs.sort(key=lambda m: m['rcvTime'])
            sender = msgs[0]['sender']
            at = attacker.get(sender)
            if at is None:
                continue
            for r in stream_features(msgs, track):
                r.update({'source_dataset': 'VeReMi Extension', 'receiver': receiver, 'sender': sender,
                          'sender_pseudo': pseudo, 'trajectory_id': f's{sender}',
                          'attack_type': at, 'attack_name': ATTACKS[at], 'is_malicious': int(at > 0)})
                r['signal_strength'] = np.nan
                rows.append(r)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=['receiver', 'sender_pseudo', 'message_id'])
    df.to_csv(a.out, index=False)
    print(f'{len(df)} messages, {df.trajectory_id.nunique()} sender vehicles, '
          f'{df.groupby(["receiver", "sender_pseudo"]).ngroups} streams')
    print(df.groupby('attack_name').agg(messages=('is_malicious', 'size'), senders=('sender', 'nunique')))


if __name__ == '__main__':
    main()
