"""The tune pinned on the cylinder: an original 16-bar waltz in C (ours), one cylinder turn = 16 bars.

Comb: 18 tuned teeth, index 0 (bass, left, -X) .. 17 (treble, right)."""
COMB = ['G3', 'C4', 'D4', 'E4', 'F4', 'G4', 'A4', 'B4', 'C5', 'D5', 'E5', 'F5', 'G5', 'A5', 'B5', 'C6', 'D6', 'E6']
NOTE = {n: i for i, n in enumerate(COMB)}
BEAT = 0.5          # s per quarter note at the cylinder's normal speed
BAR = 3 * BEAT
TURN = 16 * BAR     # 24 s per cylinder revolution


def freq(name):
    names = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    semis = names[name[0]] + 12 * (int(name[1:]) + 1)
    return 440.0 * 2 ** ((semis - 69) / 12)


# melody (beat within bar, note); chords: bass on beat 0, dyad on beats 1 and 2
MELODY = [
    [(0, 'E5'), (1, 'G5'), (2, 'C6')],
    [(0, 'B5'), (1.5, 'A5'), (2, 'G5')],
    [(0, 'A5'), (1, 'C6'), (1.5, 'B5'), (2, 'D6')],
    [(0, 'C6')],
    [(0, 'E6'), (1, 'D6'), (2, 'C6')],
    [(0, 'B5'), (1, 'G5'), (2, 'E5')],
    [(0, 'A5'), (1, 'C6'), (2, 'F5')],
    [(0, 'G5'), (2, 'D5')],
    [(0, 'C6'), (1, 'B5'), (2, 'A5')],
    [(0, 'G5'), (1, 'B5'), (2, 'E6')],
    [(0, 'D6'), (1, 'C6'), (2, 'A5')],
    [(0, 'G5'), (2, 'E5')],
    [(0, 'F5'), (1, 'A5'), (2, 'D6')],
    [(0, 'C6'), (1, 'B5'), (1.5, 'A5'), (2, 'B5')],
    [(0, 'C6'), (1.5, 'G5'), (2, 'E5')],
    [(0, 'D5'), (1, 'F5'), (2, 'B5')],
]
CHORDS = [('C4', 'E4', 'G4'), ('G3', 'D4', 'B4'), ('F4', 'A4', 'C5'), ('C4', 'E4', 'G4'),
          ('C4', 'G4', 'C5'), ('E4', 'G4', 'B4'), ('F4', 'A4', 'C5'), ('G3', 'D4', 'B4'),
          ('A4', 'C5', 'E5'), ('E4', 'G4', 'B4'), ('F4', 'A4', 'C5'), ('C4', 'E4', 'G4'),
          ('D4', 'F4', 'A4'), ('G3', 'D4', 'B4'), ('C4', 'E4', 'G4'), ('G3', 'F4', 'B4')]


TOPS = ['C5', 'G4', 'A4', 'C5', 'E5', 'B4', 'A4', 'G4', 'A4', 'B4', 'A4', 'C5', 'D5', 'G4', 'C5', 'D5']


def events():
    """[(time in cylinder seconds 0..TURN, tooth index)], de-duplicated; a tooth is never re-struck within 0.5 s.
    Melody in thirds, bass on 1, a broken chord on every eighth after it."""
    ev = []
    for b in range(16):
        t0 = b * BAR
        for beat, n in MELODY[b]:
            ev.append((t0 + beat * BEAT, NOTE[n]))
            if NOTE[n] - 2 >= 8:
                ev.append((t0 + beat * BEAT, NOTE[n] - 2))   # diatonic third below (the comb is C major above G3)
        bass, c1, c2 = CHORDS[b]
        ev.append((t0, NOTE[bass]))
        if b == 3:  # the cadence: a full chord under the C6
            ev += [(t0, NOTE['E4']), (t0, NOTE['G4']), (t0, NOTE['C5'])]
            continue
        for beat, n in ((0.5, c1), (1, c2), (1.5, TOPS[b]), (2, c1), (2.5, c2)):
            ev.append((t0 + beat * BEAT, NOTE[n]))
    ev = sorted(set(ev))
    out, last = [], {}
    for t, k in ev:
        if k in last and t - last[k] < 0.5 - 1e-9:
            continue
        out.append((t, k)); last[k] = t
    return out


if __name__ == '__main__':
    e = events()
    print(len(e), 'pins')
    import collections
    print(sorted(collections.Counter(k for _, k in e).items()))
