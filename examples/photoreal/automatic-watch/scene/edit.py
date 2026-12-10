"""The cut, taken from the voiceover's timestamps.

Nothing here is a fixed time: every cut, caption and label is placed from the character
timestamps of the chosen voice (vo/<Voice>.json), so another voice means running the edit
again and nothing else. The voice is laid out with a short lead-in, a pause after four of
its sentences and a beat at the end; each shot starts a fixed interval before a word; and
a moment inside each shot (its anchor) is held to a word, with the handles rendered round
every shot giving the room to do it.
"""
import json
import pathlib

import numpy as np

FPS = 24
LEAD = 0.50                     # seconds of picture before the first word
BEAT = 2.2                      # seconds after the last word
# (word, which occurrence, extra pause after it in seconds)
PAUSES = [('arm.', 0, 0.50), ('it.', 0, 0.40), ('Forward.', 0, 0.60), ('snapping.', 0, 0.50)]
# shot, the word it starts before (word, occurrence), and how long before it
CUTS = [
    ('a_wrist', None, 0.0),
    ('b1_rotor', ('Inside', 0), 0.30),
    ('b2_gravity', ('When', 0), 0.18),
    ('c1_drive', ('That', 0), 0.33),
    ('c2_hooks', ('It', 0), 0.19),
    ('c3_oneway', ('So', 0), 0.19),
    ('d1_coil', ('Swing', 0), 0.31),
    ('d2_day', ('A', 0), 0.16),
    ('d3_slip', ('And', 0), 0.15),
    ('e1_train', ('Then', 0), 0.29),
    ('e2_tick', ('eight', 0), 0.16),
    ('e3_hands', ("that's", 0), 0.22),
]
# where the caption line sits (fraction of the frame height) in shots whose action is where it
# would normally go: the rotor low in the gravity shot, the claws low in the claw shot
CAPTION_Y = {'b2_gravity': {'h': 0.13, 'v': 0.72}, 'c2_hooks': {'h': 0.15}}
MAX_STRETCH = 1.30              # a shot may be slowed by this much before the edit complains


class Voice:
    """Words of the voiceover with their times, and the film time each one lands on."""

    def __init__(self, root, name='brian'):
        self.name = name
        self.path = pathlib.Path(root) / 'vo' / f'{name}.mp3'
        data = json.load(open(pathlib.Path(root) / 'vo' / f'{name}.json'))
        ch, st, en = [], [], []
        for part in data['timestamps']:
            ch += part['characters']
            st += part['character_start_times_seconds']
            en += part['character_end_times_seconds']
        words, cur, s0, e0 = [], '', None, None
        for c, s, e in zip(ch, st, en):
            if c.isspace():
                if cur:
                    words.append((cur, s0, e0))
                    cur = ''
            else:
                if not cur:
                    s0 = s
                cur += c
                e0 = e
        if cur:
            words.append((cur, s0, e0))
        self.words = words
        self.duration = en[-1]
        # pauses: the voice is cut in the silence after each listed word and moved later
        self.breaks = []                       # (voice time of the cut, total shift after it)
        shift = 0.0
        for word, occ, extra in PAUSES:
            i = self.index(word, occ)
            gap_start = words[i][2]
            gap_end = words[i + 1][1] if i + 1 < len(words) else self.duration
            shift += extra
            self.breaks.append(((gap_start + gap_end) / 2, shift))
        self.breaks.sort()
        self.total = LEAD + self.duration + shift + BEAT

    def index(self, word, occurrence=0):
        hits = [i for i, w in enumerate(self.words) if w[0] == word]
        if len(hits) <= occurrence:
            raise KeyError(f'word {word!r} #{occurrence} not in the voiceover')
        return hits[occurrence]

    def film_time(self, voice_time):
        shift = 0.0
        for at, total in self.breaks:
            if voice_time >= at:
                shift = total
        return LEAD + voice_time + shift

    def word_time(self, word, occurrence=0, offset=0.0, end=False):
        w = self.words[self.index(word, occurrence)]
        return self.film_time(w[2] if end else w[1]) + offset

    def film_words(self):
        """(text, film start, film end) for every word."""
        return [(w, self.film_time(s), self.film_time(s) + (e - s)) for w, s, e in self.words]

    def segments(self):
        """Pieces of the voice file and where they go: (voice start, voice end, film start)."""
        cuts = [0.0] + [b[0] for b in self.breaks] + [self.duration + 0.25]
        return [(a, b, self.film_time(a + 1e-6) - 1e-6) for a, b in zip(cuts[:-1], cuts[1:])]


def plan(root, voice, shots):
    """Frame-accurate cut list: for each shot the film frames it covers and the scene frame of each.

    shots: {name: dict(frames, pre, nominal, anchor)} from generated/film/shots.json.
    Returns a list of dict(name, start, count, source) where source[k] is the (fractional)
    scene frame to show at film frame start + k, and notes on any shot that had to be slowed.
    """
    total_frames = int(round(voice.total * FPS))
    starts = []
    for name, word, before in CUTS:
        t = 0.0 if word is None else voice.word_time(word[0], word[1]) - before
        starts.append(int(round(t * FPS)))
    out, notes = [], []
    for i, (name, word, before) in enumerate(CUTS):
        if name not in shots:
            continue
        start = starts[i]
        end = starts[i + 1] if i + 1 < len(CUTS) else total_frames
        info = shots[name]
        anchor = info.get('anchor') or {}
        if anchor.get('word'):
            w = anchor['word']
            t_anchor = voice.word_time(w[0], w[1], w[2] if len(w) > 2 else 0.0)
        else:
            t_anchor = start / FPS
        local = anchor.get('local', 0.0)
        # scene time = pre + nominal time; scene frame n is scene time n / FPS
        k = np.arange(end - start)
        scene_t = info['pre'] + local + ((start + k) / FPS - t_anchor)
        source = scene_t * FPS
        lo, hi = 1.0, float(info['frames'])
        if source[0] < lo or source[-1] > hi:
            # not enough handle for this voice: slow the shot evenly about its anchor
            a = max(source[0], lo)
            b = min(source[-1], hi)
            need = source[-1] - source[0]
            have = hi - lo
            if need <= have:
                # it fits if moved: slide it, the anchor drifts by the amount noted
                slide = lo - source[0] if source[0] < lo else hi - source[-1]
                source = source + slide
                notes.append(f'{name}: moved {slide / FPS:+.2f} s against its anchor to stay inside the rendered frames')
            else:
                stretch = need / have
                source = lo + (source - source[0]) / stretch
                notes.append(f'{name}: slowed to {1 / stretch:.2f}x speed ({need / FPS:.2f} s needed, {have / FPS:.2f} s rendered)'
                             + ('' if stretch <= MAX_STRETCH else '  ** more than the edit allows without re-rendering'))
        out.append(dict(name=name, start=start, count=end - start, source=source))
    return out, notes, total_frames


def captions(voice, max_chars=16, max_words=3):
    """Caption groups: a few words at a time, never across a comma or a full stop.

    Returns a list of groups, each a list of (text, start, end) in film time.
    """
    clauses, cur = [], []
    for w in voice.film_words():
        cur.append(w)
        if w[0][-1] in '.,:;!?':
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)
    groups = []
    for clause in clauses:
        # fewest pieces that respect the limits, then even them out
        n = len(clause)
        pieces = 1
        while True:
            size = int(np.ceil(n / pieces))
            ok = size <= max_words
            if ok:
                bounds = [round(i * n / pieces) for i in range(pieces + 1)]
                parts = [clause[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
                ok = all(len(' '.join(x[0] for x in part)) <= max_chars or len(part) == 1 for part in parts)
            if ok or pieces >= n:
                break
            pieces += 1
        bounds = [round(i * n / pieces) for i in range(pieces + 1)]
        groups += [clause[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    return groups
