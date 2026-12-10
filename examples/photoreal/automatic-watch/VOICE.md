# Re-cutting another take

Record the words in `vo/script.txt`. Supply `vo/alternate.mp3` and `vo/alternate.json` in the same character-alignment format as `vo/brian.json`. Each item in `timestamps` contains parallel arrays of characters, start seconds and end seconds on the MP3 timeline. The cut and pause cues in `scene/edit.py` match words and punctuation exactly. Update them for a rewritten script.

After building the shots and rendering their frames, run these commands from the example directory.

```sh
python scene/07_edit.py --voice alternate --plan
python scene/06_sound.py --voice alternate
python scene/07_edit.py --voice alternate --format v --out renders/alternate-v.mp4
python scene/07_edit.py --voice alternate --format h --out renders/alternate-h.mp4
```

The edit adds a half-second lead, four pauses and a 2.2-second tail. It aligns each shot to its cue, highlights the current word and projects labels through the shot camera. The plan reports where it must slide or slow a shot to fit. Lengthen the shot in `scene/shots.py` and regenerate and render it if the available handles give too much slow motion.
