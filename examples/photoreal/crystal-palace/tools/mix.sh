set -eu
python3 tools/sound.py
ffmpeg -loglevel error -y -i generated/hall.wav -af 'loudnorm=I=-14:TP=-1.5:LRA=8,volume=-2dB' -ar 48000 generated/mix.wav
