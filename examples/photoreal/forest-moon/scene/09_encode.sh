#!/bin/sh
# Step 9: frames + soundtrack -> film.mp4 (master) and film-share.mp4 (about 10 MB).
set -e
cd "$(dirname "$0")/.."
FRAMES=renders/final/frames/%06d.png
MIX=generated/audio/mix.wav
ffmpeg -y -loglevel error -framerate 24 -i "$FRAMES" -i "$MIX" \
  -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709 \
  -c:a aac -b:a 320k -movflags +faststart -shortest film.mp4
# share encode: two passes at a bitrate that lands near 10 MB for 60 s
ffmpeg -y -loglevel error -framerate 24 -i "$FRAMES" -c:v libx264 -preset slow -b:v 1180k -pass 1 \
  -passlogfile renders/final/x264pass -pix_fmt yuv420p -an -f mp4 /dev/null
ffmpeg -y -loglevel error -framerate 24 -i "$FRAMES" -i "$MIX" -c:v libx264 -preset slow -b:v 1180k -pass 2 \
  -passlogfile renders/final/x264pass -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709 \
  -c:a aac -b:a 128k -movflags +faststart -shortest film-share.mp4
ls -l film.mp4 film-share.mp4
