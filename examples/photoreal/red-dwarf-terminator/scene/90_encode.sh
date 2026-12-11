#!/bin/sh
# Step 90: frames + sound -> film.mp4 and a ~10 MB share encode.
# usage: sh scene/90_encode.sh [FRAMES_DIR] [OUT_STEM]     (defaults: renders/graded film)
set -e
FRAMES=${1:-renders/graded}
STEM=${2:-film}
WAV=renders/sound/mix.wav
ffmpeg -y -loglevel error -framerate 24 -i "$FRAMES/%06d.png" -i "$WAV" \
  -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 256k -shortest -movflags +faststart "$STEM.mp4"
# 1080p share copy, about 10 MB for the 72-second take.
VBR=950k
ffmpeg -y -loglevel error -i "$STEM.mp4" -c:v libx264 -preset slow -b:v $VBR -pass 1 -passlogfile renders/x264pass -an -f null /dev/null
ffmpeg -y -loglevel error -i "$STEM.mp4" -c:v libx264 -preset slow -b:v $VBR -pass 2 -passlogfile renders/x264pass \
  -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 128k -movflags +faststart "$STEM-share.mp4"
ls -la "$STEM.mp4" "$STEM-share.mp4"
