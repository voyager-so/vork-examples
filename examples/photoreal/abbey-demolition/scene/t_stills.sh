set -uo pipefail
R="--profile ../path_still.json --set resolution=1920x1080"
f(){ bash modal_frames.sh full3 abbey3 play_$1.json x $R --set camera=$1 --at $2 --out renders/v2still_$3.png; }
f wide 0.5 1_calm; f low 3.125 2_nave; f wide 5.3 3_lean; f wide 7.125 4_impact; f three 9.0 5_gable
