set -uo pipefail
bash modal_dust.sh full3 abbey3 || exit 1
cd full3 && python3 ../make_play.py . --dust && cd ..
R="--profile ../path32.json --set resolution=960x540"
f(){ bash modal_frames.sh full3 abbey3 play_$1.json x $R --set camera=$1 --at $2 --out renders/V_$1_$3.png; }
f wide 0.5 a; f low 2.4 a; f low 3.1 b; f low 3.6 c; f wide 5.3 b; f wide 7.2 c; f three 7.6 a; f three 9.0 b; f wide 9.0 d
