# 3D poster figure for Target Heading: style reward (left) and 3D filmstrips at v* = 4 m/s (right)
# of AMP Walk, Run and Locomotion of one series.
#
#   bash outputs/heading/make_heading_3d.sh <series>        e.g.  bash outputs/heading/make_heading_3d.sh 6
#
# For each task, uses outputs/rl/amp_<task>_<series>, or amp_<task>_6 when that run does not exist or
# is not finished (no eval_policy.txt; series 7 and 8 only have Run). Steps:
#   1. record   validation/poster_filmstrip.py record --task heading (GPU, 1 env, 8 s)
#   2. render   validation/poster_filmstrip.py render (MuJoCo 3D, 5 to 7 s, a pose every 0.2 s, 9.4 m wide)
#   3. figure   outputs/heading/make_style_strobe.py --series <series>
# Output: outputs/heading/heading_style_strobe_3d_s<series>.png (filmstrips in outputs/poster/).
# Run with the project venv activated (python = .venv's python).

set -e
cd "$(dirname "$0")/../.."                 # project root (this script is in outputs/heading/)

series=$1
if [ -z "$series" ]; then
    echo "usage: bash outputs/heading/make_heading_3d.sh <series>"; exit 1
fi

for task in walk run locomotion; do
    run=amp_${task}_${series}
    if [ ! -f "outputs/rl/$run/eval_policy.txt" ]; then          # written after training only
        echo "$run: missing or not finished, series 6 used instead"
        run=amp_${task}_6
    fi
    echo "$(date +%H:%M) $run: record"
    python validation/poster_filmstrip.py record --task heading --run_dir "outputs/rl/$run" --seconds 8 \
        2>&1 | grep -E "^$run:|^->|Error|error" || true
    echo "$(date +%H:%M) $run: render"
    python validation/poster_filmstrip.py render --task heading --run_dir "outputs/rl/$run" \
        --t_start 5 --t_end 7.05 --span 9.4 --x0 -0.6 --width 3600 --height 800
done

python outputs/heading/make_style_strobe.py --series "$series"
echo "-> outputs/heading/heading_style_strobe_3d_s${series}.png"
