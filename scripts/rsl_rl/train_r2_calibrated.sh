#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source ./env.sh
export BSRL_EXPLICIT_CLOSED_ANKLES=0
export LEGGED_LAB_MOTION_DIR="${LEGGED_LAB_MOTION_DIR:-$BIPEDAL_AMP_ROOT/../datasets/lafan1/amp/bsrl_12dof}"
exec python scripts/rsl_rl/train_bsrl_r2_calibrated.py --headless --device cuda:0 "$@"
