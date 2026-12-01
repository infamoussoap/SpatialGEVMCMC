#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python_bin="${PYTHON:-python}"
export JAX_ENABLE_X64=true
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/results/.cache/matplotlib}"

stage="${1:-check}"
if (( $# )); then
    shift
fi

case "$stage" in
    check)
        "$python_bin" tests/validate_inputs.py "$@"
        "$python_bin" tests/check_reference.py
        "$python_bin" -m pytest -q tests vbc_comparison/test_joint_vbc.py
        ;;
    national)
        "$python_bin" results/scripts/run_experiments.py "$@"
        ;;
    national-assets)
        "$python_bin" paper_support/scripts/build_fresh_assets.py "$@"
        ;;
    parameter-maps)
        "$python_bin" paper_support/scripts/build_parameter_maps.py
        ;;
    edinburgh)
        "$python_bin" results/scripts/run_edinburgh.py --run "$@"
        ;;
    regional)
        "$python_bin" experiments/reproduce_area.py "$@"
        ;;
    paca)
        "$python_bin" vbc_comparison/scripts/paca_sensitivity.py "$@"
        ;;
    synthetic)
        "$python_bin" tests/tmb/run_batch.py --resume \
          --seeds 28 29 30 31 32 33 34 35 36 37 "$@"
        ;;
    all)
        for part in check national national-assets edinburgh regional parameter-maps paca synthetic; do
            bash reproduce.sh "$part"
        done
        ;;
    *)
        echo "Usage: bash reproduce.sh {check|national|national-assets|edinburgh|regional|parameter-maps|paca|synthetic|all}" >&2
        exit 2
        ;;
esac
