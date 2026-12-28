#!/usr/bin/env bash
set -euo pipefail

dataset="${1:-criteo}"
gpu="${2:-6}"
seed="${3:-42}"
epochs="${4:-10}"
selected="${5:-suite}"

case "$dataset" in criteo|lazada) ;; *) printf 'Dataset must be criteo or lazada\n' >&2; exit 2 ;; esac
case "$selected" in
    suite|baseline|gate_only|cross_only|aux_only|flex_only|all_on|without_gate|without_cross|without_aux|without_flex) ;;
    *) printf 'Unknown experiment: %s\n' "$selected" >&2; exit 2 ;;
esac
if [[ ! "$epochs" =~ ^[1-9][0-9]*$ || ! "$seed" =~ ^[0-9]+$ ]]; then
    printf 'Epochs must be positive; seed must be a nonnegative integer\n' >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "$dataset" == lazada ]]; then
    model_script="lazada_all_author_holdout.py"
    expected_implementation='CPM_IMPLEMENTATION = "cpm_four_modules_v1_lazada_train_validation_holdout"'
    validation_protocol='validation=10 percent split from original Lazada train CSV; official test held out'
else
    model_script="criteo_all_author.py"
    expected_implementation='CPM_IMPLEMENTATION = "cpm_four_modules_v1"'
    validation_protocol='validation=Criteo 80/10/10 random split of raw data, seed 42'
fi
if [[ ! -f "$model_script" ]] ||
    ! grep -Fq "$expected_implementation" "$model_script" ||
    ! grep -Fq 'CPM_LAYER_MODE = "author"' "$model_script" ||
    ! grep -Fq 'def configure_environment():' "$model_script"; then
    printf 'Incompatible author script: %s. Check the indicated Python file in the runner directory.\n' "$model_script" >&2
    exit 2
fi
python_bin="${CPM_PYTHON:-python}"
if ! command -v "$python_bin" > /dev/null 2>&1; then
    printf 'Python interpreter not found: %s\n' "$python_bin" >&2
    exit 2
fi
suite_dir="${CPM_SUITE_DIR:-runs/ablations_${dataset}_author_seed${seed}_$(date +%Y%m%d_%H%M%S)_$$}"
if [[ -e "$suite_dir" ]]; then
    printf 'Use a new CPM_SUITE_DIR; path already exists: %s\n' "$suite_dir" >&2
    exit 2
fi
mkdir -p -- "$suite_dir"
printf 'experiment\tstatus\texit_code\trun_dir\n' > "$suite_dir/status.tsv"
printf 'dataset=%s\nmodel_script=%s\n%s\ngpu=%s\nseed=%s\nepochs=%s\nlayer_mode=author\nselection=%s\n' \
    "$dataset" "$model_script" "$validation_protocol" "$gpu" "$seed" "$epochs" "$selected" > "$suite_dir/settings.txt"
printf 'SUITE_DIR=%s\n' "$(cd -- "$suite_dir" && pwd)"

while read -r name gate cross aux flex; do
    if [[ "$selected" != suite && "$selected" != "$name" ]]; then
        continue
    fi
    run_dir="$suite_dir/$name"
    printf '\nSTART %s: author gate=%s cross=%s aux=%s flex=%s\n' "$name" "$gate" "$cross" "$aux" "$flex"
    printf '%s\trunning\t-\t%s\n' "$name" "$run_dir" >> "$suite_dir/status.tsv"
    if env CUDA_VISIBLE_DEVICES="$gpu" CPM_EPOCHS="$epochs" CPM_SEED="$seed" \
        CPM_LAYER_MODE=author CPM_GATE="$gate" CPM_CROSS="$cross" \
        CPM_AUX="$aux" CPM_FLEX="$flex" CPM_FLEX_LAMBDA=0.001 \
        CPM_LAMBDA_X=0.1 CPM_LAMBDA_E=0.1 CPM_LAMBDA_ES=0.1 \
        CPM_PRED_BATCH_SIZE=4096 CPM_RUN_DIR="$run_dir" "$python_bin" -u "$model_script" \
        --epochs "$epochs" --seed "$seed" \
        --gate "$gate" --cross "$cross" --aux "$aux" --flex "$flex" \
        --flex_lambda 0.001 --lambda_x 0.1 --lambda_e 0.1 --lambda_es 0.1 \
        --pred_batch_size 4096 --run_dir "$run_dir"; then
        printf '%s\tcompleted\t0\t%s\n' "$name" "$run_dir" >> "$suite_dir/status.tsv"
    else
        exit_code=$?
        printf '%s\tfailed\t%s\t%s\n' "$name" "$exit_code" "$run_dir" >> "$suite_dir/status.tsv"
        printf 'Experiment %s failed with exit code %s\n' "$name" "$exit_code" > "$suite_dir/FAILED.txt"
        exit "$exit_code"
    fi
done <<'EXPERIMENTS'
baseline treatment 0 off off
gate_only user 0 off off
cross_only treatment 1 off off
aux_only treatment 0 full off
flex_only treatment 0 off on
all_on user 1 full on
without_gate treatment 1 full on
without_cross user 0 full on
without_aux user 1 off on
without_flex user 1 full off
EXPERIMENTS

printf '\nSUITE_COMPLETED=%s\n' "$suite_dir"
