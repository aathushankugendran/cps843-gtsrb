#!/usr/bin/env bash
# Clean clone -> every number and figure in the report, in one command.
#
#   ./run_all.sh                      full study
#   FAST=1 ./run_all.sh               short epochs, skip RBF + ablations (~15 min)
#   RESULTS_DIR=out FIGURES_DIR=out_fig ./run_all.sh   write outputs elsewhere (own test ledger)
#   RUN_SWEEP=1 ./run_all.sh          also run the exploratory HOG hyper-parameter sweep (slow)
#   EPOCHS=40 ./run_all.sh            override deep-model epochs
#   SKIP_ABLATIONS=1 ./run_all.sh     time-boxed: drop the ablation suite
#   SKIP_RESNET=1 ./run_all.sh        time-boxed: drop the transfer track
#   DATA_ROOT=/path/to/GTSRB ./run_all.sh     use a dataset you already have
#   ALLOW_COUNT_MISMATCH=1 ./run_all.sh       for the synthetic fixture
#
# Stages are skipped when their outputs already exist, so re-running after an
# interruption resumes rather than restarting.
set -euo pipefail

# Apple silicon: let any op MPS lacks fall back to CPU instead of crashing.
export PYTORCH_ENABLE_MPS_FALLBACK=1

cd "$(dirname "$0")"

# Where outputs go. A fresh training run needs its own results folder and test ledger,
# otherwise the committed ledger (one test scoring per model) refuses the repeat.
# Default: results/ on a clean clone; results_rerun/ if results/ already holds a ledger.
if [[ -z "${RESULTS_DIR:-}" ]]; then
  if [[ -s results/test_evaluation_log.jsonl ]]; then
    RESULTS_DIR=results_rerun; FIGURES_DIR="${FIGURES_DIR:-figures_rerun}"
    echo "NOTE: results/ already contains the submitted test ledger; writing this run to $RESULTS_DIR/ and $FIGURES_DIR/."
  else
    RESULTS_DIR=results; FIGURES_DIR="${FIGURES_DIR:-figures}"
  fi
fi
FIGURES_DIR="${FIGURES_DIR:-figures_rerun}"
export GTSRB_RESULTS="$RESULTS_DIR" GTSRB_FIGURES="$FIGURES_DIR"

EPOCHS="${EPOCHS:-30}"
RESNET_EPOCHS="${RESNET_EPOCHS:-12}"
DATA_ROOT="${DATA_ROOT:-data/raw}"
SEED="${SEED:-1337}"
N_BOOT="${N_BOOT:-1000}"
LAT_TIMED="${LAT_TIMED:-500}"

if [[ "${FAST:-0}" == "1" ]]; then
  EPOCHS=3; RESNET_EPOCHS=2; N_BOOT=200; LAT_TIMED=50
  SKIP_RBF=1; SKIP_ABLATIONS=1
fi

VERIFY_FLAGS=()
[[ "${ALLOW_COUNT_MISMATCH:-0}" == "1" ]] && VERIFY_FLAGS+=(--allow-count-mismatch)

step() { printf '\n\033[1m=== %s\033[0m\n' "$*"; }

step "0/9  acquire dataset"
python -m src.data.download --root "$DATA_ROOT" --source "${SOURCE:-auto}"

step "1/9  verify dataset integrity"
python -m src.data.verify --root "$DATA_ROOT" "${VERIFY_FLAGS[@]+"${VERIFY_FLAGS[@]}"}"

step "2/9  preprocess (shared by BOTH tracks) + track-aware split"
python -m src.data.preprocess --root "$DATA_ROOT" --image-size 32
python -m src.data.splits --image-size 32 --mode track --seed "$SEED"
if [[ "${SKIP_RESNET:-0}" != "1" ]]; then
  python -m src.data.preprocess --root "$DATA_ROOT" --image-size 64
fi

step "3/9  Track A: hand-crafted features"
python -m src.train_classical --config configs/hog_svm.yaml --final
python -m src.train_classical --config configs/hog_svm_color.yaml --final
python -m src.train_classical --config configs/hog_rf.yaml --final
if [[ "${SKIP_RBF:-0}" != "1" ]]; then
  python -m src.train_classical --config configs/hog_rbf.yaml --final
fi
# The sweep is exploratory and not one of the seven reported models: opt in.
if [[ "${RUN_SWEEP:-0}" == "1" ]]; then
  python -m src.train_classical --config configs/hog_svm.yaml --sweep
fi

step "4/9  Track B: learned representations"
python -m src.train_deep --config configs/cnn32.yaml --epochs "$EPOCHS" --final
if [[ "${SKIP_RESNET:-0}" != "1" ]]; then
  # The transfer track needs an ImageNet weight download. A failure here is NOT
  # swallowed: the seven-model check in stage 9 would fail anyway, so stop now.
  python -m src.train_deep --config configs/resnet18.yaml --epochs "$RESNET_EPOCHS" --final
  python -m src.train_deep --config configs/resnet18_scratch.yaml --epochs "$RESNET_EPOCHS" --final
fi

step "5/9  ablations"
if [[ "${SKIP_ABLATIONS:-0}" != "1" ]]; then
  python -m src.ablations --config configs/cnn32.yaml --root "$DATA_ROOT" \
    --epochs "$EPOCHS" --resolutions 24 32 48
else
  echo "skipped (SKIP_ABLATIONS=1)"
fi

step "6/9  CPU latency benchmark"
LAT_CONFIGS=(configs/hog_svm.yaml configs/cnn32.yaml)
[[ "${SKIP_RESNET:-0}" != "1" ]] && LAT_CONFIGS+=(configs/resnet18.yaml)
python -m src.latency --configs "${LAT_CONFIGS[@]}" --n-timed "$LAT_TIMED"

step "7/9  shared evaluation (validation, then the single test pass)"
python -m src.evaluate --split val --compare-all --n-boot "$N_BOOT"
python -m src.evaluate --split test --compare-all --n-boot "$N_BOOT" ${FORCE_TEST:+--force}

step "8/9  interpretability figures"
python -m src.explain --deep-config configs/cnn32.yaml \
                      --classical-config configs/hog_svm.yaml --errors-only

step "9/9  report figures and tables"
python -m src.figures --split test
python -m src.report --split test
python -m src.paper_stats --split test

# Fail loudly if a reported model is missing from the final results.
EXPECTED="cnn32 hog_svm hog_svm_color hog_rf"
[[ "${SKIP_RBF:-0}" != "1" ]] && EXPECTED="$EXPECTED hog_rbf"
[[ "${SKIP_RESNET:-0}" != "1" ]] && EXPECTED="$EXPECTED resnet18 resnet18_scratch"
python -m src.check_runs --split test --expect $EXPECTED

printf '\n\033[1mDone.\033[0m $RESULTS_DIR/ holds every number, $FIGURES_DIR/ every figure.\n'
printf 'Main table: $RESULTS_DIR/report_tables.md\n'
