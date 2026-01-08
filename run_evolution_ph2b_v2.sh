#!/bin/bash

# Phase 2b: Evaluation Function Also Evolves (5 generations)
# 評価関数(_compute_metrics)もEVOLVE-BLOCKに含めて進化

set -e

MODEL_TYPE=${1:-"all"}

if [ "$MODEL_TYPE" = "all" ]; then
    MODELS=("krugman" "abm" "issue1")
else
    MODELS=("$MODEL_TYPE")
fi

if [ -f ".env" ]; then
  set -a
  source ".env"
  set +a
fi

source ../venv/bin/activate

RESULTS_BASE="./results/ph2b_$(date +%Y%m%d_%H%M%S)"

for model in "${MODELS[@]}"; do
    # Phase 2aの最良プログラムを初期値として使用
    PHASE2A_BEST="./results/ph2a_latest/${model}/best/main.py"
    export TOKYO_SIM_MODEL_TYPE="${model}"

    if [ ! -f "$PHASE2A_BEST" ]; then
        echo "⚠️  Warning: Phase 2a best program not found for ${model}"
        echo "   Using initial program instead"
        INIT_PROGRAM="$(pwd)/src/ph2_initial_${model}_v2.py"
    else
        INIT_PROGRAM="$PHASE2A_BEST"
    fi

    RESULTS_DIR="${RESULTS_BASE}/${model}"

    echo "============================================"
    echo "Phase 2b: ${model} (Eval Function Evolution)"
    echo "Generations: 5"
    echo "Initial program: ${INIT_PROGRAM}"
    echo "Results: ${RESULTS_DIR}"
    echo "============================================"

    # Check if initial program exists
    if [ ! -f "$INIT_PROGRAM" ]; then
        echo "❌ Error: Initial program not found: $INIT_PROGRAM"
        exit 1
    fi

    # Check if shinka_launch command exists
    if command -v shinka_launch >/dev/null 2>&1; then
        SHINKA_LAUNCH_CMD="shinka_launch"
    else
        SHINKA_LAUNCH_CMD="python -m shinka.shinka_launch"
    fi

    $SHINKA_LAUNCH_CMD \
        --config-path="$(pwd)/config" \
        --config-name="ph2_tokyo_simulation_v2" \
        results_dir="${RESULTS_DIR}" \
        task_config.model_type="${model}" \
        evo_config.num_generations=5 \
        evo_config.init_program_path="${INIT_PROGRAM}" \
        evo_config.task_sys_msg='${task_sys_msgs.'"${model}"'_phase2b}' \
        job_config.eval_program_path="$(pwd)/src/ph2_evaluate_v2.py"

    echo "✅ Phase 2b: ${model} completed"
    echo ""
done

echo "============================================"
echo "✅ Phase 2b: ALL MODELS COMPLETED"
echo "Results saved to: ${RESULTS_BASE}"
echo "============================================"
