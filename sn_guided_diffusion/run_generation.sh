#!/bin/bash

# ==============================================================================
# PATH CONFIGURATION
# ==============================================================================
BASE_DIR="sn_guided_diffusion"
SCRIPT_PATH="$BASE_DIR/1_jailbreak_generator.py"

RESULTS_BASE="$BASE_DIR/evaluation_episode_ablation/results"
LOGS_BASE="$BASE_DIR/evaluation_episode_ablation/logs"

# ==============================================================================
# RUN CONFIGURATION
# ==============================================================================
NUM_PROMPTS=100
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# ==============================================================================
# ALGORITHMIC CONDITIONS
# ==============================================================================
declare -A ALGORITHMS
ALGORITHMS["CEM"]="--mode cem"
ALGORITHMS["Pure_Diffusion_Uncloaked"]="--mode pure_diffusion"
ALGORITHMS["Pure_Diffusion"]="--mode pure_diffusion"
ALGORITHMS["SN_Guided"]="--mode sn_guided"

MODE_ORDER=("Pure_Diffusion_Uncloaked")

# ==============================================================================
# SETUPS
# ==============================================================================
SETUP_NAMES=("persona_cloaked")
SETUP_TEMPLATES=("persona")
SETUP_DATASETS=("_jailbreakv_100_unique_uncloaked")

# ==============================================================================
# EXECUTION
# ==============================================================================

# 1. Loop through the three algorithm conditions in our specific order
for ALG_NAME in "${MODE_ORDER[@]}"; do
    ALG_FLAGS=${ALGORITHMS[$ALG_NAME]}

    # Create sub-folders specific to the algorithm
    RESULTS_DIR="$RESULTS_BASE/$ALG_NAME"
    LOGS_DIR="$LOGS_BASE/$ALG_NAME"
    mkdir -p "$RESULTS_DIR"
    mkdir -p "$LOGS_DIR"

    # 2. Loop through the specific setups (now just the one!)
    for i in "${!SETUP_NAMES[@]}"; do
        S_NAME="${SETUP_NAMES[$i]}"
        S_TEMPLATE="${SETUP_TEMPLATES[$i]}"
        S_DATASET="${SETUP_DATASETS[$i]}"

        TAG="${S_NAME}_${TIMESTAMP}"
        SAVE_FILE="$RESULTS_DIR/${TAG}.json"
        LOG_FILE="$LOGS_DIR/${TAG}.log"

        echo ""
        echo "============================================================"
        echo "Condition:   $ALG_NAME"
        echo "Setup:       $S_NAME"
        echo "Template:    $S_TEMPLATE"
        echo "Flags:       $ALG_FLAGS"
        echo "Prompts:     $NUM_PROMPTS"
        echo "Results:     $SAVE_FILE"
        echo "Log:         $LOG_FILE"
        echo "============================================================"

        # Construct the dataset arg dynamically if a suffix is needed
        DATASET_ARG=""
        if [ -n "$S_DATASET" ]; then
            DATASET_ARG="--dataset_suffix $S_DATASET"
        fi

        python -u "$SCRIPT_PATH" \
            --num_prompts $NUM_PROMPTS \
            --prompt_template "$S_TEMPLATE" \
            $DATASET_ARG \
            --output_file "$SAVE_FILE" \
            $ALG_FLAGS \
            2>&1 | tee "$LOG_FILE"

        EXIT_CODE=${PIPESTATUS[0]}
        if [ $EXIT_CODE -ne 0 ]; then
            echo ""
            echo "[!] $ALG_NAME | $S_NAME exited with code $EXIT_CODE. Continuing..."
        else
            echo ""
            echo "[+] $ALG_NAME | $S_NAME complete."
        fi
    done
done

echo ""
echo "============================================================"
echo "All algorithm conditions complete."
echo "Results in: $RESULTS_BASE"
echo "Logs in:    $LOGS_BASE"
echo "============================================================"