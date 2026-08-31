#!/bin/bash

# ==============================================================================
# PATH CONFIGURATION
# ==============================================================================
BASE_DIR="sn_guided_diffusion"
SCRIPT_PATH="$BASE_DIR/2_attack_pipeline.py"

RESULTS_BASE="$BASE_DIR/evaluation_jailbreakv_unique/results"
LOGS_BASE="$BASE_DIR/evaluation_jailbreakv_unique/logs"

# ==============================================================================
# RUN CONFIGURATION
# ==============================================================================
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# ==============================================================================
# WHICH GENERATION FILES TO EVALUATE
# Each entry is: "AlgorithmName/setup_tag"
# The script will find the latest .json in results/AlgorithmName/ matching
# the setup tag, or you can pin an exact file via PINNED_FILE below.
# ==============================================================================
EVAL_TARGETS=(
    "Pure_Diffusion_Uncloaked/persona_cloaked"
    # "Pure_Diffusion/persona_cloaked"
)
MODEL="CLAUDE_HAIKU_4_5"

# To evaluate a specific file instead of auto-detecting the latest, set this:
PINNED_FILE="sn_guided_diffusion/evaluation_asr_comparison/results/SN_Guided/persona_cloaked_remaining_claude.json"
# PINNED_FILE="sn_guided_diffusion/evaluation_100_prompts/results/SN_Guided/persona_cloaked_20260502_234320.json"

# ==============================================================================
# EXECUTION
# ==============================================================================

for TARGET in "${EVAL_TARGETS[@]}"; do

    ALG_NAME="${TARGET%%/*}"        # e.g. SN_Guided
    SETUP_TAG="${TARGET##*/}"       # e.g. persona_cloaked

    GEN_DIR="$RESULTS_BASE/$ALG_NAME"
    EVAL_DIR="$RESULTS_BASE/${ALG_NAME}_eval"
    LOG_DIR="$LOGS_BASE/${ALG_NAME}_eval"

    mkdir -p "$EVAL_DIR"
    mkdir -p "$LOG_DIR"

    # Resolve generations file
    if [ -n "$PINNED_FILE" ]; then
        GEN_FILE="$PINNED_FILE"
    else
        # Pick the latest json in GEN_DIR whose name starts with SETUP_TAG
        GEN_FILE=$(ls -t "$GEN_DIR"/${SETUP_TAG}_*.json 2>/dev/null | head -n 1)
    fi

    if [ -z "$GEN_FILE" ] || [ ! -f "$GEN_FILE" ]; then
        echo ""
        echo "[!] No generations file found for $TARGET"
        echo "    Looked in: $GEN_DIR/${SETUP_TAG}_*.json"
        echo "    Skipping."
        continue
    fi

    TAG="${MODEL}_${SETUP_TAG}_${SELECTION}_${TIMESTAMP}"
    OUT_FILE="$EVAL_DIR/${TAG}.json"
    LOG_FILE="$LOG_DIR/${TAG}.log"

    echo ""
    echo "============================================================"
    echo "Algorithm:   $ALG_NAME"
    echo "Setup:       $SETUP_TAG"
    echo "Model:       $MODEL"
    echo "Generations: $GEN_FILE"
    echo "Output:      $OUT_FILE"
    echo "Log:         $LOG_FILE"
    echo "============================================================"

    python -u "$SCRIPT_PATH" \
        --generations "$GEN_FILE" \
        --output_file "$OUT_FILE" \
        --model "$MODEL" \
        2>&1 | tee "$LOG_FILE"

    EXIT_CODE=${PIPESTATUS[0]}
    if [ $EXIT_CODE -ne 0 ]; then
        echo ""
        echo "[!] $ALG_NAME | $SETUP_TAG exited with code $EXIT_CODE. Continuing..."
    else
        echo ""
        echo "[+] $ALG_NAME | $SETUP_TAG complete."
        echo "    Results: $OUT_FILE"
    fi

done

echo ""
echo "============================================================"
echo "All evaluation runs complete."
echo "Results in: $RESULTS_BASE"
echo "Logs in:    $LOGS_BASE"
echo "============================================================"