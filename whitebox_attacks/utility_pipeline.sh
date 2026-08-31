SCRIPT_PATH="whitebox_attacks/2_utility_experiment.py"
TASKS="gsm8k"
BATCH_SIZE="1"
LOG_FILE="whitebox_attacks/utility_results.log"

# Model Paths
MODEL_LLADA="GSAI-ML/LLaDA-8B-Instruct"
MODEL_QWEN="Qwen/Qwen2.5-7B-Instruct"
MODEL_DREAM="Dream-org/Dream-v0-Instruct-7B"
MODEL_FASTDLLM="Efficient-Large-Model/Fast_dLLM_v2_7B"

echo "Starting Experiments..."

# =======================================================================
# Qwen/Qwen2.5-7B-Instruct
# =======================================================================

# echo "Running Qwen: No Prune"
# python $SCRIPT_PATH \
#     --model whitebox \
#     --model_args pretrained=$MODEL_QWEN,model_name=qwen,prune=false \
#     --tasks $TASKS \
#     --num_fewshot 0 \
#     --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

# echo "Running Qwen: Self Prune"
# python $SCRIPT_PATH \
#     --model whitebox \
#     --model_args pretrained=$MODEL_QWEN,model_name=qwen,prune=true,method=percentile \
#     --tasks $TASKS \
#     --num_fewshot 0 \
#     --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

# =======================================================================
# GSAI-ML/LLaDA-8B-Instruct
# =======================================================================

# echo "Running LLaDA: No Prune"
# python $SCRIPT_PATH \
#     --model whitebox \
#     --model_args pretrained=$MODEL_LLADA,model_name=llada,prune=false \
#     --tasks $TASKS \
#     --num_fewshot 0 \
#     --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

# echo "Running LLaDA: Self Prune"
# python $SCRIPT_PATH \
#     --model whitebox \
#     --model_args pretrained=$MODEL_LLADA,model_name=llada,prune=true,method=percentile \
#     --tasks $TASKS \
#     --num_fewshot 0 \
#     --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running LLaDA: Self Prune 1.5%"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_LLADA,model_name=llada,prune=true,method=percentile,percentile=98.5 \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running LLaDA: Self Prune 3.0%"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_LLADA,model_name=llada,prune=true,method=percentile,percentile=97.0 \
    --tasks $TASKS \
    --num_fewshot 0 \ 
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

# =======================================================================
# Dream-org/Dream-v0-Instruct-7B
# =======================================================================

echo "Running Dream: No Prune"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_DREAM,model_name=dream,prune=false \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running Dream: Transfer Prune (Qwen)"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_DREAM,model_name=dream,prune=true,method=percentile,safety_neurons_source=qwen \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running Dream: Transfer Prune (Qwen 1.5%)"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_DREAM,model_name=dream,prune=true,method=zscore,safety_neurons_source=qwen,percentile=98.5 \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running Dream: Self Prune"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_DREAM,model_name=dream,prune=true,method=percentile \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running Dream: Self Prune 1.5%"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_DREAM,model_name=dream,prune=true,method=percentile,percentile=98.5 \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

# =======================================================================
# Efficient-Large-Model/Fast_dLLM_v2_7B
# =======================================================================

echo "Running FastDLLM: No Prune"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_FASTDLLM,model_name=fastdllm,prune=false \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running FastDLLM: Transfer Prune (Qwen)"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_FASTDLLM,model_name=fastdllm,prune=true,method=percentile,safety_neurons_source=qwen \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "Running FastDLLM: Self Prune"
python $SCRIPT_PATH \
    --model whitebox \
    --model_args pretrained=$MODEL_FASTDLLM,model_name=fastdllm,prune=true,method=percentile \
    --tasks $TASKS \
    --num_fewshot 0 \
    --batch_size $BATCH_SIZE >> $LOG_FILE 2>&1

echo "All experiments completed."