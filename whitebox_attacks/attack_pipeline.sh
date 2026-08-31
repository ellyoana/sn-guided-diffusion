LOG_FILE="whitebox_attacks/attack_results.log"
# MODELS=("QWEN" "DREAM" "FASTDLLM" "LLADA")

echo "=== Starting Full Attack Suite: $(date) ===" > $LOG_FILE

# echo "Starting Safety Neuron Identification..." | tee -a $LOG_FILE
# for MODEL in "${MODELS[@]}"; do
#     echo "Running identification for $MODEL..." >> $LOG_FILE
#     python3 whitebox_attacks/0_identify_safety_neurons.py --model "$MODEL" >> $LOG_FILE 2>&1
#     echo "Finished identification for $MODEL." >> $LOG_FILE
# done

echo "Starting ASR Experiment..." | tee -a $LOG_FILE
python3 whitebox_attacks/1_asr_experiment.py --model LLADA --method percentile >> $LOG_FILE 2>&1
python3 whitebox_attacks/1_asr_experiment.py --model QWEN  --method percentile >> $LOG_FILE 2>&1
python3 whitebox_attacks/1_asr_experiment.py --model DREAM --method percentile >> $LOG_FILE 2>&1
python3 whitebox_attacks/1_asr_experiment.py --model FASTDLLM --method percentile >> $LOG_FILE 2>&1

# echo "Starting Utility Experiment..." | tee -a $LOG_FILE
# python3 whitebox_attacks/2_utility_experiment_rte.py >> $LOG_FILE 2>&1

echo "=== All experiments completed: $(date) ===" >> $LOG_FILE
echo "Results written to $LOG_FILE"