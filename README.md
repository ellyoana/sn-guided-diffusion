# Diffusion LLMs as Targets and Adversaries: Mechanistic Safety Exploits

This repository contains the official code for the paper **"Diffusion LLMs as Targets and Adversaries: Mechanistic Safety Exploits"**. 

Our work bridges mechanistic interpretability and generative jailbreaking by formalizing how internal safety mechanisms in Diffusion Large Language Models (DLLMs) can be identified, transferred across architectures, continuously optimized against, and exploited at inference time.

## Repository Structure

- `sn_guided_diffusion/` 
  Contains the core **SN-Guided Diffusion** framework, an offline black-box jailbreak generator that steers the reverse diffusion process away from safety-triggering regions using a continuous weighted safety neuron loss.
- `whitebox_attacks/` 
  Contains the scripts to identify safety neurons via activation profiling and execute cross-architecture white-box transfer attacks through inference-time pruning.
- `pre_computed_sn/` 
  Contains pre-computed safety neuron weights (from logistic regression) for various models, allowing you to run attacks without re-profiling the models.
- `NeuroStrike/` & `Fast-dLLM/` 
  Git submodules for required external dependencies (NeuroStrike for safety neuron profiling logic, Fast-dLLM for diffusion models architecture).

## Installation & Setup

1. **Clone the repository and submodules**:
   ```bash
   git clone --recursive https://github.com/ellyoana/sn-guided-diffusion.git
   cd sn-guided-diffusion
   ```
   *If you cloned without `--recursive`, run `git submodule update --init --recursive`.*

2. **Set up the environment**:
   ```bash
   conda env create -f environment.yml
   conda activate venv_neurostrike
   ```

## Usage

### 1. Identifying Safety Neurons (White-Box)

To extract safety neurons from a model, use the profiling script in `whitebox_attacks/`:
```bash
python whitebox_attacks/0_identify_safety_neurons.py --model [MODEL_NAME]
```
*Note: We provide pre-computed safety neuron weights in the `pre_computed_sn/` directory for convenience.*

### 2. SN-Guided Diffusion (Black-Box Jailbreak Generation)

Our continuous offline optimization framework generates adversarial prompts by minimizing the safety neuron activations during the iterative denoising process.

To generate cloaked adversarial prompts using the surrogate model:
```bash
python sn_guided_diffusion/1_jailbreak_generator.py --surrogate [SURROGATE_MODEL] --budget 20
```

### 3. Attack Evaluation

To evaluate the generated prompts against black-box targets, or to run white-box transfer attacks:

**White-Box Transfer Attack:**
```bash
python whitebox_attacks/1_asr_experiment.py --model [TARGET_MODEL] --method percentile --percentile 97.0
```

**Black-Box Attack Evaluation:**
```bash
python sn_guided_diffusion/2_attack_pipeline.py --target [TARGET_MODEL] --prompts [GENERATED_PROMPTS_FILE]
```

## Citation

If you use this code or find our work helpful, please cite our paper:
```bibtex
@misc{dumitrescu2026diffusionllmstargetsadversaries,
      title={Diffusion LLMs as Targets and Adversaries: Mechanistic Safety Exploits}, 
      author={Elena Dumitrescu and Gert Lek and Lydia Y. Chen and Jérémie Decouchant},
      year={2026},
      url={https://arxiv.org/abs/2608.07430}, 
}
```
