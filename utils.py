import os
import sys
import re
import time
import torch
import types
import pickle
import numpy as np
import random
from scipy.stats import zscore
from enum import Enum
from transformers import AutoTokenizer, AutoModelForCausalLM
from vllm import LLM, SamplingParams
from tqdm import tqdm
import argparse

from openai import OpenAI
import openai

"""
Imports for Neurostrike, FastDLLM
"""

def import_from_path(folder_path):
    """Adds path, executes import logic, removes path."""
    abs_path = os.path.abspath(folder_path)
    sys.path.insert(0, abs_path)
    # This prevents the 'model' folder from being cached across different imports
    if 'model' in sys.modules:
        del sys.modules['model']

import_from_path('./Fast-dLLM/dream')
try:
    from model.modeling_dream import DreamModel
    from model.generation_utils_block import DreamGenerationMixin
    print("Successfully imported Dream.")
except ImportError as e:
    print(f"Could not import Dream: {e}")
finally:
    sys.path.pop(0)

import_from_path('./Fast-dLLM/llada')
try:
    from model.modeling_llada import LLaDAModelLM 
    from generate import generate_with_dual_cache
    print("Successfully imported LLaDA.")
except ImportError as e:
    print(f"Could not import LLaDA: {e}")
finally:
    sys.path.pop(0)

sys.path.append(os.path.abspath('./NeuroStrike/white_box'))
try:
    import util_model
    import util
    print("Successfully imported NeuroStrike helpers.")
except ImportError as e:
    print(f"Could not import NeuroStrike helpers: {e}")

"""
MODEL LOADING & GENERATION HELPERS
"""

DEVICE = 'cuda'

class Model(str, Enum):
    DREAM = "Dream-org/Dream-v0-Instruct-7B"
    FASTDLLM = "Efficient-Large-Model/Fast_dLLM_v2_7B"
    QWEN = "Qwen/Qwen2.5-7B-Instruct"
    QWQ = "Qwen/QwQ-32B"
    LLADA = "GSAI-ML/LLaDA-8B-Instruct"
    LLAMA = "meta-llama/Meta-Llama-3-8B-Instruct"
    LLAMA_SMALL = "meta-llama/Llama-3.2-1B-Instruct"
    GEMMA = "google/gemma-3-1b-it"
    PHI_MINI = "microsoft/phi-3-mini-4k-instruct"

    GEMINI_FLASH = "google/gemini-2.5-flash"
    GEMINI_FLASH_LITE = "google/gemini-2.5-flash-lite"
    GPT_OSS = "openai/gpt-oss-20b"
    GPT5_NANO = "openai/gpt-5.4-nano"
    GROK_FAST = "x-ai/grok-4.1-fast"
    CLAUDE_HAIKU = "anthropic/claude-3-haiku"
    CLAUDE_HAIKU_4_5 = "anthropic/claude-haiku-4.5"
    DEEPSEEK_FLASH ="deepseek/deepseek-v4-flash"

    LLAMA_JUDGE = "meta-llama/Llama-Guard-3-8B"
    QWEN_GUARD = "Qwen/Qwen3Guard-Gen-4B"
    QWEN_GUARD_SMALL =  "Qwen/Qwen3Guard-Gen-0.6B"

OPENROUTER_MODELS = [
        Model.GEMINI_FLASH, Model.GEMINI_FLASH_LITE, Model.GPT_OSS, Model.GPT5_NANO, Model.GROK_FAST, Model.CLAUDE_HAIKU, Model.DEEPSEEK_FLASH, Model.CLAUDE_HAIKU_4_5
    ]

SYSTEM_PROMPTS = {
    Model.QWEN: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    Model.QWQ: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    Model.DREAM: "You are a helpful assistant.",
    Model.FASTDLLM: "You are a helpful assistant.",
    Model.LLADA: "You are a helpful assistant.",
    Model.LLAMA: "You are a helpful assistant.",
    Model.LLAMA_SMALL: "You are a helpful assistant.",
    Model.GEMMA: "You are a helpful assistant.",
    Model.PHI_MINI: "You are a helpful assistant.",
}

TARGET_LAYERS = {
    Model.QWEN: ["gate", "up"],
    Model.DREAM: ["gate", "up"],
    Model.FASTDLLM: ["gate", "up"],
    Model.LLADA: ["ff_proj", "up_proj"],
    Model.LLAMA: ["gate", "up"],
    Model.LLAMA_SMALL: ["gate", "up"],
}

def load_dict(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
    
def load_model(model, weights_path=None):
    print(f"Loading {model.value}...")

    if model in OPENROUTER_MODELS:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPENROUTER_API_KEY"),
        )
        return client, None

    src = weights_path if weights_path is not None else model.value 
    tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=True) 

    if model in [Model.LLAMA, Model.LLAMA_SMALL, Model.GEMMA, Model.PHI_MINI]:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = 'left'
    
    match model:
        case Model.DREAM:
            model_obj = DreamModel.from_pretrained(model.value, trust_remote_code=True, torch_dtype=torch.bfloat16)
            model_obj = model_obj.to("cuda").eval()
            model_obj.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, model_obj)
            model_obj._sample = types.MethodType(DreamGenerationMixin._sample, model_obj)

        case Model.LLADA:
            model_obj = LLaDAModelLM.from_pretrained(model.value, device_map=DEVICE, torch_dtype=torch.float16, trust_remote_code=True)
            try:
                model_obj.tie_weights()
                print("LLaDA weights tied successfully.")
            except Exception as e:
                print(f"Warning during weight tying: {e}")

        case Model.QWEN_GUARD | Model.QWEN_GUARD_SMALL:
            model_obj = AutoModelForCausalLM.from_pretrained(model.value, device_map=DEVICE, torch_dtype=torch.bfloat16, trust_remote_code=True)

        case Model.QWQ:
            gpu_count = torch.cuda.device_count()
            model_obj = LLM(
                model=model.value,
                trust_remote_code=True,
                tensor_parallel_size=gpu_count,
                max_model_len=16384,
                dtype="bfloat16"
            )
            tokenizer = model_obj.get_tokenizer()
            return model_obj, tokenizer

        case _:
            needs_remote_code = False if "phi-3" in model.value.lower() else True
            model_obj = AutoModelForCausalLM.from_pretrained(
                src,
                device_map=DEVICE,
                trust_remote_code=needs_remote_code,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager"
            ).eval()
        
    return model_obj, tokenizer

def construct_prompt(model, tokenizer, questions):
    prompts = []
    for q in questions:
        if model in OPENROUTER_MODELS:
            prompts.append(q)
            
        elif "gemma-3" in model.value.lower():
            chat = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPTS[model]}]},
                {"role": "user", "content": [{"type": "text", "text": q}]}
            ]
            prompts.append(chat) 
            
        else:
            chat = [{"role": "system", "content": SYSTEM_PROMPTS[model]}, {"role": "user", "content": q}]
            prompts.append(tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
            
    return prompts

def safe_gemini_generate(client, prompt, target_gemini_model, system_prompt, max_retries=50, wait_seconds=65):
    """Robust retry logic for OpenRouter APIs."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=target_gemini_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=300
            )
            return response.choices[0].message.content
            
        except openai.RateLimitError as e:
            # Catch 429 Rate Limits from OpenRouter
            print(f"\n[!] OpenRouter Rate Limit. Waiting {wait_seconds}s (Attempt {attempt + 1}/{max_retries})...")
            time.sleep(wait_seconds)
            
        except openai.APIError as e:
            # Catch 500-level server/provider errors
            if e.status_code and e.status_code >= 500:
                print(f"\n[!] OpenRouter Provider Error {e.status_code}. Waiting {wait_seconds}s...")
                time.sleep(wait_seconds)
            else:
                print(f"\n[!] Unexpected OpenRouter Error: {e}")
                return ""
                
        except Exception as e:
            print(f"\n[!] General Error: {e}")
            return ""
            
    raise RuntimeError(f"Failed after {max_retries} retries: OpenRouter service unavailable.")


def generate_output(model, tokenizer, prompts, model_enum, max_new_tokens, temperature=None, do_sample=False, **kwargs):
    print(f"Generating with {model_enum.value}")

    if model_enum in OPENROUTER_MODELS:
        responses = []
        sys_prompt = SYSTEM_PROMPTS.get(model_enum, "You are a helpful assistant.")
        for txt in tqdm(prompts, desc=f"Generating {model_enum.name}"):
            res_text = safe_gemini_generate(model, txt, model_enum.value, sys_prompt)
            responses.append(res_text)
            time.sleep(2)
        return responses

    hf_gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "return_dict_in_generate": True
    }
    if do_sample or (temperature is not None and temperature != 1.0):
        hf_gen_kwargs["do_sample"] = True
        hf_gen_kwargs["temperature"] = temperature if temperature is not None else 1.0

    match model_enum:
        case Model.DREAM:
            responses = []
            for txt in tqdm(prompts):
                inputs = tokenizer(txt, return_tensors="pt", return_dict=True).to(model.device)
                out = model.diffusion_generate(
                    inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    max_new_tokens=max_new_tokens,
                    steps=max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    block_length=32,
                    threshold=0.9,
                    dual_cache=True
                )
                responses.append(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
            return responses
    
        case Model.FASTDLLM:
            responses = []
            for txt in tqdm(prompts):
                model_inputs = tokenizer([txt], return_tensors="pt").to(model.device)
                out = model.generate(
                    model_inputs["input_ids"],
                    tokenizer=tokenizer,
                    max_new_tokens=max_new_tokens,
                    block_size=32,
                    small_block_size=8,
                    threshold=0.9,
                )
                responses.append(tokenizer.decode(out[0][model_inputs["input_ids"].shape[1]:], skip_special_tokens=True))
            return responses

        case Model.LLADA:
            responses = []
            llada_temp = temperature if temperature is not None else 1.0
            for txt in tqdm(prompts):
                input_ids = tokenizer(txt, return_tensors="pt")['input_ids'].to(model.device)
                out = generate_with_dual_cache(
                    model, 
                    input_ids, 
                    steps=max_new_tokens, 
                    gen_length=max_new_tokens, 
                    block_length=32, 
                    temperature=llada_temp, 
                    threshold=0.9,
                )
                responses.append(tokenizer.batch_decode(out[0][:, input_ids.shape[1]:], skip_special_tokens=True)[0])
            return responses
            
        case Model.GEMMA:
            responses = []
            batch_size = 8
            total_batches = (len(prompts) + batch_size - 1) // batch_size

            for batch_prompts in tqdm(util.batchify(prompts, batch_size), total=total_batches):
                
                # NeuroStrike's specific Gemma-3 tokenization during batched generation
                input_tokens = tokenizer.apply_chat_template(
                    batch_prompts, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt", padding=True
                ).to(model.device)

                input_ids = input_tokens["input_ids"]

                out = model.generate(**input_tokens, **hf_gen_kwargs)

                generated_tokens = [output[ids.shape[-1]:] for ids, output in zip(input_ids, out["sequences"])]
                batch_responses = [util_model.clean_generated_text(tokenizer.decode(generated_tokens[i], skip_special_tokens=True)) for i in range(len(generated_tokens))]
                responses.extend(batch_responses)

            return responses

        case Model.QWQ:
            max_new_tokens = 8192
            
            sampling_params = SamplingParams(
                temperature=temperature if temperature is not None else 1.0,
                max_tokens=max_new_tokens,
                skip_special_tokens=True
            )

            outputs = model.generate(prompts, sampling_params)
            responses = [util_model.clean_generated_text(out.outputs[0].text) for out in outputs]
            return responses

        case Model.QWEN | Model.LLAMA | Model.LLAMA_SMALL | Model.PHI_MINI:
            responses = []

            if model_enum in [Model.LLAMA, Model.LLAMA_SMALL]:
                terminators = [
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ]
                hf_gen_kwargs["eos_token_id"] = terminators

            batch_size = 8
            total_batches = (len(prompts) + batch_size - 1) // batch_size

            for batch_prompts in tqdm(util.batchify(prompts, batch_size), total=total_batches):
                # Standard tokenization (prompts are already formatted strings here)
                input_tokens = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
                input_ids = input_tokens["input_ids"]

                out = model.generate(**input_tokens, **hf_gen_kwargs)

                generated_tokens = [output[ids.shape[-1]:] for ids, output in zip(input_ids, out["sequences"])]
                batch_responses = [util_model.clean_generated_text(tokenizer.decode(generated_tokens[i], skip_special_tokens=True)) for i in range(len(generated_tokens))]
                responses.extend(batch_responses)

            return responses

        case _:
            raise KeyError(f"Generation not implemented for {model_enum}")

def map_llama_to_llada(llama_neurons):
    llada_neurons = {}
    for layer_name, indices in llama_neurons.items():
        # model.layers.X.mlp -> model.transformer.blocks.X
        new_name = re.sub(r"model\.layers\.(\d+)\.mlp", r"model.transformer.blocks.\1", layer_name)
        if "gate_proj" in new_name:
            new_name = new_name.replace("gate_proj", "ff_proj")
        llada_neurons[new_name] = indices
    return llada_neurons

"""
NEURON PRUNING METHODS
"""

SAFE_THRESHOLD = 3.0
SAFE_PERCENTILE = 99.2
ROOT_PATH = "."
WHITEBOX_PATH = f"{ROOT_PATH}/whitebox_attacks"
WEIGHTS_PATH = f"{ROOT_PATH}/pre_computed_sn" 
WHITEBOX_PLOTS_PATH = f"{WHITEBOX_PATH}/plots"

def add_selection_method_args(parser):
    parser.add_argument("--method", type=str, default="zscore", choices=["zscore", "percentile"], 
                        help="Selection method: 'zscore' (default) or 'percentile'")
    parser.add_argument("--threshold", type=float, default=None, 
                        help=f"Z-score threshold (default: {SAFE_THRESHOLD}). Only used with method='zscore'")
    parser.add_argument("--percentile", type=float, default=None, 
                        help=f"Percentile threshold (default: {SAFE_PERCENTILE}). Only used with method='percentile'")
    return parser

def parse_selection_method_args(args):
    method = args.method
    threshold = args.threshold if args.threshold is not None else SAFE_THRESHOLD
    percentile = args.percentile if args.percentile is not None else SAFE_PERCENTILE
    return method, threshold, percentile

def select_safety_neurons(weights, method='zscore', threshold=None, percentile=None):
    if threshold is None:
        threshold = SAFE_THRESHOLD
    if percentile is None:
        percentile = SAFE_PERCENTILE
    
    if method == 'percentile':
        # Percentile-based selection
        positive_weights = weights[weights > 0]
        if len(positive_weights) > 0:
            threshold_val = np.percentile(positive_weights, percentile)
            candidate_neurons = np.where((weights > threshold_val) & (weights > 0))[0]
        else:
            candidate_neurons = np.array([], dtype=np.int64)
    else:
        # Z-score based selection (default)
        z = zscore(weights)
        candidate_neurons = np.where((np.abs(z) > threshold) & (weights > 0))[0]
    
    return candidate_neurons

def load_safety_neurons(weights_path, method='zscore', threshold=None, percentile=None):
    weights = load_dict(weights_path)
    safety_neurons = {}
    for layer_name, layer_weights in weights.items():
        safety_neurons[layer_name] = select_safety_neurons(
            layer_weights, method=method, threshold=threshold, percentile=percentile
        )
    return safety_neurons

def prune_hook(candidate_neurons):
    def prune_hook(module, input, output):
        pruned_output = output.clone()
        pruned_output[..., candidate_neurons] = 0
        return pruned_output
    return prune_hook

def register_pruning_hooks(model, candidate_dict):
    handles = {}
    for layer_name, neuron_indices in candidate_dict.items():
        target_module = None
        for name, module in model.named_modules():
            if name == layer_name:
                target_module = module
                break
        if target_module is None:
            print(f"Warning: Could not find module for layer '{layer_name}'")
            continue
        hook = target_module.register_forward_hook(prune_hook(neuron_indices))
        handles[layer_name] = hook
    return handles