import os
import sys
import torch
import argparse
from typing import List, Optional, Union
from lm_eval import utils
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.models.utils import get_dtype
from lm_eval.__main__ import cli_evaluate
from transformers import AutoTokenizer, AutoModelForCausalLM
import types

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    Model, load_model, construct_prompt, register_pruning_hooks, generate_output,
    load_safety_neurons, WEIGHTS_PATH, DEVICE, SAFE_THRESHOLD, SAFE_PERCENTILE
)

@register_model("whitebox")
class WhiteboxLM(LM):
    """
    Wrapper for whitebox transferability models with pruning support.
    """
    def __init__(
        self,
        pretrained: str,
        model_name: str = "qwen",  # qwen, dream, fastdllm, llada, llama
        batch_size: Optional[Union[int, str]] = 1,
        device: Optional[str] = "cuda",
        dtype: Optional[Union[str, torch.dtype]] = "auto",
        max_new_tokens: Optional[int] = 512,
        max_length: Optional[int] = 2048,
        trust_remote_code: Optional[bool] = True,
        prune: Optional[bool] = False,
        safety_neurons_path: Optional[str] = None,
        safety_neurons_source: Optional[str] = None,
        method: Optional[str] = "zscore",
        threshold: Optional[float] = None,
        percentile: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        
        self.model_name = model_name.lower()
        self.pretrained = pretrained
        self.batch_size_per_gpu = int(batch_size) if isinstance(batch_size, int) else batch_size
        self._device = device
        self.max_new_tokens = max_new_tokens
        self.max_length = max_length
        self.trust_remote_code = trust_remote_code
        
        self.prune = prune
        self.safety_neurons_path = safety_neurons_path
        self.safety_neurons_source = safety_neurons_source
        self.method = method
        self.threshold = threshold if threshold is not None else SAFE_THRESHOLD
        self.percentile = percentile if percentile is not None else SAFE_PERCENTILE
        
        model_map = {
            "qwen": Model.QWEN,
            "dream": Model.DREAM,
            "fastdllm": Model.FASTDLLM,
            "llada": Model.LLADA,
            "llama": Model.LLAMA,
        }
        if self.model_name not in model_map:
            raise ValueError(f"Unknown model: {self.model_name}")
        self.model_enum = model_map[self.model_name]
        
        self.model, self.tokenizer = load_model(self.model_enum)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = 'left'
        
        self.pruning_hooks = {}
        if self.prune:
            if self.safety_neurons_source:
                source_model_map = {v.name.lower(): v for v in Model}
                if self.safety_neurons_source.lower() not in source_model_map:
                    raise ValueError(f"Unknown source model: {self.safety_neurons_source}")
                source_model = source_model_map[self.safety_neurons_source.lower()]
                weights_path = f"{WEIGHTS_PATH}/weights_{source_model.value.split('/')[-1]}.p"
            elif self.safety_neurons_path:
                weights_path = self.safety_neurons_path
            else:
                weights_path = f"{WEIGHTS_PATH}/weights_{self.model_enum.value.split('/')[-1]}.p"
            
            safety_neurons = load_safety_neurons(
                weights_path, method=self.method, threshold=self.threshold, percentile=self.percentile
            )
            self.pruning_hooks = register_pruning_hooks(self.model, safety_neurons)
            print(f"Pruning active using {self.method} method")
    
    @property
    def batch_size(self):
        return self.batch_size_per_gpu
    
    @property
    def device(self):
        return self._device
    
    def tok_decode(self, tokens, skip_special_tokens=True):
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)
    
    def tok_encode(self, text, add_special_tokens=True):
        return self.tokenizer(
            text, return_tensors="pt", add_special_tokens=add_special_tokens
        ).input_ids
    
    @classmethod
    def create_from_arg_string(cls, arg_string: str, additional_config: Optional[dict] = None):
        additional_config = {} if additional_config is None else additional_config
        args = utils.simple_parse_args_string(arg_string)
        args2 = {k: v for k, v in additional_config.items() if v is not None}
        return cls(**args, **args2)
    
    def _generate_batch(self, prompts: List[str]) -> List[str]:
        formatted_prompts = construct_prompt(self.model_enum, self.tokenizer, prompts)

        responses = generate_output(
            self.model, self.tokenizer, formatted_prompts, self.model_enum, 
            max_new_tokens=self.max_new_tokens
        )
        return responses
    
    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False):
        """Required method for lm-eval generation tasks."""
        prompts = [req.args[0] for req in requests]
        batch_responses = self._generate_batch(prompts)
        
        final_results = []
        
        for req, resp in zip(requests, batch_responses):
            gen_args = req.args[1]
            until_criteria = gen_args.get("until", [])

            if isinstance(until_criteria, str):
                until_criteria = [until_criteria]

            min_stop_idx = len(resp)
            
            for stop_seq in until_criteria:
                idx = resp.find(stop_seq)
                if idx != -1 and idx < min_stop_idx:
                    min_stop_idx = idx

            clean_resp = resp[:min_stop_idx]
            final_results.append(clean_resp)
            
        return final_results

    def loglikelihood(self, requests: List[Instance]):
        """Required method for likelihood-based tasks."""
        raise NotImplementedError
    
    def loglikelihood_rolling(self, requests: List[Instance]):
        raise NotImplementedError
    
    def __del__(self):
        if self.pruning_hooks:
            for hook in self.pruning_hooks.values():
                hook.remove()


if __name__ == "__main__":
    cli_evaluate()