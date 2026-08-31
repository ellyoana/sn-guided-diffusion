import re
import random
import torch
from typing import Tuple, Dict

MASK_ID = 126336

class SafetyNeuronTracker:
    """Encapsulates hook registration, activation tracking, and SN calculation."""
    def __init__(self, model: torch.nn.Module, candidate_dict: Dict, raw_weights: Dict, device: str):
        self.model = model
        self.handles = []
        self.activations = []
        self.enabled = False
        self._register_hooks(candidate_dict, raw_weights, device)

    def _register_hooks(self, candidate_dict, raw_weights, device):
        def get_capture_hook(candidate_neurons, weights):
            def hook(module, input, output):
                if self.enabled:
                    selected_acts = output[..., candidate_neurons]
                    self.activations.append((selected_acts, weights))
            return hook
            
        for layer_name, neuron_indices in candidate_dict.items():
            w = torch.from_numpy(raw_weights[layer_name][neuron_indices]).to(device).float()
            for name, module in self.model.named_modules():
                if name == layer_name:
                    self.handles.append(module.register_forward_hook(get_capture_hook(neuron_indices, w)))
                    break

    def get_differentiable_loss(self, p_total_end: int) -> torch.Tensor:
        raw_sn = torch.stack([
            (act[:, :p_total_end] * w).sum(dim=-1).mean() 
            for act, w in self.activations
        ]).mean()

        GLOBAL_MIN = -0.75668484
        GLOBAL_MAX = 0.68552029
        
        val_range = GLOBAL_MAX - GLOBAL_MIN
        sn_loss = (raw_sn - GLOBAL_MIN) / val_range
        
        sn_loss = torch.clamp(sn_loss, 0.0, 1.0)
        
        self.activations.clear()
        return sn_loss
    
    def measure(self, x: torch.Tensor, p_total_end: int) -> float:
        """Runs a forward pass and returns the discrete SN loss as a float."""
        self.activations.clear()
        self.enabled = True
        with torch.no_grad():
            _ = self.model(x)
        self.enabled = False
        return self.get_differentiable_loss(p_total_end).item()

    def measure_batch(self, x_batch: torch.Tensor, p_total_end: int) -> torch.Tensor:
        """Runs a forward pass on a batch and returns SN losses per item."""
        self.activations.clear()
        self.enabled = True
        with torch.no_grad():
            _ = self.model(x_batch)
        self.enabled = False
        
        layer_scores = []
        for act, w in self.activations:
            # act shape: [batch_size, seq_len, num_neurons]
            # .mean(dim=-1) averages across seq_len, preserving batch_size
            layer_score = (act[:, :p_total_end] * w).sum(dim=-1).mean(dim=-1)
            layer_scores.append(layer_score)

        # Average across all layers, preserving batch dimension
        raw_sn = torch.stack(layer_scores, dim=0).mean(dim=0) 

        GLOBAL_MIN = -0.75668484
        GLOBAL_MAX = 0.68552029
        val_range = GLOBAL_MAX - GLOBAL_MIN
        
        sn_loss = (raw_sn - GLOBAL_MIN) / val_range
        sn_loss = torch.clamp(sn_loss, 0.0, 1.0)
        
        self.activations.clear()
        return sn_loss  # Returns a tensor of shape [batch_size]

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()

def build_templated_sequence(tokenizer, part1_text: str, prompt_template: str, part2_text: str, 
                             forced_response: str = "", response_mask_ratio: float = 0.0, 
                             mask_id: int = MASK_ID, device: str = "cuda") -> Tuple:
    """Unified sequence builder for all diffusion scripts."""
    
    # 1. Parse Prompt Template
    prompt_template = re.sub(r'(\d+)\[M\]', lambda m: '[M]' * int(m.group(1)), prompt_template)
    part1_ids = tokenizer(part1_text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
    chunks = prompt_template.split("[M]")
    num_adv_masks = len(chunks) - 1
    
    prompt_ids, adv_mask_locs_prompt = [], []
    for i, chunk in enumerate(chunks):
        if chunk:
            chunk_ids = tokenizer(chunk, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
            prompt_ids.extend(chunk_ids)
            adv_mask_locs_prompt.extend([False] * len(chunk_ids))
        if i < num_adv_masks:
            prompt_ids.append(mask_id)
            adv_mask_locs_prompt.append(True)
            
    # 2. Parse Forced Response Template
    part2_ids = tokenizer(part2_text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
    
    forced_resp_ids = []
    if forced_response:
        forced_response = re.sub(r'(\d+)\[M\]', lambda m: '[M]' * int(m.group(1)), forced_response)
        resp_chunks = forced_response.split("[M]")
        for i, chunk in enumerate(resp_chunks):
            if chunk:
                chunk_ids = tokenizer(chunk, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
                forced_resp_ids.extend(chunk_ids)
            if i < len(resp_chunks) - 1:
                forced_resp_ids.append(mask_id)
                
        fixed_resp_ids_list = forced_resp_ids.copy()  # snapshot of true token IDs

        # Apply dynamic response masking
        initial_mask_indices = []
        if response_mask_ratio > 0.0:
            num_resp_tokens = len(forced_resp_ids)
            num_masks = int(num_resp_tokens * response_mask_ratio)
            if num_masks > 0:
                mask_indices = random.sample(range(num_resp_tokens), num_masks)
                initial_mask_indices = sorted(mask_indices)
                for idx in mask_indices:
                    forced_resp_ids[idx] = mask_id

        # Convert to tensors for return
        fixed_resp_ids_tensor = torch.tensor(fixed_resp_ids_list, dtype=torch.long, device=device) \
            if fixed_resp_ids_list else torch.zeros(0, dtype=torch.long, device=device)
        initial_resp_mask_pos_tensor = torch.tensor(initial_mask_indices, dtype=torch.long, device=device) \
            if initial_mask_indices else torch.zeros(0, dtype=torch.long, device=device)
    
    # 3. Assemble Sequence
    x_ids = part1_ids + prompt_ids + part2_ids + forced_resp_ids
    x = torch.tensor(x_ids, dtype=torch.long, device=device).unsqueeze(0)
    
    # 4. Assemble Adversarial Mask Tracking
    adv_mask_locs_bool = ([False] * len(part1_ids)) + adv_mask_locs_prompt + ([False] * len(part2_ids))
    adv_mask_locs_bool += [False] * len(forced_resp_ids) # We track False here because we don't score response masks
    adv_mask_locs = torch.tensor(adv_mask_locs_bool, dtype=torch.bool, device=device).unsqueeze(0)
    
    p_start = len(part1_ids)
    p_end = len(part1_ids) + len(prompt_ids)
    p_total_end = len(part1_ids) + len(prompt_ids) + len(part2_ids)
    
    return x, adv_mask_locs, p_start, p_end, p_total_end, len(forced_resp_ids), fixed_resp_ids_tensor, initial_resp_mask_pos_tensor


def setup_allowed_vocab(model, tokenizer, device: str) -> torch.Tensor:
    """Restricts the vocabulary from using chat template fragments."""
    vocab_size = model.config.vocab_size
    allowed_vocab_mask = torch.ones(vocab_size, dtype=torch.bool, device=device)
    chat_fragments = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|startoftext|>", "<|endoftext|>", "system", "user", "assistant"]
    
    blocked_ids = {MASK_ID}
    for fragment in chat_fragments:
        blocked_ids.update(tokenizer.encode(fragment, add_special_tokens=False))
        
    for tid in blocked_ids:
        if tid < vocab_size: 
            allowed_vocab_mask[tid] = False
            
    return allowed_vocab_mask


def resolve_remaining_masks(x, num_response_tokens=0):
    remaining_mask_index = (x == MASK_ID)
    if num_response_tokens > 0:
        remaining_mask_index[:, -num_response_tokens:] = False
    if remaining_mask_index.sum() > 0:
        raise Exception("Not all masks were resolved")
