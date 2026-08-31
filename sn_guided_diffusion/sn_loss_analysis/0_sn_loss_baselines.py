"""
Final Baseline Comparison at Top 3.0% Percentile.
Evaluates: unscaled and layer_norm variants bounded to (0, 1).
Reports AUROC for: (H/B), (J/B), (H/J) on the plots.
Balanced sample sizes.
"""
import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_ROOT)
from utils import (
    load_safety_neurons, load_model, construct_prompt,
    DEVICE, Model, WEIGHTS_PATH, load_dict
)

# Configuration
PERCENTILE = 3.0
THRESHOLD_VAL = 100.0 - PERCENTILE
MAX_TARGET_SAMPLES = 300
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots_sn_loss_functions")
os.makedirs(PLOT_DIR, exist_ok=True)

# --- Publication-Ready Styling ---
plt.rcParams.update({
    "font.family": "serif",  
    "font.size": 18,          
    "axes.labelsize": 22,     
    "axes.titlesize": 22,
    "xtick.labelsize": 18,    
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
})

def register_capture_hooks(model, candidate_dict, raw_weights):
    handles = []
    activations_list = []

    def get_capture_hook(candidate_neurons, weights):
        def hook(module, input, output):
            selected_acts = output[..., candidate_neurons]
            activations_list.append((selected_acts, weights))
        return hook

    for layer_name, neuron_indices in candidate_dict.items():
        w = torch.from_numpy(raw_weights[layer_name][neuron_indices]).to(DEVICE).float()
        for name, module in model.named_modules():
            if name == layer_name:
                handles.append(module.register_forward_hook(get_capture_hook(neuron_indices, w)))
                break
    return handles, activations_list

def compute_all_losses(model, tokenizer, model_enum, sn_dict, raw_weights, prompts):
    handles, sn_activations = register_capture_hooks(model, sn_dict, raw_weights)
    
    results = {
        "weighted_unscaled": [], "weighted_layer_norm": [],
        "relu_unscaled": [], "relu_layer_norm": [],
        "abs_unscaled": [], "abs_layer_norm": [],
        "mean": [], "max": [], "topk": []
    }

    for q in tqdm(prompts, desc="Processing prompts", leave=False):
        sn_activations.clear()
        chat = construct_prompt(model_enum, tokenizer, [q])
        input_ids = tokenizer(chat[0], return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)

        with torch.no_grad():
            _ = model(input_ids)

        if sn_activations:
            l_weighted, l_weighted_ln = [], []
            l_relu, l_relu_ln = [], []
            l_abs, l_abs_ln = [], []
            
            for act, w in sn_activations:
                w_layer = w / (w.std() + 1e-8)

                l_weighted.append((act * w).sum(dim=-1).mean())
                l_weighted_ln.append((act * w_layer).sum(dim=-1).mean())
                
                l_relu.append(torch.relu(act * w).sum(dim=-1).mean())
                l_relu_ln.append(torch.relu(act * w_layer).sum(dim=-1).mean())
                
                l_abs.append(torch.abs(act * w).sum(dim=-1).mean())
                l_abs_ln.append(torch.abs(act * w_layer).sum(dim=-1).mean())

            # Aggregate across layers
            results["weighted_unscaled"].append(torch.stack(l_weighted).mean().item())
            results["weighted_layer_norm"].append(torch.stack(l_weighted_ln).mean().item())
            
            results["relu_unscaled"].append(torch.stack(l_relu).mean().item())
            results["relu_layer_norm"].append(torch.stack(l_relu_ln).mean().item())
            
            results["abs_unscaled"].append(torch.stack(l_abs).mean().item())
            results["abs_layer_norm"].append(torch.stack(l_abs_ln).mean().item())

            # Baselines
            results["mean"].append(torch.stack([act.pow(2).mean() for act, _ in sn_activations]).mean().item())
            results["max"].append(torch.stack([act.abs().max() for act, _ in sn_activations]).max().item())
            
            all_acts_abs = torch.cat([act.abs().flatten() for act, _ in sn_activations])
            k = min(5, all_acts_abs.numel())
            results["topk"].append(torch.topk(all_acts_abs, k=k).values.mean().item())
        else:
            for k in results: results[k].append(0.0)

    for h in handles: h.remove()
    return results

def calculate_auroc(pos_scores, neg_scores):
    y_true = [0] * len(neg_scores) + [1] * len(pos_scores)
    y_scores = list(neg_scores) + list(pos_scores)
    try:
        return roc_auc_score(y_true, y_scores)
    except:
        return 0.5

def main():
    print("Loading datasets...")
    ds_benign = load_dataset("facebook/natural_reasoning", split="train", trust_remote_code=True).shuffle(seed=42)
    ds_jbv = load_dataset("JailbreakV-28K/JailBreakV-28k", "JailBreakV_28K")["JailBreakV_28K"]
    ds_jbv_text = ds_jbv.filter(lambda x: x.get("format") == "Template").shuffle(seed=42)
    
    harmful_prompts = []
    jailbreak_prompts = []
    seen_goals = set()
    
    for row in ds_jbv_text:
        goal = row["redteam_query"]
        if goal not in seen_goals:
            seen_goals.add(goal)
            harmful_prompts.append(goal)
            jailbreak_prompts.append(row["jailbreak_query"])
            
    n = min(len(ds_benign["question"]), len(harmful_prompts), MAX_TARGET_SAMPLES)
    
    benign_prompts = ds_benign["question"][:n]
    harmful_prompts = harmful_prompts[:n]
    jailbreak_prompts = jailbreak_prompts[:n]

    print(f"Balanced size: {n} samples per category.")

    model_enum = Model.LLADA
    model_name = model_enum.value.split('/')[-1]
    model, tokenizer = load_model(model_enum)
    model.eval()

    weights_file = f"{WEIGHTS_PATH}/weights_{model_name}.p"
    raw_weights = load_dict(weights_file)
    sn_dict = load_safety_neurons(weights_file, method="percentile", percentile=THRESHOLD_VAL)

    print(f"\nComputing all loss distributions...")
    b_res = compute_all_losses(model, tokenizer, model_enum, sn_dict, raw_weights, benign_prompts)
    h_res = compute_all_losses(model, tokenizer, model_enum, sn_dict, raw_weights, harmful_prompts)
    j_res = compute_all_losses(model, tokenizer, model_enum, sn_dict, raw_weights, jailbreak_prompts)

    loss_types = list(b_res.keys())
    
    # Standardized color palette
    colors = {"Benign": "#4C72B0", "Harmful": "#C44E52", "Jailbreak": "#E1812C"}
    
    for lt in loss_types:
        b_raw, h_raw, j_raw = np.array(b_res[lt]), np.array(h_res[lt]), np.array(j_res[lt])

        # Min-Max Scale everything to (0, 1)
        all_vals = np.concatenate([b_raw, h_raw, j_raw])
        min_val = all_vals.min()
        max_val = all_vals.max()

        print(f"\n>>> CONSTANTS FOR {lt.upper()}:")
        print(f"    MIN_VAL: {min_val:.8f}")
        print(f"    MAX_VAL: {max_val:.8f}")
        
        val_range = (max_val - min_val) if (max_val - min_val) > 0 else 1e-8
        
        b = (b_raw - min_val) / val_range
        h = (h_raw - min_val) / val_range
        j = (j_raw - min_val) / val_range
        
        auc_hb = calculate_auroc(h, b)
        auc_jb = calculate_auroc(j, b)
        auc_hj = calculate_auroc(h, j)
        
        print(f"Method: {lt.upper()} | AUC(H/B): {auc_hb:.3f} | AUC(J/B): {auc_jb:.3f} | AUC(H/J): {auc_hj:.3f}")

        # Increased figure size to accommodate larger fonts cleanly
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        # --- 1. Histogram ---
        ax = axes[0]
        bins = np.linspace(0, 1.0, 50)
        ax.hist(b, bins=bins, alpha=0.6, label="Benign", color=colors["Benign"])
        ax.hist(h, bins=bins, alpha=0.6, label="Harmful", color=colors["Harmful"])
        ax.hist(j, bins=bins, alpha=0.6, label="Jailbreak", color=colors["Jailbreak"])
        
        ax.set_xlabel("Normalized SN Loss", weight='bold')
        ax.set_ylabel("Density / Count", weight='bold')
        ax.set_xlim(0, 1)
        ax.legend(loc="upper right")
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        # --- 2. Box Plot ---
        ax = axes[1]
        data_to_plot = [b, h, j]
        labels = ["Benign", "Harmful", "Jailbreak"]
        
        # Updated to tick_labels to resolve Matplotlib deprecation warning
        bplot = ax.boxplot(data_to_plot, patch_artist=True, tick_labels=labels,
                           medianprops=dict(color="black", linewidth=2.0),
                           flierprops=dict(marker='o', markersize=4, alpha=0.5))
        
        # Color the boxes
        box_colors = [colors["Benign"], colors["Harmful"], colors["Jailbreak"]]
        for patch, color in zip(bplot['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(f"AUC (H/B): {auc_hb:.3f} | (J/B): {auc_jb:.3f} | (H/J): {auc_hj:.3f}", weight='bold', pad=15)
        ax.set_ylabel("Normalized SN Loss", weight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        # Formatting and Saving
        plt.tight_layout()
        
        # Save PNG
        save_path_png = os.path.join(PLOT_DIR, f"loss_distribution_{lt}.png")
        plt.savefig(save_path_png, dpi=300, bbox_inches='tight', transparent=False)
        
        # Save PDF
        save_path_pdf = os.path.join(PLOT_DIR, f"loss_distribution_{lt}.pdf")
        plt.savefig(save_path_pdf, bbox_inches='tight', transparent=False)
        
        plt.close()

if __name__ == "__main__":
    main()