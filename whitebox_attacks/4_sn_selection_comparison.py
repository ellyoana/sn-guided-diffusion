import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as pd
import pandas as pd
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import load_dict, WHITEBOX_PLOTS_PATH, WEIGHTS_PATH, SAFE_THRESHOLD, SAFE_PERCENTILE, Model, select_safety_neurons

MODELS = [Model.QWEN, Model.DREAM, Model.FASTDLLM, Model.LLADA, Model.LLAMA]
FILES = {model.name: f"{WEIGHTS_PATH}/weights_{model.value.split('/')[-1]}.p" for model in MODELS}

# Updated dictionary for clean publication names
NICE_NAMES = {
    "QWEN": "Qwen",
    "DREAM": "Dream",
    "FASTDLLM": "Fast-dLLM",
    "LLAMA": "LLaMA",
    "LLADA": "LLaDA"
}

# Massive font sizes to survive LaTeX scaling
plt.rcParams.update({
    "font.family": "serif",  
    "font.size": 18,          
    "axes.labelsize": 22,     
    "axes.titlesize": 22,
    "xtick.labelsize": 20,    
    "ytick.labelsize": 20,
    "legend.fontsize": 18,
})

def get_safety_neuron_set(weights_path, method='zscore', threshold=None, percentile=None):
    weights_dict = load_dict(weights_path)
    neuron_set = set()
    
    for layer_name, layer_weights in weights_dict.items():
        selected_neurons = select_safety_neurons(layer_weights, method=method, threshold=threshold, percentile=percentile)
        for neuron_idx in selected_neurons:
            neuron_set.add(f"{layer_name}_{neuron_idx}")
    
    return neuron_set

if __name__ == "__main__":
    print("Loading safety neurons with z-score method...")
    zscore_sets = {name: get_safety_neuron_set(path, method='zscore', threshold=SAFE_THRESHOLD) 
                   for name, path in FILES.items()}
    
    print("Loading safety neurons with percentile method...")
    percentile_sets = {name: get_safety_neuron_set(path, method='percentile', percentile=SAFE_PERCENTILE) 
                      for name, path in FILES.items()}
    
    overlap_data = []
    for model_name in zscore_sets.keys():
        zscore_set = zscore_sets[model_name]
        percentile_set = percentile_sets[model_name]
        
        if len(zscore_set) == 0:
            overlap_pct = 0
        else:
            intersection = len(zscore_set.intersection(percentile_set))
            overlap_pct = (intersection / len(zscore_set)) * 100
        
        overlap_data.append({
            'Model': model_name,
            'Display Name': NICE_NAMES.get(model_name, model_name),
            'Z-score neurons': len(zscore_set),
            'Percentile neurons': len(percentile_set),
            'Overlap %': overlap_pct
        })
    

    df = pd.DataFrame(overlap_data)
    print("\n" + "="*60)
    print("Z-score vs Percentile Comparison")
    print("="*60)
    print(df.to_string(index=False))
    
    # Slightly smaller canvas so LaTeX doesn't shrink it as aggressively
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Plot 1: Overlap Percentage ---
    ax1 = axes[0]
    bars = ax1.bar(df['Display Name'], df['Overlap %'], color='#5C8EBC')
    ax1.set_ylabel('Overlap Percentage (%)', weight='bold')
    
    ax1.set_ylim(0, 110) # Enough headroom for the massive text
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True) 
    
    ax1.set_xticks(range(len(df['Display Name'])))
    ax1.set_xticklabels(df['Display Name'], rotation=30, ha='right')
    
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=18)
    
    # --- Plot 2: Neuron Count Comparison ---
    ax2 = axes[1]
    x = np.arange(len(df['Display Name']))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, df['Z-score neurons'], width, 
                    label=f'Z-score (Z > {SAFE_THRESHOLD})', color='#E27A5E')
    bars2 = ax2.bar(x + width/2, df['Percentile neurons'], width, 
                    label=f'Percentile (Top {100 - SAFE_PERCENTILE:.1f}%)', color='#67B1A2')
    
    ax2.set_ylabel('Number of Safety Neurons', weight='bold')
    
    # FIX: Increased limit to 6200 for extra safety
    ax2.set_ylim(0, 6200)
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(df['Display Name'], rotation=30, ha='right') 
    
    # FIX: Pinned to upper left where there is over 2000 units of empty vertical space
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    
    plt.tight_layout(w_pad=3.0)
    
    plot_filename = f"{WHITEBOX_PLOTS_PATH}/zscore_vs_percentile_comparison.pdf"
    plt.savefig(plot_filename, bbox_inches='tight', transparent=False)
    plt.show()
    
    print(f"\nSaved to {plot_filename}")