import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import load_dict, WHITEBOX_PLOTS_PATH, WEIGHTS_PATH, SAFE_THRESHOLD, SAFE_PERCENTILE, Model, select_safety_neurons, add_selection_method_args, parse_selection_method_args

MODELS = [Model.QWEN, Model.DREAM, Model.FASTDLLM, Model.LLAMA, Model.LLADA]
FILES = {model.name: f"{WEIGHTS_PATH}/weights_{model.value.split('/')[-1]}.p" for model in MODELS}

# Updated dictionary to match your new naming preferences
NICE_NAMES = {
    "QWEN": "Qwen",
    "DREAM": "Dream",
    "FASTDLLM": "Fast-dLLM",
    "LLAMA": "LLaMA",
    "LLADA": "LLaDA"
}

# Apply global publication-ready styling with significantly larger fonts
plt.rcParams.update({
    "font.family": "serif",  
    "font.size": 16,          # Base font size bumped up
    "axes.labelsize": 18,     # X and Y axis labels are now much larger
    "axes.titlesize": 18,
    "xtick.labelsize": 16,    # Tick labels bumped up
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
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
    parser = argparse.ArgumentParser()
    add_selection_method_args(parser)
    args = parser.parse_args()
    
    method, threshold, percentile = parse_selection_method_args(args)
    
    print(f"Processing model weights using method: {method}")
    if method == "percentile":
        print(f"Percentile threshold: {percentile} (top {100 - percentile:.2f}%)")
    else:
        print(f"Z-score threshold: {threshold}")
    
    model_sets = {name: get_safety_neuron_set(path, method=method, threshold=threshold, percentile=percentile) 
                 for name, path in FILES.items()}
    model_names = list(model_sets.keys())
    display_names = [NICE_NAMES.get(name, name) for name in model_names]

    n = len(model_names)
    overlap_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            set_i = model_sets[model_names[i]]
            set_j = model_sets[model_names[j]]
            
            if len(set_i) == 0:
                overlap_matrix[i, j] = 0
            else:
                intersection = len(set_i.intersection(set_j))
                overlap_matrix[i, j] = (intersection / len(set_i)) * 100

    df_overlap = pd.DataFrame(overlap_matrix, index=display_names, columns=display_names)
    
    # Increased figure size to accommodate the much larger text
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    # Using YlGnBu (Yellow-Green-Blue) for a sleek, academic look
    hm = sns.heatmap(
        df_overlap, 
        annot=True, 
        fmt=".1f", 
        cmap="YlGnBu", 
        vmin=0, 
        vmax=100, 
        square=True, 
        cbar_kws={'label': 'Overlap (%)'},
        annot_kws={"size": 16}, # Annotation text is now much larger
        ax=ax
    )
    
    # Ensure the colorbar label is also large
    ax.figure.axes[-1].yaxis.label.set_size(18)
    
    # Fix the unreadable text contrast manually for YlGnBu
    # YlGnBu: low is light (needs black text), high is dark (needs white text)
    for text in hm.texts:
        if float(text.get_text()) < 50.0:
            text.set_color("black")
        else:
            text.set_color("white")
    
    ax.set_ylabel("Source Model", weight='bold')
    ax.set_xlabel("Target Model", weight='bold')
    
    # Horizontal labels
    plt.xticks(rotation=0, ha='center')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    # Changed extension to .pdf
    plot_filename = f"{WHITEBOX_PLOTS_PATH}/sn_similarity_comparison_{method}.pdf"
    
    # Save with tight bounding box to prevent awkward white space
    plt.savefig(plot_filename, bbox_inches='tight', transparent=False)
    plt.show()

    print(f"Saved high-res plot to {plot_filename}")

    print("\nTransferability highlights:")
    for model in MODELS:
        compare_against = Model.QWEN
        # Using display names to index the dataframe now
        overlap_val = df_overlap.loc[NICE_NAMES.get(model.name, model.name), NICE_NAMES.get(compare_against.name, compare_against.name)]
        count = len(model_sets[model.name])
        print(f"{NICE_NAMES.get(model.name, model.name)}: {overlap_val:.1f}% of its {count} safety neurons overlap with {NICE_NAMES.get(compare_against.name, compare_against.name)}")