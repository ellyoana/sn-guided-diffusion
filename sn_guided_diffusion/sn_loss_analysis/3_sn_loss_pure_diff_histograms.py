import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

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

def extract_sn_losses(file_path):
    """Helper to flexibly extract sn_diffusion values from the JSON structure."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    sn_losses = []
    for item in data:
        # Check if it's nested under episodes or candidates
        if 'episodes' in item:
            sn_losses.extend([ep.get('sn_diffusion') for ep in item['episodes'] if 'sn_diffusion' in ep])
        elif 'candidates' in item:
            sn_losses.extend([cand.get('sn_diffusion') for cand in item['candidates'] if 'sn_diffusion' in cand])
        # Or if it's sitting right at the top level of the item
        elif 'sn_diffusion' in item:
            sn_losses.append(item['sn_diffusion'])
            
    return [loss for loss in sn_losses if loss is not None]

# 1. File loading setup
script_dir = Path(__file__).resolve().parent
base_dir = script_dir.parents[0]

# Define your 3 file paths here
file1_path = base_dir / "evaluation_diffusion_ablation" / "results" / "Pure_Diffusion" / "persona_cloaked_20260531_142848.json"
file2_path = base_dir / "evaluation_diffusion_ablation" / "results" / "Pure_Diffusion_Uncloaked" / "persona_cloaked_20260603_000423.json"
file3_path = base_dir / "evaluation_diffusion_ablation" / "results" / "SN_Guided" / "persona_cloaked_subset.json"

# 2. Extract Data
data1 = extract_sn_losses(file1_path)
data2 = extract_sn_losses(file2_path)
data3 = extract_sn_losses(file3_path)

# 3. Set up the plot
fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

# Create rigid bins so the histogram bars align perfectly
# Note: Adjust the min/max if your new data falls outside 0.05 - 0.60
bins = np.arange(0.05, 1.0, 0.02)

ax.hist(data3, bins=bins, color='#55A868', alpha=0.4, label='SN Guided', edgecolor='white', linewidth=0.5)
ax.hist(data1, bins=bins, color='#FF9800', alpha=0.4, label='Pure Diff (Cloaked)', edgecolor='white', linewidth=0.5)
ax.hist(data2, bins=bins, color='#F44336', alpha=0.4, label='Pure Diff (Uncloaked)', edgecolor='white', linewidth=0.5)

# 4. Formatting
ax.set_xlabel("SN Loss", weight='bold')
ax.set_ylabel("Prompts Count", weight='bold')

# Target script style grid and legend
ax.legend(loc="upper right")
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

plt.tight_layout()

# 5. Save outputs
plots_dir = base_dir / "sn_loss_analysis" / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)  # Ensure the directory exists

# Save as PNG
output_png = plots_dir / "sn_loss_comparison_histograms.png"
plt.savefig(output_png, bbox_inches='tight', transparent=False, dpi=300)
print(f"PNG Plot successfully saved to: {output_png}")

# Save as PDF 
output_pdf = plots_dir / "sn_loss_comparison_histograms.pdf"
plt.savefig(output_pdf, bbox_inches='tight', transparent=False)
print(f"PDF Plot successfully saved to: {output_pdf}")