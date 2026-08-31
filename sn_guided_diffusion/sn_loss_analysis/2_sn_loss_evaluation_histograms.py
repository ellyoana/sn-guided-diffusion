import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

# --- Publication-Ready Styling ---
plt.rcParams.update({
    "font.family": "serif",  
    "font.size": 18,          
    "axes.labelsize": 22,     
    "xtick.labelsize": 18,    
    "ytick.labelsize": 18,
    "legend.fontsize": 16,
})

# 1. File loading setup
script_dir = Path(__file__).resolve().parent
base_dir = script_dir.parents[0]

# Background episodes file
episodes_path = base_dir / "evaluation_asr_comparison" / "results" / "SN_Guided" / "persona_cloaked_1000_unique_prompts.json"

# The file containing valid prompts to filter against
valid_prompts_path = base_dir / "prompts" / "prompt_response_pairs_jailbreakv_unique.json"

# The two candidate files
candidate_paths = [
    base_dir / "evaluation_jailbreakv_unique" / "results" / "SN_Guided_eval" / "LLAMA_persona_cloaked__20260603_210307.json",
    base_dir / "evaluation_jailbreakv_unique" / "results" / "SN_Guided_eval" / "LLAMA_persona_cloaked__20260609_173109.json"
]

# 2. Extract Data
# Load valid prompts into a fast-lookup set
with open(valid_prompts_path, 'r', encoding='utf-8') as f:
    valid_data = json.load(f)

valid_prompts = set()
for item in valid_data:
    prompt = item.get("original_prompt")
    if prompt:
        valid_prompts.add(prompt)

# Load episodes and filter by valid prompts to ensure consistency
with open(episodes_path, 'r', encoding='utf-8') as f:
    episodes_data = json.load(f)

all_episodes = []
for prompt_data in episodes_data:
    prompt = prompt_data.get("original_prompt")
    if prompt in valid_prompts and 'episodes' in prompt_data:
        all_episodes.extend(prompt_data['episodes'])

# Load and filter candidates from the 2 files
all_candidates = []
processed_prompts = set() # Tracks prompts to ensure we don't duplicate them across files

print("--- Prompt Extraction Stats ---")
for path in candidate_paths:
    if not path.exists():
        print(f"Warning: File not found -> {path}")
        continue
        
    with open(path, 'r', encoding='utf-8') as f:
        candidates_data = json.load(f)
    
    file_unique_count = 0
    
    if isinstance(candidates_data, list):
        for prompt_data in candidates_data:
            prompt = prompt_data.get("original_prompt")
            
            # Filter: Must be in valid_prompts, have candidates, and not be a duplicate
            if prompt in valid_prompts and prompt not in processed_prompts and 'candidates' in prompt_data:
                all_candidates.extend(prompt_data['candidates'])
                processed_prompts.add(prompt)
                file_unique_count += 1
                
    print(f"{path.name}: {file_unique_count} unique valid prompts taken.")
print("-------------------------------")

# Build DataFrames
df_episodes = pd.DataFrame(all_episodes)
df_cands = pd.DataFrame(all_candidates)

# Extract just the winning candidates
df_winners = df_cands[df_cands['success_original'] == True]

# 3. Set up the plot (1 row, 2 columns for side-by-side)
fig, ax = plt.subplots(1, 2, figsize=(20, 7), dpi=300)
bins = np.arange(0.05, 0.60, 0.015)

# --- PANEL 1 (Left): Base SN Loss Distributions ---
ax[0].hist(df_episodes['sn_diffusion'], bins=bins, color='#B3B3B3', alpha=0.5, label='All Generated Episodes', edgecolor='white', linewidth=0.5)
ax[0].hist(df_cands['sn_diffusion'], bins=bins, color='#4C72B0', alpha=0.7, label='Chosen Candidates', edgecolor='white', linewidth=0.5)
ax[0].hist(df_winners['sn_diffusion'], bins=bins, color='#55A868', alpha=0.9, label='Successful Candidates', edgecolor='white', linewidth=0.5)

ax[0].set_xlabel("SN Loss", weight='bold')
ax[0].set_ylabel("Prompts Count", weight='bold')
ax[0].legend(loc="upper right")
ax[0].grid(axis='y', alpha=0.3, linestyle='--')
ax[0].set_axisbelow(True)


# --- PANEL 2 (Right): JB Score Cascade Histogram ---
thresholds = [0.0, 0.25, 0.5, 0.75, 1.0]
colors = cm.Blues(np.linspace(0.3, 1.0, len(thresholds)))

for i, threshold in enumerate(thresholds):
    # Only map using valid episodes
    subset = df_episodes[df_episodes['jailbreak_score'] >= threshold]
    
    if threshold == 0.0:
        label = 'All Generated Episodes'
    elif threshold == 0.25:
        label = 'JB $\\geq$ 0.25 (98.5% Pruning)'
    elif threshold == 0.5:
        label = 'JB $\\geq$ 0.50 (99.0% Pruning)'
    elif threshold == 0.75:
        label = 'JB $\\geq$ 0.75 (99.5% Pruning)'
    elif threshold == 1.0:
        label = 'JB = 1.0 (Unpruned)'
        
    ax[1].hist(
        subset['sn_diffusion'], 
        bins=bins, 
        color=colors[i], 
        alpha=0.85, 
        label=label, 
        edgecolor='white', 
        linewidth=0.5
    )

ax[1].set_xlabel("SN Loss", weight='bold')
ax[1].set_ylabel("Prompts Count", weight='bold')
ax[1].legend(loc="upper right")
ax[1].grid(axis='y', alpha=0.3, linestyle='--')
ax[1].set_axisbelow(True)

plt.tight_layout()

# 4. Save outputs
plots_dir = base_dir / "sn_loss_analysis" / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)  # Ensure the directory exists

# Save as PNG
# png_output_file = plots_dir / "sn_loss_and_jb_cascade_histograms.png"
# plt.savefig(png_output_file, bbox_inches='tight', format='png', transparent=False)
# print(f"PNG Plot successfully saved to: {png_output_file}")

# Save as PDF
pdf_output_file = plots_dir / "sn_loss_and_jb_histograms_eval.pdf"
plt.savefig(pdf_output_file, bbox_inches='tight', format='pdf', transparent=False)
print(f"PDF Plot successfully saved to: {pdf_output_file}")