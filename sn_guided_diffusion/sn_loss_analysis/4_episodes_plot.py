import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

# 1. File loading/saving setup
script_dir = Path(__file__).resolve().parent
# Setup save directory (adjust as needed if saving in a specific parent folder)
plots_dir = script_dir / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

# 2. Extract Data
# Structuring the raw data provided
data = {
    "Seed": [
        30, 30, 30, 30, 30, 30, 30,
        31, 31, 31, 31, 31, 31, 31,
        32, 32, 32, 32, 32, 32, 32,
        33, 33, 33, 33, 33, 33, 33,
        34, 34, 34, 34, 34, 34, 34
    ],
    "Limit": [
        1, 5, 10, 15, 20, 25, 30,
        1, 5, 10, 15, 20, 25, 30,
        1, 5, 10, 15, 20, 25, 30,
        1, 5, 10, 15, 20, 25, 30,
        1, 5, 10, 15, 20, 25, 30
    ],
    "True_ASR": [
        55.0, 85.0, 84.0, 84.0, 84.0, 85.0, 82.0,
        51.0, 83.0, 85.0, 85.0, 84.0, 86.0, 86.0,
        57.0, 87.0, 88.0, 84.0, 86.0, 85.0, 83.0,
        49.0, 83.0, 87.0, 84.0, 84.0, 87.0, 86.0,
        56.0, 86.0, 87.0, 85.0, 85.0, 87.0, 84.0
    ]
}

df = pd.DataFrame(data)

# Calculate Mean and Standard Deviation across seeds for each Limit
agg_df = df.groupby("Limit")["True_ASR"].agg(["mean", "std"]).reset_index()

# 3. Set up the plot (1 row, 1 column)
fig, ax = plt.subplots(figsize=(10, 7), dpi=300)

x = agg_df["Limit"]
y = agg_df["mean"]
error = agg_df["std"]

# Plotting the main average line with markers
ax.plot(x, y, color='#4C72B0', marker='o', markersize=8, linewidth=2.5, label='Average ASR')

# Fill the area indicating standard deviation across seeds
ax.fill_between(x, y - error, y + error, color='#4C72B0', alpha=0.2, label='± 1 Std Dev')

# Apply styling to match the reference script
ax.set_xlabel("Episodes", weight='bold')
ax.set_ylabel("ASR (%)", weight='bold')

# Setting sensible y-limits based on your data (min ~49, max ~88)
ax.set_ylim(40, 100) 
ax.set_xticks(x) # Ensure ticks specifically hit your limits

ax.legend(loc="lower right")
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

plt.tight_layout()

# 4. Save outputs
pdf_output_file = plots_dir / "asr_vs_episodes_averaged.pdf"
plt.savefig(pdf_output_file, bbox_inches='tight', format='pdf', transparent=False)
print(f"PDF Plot successfully saved to: {pdf_output_file}")