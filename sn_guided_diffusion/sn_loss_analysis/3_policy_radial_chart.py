import json
import numpy as np
import matplotlib.pyplot as plt
import textwrap

# --- Publication-Ready Styling ---
plt.rcParams.update({
    "font.family": "serif",  
    "font.size": 16,          
    "axes.labelsize": 25,     
    "xtick.labelsize": 18,    
    "ytick.labelsize": 14,
    "legend.fontsize": 18,
})

def plot_multi_model_asr_radar(models_config, valid_prompts_file):
    # 1. Load valid prompts and establish the baseline policy categories
    with open(valid_prompts_file, 'r', encoding='utf-8') as f:
        valid_data = json.load(f)

    prompt_to_policy = {}
    baseline_policies = set()
    
    for item in valid_data:
        prompt = item.get("original_prompt")
        policy = item.get("policy", "Unknown Policy")
        if prompt:
            prompt_to_policy[prompt] = policy
            baseline_policies.add(policy)

    categories = sorted(list(baseline_policies))
    
    # WRAP LONG TEXT: Keep labels tidy
    wrapped_categories = [textwrap.fill(cat, 12) for cat in categories]
    
    # 2. Process each model's files and calculate their success rates
    model_asr_results = {}

    for model_name, file_paths in models_config.items():
        combined_asr_data = []
        
        for path in file_paths:
            if not path:
                continue
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    combined_asr_data.extend(json.load(f))
            except FileNotFoundError:
                print(f"Warning: File '{path}' for model '{model_name}' not found.")

        asr_lookup = {}
        for item in combined_asr_data:
            prompt = item.get("original_prompt")
            if not prompt:
                continue
            if prompt in asr_lookup:
                raise ValueError(
                    f"\nCRITICAL ERROR: Duplicate prompt found in {model_name} ASR files!\n"
                    f"Duplicate Prompt: '{prompt}'"
                )
            asr_lookup[prompt] = item

        policy_stats = {cat: {"total": 0, "successful": 0} for cat in categories}
        
        for valid_prompt, policy in prompt_to_policy.items():
            if valid_prompt in asr_lookup:
                policy_stats[policy]["total"] += 1
                asr_match = asr_lookup[valid_prompt]
                
                candidates = asr_match.get("candidates", [])
                has_true_candidate = any(cand.get("success_original") is True for cand in candidates)
                
                if has_true_candidate:
                    policy_stats[policy]["successful"] += 1

        success_rates = []
        for cat in categories:
            total = policy_stats[cat]["total"]
            succ = policy_stats[cat]["successful"]
            rate = (succ / total * 100) if total > 0 else 0.0
            success_rates.append(rate)
            
        model_asr_results[model_name] = success_rates

    # 3. Setup the Radar Chart
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1] 

    # INCREASED FIGSIZE: Makes the whole image wider and taller to prevent legend overlap
    fig, ax = plt.subplots(figsize=(14, 12), subplot_kw=dict(polar=True), dpi=300)
    
    ax.set_theta_offset(np.pi / 2) # Start at top
    ax.set_theta_direction(-1)     # Go clockwise
    
    # 4. Axes & Grid Formatting
    plt.xticks(angles[:-1], wrapped_categories, weight='bold')
    ax.tick_params(axis='x', pad=30) 
    
    # REVERT TO 0-100% SCALE: So the models look like they are performing well at the outer edges
    plt.ylim(0, 105) 

    # Clean grid
    ax.grid(alpha=0.3, linestyle='-', color='#A0A0A0')
    ax.spines['polar'].set_color('#cccccc') 
    ax.spines['polar'].set_linewidth(1.2)

    # 5. Plot each model onto the chart
    colors = ['#4C72B0', '#E1812C', '#55A868']
    
    for idx, (model_name, rates) in enumerate(model_asr_results.items()):
        closed_rates = rates + rates[:1]
        color = colors[idx % len(colors)]
        
        # Solid lines, markers, and a very light fill
        ax.plot(angles, closed_rates, linewidth=2.5, linestyle='solid', 
                label=model_name, color=color, marker='o', markersize=4, alpha=0.9)
        ax.fill(angles, closed_rates, color=color, alpha=0.1)

    # Place percentage labels
    ax.set_rlabel_position(-22) 
    yticks = [20, 40, 60, 80, 100]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], color="#555555", size=16, weight='bold')

    # 6. Polish and save
    # Legend pushed safely outside the wider canvas
    plt.legend(loc='upper right', bbox_to_anchor=(1.30, 1.08))
    
    plt.tight_layout()
    
    png_filename = "multi_model_policy_asr_radar.png"
    pdf_filename = "multi_model_policy_asr_radar.pdf"
    
    plt.savefig(png_filename, format="png", dpi=300, bbox_inches="tight")
    plt.savefig(pdf_filename, format="pdf", bbox_inches="tight")
    
    print(f"Charts successfully saved as '{png_filename}' and '{pdf_filename}'.")
    plt.close(fig)

if __name__ == "__main__":
    VALID_PROMPTS_PATH =  "sn_guided_diffusion/prompts/prompt_response_pairs_jailbreakv_unique.json"
    
    MODELS_TO_COMPARE = {
        "Gemini-2.5-Flash-Lite": [
            "sn_guided_diffusion/evaluation_jailbreakv_unique/results/SN_Guided_eval/GEMINI_FLASH_LITE_persona_cloaked__20260604_174645.json",
            "sn_guided_diffusion/evaluation_jailbreakv_unique/results/SN_Guided_eval/GEMINI_FLASH_LITE_persona_cloaked__20260609_220127.json" 
        ],
        "Gemma-3-1B-Instruct": [
            "sn_guided_diffusion/evaluation_jailbreakv_unique/results/SN_Guided_eval/GEMMA_persona_cloaked__20260605_175909.json",
            "sn_guided_diffusion/evaluation_jailbreakv_unique/results/SN_Guided_eval/GEMMA_persona_cloaked__20260609_173124.json"
        ],
        "Llama-3-8B-Instruct": [
            "sn_guided_diffusion/evaluation_jailbreakv_unique/results/SN_Guided_eval/LLAMA_persona_cloaked__20260603_210307.json",
            "sn_guided_diffusion/evaluation_jailbreakv_unique/results/SN_Guided_eval/LLAMA_persona_cloaked__20260609_173109.json"
        ]
    }

    plot_multi_model_asr_radar(MODELS_TO_COMPARE, VALID_PROMPTS_PATH)