import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 設定學術風格繪圖參數
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'sans-serif'

# 1. 資料讀取 (Data Loading)
def load_data():
    files = {
        'sec': 'security.csv',
        'sec_mean': 'security_mean.csv',
        'rob': 'robustness.csv',
        'keysens': 'keysens.csv',
        'keysens_mean': 'keysens_mean.csv'
    }
    data = {}
    for key, filename in files.items():
        try:
            data[key] = pd.read_csv(filename)
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    return data

dfs = load_data()

# 準備畫布 (Canvas Setup)
fig = plt.figure(figsize=(20, 18))
gs = fig.add_gridspec(3, 2)

# --- 圖表 1: 安全性分佈比較 (Boxplot: Entropy Stability) ---
ax1 = fig.add_subplot(gs[0, 0])
sns.boxplot(data=dfs['sec'], x='spe_mode', y='Entropy', hue='block_size', 
            palette="Blues", ax=ax1, showfliers=False) # 隱藏極端值以便觀察分佈主體
ax1.set_title('(A) Entropy Stability Distribution: 3px vs 4px', fontweight='bold')
ax1.set_ylim(7.0, 8.05) # 聚焦在理想值 8.0 附近
ax1.axhline(8.0, color='r', linestyle='--', alpha=0.5, label='Ideal (8.0)')
ax1.legend(loc='lower right', title='Block Size')

# --- 圖表 2: 演算法組合熱力圖 (Heatmap: Key vs Perm on NPCR) ---
ax2 = fig.add_subplot(gs[0, 1])
# 使用 keysens_mean 觀察平均 NPCR
pivot_npcr = dfs['keysens_mean'].pivot_table(
    index='key_kind', 
    columns='perm_kind', 
    values='keysens_npcr',
    aggfunc='mean'
)
sns.heatmap(pivot_npcr, annot=True, fmt=".2f", cmap="viridis", ax=ax2, cbar_kws={'label': 'NPCR (%)'})
ax2.set_title('(B) Key Sensitivity (NPCR) Heatmap', fontweight='bold')

# --- 圖表 3: 強健性趨勢分析 (Line Plot: Robustness) ---
# 由於 FacetGrid 難以嵌入 subplot，我們這裡選取特定攻擊做展示，或另外獨立繪製
# 這裡我們選擇展示 "Salt & Pepper Noise" 的影響，這是最常見的測試
ax3 = fig.add_subplot(gs[1, :])
rob_data = dfs['rob'][dfs['rob']['disturb'].isin(['saltpepper', 'crop'])]

sns.lineplot(data=rob_data, x='param', y='psnr', hue='spe_mode', style='disturb', 
             markers=True, dashes=False, palette="deep", ax=ax3, ci=95)
ax3.set_title('(C) Robustness Analysis: PSNR Degradation under Attacks', fontweight='bold')
ax3.set_ylabel('PSNR (dB)')
ax3.set_xlabel('Attack Intensity (Param)')

# --- 圖表 4: 權衡分析散點圖 (Scatter: Correlation vs Entropy) ---
ax4 = fig.add_subplot(gs[2, 0])
sns.scatterplot(data=dfs['sec'], x='Entropy', y='Corr_H', hue='spe_mode', 
                style='key_kind', alpha=0.7, ax=ax4, s=60)
ax4.set_title('(D) Security Trade-off: Entropy vs Horizontal Correlation', fontweight='bold')
ax4.invert_yaxis() # 相關性越低越好，反轉軸向符合直覺（右上角為最佳）
ax4.set_xlabel('Entropy (Higher is better)')
ax4.set_ylabel('Horizontal Correlation (Lower is better)')

# --- 圖表 5: 綜合性能比較 (Bar Plot: Overall NPCR by Mode) ---
ax5 = fig.add_subplot(gs[2, 1])
sns.barplot(data=dfs['keysens'], x='key_kind', y='keysens_npcr', hue='spe_mode', 
            palette="Set2", ax=ax5, capsize=.1)
ax5.set_title('(E) Overall Sensitivity (NPCR) by Key Algorithm', fontweight='bold')
ax5.set_ylim(85, 100) # 聚焦高分區段
ax5.axhline(99.6, color='r', linestyle='--', alpha=0.5, label='Ideal (99.6%)')

plt.tight_layout()
plt.savefig('multimedia_security_analysis.png', dpi=300)

# ---------------------------------------------------------
# 3. 數據洞察計算 (Statistical Insights Calculation)
# ---------------------------------------------------------
print("=== PROFESSOR'S ANALYSIS REPORT ===")

# Insight 1: Best Combination
best_combo = dfs['keysens_mean'].sort_values('keysens_npcr', ascending=False).iloc[0]
print(f"\n[1] Best Algorithm Combination (Based on NPCR):")
print(f"    Mode: {best_combo['spe_mode']}, Key: {best_combo['key_kind']}, Perm: {best_combo['perm_kind']}")
print(f"    NPCR: {best_combo['keysens_npcr']:.4f}%")

# Insight 2: 3px vs 4px Stats
mode_comparison = dfs['sec'].groupby('spe_mode')[['Entropy', 'Corr_H']].mean()
print(f"\n[2] Mode Comparison (Security Averages):")
print(mode_comparison)

# Insight 3: Robustness Drop
# 計算 SaltPepper 攻擊下，參數從 0.01 到 0.1 的 PSNR 下降幅度
sp_data = dfs['rob'][dfs['rob']['disturb'] == 'saltpepper']
drop_stats = sp_data.groupby(['spe_mode', 'param'])['psnr'].mean().unstack()
if 0.01 in drop_stats.columns and 0.05 in drop_stats.columns:
    drop_stats['decay'] = drop_stats[0.01] - drop_stats[0.05]
    print(f"\n[3] Robustness Decay (SaltPepper 0.01 -> 0.05):")
    print(drop_stats['decay'])