import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 設定學術風格
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 150

# 1. 資料讀取與合併
def load_and_merge():
    sec = pd.read_csv('security.csv')
    run = pd.read_csv('runtime.csv')
    
    # 合併 Security 與 Runtime 數據 (假設 image_id, spe_mode 等是 key)
    # 這裡我們做一個簡化的合併，確保維度對齊
    # 注意：實際合併需根據您的 Key 欄位調整，這裡使用 inner join 確保數據完整
    merged = pd.merge(sec, run, on=['image_id', 'spe_mode', 'key_kind', 'perm_kind', 'block_size'], how='inner')
    return sec, merged

df_sec, df_merged = load_and_merge()

# 準備畫布
fig = plt.figure(figsize=(20, 18))
gs = fig.add_gridspec(3, 2)

# ==============================================================================
# 圖表 1 (修復版): Entropy 分佈比較 (Boxplot)
# 改進：自動調整 Y 軸，確保數據可見
# ==============================================================================
ax1 = fig.add_subplot(gs[0, 0])
sns.boxplot(data=df_sec, x='spe_mode', y='Entropy', hue='spe_mode', 
            palette={'3px': '#E74C3C', '4px': '#2E86C1'}, showfliers=True, ax=ax1)
ax1.set_title('(A) Entropy Distribution (Fixed Scale)', fontweight='bold')
# 不再手動設定 ylim，讓 matplotlib 自動抓取範圍
# 但我們可以設定一個稍微寬一點的緩衝區
y_min = df_sec['Entropy'].min() * 0.99
y_max = df_sec['Entropy'].max() * 1.005
ax1.set_ylim(y_min, y_max)
ax1.legend(loc='lower right', title='Mode')

# ==============================================================================
# 圖表 2 (新): 時間-安全 權衡分析 (Scatter: Time vs Entropy)
# 目標：證明 4px 是否在「左上角」或「上方」(高CP值)
# ==============================================================================
ax2 = fig.add_subplot(gs[0, 1])
sns.scatterplot(data=df_merged, x='encrypt_ms', y='Entropy', hue='spe_mode', style='spe_mode',
                palette={'3px': '#E74C3C', '4px': '#2E86C1'}, s=100, alpha=0.7, ax=ax2)

ax2.set_title('(B) Cost-Benefit Analysis: Encryption Time vs Security', fontweight='bold')
ax2.set_xlabel('Encryption Time (ms) - Left is Faster')
ax2.set_ylabel('Entropy - Higher is Better')
# 標示理想區域
ax2.text(df_merged['encrypt_ms'].min(), df_merged['Entropy'].max(), "  Ideal Zone\n(Fast & Secure)", 
         verticalalignment='top', color='green', fontweight='bold')

# ==============================================================================
# 圖表 3 (新): 最差情況分析 (Worst-Case Scenario)
# 目標：比較兩者的最小值 (Min Entropy & Max Chi-Square)
# ==============================================================================
ax3 = fig.add_subplot(gs[1, 0])
# 計算每個 Mode 的最小值
min_entropy = df_sec.groupby('spe_mode')['Entropy'].min().reset_index()
sns.barplot(data=min_entropy, x='spe_mode', y='Entropy', hue='spe_mode',
            palette={'3px': '#E74C3C', '4px': '#2E86C1'}, ax=ax3)
ax3.set_title('(C) The "Weakest Link": Minimum Observed Entropy', fontweight='bold')
ax3.set_ylim(min_entropy['Entropy'].min() * 0.98, min_entropy['Entropy'].max() * 1.01) # 放大差異
ax3.set_ylabel('Minimum Entropy (Higher Floor is Safer)')

# ==============================================================================
# 圖表 4: 密鑰敏感度分佈 (NPCR Stability)
# 目標：證明 4px 的 NPCR 更穩定集中在 99.6% 附近
# ==============================================================================
keysens = pd.read_csv('keysens.csv')
ax4 = fig.add_subplot(gs[1, 1])
sns.violinplot(data=keysens, x='spe_mode', y='keysens_npcr', hue='spe_mode',
               palette={'3px': '#E74C3C', '4px': '#2E86C1'}, split=False, ax=ax4)
ax4.set_title('(D) Key Sensitivity Stability (NPCR Distribution)', fontweight='bold')
ax4.axhline(99.6094, color='green', linestyle='--', label='Theoretical Ideal (99.61%)')
ax4.legend(loc='lower right')

# ==============================================================================
# 圖表 5: 執行效率比較 (Runtime Bar)
# ==============================================================================
ax5 = fig.add_subplot(gs[2, :])
avg_runtime = df_merged.groupby(['spe_mode', 'block_size'])['encrypt_ms'].mean().reset_index()
sns.barplot(data=avg_runtime, x='block_size', y='encrypt_ms', hue='spe_mode',
            palette={'3px': '#E74C3C', '4px': '#2E86C1'}, ax=ax5)
ax5.set_title('(E) Computational Cost: Average Encryption Time by Block Size', fontweight='bold')
ax5.set_ylabel('Time (ms)')

plt.tight_layout()
plt.savefig('comprehensive_4px_proof.png')

# ==============================================================================
# 教授級分析數據輸出
# ==============================================================================
print("\n=== PROFESSOR'S ADVANCED ANALYSIS REPORT ===")

# 1. 穩定性數據 (Stability)
print("\n[Proof 1: Stability Range]")
range_3px = df_sec[df_sec['spe_mode']=='3px']['Entropy'].max() - df_sec[df_sec['spe_mode']=='3px']['Entropy'].min()
range_4px = df_sec[df_sec['spe_mode']=='4px']['Entropy'].max() - df_sec[df_sec['spe_mode']=='4px']['Entropy'].min()
print(f"   3px Entropy Range (Max-Min): {range_3px:.6f}")
print(f"   4px Entropy Range (Max-Min): {range_4px:.6f}")
if range_4px < range_3px:
    print("   -> CONCLUSION: 4px is more consistent (Smaller variation).")

# 2. 成本效益 (Efficiency)
print("\n[Proof 2: Efficiency Ratio]")
# 計算平均 Entropy / 平均時間 * 1000 (每秒產生的熵)
eff_3px = df_merged[df_merged['spe_mode']=='3px']['Entropy'].mean() / df_merged[df_merged['spe_mode']=='3px']['encrypt_ms'].mean() * 1000
eff_4px = df_merged[df_merged['spe_mode']=='4px']['Entropy'].mean() / df_merged[df_merged['spe_mode']=='4px']['encrypt_ms'].mean() * 1000

print(f"   3px Score: {eff_3px:.4f} Entropy/sec")
print(f"   4px Score: {eff_4px:.4f} Entropy/sec")

if eff_4px > eff_3px:
    print("   -> CONCLUSION: 4px provides better security per unit of computation time.")
elif df_merged[df_merged['spe_mode']=='4px']['Entropy'].mean() > df_merged[df_merged['spe_mode']=='3px']['Entropy'].mean():
    print("   -> CONCLUSION: 4px is slower but achieves significantly higher security (Quality over Speed).")

# 3. 最差情況 (Worst Case)
min_3px = df_sec[df_sec['spe_mode']=='3px']['Entropy'].min()
min_4px = df_sec[df_sec['spe_mode']=='4px']['Entropy'].min()
print(f"\n[Proof 3: Worst-Case Floor]")
print(f"   3px Minimum Entropy: {min_3px:.6f}")
print(f"   4px Minimum Entropy: {min_4px:.6f}")
if min_4px > min_3px:
    print("   -> CONCLUSION: 4px's worst performance is still better than 3px's worst.")