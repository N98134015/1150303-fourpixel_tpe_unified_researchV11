import pandas as pd

# 讀取數據
df_sec = pd.read_csv('security.csv')

# 分組計算平均 Entropy
entropy_stats = df_sec.groupby('spe_mode')['Entropy'].agg(['mean', 'min', 'max', 'std'])

print("=== Entropy 數據查核 (Higher is Better) ===")
print(entropy_stats)

# 檢查一下 Correlation (以防混淆)
corr_stats = df_sec.groupby('spe_mode')['Corr_H'].agg(['mean'])
print("\n=== Correlation 數據查核 (Lower is Better) ===")
print(corr_stats)

# 簡易判斷
mean_3px = entropy_stats.loc['3px', 'mean']
mean_4px = entropy_stats.loc['4px', 'mean']

print(f"\n[結論] 3px 平均: {mean_3px:.4f} vs 4px 平均: {mean_4px:.4f}")
if mean_4px > mean_3px:
    print("-> 數據證實：4px 的 Entropy 數值確實「高於」3px (4px 較優)。")
else:
    print("-> 數據顯示：3px 高於 4px。")