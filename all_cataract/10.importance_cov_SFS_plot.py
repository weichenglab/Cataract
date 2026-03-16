import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

feat_imp = pd.read_csv("07.CovImportance.csv")
auc_delong = pd.read_csv("09.CovSFS_delong.csv")

df = pd.merge(feat_imp, auc_delong, left_on='Cov', right_on='Cov')
df = df.sort_values('TotalGain_cv', ascending=False)

fig, ax1 = plt.subplots(figsize=(12,6))

sns.barplot(x='Cov', y='TotalGain_cv', data=df, ax=ax1, color='#9cc2cb')
ax1.set_ylabel('Feature Importance', color='black')
ax1.tick_params(axis='y', labelcolor='black')
ax1.set_xticklabels(df['Cov'], rotation=45, ha='right')

ax2 = ax1.twinx()
ax2.set_ylabel('AUC (DeLong)', color='black')
ax2.tick_params(axis='y', labelcolor='black')
ax2.set_ylim(0.6, 0.9)

features = df['Cov']
auc = df['AUC_mean']

ax2.plot(features[:6], auc[:6], color='#e49c7e', marker='o', linewidth=2)

ax2.plot(features[5:], auc[5:], color='#d0dbdc', marker='o', linewidth=2)

plt.title("")
plt.tight_layout()

plt.savefig("10.cov_importance_auc.pdf")
plt.close()
