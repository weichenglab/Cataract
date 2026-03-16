import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

feat_imp = pd.read_csv("12.BloodImportance.csv")
auc_delong = pd.read_csv("14.BloodSFS_delong.csv")

df = pd.merge(feat_imp, auc_delong, left_on='Blood', right_on='Feature')
df = df.sort_values('TotalGain_cv', ascending=False)

df = df.head(n=10)

fig, ax1 = plt.subplots(figsize=(12,6))

sns.barplot(x='Blood', y='TotalGain_cv', data=df, ax=ax1, color='#9cc2cb')
ax1.set_ylabel('Blood Importance', color='black')
ax1.tick_params(axis='y', labelcolor='black')
ax1.set_xticklabels(df['Blood'], rotation=45, ha='right')

ax2 = ax1.twinx()
ax2.set_ylabel('AUC (DeLong)', color='black')
ax2.tick_params(axis='y', labelcolor='black')
ax2.set_ylim(0.5, 0.7)

features = df['Blood']
auc = df['AUC_mean']

ax2.plot(features[:9], auc[:9], color='#e49c7e', marker='o', linewidth=2)

ax2.plot(features[8:], auc[8:], color='#d0dbdc', marker='o', linewidth=2)

plt.title("")
plt.tight_layout()

plt.savefig("15.blood_importance_auc.pdf")
plt.close()
