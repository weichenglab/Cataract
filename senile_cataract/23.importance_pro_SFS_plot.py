import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib as mpl

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.family'] = 'DejaVu Sans'

feat_imp = pd.read_csv("20.ProImportance.csv")
auc_delong = pd.read_csv("22.ProSFS_delong.csv")

df = pd.merge(feat_imp, auc_delong, left_on='Protein', right_on='Protein')
df = df.sort_values('TotalGain_cv', ascending=False)

fig, ax1 = plt.subplots(figsize=(12,6))

sns.barplot(x='Protein', y='TotalGain_cv', data=df, ax=ax1, color='#9cc2cb')
ax1.set_ylabel('Feature Importance', color='black')
ax1.tick_params(axis='y', labelcolor='black')
ax1.set_xticklabels(df['Protein'], rotation=45, ha='right')

ax2 = ax1.twinx()
ax2.set_ylabel('AUC (DeLong)', color='black')
ax2.tick_params(axis='y', labelcolor='black')
ax2.set_ylim(0.55, 0.9)

features = df['Protein']
auc = df['AUC_mean']

ax2.plot(features[:12], auc[:12], color='#e49c7e', marker='o', linewidth=2)

ax2.plot(features[11:], auc[11:], color='#d0dbdc', marker='o', linewidth=2)

plt.title("")
plt.tight_layout()

plt.savefig("23.pro_importance_auc.pdf")
plt.close()
