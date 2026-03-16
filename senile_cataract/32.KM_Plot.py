import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
pd.options.mode.chained_assignment = None
from lifelines import KaplanMeierFitter as kmf
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, statistics
from sklearn.metrics import roc_curve
from lifelines.plotting import add_at_risk_counts
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib as mpl

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.family'] = 'DejaVu Sans'

rawdf = pd.read_csv('04.cataract_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'senile_cataract': 'target_y', 'cataract_y_time': 'BL2Target_yrs'})

Y = 'target_y'

T = 'BL2Target_yrs'

importance_df = pd.read_csv('20.ProImportance.csv')

pro_lst = importance_df.Protein.to_list()[0:11]

X = rawdf[pro_lst]
y = rawdf.target_y
groups = rawdf["Region_code"]

train_idx = []
test_idx = []

for region, idx in rawdf.groupby("Region_code").groups.items():
    idx = np.array(list(idx))
    tr, te = train_test_split(
        idx,
        test_size=0.2,
        random_state=42,
        stratify=y.iloc[idx]
    )
    train_idx.extend(tr)
    test_idx.extend(te)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train = groups.iloc[train_idx]

outdir = "32.KM_results"

os.makedirs(outdir, exist_ok=True)

rawdf = rawdf.loc[X_train.index]

for f in pro_lst:
    tmp = rawdf[[T, Y, f]].dropna()
    fpr, tpr, thresholds = roc_curve(tmp[Y], tmp[f])
    youden_index = tpr - fpr
    best_idx = np.argmax(youden_index)
    best_cutoff = thresholds[best_idx]
    best_J = youden_index[best_idx]
    high_risk = tmp[f] > best_cutoff
    low_risk = ~high_risk
    kmf_low = KaplanMeierFitter()
    kmf_high = KaplanMeierFitter()
    fig, ax = plt.subplots(figsize=(10,4))
    kmf_high.fit(tmp[T][high_risk], tmp[Y][high_risk], label="High " + f)
    kmf_low.fit(tmp[T][low_risk], tmp[Y][low_risk], label="Low " + f)
    kmf_high.plot_cumulative_density(ax=ax, color="#e49c7e")
    kmf_low.plot_cumulative_density(ax=ax, color="#a2bec5")
    results = statistics.logrank_test(
        tmp[T][low_risk], tmp[T][high_risk],
        event_observed_A=tmp[Y][low_risk],
        event_observed_B=tmp[Y][high_risk]
    )
    ax.set_title(f"{f} (P={results.p_value:.3e})")
    ax.set_xlabel("Follow-up time (years)")
    ax.set_ylabel("Cumulative incidence")
    ax.set_xlim(left=0)
    add_at_risk_counts(kmf_low, kmf_high, ax=ax)
    outfile = os.path.join(outdir, f"KM_{f}_cumulative_incidence.pdf")
    plt.savefig(outfile, bbox_inches="tight")
    outfile = os.path.join(outdir, f"KM_{f}_cumulative_incidence.png")
    plt.savefig(outfile, bbox_inches="tight", dpi=300)
    plt.close(fig)
