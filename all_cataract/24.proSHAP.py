import re
import sys
import numpy as np
import pandas as pd
from Utility.Training_Utilities import *
import lightgbm as lgb
import warnings
from tqdm import tqdm
pd.options.mode.chained_assignment = None  # default='warn'
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed
from collections import Counter
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.model_selection import LeaveOneGroupOut
import shap
import matplotlib.pyplot as plt

rawdf = pd.read_csv('04.cataract_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'cataract': 'target_y', 'cataract_y_time': 'BL2Target_yrs'})

pro_df = rawdf[['eid'] + rawdf.columns[103:3014].tolist()]
pro_f_lst = rawdf.columns[103:3014].tolist()
pro_dict = pd.DataFrame({"Pro_code": pro_f_lst, "Pro_definition": pro_f_lst})

cov_df = rawdf[['eid', 'Age_at_recruitment', 'Sex', 'Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption', 'Household_income', 'Edu_group', 'TD_group', 'Exercise_Frequency', 'Occupation_group', 'hypertension', 'hyperlipidemia', 'depression', 'diabetes']]

m1_f_lst = ['Age_at_recruitment_at_recruitment', 'Sex', 'Edu_group']
m2_f_lst = m1_f_lst + ['Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption',
                       'Household_income', 'TD_group', 'Exercise_Frequency', 'Occupation_group',
                       'hypertension', 'diabetes', 'depression', 'hyperlipidemia'
                       ]

target_df = rawdf[['eid', 'target_y', 'BL2Target_yrs']]
target_df.BL2Target_yrs.describe()

rawdf['stratify_col'] = rawdf['target_y'].astype(str) + '_' + rawdf['Region_code'].astype(str)
rawdf['in_cv_fold'] = -1
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=2025)

for fold, (_, val_idx) in enumerate(skf.split(rawdf, rawdf['stratify_col'])):
    rawdf.loc[val_idx, 'in_cv_fold'] = fold

rawdf.drop(columns=['stratify_col'], inplace=True)

mydf = rawdf

target = 'target_y'

fold_id_lst = list(set(mydf.Region_code))
fold_id_lst = [int(ele) for ele in fold_id_lst]
inner_cv_fold_lst = list(set(mydf.in_cv_fold))
inner_cv_fold_lst = [int(ele) for ele in inner_cv_fold_lst]

def normal_imp(mydict):
    mysum = sum(mydict.values())
    mykeys = mydict.keys()
    for key in mykeys:
        mydict[key] = mydict[key]/mysum
    return mydict

param_dist = {
    "n_estimators": list(range(100, 1001, 100)),
    "num_leaves": list(range(10, 101, 10)),
    "max_depth": list(range(3, 31, 3)),
    "subsample": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "colsample_bytree": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "learning_rate": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
}

model = lgb.LGBMClassifier(objective = 'binary', metric = 'auc', is_unbalance = True, random_state=2025, verbosity = -1, n_jobs=4)

proImportance = pd.read_csv('20.ProImportance.csv')
pro_lst = proImportance['Protein'].head(11).to_list()

X = rawdf[pro_lst]
y = rawdf.target_y
groups = mydf["Region_code"]

train_idx = []
test_idx = []

for region, idx in mydf.groupby("Region_code").groups.items():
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

logo = LeaveOneGroupOut()

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=100,
    scoring="roc_auc",
    random_state=2025,
    cv=logo,
    n_jobs=25
)

random_search.fit(X_train, y_train, groups=groups_train)

my_lgb = random_search.best_estimator_

explainer = shap.Explainer(my_lgb, X_train)
X_test_aligned = X_test[X_train.columns]
shap_values = explainer(X_test, check_additivity=False)

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib as mpl

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.family'] = 'DejaVu Sans'

plt.figure(figsize=(12,8))
shap.summary_plot(shap_values, X_test_aligned, plot_type="dot", show=False)
plt.tight_layout()
plt.savefig("24.pro_shap_beeswarm.pdf", dpi=300)
plt.savefig("24.pro_shap_beeswarm.png", dpi=300)
plt.close()
