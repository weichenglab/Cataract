import sys
import numpy as np
import pandas as pd
from Utility.Training_Utilities import *
from Utility.DelongTest import delong_roc_test
from lightgbm import LGBMClassifier
import lightgbm as lgb
import scipy.stats as stats
pd.options.mode.chained_assignment = None  # default='warn'
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.model_selection import LeaveOneGroupOut

rawdf = pd.read_csv('04.cataract_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'other_cataract': 'target_y', 'other_cataract_y_time': 'BL2Target_yrs'})

rawdf.loc[(rawdf['target_y'] == 1) & (rawdf['BL2Target_yrs'] > 10), 'target_y'] = False

pro_df = rawdf[['eid'] + rawdf.columns[103:3014].tolist()]
pro_f_lst = rawdf.columns[103:3014].tolist()
pro_dict = df_pro = pd.DataFrame({"Pro_code": pro_f_lst, "Pro_definition": pro_f_lst})

cov_df = rawdf[['eid', 'Age_at_recruitment', 'Sex', 'Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption', 'Household_income', 'Edu_group', 'TD_group', 'Exercise_Frequency', 'Occupation_group', 'hypertension', 'hyperlipidemia', 'depression', 'diabetes']]

m1_f_lst = ['Age_at_recruitment', 'Sex', 'Edu_group']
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

cov_f_lst = ['Age_at_recruitment', 'Occupation_group', 'diabetes', 'Household_income', 'Sex']

blood_lst = ['HbA1c', 'Oestradiol', 'Cystatin_C', 'Testosterone', 'IGF_1', 'clinical_SHBG', 'Creatinine', 'Albumin']

target_df = rawdf[['eid', 'target_y', 'BL2Target_yrs']]
target_df.BL2Target_yrs.describe()

rawdf['stratify_col'] = rawdf['target_y'].astype(str) + '_' + rawdf['Region_code'].astype(str)
rawdf['in_cv_fold'] = -1
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2025)

for fold, (_, val_idx) in enumerate(skf.split(rawdf, rawdf['stratify_col'])):
    rawdf.loc[val_idx, 'in_cv_fold'] = fold

rawdf.drop(columns=['stratify_col'], inplace=True)

mydf = rawdf

fold_id_lst = list(set(mydf.Region_code))
fold_id_lst = [int(ele) for ele in fold_id_lst]
inner_cv_fold_lst = list(set(mydf.in_cv_fold))
inner_cv_fold_lst = [int(ele) for ele in inner_cv_fold_lst]

param_dist = {
    "n_estimators": list(range(100, 1001, 100)),
    "num_leaves": list(range(10, 101, 10)),
    "max_depth": list(range(3, 31, 3)),
    "subsample": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "colsample_bytree": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "learning_rate": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
}

model = lgb.LGBMClassifier(objective = 'binary', metric = 'auc', is_unbalance = True, verbosity = -1, random_state=2025, n_jobs=4)

importance_df = pd.read_csv('20.ProImportance.csv')

pro_f_lst = importance_df.head(6).Protein.to_list()

X = rawdf[pro_f_lst + cov_f_lst  + blood_lst]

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

cov_train,cov_test = X_train[cov_f_lst], X_test[cov_f_lst]

pro_train,pro_test = X_train[pro_f_lst], X_test[pro_f_lst]

procov_train,procov_test = X_train[pro_f_lst+cov_f_lst], X_test[pro_f_lst+cov_f_lst]

blood_train,blood_test = X_train[blood_lst], X_test[blood_lst]

problood_train,problood_test = X_train[pro_f_lst + blood_lst], X_test[pro_f_lst + blood_lst]

procovblood_train,procovblood_test = X_train[pro_f_lst+cov_f_lst+blood_lst], X_test[pro_f_lst+cov_f_lst+blood_lst]

random_search.fit(cov_train, y_train, groups=groups_train)
my_lgb_cov = random_search.best_estimator_
cov_pred = my_lgb_cov.predict_proba(cov_test)[:, 1].tolist()

random_search.fit(pro_train, y_train, groups=groups_train)
my_lgb_pro = random_search.best_estimator_
pro_pred = my_lgb_pro.predict_proba(pro_test)[:, 1].tolist()

random_search.fit(procov_train, y_train, groups=groups_train)
my_lgb_procov = random_search.best_estimator_
procov_pred = my_lgb_procov.predict_proba(procov_test)[:, 1].tolist()

random_search.fit(blood_train, y_train, groups=groups_train)
my_lgb_blood = random_search.best_estimator_
blood_pred = my_lgb_blood.predict_proba(blood_test)[:, 1].tolist()

random_search.fit(problood_train, y_train, groups=groups_train)
my_lgb_problood = random_search.best_estimator_
problood_pred = my_lgb_problood.predict_proba(problood_test)[:, 1].tolist()

random_search.fit(procovblood_train, y_train, groups=groups_train)
my_lgb_procovblood = random_search.best_estimator_
procovblood_pred = my_lgb_procovblood.predict_proba(procovblood_test)[:, 1].tolist()

pred_df = pd.DataFrame({'eid':rawdf.loc[X_test.index].eid.tolist(), 
                        'target_y':rawdf.loc[X_test.index].target_y.tolist(),
                        'y_pred_cov':cov_pred, 'y_pred_pro':pro_pred, 'y_pred_procov':procov_pred,
                        'y_pred_blood':blood_pred, 'y_pred_problood':problood_pred,
                        'y_pred_procovblood':procovblood_pred
                        })

pred_df = pd.merge(pred_df, mydf[['eid', 'Region_code', 'in_cv_fold']], how = 'left', on = 'eid')

pred_df.to_csv('27.ML_result.csv')

#import matplotlib.pyplot as plt
#from sklearn.metrics import roc_curve, roc_auc_score
#
#plt.figure(figsize=(6,6))
#model_cols = ['y_pred_cov', 'y_pred_pro', 'y_pred_procov', 'y_pred_blood', 'y_pred_problood', 'y_pred_procovblood']
#
#for col in model_cols:
#    fpr, tpr, _ = roc_curve(pred_df['target_y'], pred_df[col])
#    auc = roc_auc_score(pred_df['target_y'], pred_df[col])
#    plt.plot(fpr, tpr, lw=2, label=f'{col} (AUC={auc:.3f})')
#
#plt.plot([0,1], [0,1], 'k--', lw=1)
#plt.xlabel('False Positive Rate')
#plt.ylabel('True Positive Rate')
#plt.title('ROC Curves (All Models)')
#plt.legend()
#plt.grid(True)
#plt.savefig('27.10_years_ML_ROC_curves.pdf', bbox_inches='tight')

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib as mpl

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['font.family'] = 'DejaVu Sans'

plt.figure(figsize=(6,6))

model_cols = ['y_pred_cov', 'y_pred_pro', 'y_pred_procov', 'y_pred_blood', 'y_pred_problood', 'y_pred_procovblood']

for col in model_cols:
    fpr, tpr, _ = roc_curve(pred_df['target_y'], pred_df[col])
    auc = roc_auc_score(pred_df['target_y'], pred_df[col])
    plt.plot(fpr, tpr, lw=2, label=f'{col} (AUC={auc:.3f})')

plt.plot([0,1], [0,1], 'k--', lw=1)

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves (All Models)')

plt.legend()
plt.grid(False)

plt.savefig('27.10_years_ML_ROC_curves.pdf', bbox_inches='tight')
