import re
import sys
import shap
import numpy as np
import pandas as pd
sys.path.append("/home/wulab/wangrui/03.project/01.CVD/00.yujintai/DementiaProteomicPrediction-main/")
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

rawdf = pd.read_csv('04.amd_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'amd': 'target_y', 'amd_y_time': 'BL2Target_yrs'})

pro_df = rawdf[['eid'] + rawdf.columns[104:3016].tolist()]
pro_f_lst = rawdf.columns[104:3016].tolist()
pro_dict = df_pro = pd.DataFrame({"Pro_code": pro_f_lst, "Pro_definition": pro_f_lst})

cov_df = rawdf[['eid', 'Age_at_recruitment', 'Sex', 'Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption', 'Household_income', 'Edu_group', 'TD_group', 'Exercise_Frequency', 'Occupation_group', 'hypertension', 'hyperlipidemia', 'depression', 'diabetes']]

m1_f_lst = ['Age_at_recruitment', 'Sex', 'Edu_group']
m2_f_lst = m1_f_lst + ['Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption', 
                       'Household_income', 'TD_group', 'Exercise_Frequency', 'Occupation_group',
                       'hypertension', 'diabetes', 'depression', 'hyperlipidemia'
                       ]

blood_f_lst = rawdf.columns.to_list()[15:76]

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
ImpMethod = 'TotalGain'

fold_id_lst = list(set(mydf.Region_code))
fold_id_lst = [int(ele) for ele in fold_id_lst]
inner_cv_fold_lst = list(set(mydf.in_cv_fold))
inner_cv_fold_lst = [int(ele) for ele in inner_cv_fold_lst]

my_f_df = pd.read_csv('./12.BloodImportance.csv', index_col = 0)
my_f_df.sort_values(by = ImpMethod + '_cv', ascending=False, inplace = True)
blood_f_lst = my_f_df.index.tolist()

param_dist = {
    "n_estimators": list(range(100, 1001, 100)),
    "num_leaves": list(range(10, 101, 10)),
    "max_depth": list(range(3, 31, 3)),
    "subsample": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "colsample_bytree": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "learning_rate": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
}

model = lgb.LGBMClassifier(objective = 'binary', metric = 'auc', is_unbalance = True, verbosity = 1, random_state=2025, n_jobs=4)

X = cov_df[blood_f_lst]
y = rawdf.target_y

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=100,
    scoring="roc_auc",
    random_state=2025,
    n_jobs=25
)

y_test_full = np.zeros(shape = [1,1])
for fold_id in fold_id_lst:
    test_idx = mydf['Region_code'].index[mydf['Region_code'] == fold_id]
    y_test_full = np.concatenate([y_test_full, np.expand_dims(mydf.iloc[test_idx][target], -1)])

y_pred_full_prev = y_test_full
tmp_f, loss_cv_lst= [], []

for f in blood_f_lst:
    tmp_f.append(f)
    my_X = mydf[tmp_f]
    loss_cv = []
    y_pred_full = np.zeros(shape = [1,1])
    for fold_id in fold_id_lst:
        train_idx = mydf['Region_code'].index[mydf['Region_code'] != fold_id]
        test_idx = mydf['Region_code'].index[mydf['Region_code'] == fold_id]
        X_train, X_test = mydf.iloc[train_idx][tmp_f], mydf.iloc[test_idx][tmp_f]
        y_train, y_test = mydf.iloc[train_idx][target], mydf.iloc[test_idx][target]
        random_search.fit(X_train, y_train)
        my_lgb = random_search.best_estimator_
        y_pred_prob = my_lgb.predict_proba(X_test)[:, 1]
        loss_cv.append(np.round(log_loss(y_test, y_pred_prob), 3))
        y_pred_full = np.concatenate([y_pred_full, np.expand_dims(y_pred_prob, -1)])
    y_pred_full_prev = y_pred_full
    loss_all = log_loss(y_test_full, y_pred_full)
    tmp_out = np.array([np.round(np.mean(loss_cv), 5), np.round(np.std(loss_cv), 5), np.round(loss_all, 5)] + loss_cv)
    loss_cv_lst.append(tmp_out)
    print((f, np.round(np.mean(loss_cv), 5), np.round(loss_all, 5)))

loss_df = pd.DataFrame(loss_cv_lst, columns = ['loss_cv_mean', 'loss_cv_sd', 'loss_all'] + ['loss_' + str(i) for i in range(10)])

loss_df = pd.concat((pd.DataFrame({'Cov':tmp_f}), loss_df), axis = 1)

loss_df.to_csv('08.CovSFS_loss.csv', index = False)
