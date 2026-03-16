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

rawdf = pd.read_csv('04.cataract_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'cataract': 'target_y', 'cataract_y_time': 'BL2Target_yrs'})

pro_df = rawdf[['eid'] + rawdf.columns[103:3014].tolist()]
pro_f_lst = rawdf.columns[103:3014].tolist()
pro_dict = df_pro = pd.DataFrame({"Pro_code": pro_f_lst, "Pro_definition": pro_f_lst})

cov_df = rawdf[['eid', 'Age_at_recruitment', 'Sex', 'Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption', 'Household_income', 'Edu_group', 'TD_group', 'Exercise_Frequency', 'Occupation_group', 'hypertension', 'hyperlipidemia', 'depression', 'diabetes']]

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

param_dist = {
    "n_estimators": list(range(100, 1001, 100)),
    "num_leaves": list(range(10, 101, 10)),
    "max_depth": list(range(3, 31, 3)),
    "subsample": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "colsample_bytree": np.round(np.arange(0.7, 1.01, 0.05), 2).tolist(),
    "learning_rate": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
}

model = lgb.LGBMClassifier(objective = 'binary', metric = 'auc', is_unbalance = True, verbosity = -1, random_state=2025, n_jobs=4)

pro_f_m1_df = pd.read_csv('17.Cox_M1_all.csv')

pro_f_m2_df = pd.read_csv('18.Cox_M2_all.csv')

pro_f_m1 = pro_f_m1_df.loc[pro_f_m1_df.p_val_bfi < 0.05].Pro_code.tolist()

pro_f_m2 = pro_f_m2_df.loc[pro_f_m2_df.p_val_bfi < 0.05].Pro_code.tolist()

pro_f_lst = [ele for ele in pro_f_m2 if ele in pro_f_m1]

X = pro_df[pro_f_lst]
y = rawdf.target_y

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=10,
    scoring="roc_auc",
    random_state=2025,
    n_jobs=25
)

def normal_imp(mydict):
    mysum = sum(mydict.values())
    mykeys = mydict.keys()
    for key in mykeys:
        mydict[key] = mydict[key]/mysum
    return mydict

tg_imp_cv = Counter()
tc_imp_cv = Counter()
shap_imp_cv = np.zeros(len(pro_f_lst))

for fold_id in fold_id_lst:
    train_idx = mydf['Region_code'].index[mydf['Region_code'] != fold_id]
    test_idx = mydf['Region_code'].index[mydf['Region_code'] == fold_id]
    X_train, X_test = mydf.iloc[train_idx][pro_f_lst], mydf.iloc[test_idx][pro_f_lst]
    y_train, y_test = mydf.iloc[train_idx][target], mydf.iloc[test_idx][target]
    random_search.fit(X_train, y_train)
    my_lgb = random_search.best_estimator_
    totalgain_imp = my_lgb.booster_.feature_importance(importance_type='gain')
    totalgain_imp = dict(zip(my_lgb.booster_.feature_name(), totalgain_imp.tolist()))
    totalcover_imp = my_lgb.booster_.feature_importance(importance_type='split')
    totalcover_imp = dict(zip(my_lgb.booster_.feature_name(), totalcover_imp.tolist()))
    tg_imp_cv += Counter(normal_imp(totalgain_imp))
    tc_imp_cv += Counter(normal_imp(totalcover_imp))
    explainer = shap.TreeExplainer(my_lgb)
    shap_values = explainer.shap_values(X_test)
    shap_values = np.abs(np.average(shap_values[0], axis=0))
    shap_imp_cv += shap_values / np.sum(shap_values)

shap_imp_df = pd.DataFrame({'Protein': pro_f_lst, 'ShapValues_cv': shap_imp_cv/10})
shap_imp_df.sort_values(by = 'ShapValues_cv', ascending = False, inplace = True)

tg_imp_cv = normal_imp(tg_imp_cv)
tg_imp_df = pd.DataFrame({'Protein': list(tg_imp_cv.keys()), 'TotalGain_cv': list(tg_imp_cv.values())})

tc_imp_cv = normal_imp(tc_imp_cv)
tc_imp_df = pd.DataFrame({'Protein': list(tc_imp_cv.keys()), 'TotalCover_cv': list(tc_imp_cv.values())})

my_imp_df = pd.merge(left = shap_imp_df, right = tg_imp_df, how = 'left', on = ['Protein'])
my_imp_df = pd.merge(left = my_imp_df, right = tc_imp_df, how = 'left', on = ['Protein'])
my_imp_df['Ensemble'] = (my_imp_df['ShapValues_cv'] + my_imp_df['TotalGain_cv'] + my_imp_df['TotalCover_cv'])/3
my_imp_df.sort_values(by = 'TotalGain_cv', ascending = False, inplace = True)

my_imp_df.to_csv('20.ProImportance.csv', index = False)
