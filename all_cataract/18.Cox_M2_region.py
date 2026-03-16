import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from tqdm import tqdm
pd.options.mode.chained_assignment = None  # default='warn'
from statsmodels.stats.multitest import fdrcorrection
from mne.stats import bonferroni_correction
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

outpath = 'RegionFold/'

rawdf = pd.read_csv('04.amd_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'amd': 'target_y', 'amd_y_time': 'BL2Target_yrs'})

pro_df = rawdf[['eid'] + rawdf.columns[105:3016].tolist()]
pro_f_lst = rawdf.columns[105:3016].tolist()
pro_dict = df_pro = pd.DataFrame({"Pro_code": pro_f_lst, "Pro_definition": pro_f_lst})

cov_df = rawdf[['eid', 'Age_at_recruitment', 'Sex', 'Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption', 'Household_income', 'Edu_group', 'TD_group', 'Exercise_Frequency', 'Occupation_group', 'hypertension', 'hyperlipidemia', 'depression', 'diabetes']]

m1_f_lst = ['Age_at_recruitment', 'Sex', 'Edu_group']
m2_f_lst = m1_f_lst + ['Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption',
                       'Household_income', 'TD_group', 'Exercise_Frequency', 'Occupation_group',
                       'hypertension', 'diabetes', 'depression', 'hyperlipidemia'
                       ]

target_df = rawdf[['eid', 'target_y', 'BL2Target_yrs']]
target_df.BL2Target_yrs.describe()

fold_id_lst = list(set(rawdf.Region_code))

def fit_single_protein_m2(mydf, pro_f, m2_f_lst):
    tmpdf_f = ['target_y', 'BL2Target_yrs', pro_f] + m2_f_lst
    tmpdf = mydf[tmpdf_f].copy()
    tmpdf.rename(columns={pro_f: "target_pro"}, inplace=True)
    tmpdf.dropna(subset=["target_pro"], inplace=True)
    tmpdf.reset_index(drop=True, inplace=True)
    cph = CoxPHFitter()
    my_formula = """Age_at_recruitment + Sex + Edu_group + Ethnic_group + BMI_group + Smoking_status + Alcohol_consumption + Household_income + TD_group + Exercise_Frequency + Occupation_group + hypertension + diabetes + depression + hyperlipidemia + target_pro"""
    try:
        cph.fit(tmpdf, duration_col='BL2Target_yrs', event_col='target_y', formula=my_formula)
        hr = cph.hazard_ratios_["target_pro"]
        lbd = np.exp(cph.confidence_intervals_.loc["target_pro"]).iloc[0]
        ubd = np.exp(cph.confidence_intervals_.loc["target_pro"]).iloc[1]
        pval = cph.summary.loc["target_pro", "p"]
        return (pro_f, hr, lbd, ubd, pval)
    except Exception as e:
        print(f"Error for protein {pro_f}: {e}")
        return None

for fold_id in tqdm(fold_id_lst):
    if not os.path.exists(outpath + f'TestFold{fold_id}'):
        os.mkdir(outpath + f'TestFold{fold_id}')
    mydf = rawdf.copy()
    mydf = mydf.loc[mydf.Region_code != fold_id]
    results = Parallel(n_jobs=60)(delayed(fit_single_protein_m2)(mydf, pro_f, m2_f_lst) for pro_f in pro_f_lst)
    results = [r for r in results if r is not None]
    myout_df = pd.DataFrame(results, columns=['Pro_code','HR','HR_Lower_CI','HR_Upper_CI','HR_p_val'])
    _, p_f_fdr = fdrcorrection(myout_df.HR_p_val.fillna(1))
    _, p_f_bfi = bonferroni_correction(myout_df.HR_p_val.fillna(1), alpha=0.05)
    myout_df['p_val_fdr'] = p_f_fdr
    myout_df['p_val_bfi'] = p_f_bfi
    myout_df = pd.merge(myout_df, pro_dict, how='left', on=['Pro_code'])
    myout_df = myout_df[['Pro_code','Pro_definition','HR','HR_Lower_CI','HR_Upper_CI','HR_p_val','p_val_fdr','p_val_bfi']]
    myout_df.to_csv(outpath + f'TestFold{fold_id}/Cox_M2.csv', index=False)
