import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from mne.stats import bonferroni_correction
from tqdm import tqdm
import os
from lifelines import CoxPHFitter
pd.options.mode.chained_assignment = None  # default='warn'
from statsmodels.stats.multitest import bfcorrection
from mne.stats import bonferroni_correction
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

rawdf = pd.read_csv('04.cataract_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'cataract': 'target_y', 'cataract_y_time': 'BL2Target_yrs'})

c_lst = ['Age_at_recruitment', 'Sex', 'Ethnic_group', 'BMI_group', 'Smoking_status', 'Alcohol_consumption', 'Household_income', 'Edu_group', 'TD_group', 'Exercise_Frequency', 'Occupation_group', 'hypertension', 'hyperlipidemia', 'depression', 'diabetes']

Y = 'target_y'

T = 'BL2Target_yrs'

results = []

for var in c_lst:
    df = rawdf[[T, Y, var]].dropna()
    cph = CoxPHFitter()
    try:
        cph.fit(df, duration_col=T, event_col=Y)
        summary = cph.summary.loc[var]
        results.append({
            "variable": var,
            "coef": summary["coef"],
            "HR": summary["exp(coef)"],
            "lower95": summary["exp(coef) lower 95%"],
            "upper95": summary["exp(coef) upper 95%"],
            "p": summary["p"]
        })
    except Exception as e:
        print(f"{var} 出错: {e}")

cox_uni = pd.DataFrame(results)

cox_uni['p_fdr'] = multipletests(cox_uni['p'], method='fdr_bh')[1]

cox_uni['p_bfi'] = multipletests(cox_uni['p'], method='bonferroni')[1]

cox_uni.to_csv("06.cov_cox_results.csv", index=False)
