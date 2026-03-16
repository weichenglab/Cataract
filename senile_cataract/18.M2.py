import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
pd.options.mode.chained_assignment = None  # default='warn'
from mne.stats import bonferroni_correction
from joblib import Parallel, delayed
from statsmodels.stats.multitest import fdrcorrection, multipletests
from tqdm import tqdm
import statsmodels.stats.multitest as multi

rawdf = pd.read_csv('04.cataract_cov_protemics.csv')

rawdf = rawdf.rename(columns={'region': 'Region_code', 'senile_cataract': 'target_y', 'senile_cataract_y_time': 'BL2Target_yrs'})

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

mydf = rawdf.dropna(subset=m2_f_lst)

myout_df, pro_out_lst = pd.DataFrame(), []
i=0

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
        ci = np.exp(cph.confidence_intervals_.loc["target_pro"])
        pval = cph.summary.loc["target_pro", "p"]
        return (pro_f, hr, ci.iloc[0], ci.iloc[1], pval)
    except Exception as e:
        print(f"Error in {pro_f}: {e}")
        return None

results = Parallel(n_jobs=100)(
    delayed(fit_single_protein_m2)(mydf, pro_f, m2_f_lst) for pro_f in tqdm(pro_f_lst)
)

# 汇总结果
results = [r for r in results if r is not None]
myout_df = pd.DataFrame(results, columns=['Pro_code', 'HR', 'HR_Lower_CI', 'HR_Upper_CI', 'HR_p_val'])

# FDR 与 Bonferroni 校正
_, p_f_fdr = fdrcorrection(myout_df.HR_p_val.fillna(1))
reject, p_f_bfi, _, _ = multipletests(myout_df.HR_p_val.fillna(1), alpha=0.05, method='bonferroni')

myout_df['p_val_fdr'] = p_f_fdr
myout_df['p_val_bfi'] = p_f_bfi

# 输出结果
myout_df.to_csv('18.Cox_M2_all.csv', index=False)
