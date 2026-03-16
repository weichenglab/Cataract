library(tableone)
library(dplyr)
library(openxlsx)

rawdf <- read.csv('03.cataract_with_protemics.csv', header = 1)

# Ethnic 
rawdf$Ethnic_group <- ifelse(rawdf$Ethnic %in% c(1001,1002,1003), "White", "Others")
rawdf$Ethnic_group <- factor(rawdf$Ethnic_group, levels = c("White", "Others"))

## BMI
rawdf$BMI_group <- cut(
  rawdf$BMI,
  breaks = c(-Inf, 25, 30, Inf),
  labels = c("<25", "25–30", "≥30"),
  right = FALSE
)

## 吸烟
rawdf$Smoking_status <- factor(
  rawdf$smoking,
  levels = c(-3,0,1,2),
  labels = c("Not to know","Never","Previous","Current")
)

## 饮酒
rawdf$Alcohol_consumption<- factor(
  rawdf$drink,
  levels = c(-3,0,1,2),
  labels = c("Not to know","Low","Moderate","Frequent")
)

# Household income 
rawdf$Household_income <- factor(
  rawdf$household_income,
  levels = c(-3, -1, 1, 2, 3, 4, 5),
  labels = c(
    "Unknown",        
    "Unknown",        
    "<£18,000",
    "£18,000–£30,999",
    "£31,000–£51,999",
    "£52,000–£100,000",
    ">£100,000"
  )
)

# TD_index
rawdf$TD_group <- cut(rawdf$TD_index, breaks = quantile(rawdf$TD_index, probs = c(0, 1/3, 2/3, 1), na.rm = TRUE), labels = c("Low", "Medium", "High"),
                   include.lowest = TRUE)

# 教育
rawdf$Edu_group <- case_when(
  rawdf$edu %in% c(1,2) ~ "College or above",
  rawdf$edu %in% c(3)   ~ "High school or equivalent",
  rawdf$edu %in% c(4,5,6) ~ "Less than high school",
  rawdf$edu %in% c(-7,-3) ~ 'Not to know',
  TRUE ~ NA_character_
)

rawdf$Edu_group <- factor(
  rawdf$Edu_group,
  levels = c("College or above", "High school or equivalent", "Less than high school", "Not to know")
)

# 运动
rawdf$Exercise_Frequency <- factor(
  rawdf$exercise,
  levels = c(0,1,2),
  labels = c("Low","Moderate","High")
)

# 职业（四档）
rawdf$Occupation_group <- factor(
  rawdf$occupation,
  levels = c(1,2,3,4),
  labels = c("Corporate personnel",
             "Production/Service",
             "Agriculture/fishing",
             "Others")
)

model <- c(
  "Age_at_recruitment_at_recruitment",
  "Sex",
  "Ethnic_group",
  "BMI_group",
  "Smoking_status",
  "Alcohol_consumption",
  "Household_income",
  "Edu_group",
  "TD_group",
  "Exercise_Frequency",
  "Occupation_group",
  'hypertension',
  'depression',
  'hyperlipidemia',
  'diabetes'
)

contVars <- c("Age_at_recruitment_at_recruitment")
factorVar <- setdiff(model, "Age_at_recruitment_at_recruitment")

group_var <- 'senile_cataract'

table1_df <- CreateTableOne(vars = model, strata = group_var, data = rawdf, factorVars = factorVar, addOverall = TRUE, test = TRUE)

table1_df <- print(table1_df, showAllLevels = TRUE, quote = FALSE, nospaces = TRUE, overall = TRUE, printToggle = FALSE)

write.xlsx(table1_df, file = "04.BaselineTable.xlsx", rowNames = TRUE)

rawdf$Ethnic_group <- ifelse(rawdf$Ethnic_group == "White", 1, 2)

rawdf$BMI_group <- as.numeric(factor(rawdf$BMI_group,
                                     levels = c("<25", "25–30", "≥30"))) - 1

rawdf$Smoking_status <- as.numeric(factor(rawdf$Smoking_status,
                                         levels = c("Not to know", "Never", "Previous", "Current"))) - 0

rawdf$Alcohol_consumption <- as.numeric(factor(rawdf$Alcohol_consumption,
                                              levels = c("Not to know", "Low", "Moderate", "Frequent"))) - 0

rawdf$Household_income <- as.numeric(
  factor(
    rawdf$household_income,
    levels = c(-3, -1, 1, 2, 3, 4, 5),
    labels = c(
      "Unknown",
      "Unknown",
      "<£18,000",
      "£18,000–£30,999",
      "£31,000–£51,999",
      "£52,000–£100,000",
      ">£100,000"
    )
  )
) - 0

rawdf$Edu_group <- as.numeric(factor(rawdf$Edu_group,
                                    levels = c("Not to know",
					       "Less than high school",
                                               "High school or equivalent",
                                               "College or above"))) - 0

rawdf$TD_group <- as.numeric(
  factor(
    rawdf$TD_group,
    levels = c("Low", "Medium", "High")
  )
) - 0

rawdf$Exercise_Frequency <- as.numeric(factor(rawdf$Exercise_Frequency,
                                             levels = c("Low", "Moderate", "High"))) - 0

rawdf$Occupation_group <- as.numeric(factor(rawdf$Occupation_group,
                                           levels = c("Corporate personnel", "Production/Service",
                                                      "Agriculture/fishing", "Others"))) - 0


write.csv(rawdf, '04.cataract_cov_protemics.csv', quote = F, row.names = F)
