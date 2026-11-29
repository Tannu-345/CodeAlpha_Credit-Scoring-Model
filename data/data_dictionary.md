# Data Dictionary: UCI Statlog (German Credit Data)

**Source:** UCI Machine Learning Repository / Prof. Dr. Hans Hofmann (University of Hamburg)  
**URL:** [https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)  
**Raw File:** `data/raw/german.data`  
**Instances:** 1,000  
**Total Attributes:** 20 input features (7 numerical, 13 categorical) + 1 binary target label  

---

## 1. Feature Specifications

| # | Feature Name | Official Code | Type | Description / Value Mapping |
|---|---|---|---|---|
| 1 | `status_checking` | Attribute 1 | Categorical | **Status of existing checking account**<br>• `A11`: `< 0 DM`<br>• `A12`: `0 <= ... < 200 DM`<br>• `A13`: `>= 200 DM` / salary assignments for at least 1 year<br>• `A14`: no checking account |
| 2 | `duration_months` | Attribute 2 | Numerical (int64) | **Duration in months** (Range: 4 to 72 months, Median: 18 months) |
| 3 | `credit_history` | Attribute 3 | Categorical | **Credit history**<br>• `A30`: no credits taken / all credits paid back duly<br>• `A31`: all credits at this bank paid back duly<br>• `A32`: existing credits paid back duly till now<br>• `A33`: delay in paying off in the past<br>• `A34`: critical account / other credits existing (not at this bank) |
| 4 | `purpose` | Attribute 4 | Categorical | **Purpose of loan**<br>• `A40`: car (new)<br>• `A41`: car (used)<br>• `A42`: furniture/equipment<br>• `A43`: radio/television<br>• `A44`: domestic appliances<br>• `A45`: repairs<br>• `A46`: education<br>• `A47`: vacation<br>• `A48`: retraining<br>• `A49`: business<br>• `A410`: others |
| 5 | `credit_amount` | Attribute 5 | Numerical (int64) | **Credit amount in DM** (Range: 250 to 18,424 DM, Median: 2,319.5 DM) |
| 6 | `savings_account` | Attribute 6 | Categorical | **Savings account / bonds balance**<br>• `A61`: `< 100 DM`<br>• `A62`: `100 <= ... < 500 DM`<br>• `A63`: `500 <= ... < 1000 DM`<br>• `A64`: `>= 1000 DM`<br>• `A65`: unknown / no savings account |
| 7 | `employment_since` | Attribute 7 | Categorical | **Present employment duration**<br>• `A71`: unemployed<br>• `A72`: `< 1 year`<br>• `A73`: `1 <= ... < 4 years`<br>• `A74`: `4 <= ... < 7 years`<br>• `A75`: `>= 7 years` |
| 8 | `installment_rate` | Attribute 8 | Numerical (int64) | **Installment rate** as percentage of disposable income (Values: 1, 2, 3, 4) |
| 9 | `personal_status_sex` | Attribute 9 | Categorical | **Personal status and sex**<br>• `A91`: male : divorced/separated<br>• `A92`: female : divorced/separated/married<br>• `A93`: male : single<br>• `A94`: male : married/widowed<br>• `A95`: female : single |
| 10 | `other_debtors` | Attribute 10 | Categorical | **Other debtors / guarantors**<br>• `A101`: none<br>• `A102`: co-applicant<br>• `A103`: guarantor |
| 11 | `residence_since` | Attribute 11 | Numerical (int64) | **Present residence duration in years** (Values: 1, 2, 3, 4) |
| 12 | `property` | Attribute 12 | Categorical | **Property ownership**<br>• `A121`: real estate<br>• `A122`: building society savings agreement / life insurance<br>• `A123`: car or other property<br>• `A124`: unknown / no property |
| 13 | `age_years` | Attribute 13 | Numerical (int64) | **Age in years** (Range: 19 to 75 years, Median: 33 years) |
| 14 | `other_installment_plans` | Attribute 14 | Categorical | **Other installment plans**<br>• `A141`: bank<br>• `A142`: stores<br>• `A143`: none |
| 15 | `housing` | Attribute 15 | Categorical | **Housing arrangement**<br>• `A151`: rent<br>• `A152`: own<br>• `A153`: for free |
| 16 | `existing_credits` | Attribute 16 | Numerical (int64) | **Number of existing credits at this bank** (Values: 1, 2, 3, 4) |
| 17 | `job` | Attribute 17 | Categorical | **Job qualification**<br>• `A171`: unemployed / unskilled - non-resident<br>• `A172`: unskilled - resident<br>• `A173`: skilled employee / official<br>• `A174`: management / self-employed / highly qualified employee / officer |
| 18 | `people_liable` | Attribute 18 | Numerical (int64) | **Number of people liable to provide maintenance for** (Values: 1, 2) |
| 19 | `telephone` | Attribute 19 | Categorical | **Telephone registered under customer's name**<br>• `A191`: none<br>• `A192`: yes |
| 20 | `foreign_worker` | Attribute 20 | Categorical | **Foreign worker status**<br>• `A201`: yes<br>• `A202`: no |

---

## 2. Target Variable Specification

- **Target Column:** `credit_risk` (Attribute 21 in original layout)
- **Values & Meaning in Original Documentation (`german.doc`):**
  - `1`: **Good Credit Risk** (low risk of default) — **700 records (70.0%)**
  - `2`: **Bad Credit Risk** (high risk of default) — **300 records (30.0%)**
- **Cost Matrix Considerations:**
  - Per `german.doc`, misclassifying a **Bad customer as Good** has a penalty weight of **5**, whereas misclassifying a **Good customer as Bad** has a weight of **1**.
  - In subsequent modeling phases, defining the positive class explicitly (e.g. `1` for Default/Bad Risk or keeping a consistent binary encoding: `0 = Good`, `1 = Bad`) will be critical for precision, recall, and ROC-AUC evaluation.

---

## 3. Dataset Limitations & Ethical Considerations

1. **Academic Prototype Only:** This dataset was compiled in 1994 (Deutsche Mark currency era) and is strictly for educational demonstration. It must never be used to make real lending decisions.
2. **Limited Sample Size:** 1,000 observations is small for production credit underwriting, meaning generalization is limited.
3. **Imbalance:** 70% Good vs. 30% Bad requires threshold and class-weight considerations rather than relying on accuracy alone.
4. **Sensitive Attributes:** Attributes such as `personal_status_sex` (Attribute 9), `age_years` (Attribute 13), and `foreign_worker` (Attribute 20) involve protected/sensitive personal characteristics. In real-world credit scoring, regulations (such as the Equal Credit Opportunity Act or GDPR) strictly prohibit or heavily regulate the use of these factors.
