import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

seed = 4721

app_cols = [
    "SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "NAME_CONTRACT_TYPE",
    "DAYS_BIRTH", "CODE_GENDER", "NAME_FAMILY_STATUS", "CNT_CHILDREN",
    "NAME_INCOME_TYPE", "DAYS_EMPLOYED",
    "NAME_EDUCATION_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "EXT_SOURCE_2", "EXT_SOURCE_3",
]
home = pd.read_csv(
    "data/home-credit-default-risk/application_train.csv",
    usecols=app_cols + ["TARGET"],
)
bureau = pd.read_csv(
    "data/home-credit-default-risk/bureau.csv",
    usecols=["SK_ID_CURR", "CREDIT_ACTIVE", "CREDIT_DAY_OVERDUE",
             "AMT_CREDIT_SUM_OVERDUE", "AMT_CREDIT_SUM_DEBT"],
)
previous = pd.read_csv(
    "data/home-credit-default-risk/previous_application.csv",
    usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT"],
)

bureau["IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)
bureau_by_loan = bureau.groupby("SK_ID_CURR").agg(
    BUREAU_N_ACTIVE=("IS_ACTIVE", "sum"),
    BUREAU_DAYS_OVERDUE=("CREDIT_DAY_OVERDUE", "max"),
    BUREAU_AMT_OVERDUE=("AMT_CREDIT_SUM_OVERDUE", "sum"),
    BUREAU_AMT_DEBT=("AMT_CREDIT_SUM_DEBT", "sum"),
).reset_index()

refused = previous["NAME_CONTRACT_STATUS"] == "Refused"
prev_refused = (
    previous.loc[refused]
    .groupby("SK_ID_CURR")
    .size()
    .rename("PREV_N_REFUSED")
    .reset_index()
)
prev_amounts = previous.groupby("SK_ID_CURR").agg(
    PREV_AMT_APPLICATION=("AMT_APPLICATION", "sum"),
    PREV_AMT_CREDIT=("AMT_CREDIT", "sum"),
).reset_index()
prev_amounts["PREV_AMT_GAP"] = prev_amounts["PREV_AMT_APPLICATION"] - prev_amounts["PREV_AMT_CREDIT"]
prev_amounts = prev_amounts.drop(columns=["PREV_AMT_APPLICATION", "PREV_AMT_CREDIT"])

home = (
    home
    .merge(bureau_by_loan, on="SK_ID_CURR", how="left")
    .merge(prev_refused, on="SK_ID_CURR", how="left")
    .merge(prev_amounts, on="SK_ID_CURR", how="left")
)
history_cols = [
    "BUREAU_N_ACTIVE", "BUREAU_DAYS_OVERDUE", "BUREAU_AMT_OVERDUE", "BUREAU_AMT_DEBT",
    "PREV_N_REFUSED", "PREV_AMT_GAP",
]
home[history_cols] = home[history_cols].fillna(0)

home["DAYS_BIRTH"] = -home["DAYS_BIRTH"]
not_employed = home["DAYS_EMPLOYED"] == 365243
home["NOT_EMPLOYED"] = not_employed.astype(int)
home["DAYS_EMPLOYED"] = np.where(not_employed, 0, -home["DAYS_EMPLOYED"])
home["ANNUITY_TO_INCOME"] = home["AMT_ANNUITY"] / home["AMT_INCOME_TOTAL"]

bad_rows = (home["CODE_GENDER"] == "XNA") | (home["NAME_FAMILY_STATUS"] == "Unknown")
home = home[~bad_rows].copy()

rare_income = ["Unemployed", "Student", "Businessman", "Maternity leave"]
home["NAME_INCOME_TYPE"] = np.where(
    home["NAME_INCOME_TYPE"].isin(rare_income),
    "Other",
    home["NAME_INCOME_TYPE"],
)
home["EXT_SOURCE_3_MISSING"] = home["EXT_SOURCE_3"].isna().astype(int)

cat_cols = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_FAMILY_STATUS",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
]
home = pd.get_dummies(home, columns=cat_cols, drop_first=True, dtype=int)

indep_vars = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "ANNUITY_TO_INCOME",
    "DAYS_BIRTH", "CNT_CHILDREN", "DAYS_EMPLOYED", "NOT_EMPLOYED",
    "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_3_MISSING",
    "BUREAU_N_ACTIVE", "BUREAU_DAYS_OVERDUE", "BUREAU_AMT_OVERDUE", "BUREAU_AMT_DEBT",
    "PREV_N_REFUSED", "PREV_AMT_GAP",
] + [c for c in home.columns if c.startswith(("NAME_", "CODE_", "FLAG_"))]

X = home[indep_vars]
y = home["TARGET"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    random_state=seed,
    test_size=0.25,
    shuffle=True,
    stratify=y,
)
indep_vars.remove("AMT_ANNUITY")
for col in indep_vars:
    if X_train[col].isna().any():
        median = X_train[col].median()
        X_train[col] = X_train[col].fillna(median)
        X_test[col] = X_test[col].fillna(median)

model = joblib.load("gridsearch_results.pkl")["best_model"]
scores = model.predict(X_test[list(model.feature_names_in_)])
predicted_default = (scores >= 0.5).astype(int)
y_test = y_test.to_numpy()

true_positives = ((predicted_default == 1) & (y_test == 1)).sum()
false_positives = ((predicted_default == 1) & (y_test == 0)).sum()
false_negatives = ((predicted_default == 0) & (y_test == 1)).sum()
true_negatives = ((predicted_default == 0) & (y_test == 0)).sum()

print("true positives:", int(true_positives))
print("false positives:", int(false_positives))
print("false negatives:", int(false_negatives))
print("true negatives:", int(true_negatives))
print("false positive rate:", false_positives / (false_positives + true_negatives))
print("false negative rate:", false_negatives / (false_negatives + true_positives))
