import os
os.environ["MALLOC_ARENA_MAX"] = "2"

import gc
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
import warnings
warnings.filterwarnings('ignore')

# Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
orig = pd.read_csv('f1_strategy_dataset_v4.csv')

# Drop id / PitNextLap for X
X = train.drop(['id', 'PitNextLap'], axis=1)
y = train['PitNextLap']

orig['Compound'] = orig['Compound'].fillna('UNKNOWN')
if 'Normalized_TyreLife' in orig.columns:
    orig = orig.drop('Normalized_TyreLife', axis=1)
X_orig = orig.drop(['PitNextLap'], axis=1)
y_orig = orig['PitNextLap']

X_test = test.drop(['id'], axis=1)

# Combined for counts & mapping
combined = pd.concat([X, X_test, X_orig], axis=0).reset_index(drop=True)

driver_counts = combined['Driver'].value_counts()
race_counts = combined['Race'].value_counts()
compound_counts = combined['Compound'].value_counts()
compound_tyrelife_stats = X.groupby('Compound')['TyreLife'].agg(['mean', 'std']).to_dict()

# Track-specific stats
total_laps_map = combined.groupby(['Race', 'Year'])['LapNumber'].max().to_dict()
race_median_laptime = combined.groupby(['Race', 'Year'])['LapTime (s)'].median().to_dict()
race_median_deg = combined.groupby(['Race', 'Year'])['Cumulative_Degradation'].median().to_dict()

# Median tyre life at pit stop for each compound/race
ryc_medians = combined[combined['PitStop'] > 0].groupby(['Race', 'Year', 'Compound'])['TyreLife'].median().to_dict()
c_medians = combined[combined['PitStop'] > 0].groupby('Compound')['TyreLife'].median().to_dict()

def engineer_features(df):
    df = df.copy()

    # Count features
    df['_Driver_count'] = df['Driver'].map(driver_counts).fillna(0).astype('float32')
    df['_Race_count'] = df['Race'].map(race_counts).fillna(0).astype('float32')
    df['_Compound_count'] = df['Compound'].map(compound_counts).fillna(0).astype('float32')

    # F1 Track and Compound Normalization
    df['_Race_Median_LapTime'] = pd.MultiIndex.from_frame(df[['Race', 'Year']]).map(race_median_laptime).astype('float32')
    df['_LapTime_Ratio'] = (df['LapTime (s)'] / (df['_Race_Median_LapTime'] + 1e-6)).astype('float32')

    df['_Race_Median_Degradation'] = pd.MultiIndex.from_frame(df[['Race', 'Year']]).map(race_median_deg).astype('float32')
    df['_Degradation_Ratio'] = (df['Cumulative_Degradation'] / (df['_Race_Median_Degradation'] + 1e-6)).astype('float32')

    # Expected tyre stint lengths
    ryc_key = pd.MultiIndex.from_frame(df[['Race', 'Year', 'Compound']])
    df['_Race_Compound_Median_TyreLife'] = ryc_key.map(ryc_medians).astype('float32')
    # Fallback to compound median, then 15
    df['_Race_Compound_Median_TyreLife'] = df['_Race_Compound_Median_TyreLife'].fillna(
        df['Compound'].map(c_medians)
    ).fillna(15.0).astype('float32')

    df['_TyreLife_Ratio'] = (df['TyreLife'] / (df['_Race_Compound_Median_TyreLife'] + 1e-6)).astype('float32')
    df['_Laps_to_Expected_Pit'] = (df['_Race_Compound_Median_TyreLife'] - df['TyreLife']).astype('float32')

    # Race Progress and Laps Remaining
    df['_TotalLaps_actual'] = pd.MultiIndex.from_frame(df[['Race', 'Year']]).map(total_laps_map).astype('float32')
    df['_LapsRemaining'] = (df['_TotalLaps_actual'] - df['LapNumber']).astype('float32')
    df['_TyreLife_vs_LapsRemaining'] = (df['TyreLife'] / (df['_LapsRemaining'] + 1e-6)).astype('float32')

    # TyreLife proxy normalized by Compound globally
    mean_map = compound_tyrelife_stats['mean']
    std_map = compound_tyrelife_stats['std']
    df['_TyreLife_Compound_Mean'] = df['Compound'].map(mean_map).astype('float32')
    df['_TyreLife_Compound_Std'] = df['Compound'].map(std_map).astype('float32')
    df['_TyreLife_Compound_Diff'] = (df['TyreLife'] - df['_TyreLife_Compound_Mean']).astype('float32')
    df['_TyreLife_Compound_Norm'] = (df['_TyreLife_Compound_Diff'] / (df['_TyreLife_Compound_Std'] + 1e-6)).astype('float32')
    df = df.drop(['_TyreLife_Compound_Mean', '_TyreLife_Compound_Std'], axis=1)

    # Basic interactions
    df['_LapNumber_/_RaceProgress'] = (df['LapNumber'] / (df['RaceProgress'] + 1e-6)).astype('float32')
    df['_TyreLife_/_LapNumber'] = (df['TyreLife'] / df['LapNumber'].clip(lower=1)).astype('float32')
    df['_LapTime (s)_*_Cumulative_Degradation'] = (df['LapTime (s)'] * df['Cumulative_Degradation']).astype('float32')
    df['_LapTime (s)_*_Cumulative_Degradation_abs'] = (df['LapTime (s)'] * df['Cumulative_Degradation'].abs()).astype('float32')
    df['_LapTime (s)_/_Cumulative_Degradation_abs'] = (df['LapTime (s)'] / (df['Cumulative_Degradation'].abs() + 1e-6)).astype('float32')
    df['_TyreStartLap'] = (df['LapNumber'] - df['TyreLife']).astype('float32')
    df['_TyreLife_Stint_Ratio'] = (df['TyreLife'] / (df['Stint'] + 1e-6)).astype('float32')
    df['_Degradation_Per_Lap'] = (df['Cumulative_Degradation'] / (df['TyreLife'] + 1e-6)).astype('float32')
    df['_Degradation_LapTime_Ratio'] = (df['Cumulative_Degradation'] / (df['LapTime (s)'] + 1e-6)).astype('float32')
    df['_Year_diff'] = (df['Year'] - 2022).astype('float32')

    df['_Position_x_RaceProgress'] = (df['Position'] * df['RaceProgress']).astype('float32')
    df['_Position_x_TyreLife'] = (df['Position'] * df['TyreLife']).astype('float32')
    df['_Stint_squared'] = (df['Stint'] ** 2).astype('float32')

    # Convert categories to category type
    for col in ['Driver', 'Compound', 'Race']:
        df[col] = df[col].astype('category')

    # Interaction string categories
    df['Race_Compound'] = (df['Race'].astype(str) + '_' + df['Compound'].astype(str)).astype('category')
    df['Race_Year'] = (df['Race'].astype(str) + '_' + df['Year'].astype(str)).astype('category')

    return df

print("Engineering features...")
X_f = engineer_features(X)
X_orig_f = engineer_features(X_orig)
X_test_f = engineer_features(X_test)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X_f))

lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 127,
    'max_depth': -1,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'min_child_samples': 20,
    'random_state': 42,
    'n_estimators': 1500,
    'n_jobs': 2,
    'verbose': -1
}

te_cols = ['Race_Compound', 'Race_Year']

print("Evaluating Tuned LightGBM on new normalized features...")
for fold, ((tr_idx, val_idx), (or_tr_idx, or_val_idx)) in enumerate(
    zip(skf.split(X_f, y), skf.split(X_orig_f, y_orig)), 1
):
    X_tr = X_f.iloc[tr_idx].copy()
    y_tr = y.iloc[tr_idx].copy()
    X_val = X_f.iloc[val_idx].copy()
    y_val = y.iloc[val_idx].copy()

    # Append corresponding fold of original dataset to train
    X_tr_orig = X_orig_f.iloc[or_tr_idx].copy()
    y_tr_orig = y_orig.iloc[or_tr_idx].copy()
    X_tr = pd.concat([X_tr, X_tr_orig], axis=0).reset_index(drop=True)
    y_tr = pd.concat([y_tr, y_tr_orig], axis=0).reset_index(drop=True)

    # Target Encoding
    TE = TargetEncoder(cv=5, smooth='auto', shuffle=True, random_state=42)
    X_tr_te = X_tr[te_cols].astype(str)
    X_val_te = X_val[te_cols].astype(str)

    tr_enc = TE.fit_transform(X_tr_te, y_tr)
    val_enc = TE.transform(X_val_te)

    te_names = [f"_{col}_TE" for col in te_cols]
    X_tr[te_names] = tr_enc.astype('float32')
    X_val[te_names] = val_enc.astype('float32')

    for col in ['Driver', 'Compound', 'Race', 'Race_Compound', 'Race_Year']:
        X_tr[col] = X_tr[col].astype('category')
        X_val[col] = X_val[col].astype('category')

    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    preds = model.predict_proba(X_val)[:, 1]
    oof[val_idx] = preds
    print(f"  Fold {fold} AUC: {roc_auc_score(y_val, preds):.6f}")

score = roc_auc_score(y, oof)
print(f"\nOverall LightGBM OOF AUC: {score:.6f}")
