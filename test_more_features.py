import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
import warnings
warnings.filterwarnings('ignore')

train = pd.read_csv('train.csv')
orig = pd.read_csv('f1_strategy_dataset_v4.csv')
test = pd.read_csv('test.csv')

orig['Compound'] = orig['Compound'].fillna('UNKNOWN')
if 'Normalized_TyreLife' in orig.columns:
    orig = orig.drop('Normalized_TyreLife', axis=1)

y = train['PitNextLap']
X = train.drop(['id', 'PitNextLap'], axis=1)

y_orig = orig['PitNextLap']
X_orig = orig.drop(['PitNextLap'], axis=1)

X_test = test.drop(['id'], axis=1)

combined = pd.concat([X, X_test, X_orig], axis=0).reset_index(drop=True)
driver_counts = combined['Driver'].value_counts()
race_counts = combined['Race'].value_counts()
compound_counts = combined['Compound'].value_counts()
compound_tyrelife_stats = X.groupby('Compound')['TyreLife'].agg(['mean', 'std']).to_dict()

# Base feature engineering
def get_base_features(df):
    df = df.copy()
    df['_Driver_count'] = df['Driver'].map(driver_counts).fillna(0).astype('float32')
    df['_Race_count'] = df['Race'].map(race_counts).fillna(0).astype('float32')
    df['_Compound_count'] = df['Compound'].map(compound_counts).fillna(0).astype('float32')
    df['_LapNumber_/_RaceProgress'] = (df['LapNumber'] / (df['RaceProgress'] + 1e-6)).astype('float32')
    df['_TyreLife_/_LapNumber'] = (df['TyreLife'] / df['LapNumber'].clip(lower=1)).astype('float32')
    df['_LapTime (s)_*_Cumulative_Degradation'] = (df['LapTime (s)'] * df['Cumulative_Degradation']).astype('float32')
    df['_LapTime (s)_*_Cumulative_Degradation_abs'] = (df['LapTime (s)'] * df['Cumulative_Degradation'].abs()).astype('float32')
    df['_LapTime (s)_/_Cumulative_Degradation_abs'] = (df['LapTime (s)'] / (df['Cumulative_Degradation'].abs() + 1e-6)).astype('float32')
    df['_TotalLaps_est'] = (df['LapNumber'] / (df['RaceProgress'] + 1e-8)).astype('float32')
    df['_TyreStartLap'] = (df['LapNumber'] - df['TyreLife']).astype('float32')
    df['_TyreLife_Stint_Ratio'] = (df['TyreLife'] / (df['Stint'] + 1e-6)).astype('float32')
    mean_map, std_map = compound_tyrelife_stats['mean'], compound_tyrelife_stats['std']
    df['_TyreLife_Compound_Diff'] = (df['TyreLife'] - df['Compound'].map(mean_map)).astype('float32')
    df['_TyreLife_Compound_Norm'] = (df['_TyreLife_Compound_Diff'] / (df['Compound'].map(std_map) + 1e-6)).astype('float32')
    df['_Degradation_Per_Lap'] = (df['Cumulative_Degradation'] / (df['TyreLife'] + 1e-6)).astype('float32')
    df['_Degradation_LapTime_Ratio'] = (df['Cumulative_Degradation'] / (df['LapTime (s)'] + 1e-6)).astype('float32')
    df['_Year_diff'] = (df['Year'] - 2022).astype('float32')

    # Interaction strings
    df['Race_Compound'] = (df['Race'].astype(str) + '_' + df['Compound'].astype(str))
    df['Race_Year'] = (df['Race'].astype(str) + '_' + df['Year'].astype(str))
    df['Driver_Race'] = (df['Driver'].astype(str) + '_' + df['Race'].astype(str))
    df['Driver_Compound'] = (df['Driver'].astype(str) + '_' + df['Compound'].astype(str))
    df['Driver_Year'] = (df['Driver'].astype(str) + '_' + df['Year'].astype(str))
    return df

lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 63,
    'max_depth': 8,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'min_child_samples': 50,
    'random_state': 42,
    'n_estimators': 1000,
    'n_jobs': -1,
    'verbose': -1
}

def evaluate_te_cols(te_cols, name):
    print(f"\nEvaluating with TE columns: {te_cols} ({name})...")
    X_cfg = get_base_features(X)
    X_orig_cfg = get_base_features(X_orig)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))

    cat_cols_to_use = ['Driver', 'Compound', 'Race', 'Race_Compound', 'Race_Year', 'Driver_Race', 'Driver_Compound', 'Driver_Year']

    for fold, ((tr_idx, val_idx), (or_tr_idx, or_val_idx)) in enumerate(zip(skf.split(X_cfg, y), skf.split(X_orig_cfg, y_orig)), 1):
        X_tr = X_cfg.iloc[tr_idx].copy()
        y_tr = y.iloc[tr_idx].copy()
        X_val = X_cfg.iloc[val_idx].copy()
        y_val = y.iloc[val_idx].copy()

        X_tr_orig = X_orig_cfg.iloc[or_tr_idx].copy()
        y_tr_orig = y_orig.iloc[or_tr_idx].copy()

        X_tr = pd.concat([X_tr, X_tr_orig], axis=0).reset_index(drop=True)
        y_tr = pd.concat([y_tr, y_tr_orig], axis=0).reset_index(drop=True)

        TE = TargetEncoder(cv=5, smooth='auto', shuffle=True, random_state=42)
        tr_enc = TE.fit_transform(X_tr[te_cols].astype(str), y_tr)
        val_enc = TE.transform(X_val[te_cols].astype(str))

        te_names = [f"_{col}_TE" for col in te_cols]
        X_tr[te_names] = tr_enc.astype('float32')
        X_val[te_names] = val_enc.astype('float32')

        # Convert all to category for training
        for col in cat_cols_to_use:
            X_tr[col] = X_tr[col].astype('category')
            X_val[col] = X_val[col].astype('category')

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]

    score = roc_auc_score(y, oof_preds)
    print(f"Overall OOF AUC: {score:.6f}")
    return score

# Baseline (Config A equivalent)
score_baseline = evaluate_te_cols(['Race_Compound', 'Race_Year'], "Baseline (2 TE cols)")

# Config C (5 TE cols)
score_new = evaluate_te_cols(['Race_Compound', 'Race_Year', 'Driver_Race', 'Driver_Compound', 'Driver_Year'], "New (5 TE cols)")

print(f"\nDifference: {score_new - score_baseline:.6f}")
