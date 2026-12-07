import os
os.environ["MALLOC_ARENA_MAX"] = "2"

import gc
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

def main():
    print("==================================================")
    # Load data
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')

    ID = 'id'
    TARGET = 'PitNextLap'

    y = train[TARGET]
    X = train.drop([ID, TARGET], axis=1)
    X_test = test.drop([ID], axis=1)

    # Pre-calculate count maps on entire train + test
    combined = pd.concat([X, X_test], axis=0).reset_index(drop=True)
    driver_counts = combined['Driver'].value_counts()
    race_counts = combined['Race'].value_counts()
    compound_counts = combined['Compound'].value_counts()
    compound_tyrelife_stats = X.groupby('Compound')['TyreLife'].agg(['mean', 'std']).to_dict()

    def engineer_features(df):
        df = df.copy()

        # Count features
        df['_Driver_count'] = df['Driver'].map(driver_counts).fillna(0).astype('float32')
        df['_Race_count'] = df['Race'].map(race_counts).fillna(0).astype('float32')
        df['_Compound_count'] = df['Compound'].map(compound_counts).fillna(0).astype('float32')

        # Basic interactions
        df['_LapNumber_/_RaceProgress'] = (df['LapNumber'] / (df['RaceProgress'] + 1e-6)).astype('float32')
        df['_TyreLife_/_LapNumber'] = (df['TyreLife'] / df['LapNumber'].clip(lower=1)).astype('float32')
        df['_LapTime (s)_*_Cumulative_Degradation'] = (df['LapTime (s)'] * df['Cumulative_Degradation']).astype('float32')
        df['_LapTime (s)_*_Cumulative_Degradation_abs'] = (df['LapTime (s)'] * df['Cumulative_Degradation'].abs()).astype('float32')
        df['_LapTime (s)_/_Cumulative_Degradation_abs'] = (df['LapTime (s)'] / (df['Cumulative_Degradation'].abs() + 1e-6)).astype('float32')

        # Estimated total laps (dynamic, no leakage)
        df['_TotalLaps_est'] = (df['LapNumber'] / (df['RaceProgress'] + 1e-8)).astype('float32')

        # Lap when tires were fitted
        df['_TyreStartLap'] = (df['LapNumber'] - df['TyreLife']).astype('float32')

        # Stint efficiency
        df['_TyreLife_Stint_Ratio'] = (df['TyreLife'] / (df['Stint'] + 1e-6)).astype('float32')

        # TyreLife proxy normalized by Compound
        mean_map = compound_tyrelife_stats['mean']
        std_map = compound_tyrelife_stats['std']
        df['_TyreLife_Compound_Mean'] = df['Compound'].map(mean_map).astype('float32')
        df['_TyreLife_Compound_Std'] = df['Compound'].map(std_map).astype('float32')
        df['_TyreLife_Compound_Diff'] = (df['TyreLife'] - df['_TyreLife_Compound_Mean']).astype('float32')
        df['_TyreLife_Compound_Norm'] = (df['_TyreLife_Compound_Diff'] / (df['_TyreLife_Compound_Std'] + 1e-6)).astype('float32')
        df = df.drop(['_TyreLife_Compound_Mean', '_TyreLife_Compound_Std'], axis=1)

        # Degradation indicators
        df['_Degradation_Per_Lap'] = (df['Cumulative_Degradation'] / (df['TyreLife'] + 1e-6)).astype('float32')
        df['_Degradation_LapTime_Ratio'] = (df['Cumulative_Degradation'] / (df['LapTime (s)'] + 1e-6)).astype('float32')

        # Year interactions
        df['_Year_diff'] = (df['Year'] - 2022).astype('float32')

        # Convert categories to category type
        for col in ['Driver', 'Compound', 'Race']:
            df[col] = df[col].astype('category')

        # Interaction string categories
        df['Race_Compound'] = (df['Race'].astype(str) + '_' + df['Compound'].astype(str)).astype('category')
        df['Race_Year'] = (df['Race'].astype(str) + '_' + df['Year'].astype(str)).astype('category')

        return df

    print("Engineering features...")
    X_eng = engineer_features(X)
    X_test_eng = engineer_features(X_test)

    # Free up memory
    del X, X_test, combined
    gc.collect()

    folds = 5
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    # Initialize OOF prediction arrays
    oof_preds_lgb = np.zeros(len(train))
    oof_preds_xgb = np.zeros(len(train))
    oof_preds_cat = np.zeros(len(train))

    test_preds_lgb = np.zeros(len(test))
    test_preds_xgb = np.zeros(len(test))
    test_preds_cat = np.zeros(len(test))

    model_cat_cols = ['Driver', 'Compound', 'Race']
    te_cols = ['Race_Compound', 'Race_Year']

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
        'n_estimators': 1500,
        'n_jobs': 2,
        'verbose': -1
    }

    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'device': 'cpu',
        'learning_rate': 0.05,
        'max_depth': 8,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 50,
        'random_state': 42,
        'n_estimators': 1500,
        'n_jobs': 2,
        'enable_categorical': True
    }

    cat_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'learning_rate': 0.05,
        'depth': 8,
        'l2_leaf_reg': 5,
        'random_seed': 42,
        'iterations': 1500,
        'thread_count': 2,
        'verbose': False
    }

    print("Starting 5-Fold CV on train.csv only...")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_eng, y), 1):
        print(f"\n--- FOLD {fold}/{folds} ---")

        X_tr = X_eng.iloc[tr_idx].copy()
        y_tr = y.iloc[tr_idx].copy()
        X_val = X_eng.iloc[val_idx].copy()
        y_val = y.iloc[val_idx].copy()

        # Target Encoding fold-by-fold
        TE = TargetEncoder(cv=5, smooth='auto', shuffle=True, random_state=42)
        X_tr_te = X_tr[te_cols].astype(str)
        X_val_te = X_val[te_cols].astype(str)
        X_test_te = X_test_eng[te_cols].astype(str)

        tr_enc = TE.fit_transform(X_tr_te, y_tr)
        val_enc = TE.transform(X_val_te)
        tst_enc = TE.transform(X_test_te)

        te_names = [f"_{col}_TE" for col in te_cols]
        X_tr[te_names] = tr_enc.astype('float32')
        X_val[te_names] = val_enc.astype('float32')

        X_tst_fold = X_test_eng.copy()
        X_tst_fold[te_names] = tst_enc.astype('float32')

        # Drop the raw high-cardinality interaction columns
        X_tr = X_tr.drop(te_cols, axis=1)
        X_val = X_val.drop(te_cols, axis=1)
        X_tst_fold = X_tst_fold.drop(te_cols, axis=1)

        # Ensure correct categories
        for col in model_cat_cols:
            X_tr[col] = X_tr[col].astype('category')
            X_val[col] = X_val[col].astype('category')
            X_tst_fold[col] = X_tst_fold[col].astype('category')

        # 1. LightGBM
        model_lgb = lgb.LGBMClassifier(**lgb_params)
        model_lgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_preds_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
        test_preds_lgb += model_lgb.predict_proba(X_tst_fold)[:, 1] / folds
        print(f"LightGBM AUC: {roc_auc_score(y_val, oof_preds_lgb[val_idx]):.6f}")

        # 2. XGBoost
        model_xgb = xgb.XGBClassifier(**xgb_params)
        model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_preds_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
        test_preds_xgb += model_xgb.predict_proba(X_tst_fold)[:, 1] / folds
        print(f"XGBoost AUC : {roc_auc_score(y_val, oof_preds_xgb[val_idx]):.6f}")

        # 3. CatBoost
        X_tr_cat = X_tr.copy()
        X_val_cat = X_val.copy()
        X_tst_cat = X_tst_fold.copy()
        for col in model_cat_cols:
            X_tr_cat[col] = X_tr_cat[col].astype(str)
            X_val_cat[col] = X_val_cat[col].astype(str)
            X_tst_cat[col] = X_tst_cat[col].astype(str)

        train_pool = Pool(X_tr_cat, y_tr, cat_features=model_cat_cols)
        val_pool = Pool(X_val_cat, y_val, cat_features=model_cat_cols)

        model_cat = CatBoostClassifier(**cat_params)
        model_cat.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50, verbose=False)
        oof_preds_cat[val_idx] = model_cat.predict_proba(X_val_cat)[:, 1]
        test_preds_cat += model_cat.predict_proba(X_tst_cat)[:, 1] / folds
        print(f"CatBoost AUC: {roc_auc_score(y_val, oof_preds_cat[val_idx]):.6f}")

        del X_tr, y_tr, X_val, y_val, X_tst_fold
        del X_tr_te, X_val_te, X_test_te, tr_enc, val_enc, tst_enc
        del model_lgb, model_xgb, model_cat
        gc.collect()

    print("\n=== FINAL OOF RESULTS ===")
    print(f"LightGBM OOF AUC: {roc_auc_score(y, oof_preds_lgb):.6f}")
    print(f"XGBoost  OOF AUC: {roc_auc_score(y, oof_preds_xgb):.6f}")
    print(f"CatBoost OOF AUC: {roc_auc_score(y, oof_preds_cat):.6f}")

    # Optimize weights
    def objective(weights):
        w1, w2, w3 = weights / np.sum(weights)
        blend = w1 * oof_preds_lgb + w2 * oof_preds_xgb + w3 * oof_preds_cat
        return -roc_auc_score(y, blend)

    res = minimize(objective, [0.33, 0.33, 0.33], bounds=[(0, 1)]*3, constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    w = res.x / np.sum(res.x)
    print(f"\nOptimal Blend Weights: LGB={w[0]:.4f}, XGB={w[1]:.4f}, CAT={w[2]:.4f}")

    blended_oof = w[0] * oof_preds_lgb + w[1] * oof_preds_xgb + w[2] * oof_preds_cat
    print(f"Blended OOF AUC: {roc_auc_score(y, blended_oof):.6f}")

    # Generate test submission
    test_blend = w[0] * test_preds_lgb + w[1] * test_preds_xgb + w[2] * test_preds_cat
    sub = pd.DataFrame({'id': test['id'], 'PitNextLap': test_blend})
    sub.to_csv('submission_no_orig.csv', index=False)
    print("\nSaved submission_no_orig.csv")

if __name__ == '__main__':
    main()
