import os
# Limit glibc memory arenas to prevent RSS memory bloat and fragmentation on CPU
os.environ["MALLOC_ARENA_MAX"] = "2"

import gc
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder, OrdinalEncoder
from scipy.stats import rankdata
from scipy.optimize import minimize
import warnings

warnings.filterwarnings('ignore')

def main():
    print("==================================================")
    print("Starting Improved GBDT Ensemble Training Pipeline")
    print("==================================================")

    print("Loading data...")
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')
    orig = pd.read_csv('f1_strategy_dataset_v4.csv')

    print(f"Train shape: {train.shape}")
    print(f"Test shape : {test.shape}")
    print(f"Orig shape : {orig.shape}")

    TARGET = 'PitNextLap'
    ID = 'id'

    # Load pseudo labels from final_submission.csv
    try:
        final_sub = pd.read_csv('final_submission.csv')
        print("Loaded final_submission.csv successfully for pseudo-labeling.")

        # Merge predictions onto test set
        test_with_preds = test.merge(final_sub, on="id")

        HIGH_CONF_PIT = 0.90
        LOW_CONF_PIT = 0.04

        mask_pit = test_with_preds["PitNextLap"] >= HIGH_CONF_PIT
        mask_nopit = test_with_preds["PitNextLap"] <= LOW_CONF_PIT

        pseudo_pit = test_with_preds[mask_pit].copy()
        pseudo_nopit = test_with_preds[mask_nopit].copy()

        print(f"Pseudo-labeling: PIT rows (prob >= {HIGH_CONF_PIT}): {len(pseudo_pit):,}")
        print(f"Pseudo-labeling: NO-PIT rows (prob <= {LOW_CONF_PIT}): {len(pseudo_nopit):,}")

        pseudo_pit["PitNextLap"] = 1.0
        pseudo_nopit["PitNextLap"] = 0.0

        pseudo_all = pd.concat([pseudo_pit, pseudo_nopit], axis=0)
        pseudo_all["is_orig"] = 0
        pseudo_all["is_pseudo"] = 1
        pseudo_all["sample_weight"] = 0.6
    except Exception as e:
        print(f"Warning: Could not load final_submission.csv for pseudo-labeling: {e}")
        pseudo_all = pd.DataFrame(columns=train.columns.tolist() + ["is_orig", "is_pseudo", "sample_weight"])

    # Prepare datasets for concatenation
    train["is_orig"] = 0
    train["is_pseudo"] = 0
    train["sample_weight"] = 1.0

    orig["is_orig"] = 1
    orig["is_pseudo"] = 0
    orig["sample_weight"] = 0.7
    orig['Compound'] = orig['Compound'].fillna('UNKNOWN')
    if 'Normalized_TyreLife' in orig.columns:
        orig = orig.drop('Normalized_TyreLife', axis=1)
    orig['id'] = -1
    orig = orig[[c for c in train.columns if c in orig.columns]]

    test["is_orig"] = 0
    test["is_pseudo"] = 0
    test["sample_weight"] = 1.0
    test[TARGET] = np.nan

    # Combine everything for feature engineering
    combined = pd.concat([train, orig, pseudo_all, test], axis=0, ignore_index=True)
    print(f"Combined shape for feature engineering: {combined.shape}")

    # Clean string categories to uppercase
    for col in ["Driver", "Race", "Compound"]:
        combined[col] = combined[col].astype(str).str.strip().str.upper()

    # We compute statistical maps globally but ONLY using true train/orig labels
    train_orig_only = combined[combined[TARGET].notna() & (combined["is_pseudo"] == 0)]

    driver_counts = combined['Driver'].value_counts()
    race_counts = combined['Race'].value_counts()
    compound_counts = combined['Compound'].value_counts()
    compound_tyrelife_stats = train_orig_only.groupby('Compound')['TyreLife'].agg(['mean', 'std']).to_dict()

    total_laps_map = combined.groupby(['Race', 'Year'])['LapNumber'].max().to_dict()
    race_median_laptime = combined.groupby(['Race', 'Year'])['LapTime (s)'].median().to_dict()
    race_median_deg = combined.groupby(['Race', 'Year'])['Cumulative_Degradation'].median().to_dict()

    ryc_medians = train_orig_only[train_orig_only['PitStop'] > 0].groupby(['Race', 'Year', 'Compound'])['TyreLife'].median().to_dict()
    c_medians = train_orig_only[train_orig_only['PitStop'] > 0].groupby('Compound')['TyreLife'].median().to_dict()

    COMPOUND_ORDER = {
        "WET"          : 0,
        "INTERMEDIATE" : 1,
        "SOFT"         : 2,
        "MEDIUM"       : 3,
        "HARD"         : 4,
    }
    COMPOUND_MAX_STINT = {
        "SOFT"         : 25,
        "MEDIUM"       : 35,
        "HARD"         : 50,
        "INTERMEDIATE" : 30,
        "WET"          : 40,
    }

    print("Engineering features...")
    combined["Compound_ord"] = combined["Compound"].map(COMPOUND_ORDER).fillna(3).astype(int)
    combined["RaceYear"] = combined["Race"] + "_" + combined["Year"].astype(str)

    combined["TotalLaps_est"] = (combined["LapNumber"] / combined["RaceProgress"].replace(0, np.nan)).round()
    combined["LapsRemaining"] = combined["TotalLaps_est"] - combined["LapNumber"]

    combined["TyreLife_x_Compound"] = combined["TyreLife"] * combined["Compound_ord"]
    combined["MaxStint"] = combined["Compound"].map(COMPOUND_MAX_STINT).fillna(35).astype(float)
    combined["TyrePct_Used"] = (combined["TyreLife"] / combined["MaxStint"]).clip(0, 2)

    combined["IsEarlyRace"] = (combined["RaceProgress"] < 0.25).astype(int)
    combined["IsMidRace"] = ((combined["RaceProgress"] >= 0.25) & (combined["RaceProgress"] < 0.70)).astype(int)
    combined["IsLateRace"] = (combined["RaceProgress"] >= 0.70).astype(int)

    combined["InPitWindow"] = (
        ((combined["RaceProgress"] >= 0.20) & (combined["RaceProgress"] <= 0.40)) |
        ((combined["RaceProgress"] >= 0.55) & (combined["RaceProgress"] <= 0.75))
    ).astype(int)

    combined["StopsAlready"] = combined["Stint"] - 1
    combined["Is1Stopper"] = (combined["Stint"] == 1).astype(int)

    combined["TyreLife_x_RaceProgress"] = combined["TyreLife"] * combined["RaceProgress"]
    combined["Degradation_per_Lap"] = (combined["Cumulative_Degradation"] / combined["TyreLife"].replace(0, 1)).clip(0, 10)
    combined["TyreLife_vs_LapsRemaining"] = (combined["TyreLife"] / combined["LapsRemaining"].replace(0, 1)).clip(0, 10)
    combined["CanMakeItToEnd"] = (combined["TyreLife"] >= combined["LapsRemaining"]).astype(int)
    combined["Stint_x_Compound"] = combined["Stint"] * combined["Compound_ord"]
    combined["LapsOverMaxStint"] = (combined["TyreLife"] - combined["MaxStint"]).clip(-50, 50)

    combined["InPoints"] = (combined["Position"] <= 10).astype(int)
    combined["TopFive"] = (combined["Position"] <= 5).astype(int)
    combined["Position_x_Lap"] = combined["Position"] * combined["RaceProgress"]

    # Custom normalized features
    combined['_Driver_count'] = combined['Driver'].map(driver_counts).fillna(0).astype('float32')
    combined['_Race_count'] = combined['Race'].map(race_counts).fillna(0).astype('float32')
    combined['_Compound_count'] = combined['Compound'].map(compound_counts).fillna(0).astype('float32')

    combined['_Race_Median_LapTime'] = pd.MultiIndex.from_frame(combined[['Race', 'Year']]).map(race_median_laptime).astype('float32')
    combined['_LapTime_Ratio'] = (combined['LapTime (s)'] / (combined['_Race_Median_LapTime'] + 1e-6)).astype('float32')

    combined['_Race_Median_Degradation'] = pd.MultiIndex.from_frame(combined[['Race', 'Year']]).map(race_median_deg).astype('float32')
    combined['_Degradation_Ratio'] = (combined['Cumulative_Degradation'] / (combined['_Race_Median_Degradation'] + 1e-6)).astype('float32')

    ryc_key = pd.MultiIndex.from_frame(combined[['Race', 'Year', 'Compound']])
    combined['_Race_Compound_Median_TyreLife'] = ryc_key.map(ryc_medians).astype('float32')
    combined['_Race_Compound_Median_TyreLife'] = combined['_Race_Compound_Median_TyreLife'].fillna(
        combined['Compound'].map(c_medians)
    ).fillna(15.0).astype('float32')

    combined['_TyreLife_Ratio'] = (combined['TyreLife'] / (combined['_Race_Compound_Median_TyreLife'] + 1e-6)).astype('float32')
    combined['_Laps_to_Expected_Pit'] = (combined['_Race_Compound_Median_TyreLife'] - combined['TyreLife']).astype('float32')

    combined['_TotalLaps_actual'] = pd.MultiIndex.from_frame(combined[['Race', 'Year']]).map(total_laps_map).astype('float32')
    combined['_LapsRemaining'] = (combined['_TotalLaps_actual'] - combined['LapNumber']).astype('float32')
    combined['_TyreLife_vs_LapsRemaining'] = (combined['TyreLife'] / (combined['_LapsRemaining'] + 1e-6)).astype('float32')

    mean_map = compound_tyrelife_stats['mean']
    std_map = compound_tyrelife_stats['std']
    combined['_TyreLife_Compound_Mean'] = combined['Compound'].map(mean_map).astype('float32')
    combined['_TyreLife_Compound_Std'] = combined['Compound'].map(std_map).astype('float32')
    combined['_TyreLife_Compound_Diff'] = (combined['TyreLife'] - combined['_TyreLife_Compound_Mean']).astype('float32')
    combined['_TyreLife_Compound_Norm'] = (combined['_TyreLife_Compound_Diff'] / (combined['_TyreLife_Compound_Std'] + 1e-6)).astype('float32')
    combined = combined.drop(['_TyreLife_Compound_Mean', '_TyreLife_Compound_Std'], axis=1)

    combined['_LapNumber_/_RaceProgress'] = (combined['LapNumber'] / (combined['RaceProgress'] + 1e-6)).astype('float32')
    combined['_TyreLife_/_LapNumber'] = (combined['TyreLife'] / combined['LapNumber'].clip(lower=1)).astype('float32')
    combined['_LapTime (s)_*_Cumulative_Degradation'] = (combined['LapTime (s)'] * combined['Cumulative_Degradation']).astype('float32')
    combined['_LapTime (s)_*_Cumulative_Degradation_abs'] = (combined['LapTime (s)'] * combined['Cumulative_Degradation'].abs()).astype('float32')
    combined['_LapTime (s)_/_Cumulative_Degradation_abs'] = (combined['LapTime (s)'] / (combined['Cumulative_Degradation'].abs() + 1e-6)).astype('float32')
    combined['_TyreStartLap'] = (combined['LapNumber'] - combined['TyreLife']).astype('float32')
    combined['_TyreLife_Stint_Ratio'] = (combined['TyreLife'] / (combined['Stint'] + 1e-6)).astype('float32')
    combined['_Degradation_Per_Lap'] = (combined['Cumulative_Degradation'] / (combined['TyreLife'] + 1e-6)).astype('float32')
    combined['_Degradation_LapTime_Ratio'] = (combined['Cumulative_Degradation'] / (combined['LapTime (s)'] + 1e-6)).astype('float32')
    combined['_Year_diff'] = (combined['Year'] - 2022).astype('float32')

    combined['_Position_x_RaceProgress'] = (combined['Position'] * combined['RaceProgress']).astype('float32')
    combined['_Position_x_TyreLife'] = (combined['Position'] * combined['TyreLife']).astype('float32')
    combined['_Stint_squared'] = (combined['Stint'] ** 2).astype('float32')

    # Sort chronologically for rolling window statistics
    print("Sorting chronologically and computing rolling features...")
    combined.sort_values(["Driver", "RaceYear", "LapNumber"], inplace=True)
    combined.reset_index(drop=True, inplace=True)

    grp = combined.groupby(["Driver", "RaceYear"])
    combined["LapTime_roll3"]  = grp["LapTime (s)"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    combined["Delta_roll3"]    = grp["LapTime_Delta"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    combined["CumDeg_roll3"]   = grp["Cumulative_Degradation"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    combined["LapTime_diff1"]  = grp["LapTime (s)"].diff(1)

    combined["LapTime_roll5"]  = grp["LapTime (s)"].transform(lambda x: x.rolling(5, min_periods=1).mean())
    combined["Delta_roll5"]    = grp["LapTime_Delta"].transform(lambda x: x.rolling(5, min_periods=1).mean())

    combined["LapTime_roll10"] = grp["LapTime (s)"].transform(lambda x: x.rolling(10, min_periods=1).mean())
    combined["Delta_roll10"]   = grp["LapTime_Delta"].transform(lambda x: x.rolling(10, min_periods=1).mean())

    combined["PaceDropoff_3v10"] = combined["LapTime_roll3"] - combined["LapTime_roll10"]
    combined["DegDropoff_3v10"]  = combined["Delta_roll3"] - combined["Delta_roll10"]

    # Fill rolling window NaNs with 0
    roll_cols = [
        "LapTime_roll3", "Delta_roll3", "CumDeg_roll3", "LapTime_diff1",
        "LapTime_roll5", "Delta_roll5", "LapTime_roll10", "Delta_roll10",
        "PaceDropoff_3v10", "DegDropoff_3v10",
        "TotalLaps_est", "LapsRemaining",
        "Degradation_per_Lap", "TyreLife_vs_LapsRemaining",
        "LapsOverMaxStint"
    ]
    combined[roll_cols] = combined[roll_cols].fillna(0)

    # Global Label Encodings
    print("Label encoding categorical columns...")
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    cat_cols_le = ["Driver", "Race", "Compound", "RaceYear"]
    combined[[f"LE_{col}" for col in cat_cols_le]] = encoder.fit_transform(combined[cat_cols_le].astype(str)).astype(int)

    # Categories to string interaction format
    combined['Race_Compound'] = (combined['Race'].astype(str) + '_' + combined['Compound'].astype(str))
    combined['Race_Year'] = (combined['Race'].astype(str) + '_' + combined['Year'].astype(str))

    # Split combined dataset back into train, orig, pseudo, and test
    print("Splitting datasets back...")

    X_comp = combined[(combined[TARGET].notna()) & (combined['is_orig'] == 0) & (combined['is_pseudo'] == 0)].copy()
    y_comp = X_comp[TARGET]
    w_comp = X_comp['sample_weight']
    comp_ids = X_comp[ID]

    X_orig = combined[(combined[TARGET].notna()) & (combined['is_orig'] == 1)].copy()
    y_orig = X_orig[TARGET]
    w_orig = X_orig['sample_weight']

    X_pseudo = combined[(combined[TARGET].notna()) & (combined['is_pseudo'] == 1)].copy()
    y_pseudo = X_pseudo[TARGET]
    w_pseudo = X_pseudo['sample_weight']

    X_test = combined[combined[TARGET].isna()].copy()
    test_ids = X_test[ID]

    # Model parameters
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
        'depth': 6,
        'iterations': 1500,
        'random_seed': 42,
        'thread_count': 2,
        'verbose': 0
    }

    # Cross-validation setup (5-fold stratified)
    folds = 5
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    oof_preds_lgb = np.zeros(len(X_comp))
    oof_preds_xgb = np.zeros(len(X_comp))
    oof_preds_cat = np.zeros(len(X_comp))

    test_preds_lgb = np.zeros(len(X_test))
    test_preds_xgb = np.zeros(len(X_test))
    test_preds_cat = np.zeros(len(X_test))

    model_cat_cols = ['Driver', 'Compound', 'Race']
    te_cols = ['Driver', 'Race', 'Compound', 'RaceYear', 'Race_Compound', 'Race_Year']

    features_to_drop = [ID, TARGET, "is_orig", "is_pseudo", "sample_weight"]

    # StratifiedKFold loop
    for fold, ((tr_idx, val_idx), (or_tr_idx, or_val_idx)) in enumerate(
        zip(skf.split(X_comp, y_comp), skf.split(X_orig, y_orig)), 1
    ):
        print(f"\n========================================")
        print(f"               FOLD {fold}/{folds}               ")
        print(f"========================================")

        X_tr = X_comp.iloc[tr_idx].copy()
        y_tr = y_comp.iloc[tr_idx].copy()
        w_tr = w_comp.iloc[tr_idx].copy()

        X_val = X_comp.iloc[val_idx].copy()
        y_val = y_comp.iloc[val_idx].copy()

        # Append original dataset fold
        X_tr_orig = X_orig.iloc[or_tr_idx].copy()
        y_tr_orig = y_orig.iloc[or_tr_idx].copy()
        w_tr_orig = w_orig.iloc[or_tr_idx].copy()

        X_tr = pd.concat([X_tr, X_tr_orig, X_pseudo], axis=0).reset_index(drop=True)
        y_tr = pd.concat([y_tr, y_tr_orig, y_pseudo], axis=0).reset_index(drop=True)
        w_tr = pd.concat([w_tr, w_tr_orig, w_pseudo], axis=0).reset_index(drop=True)

        X_tst_fold = X_test.copy()

        # Target Encoding
        TE = TargetEncoder(cv=5, smooth='auto', shuffle=True, random_state=42)
        X_tr_te = X_tr[te_cols].astype(str)
        X_val_te = X_val[te_cols].astype(str)
        X_test_te = X_tst_fold[te_cols].astype(str)

        tr_enc = TE.fit_transform(X_tr_te, y_tr)
        val_enc = TE.transform(X_val_te)
        tst_enc = TE.transform(X_test_te)

        te_names = [f"_{col}_TE" for col in te_cols]
        X_tr[te_names] = tr_enc.astype('float32')
        X_val[te_names] = val_enc.astype('float32')
        X_tst_fold[te_names] = tst_enc.astype('float32')

        # Drop ID, target, meta cols, and targetencoded strings
        X_tr = X_tr.drop(columns=features_to_drop + te_cols, errors='ignore')
        X_val = X_val.drop(columns=features_to_drop + te_cols, errors='ignore')
        X_tst_fold = X_tst_fold.drop(columns=features_to_drop + te_cols, errors='ignore')

        # LightGBM / XGBoost category casting
        for col in ["LE_Driver", "LE_Race", "LE_Compound", "LE_RaceYear"]:
            X_tr[col] = X_tr[col].astype('category')
            X_val[col] = X_val[col].astype('category')
            X_tst_fold[col] = X_tst_fold[col].astype('category')

        # --------------------
        # 1. LIGHTGBM
        # --------------------
        print("Training LightGBM...")
        model_lgb = lgb.LGBMClassifier(**lgb_params)
        model_lgb.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        val_preds_lgb = model_lgb.predict_proba(X_val)[:, 1]
        oof_preds_lgb[val_idx] = val_preds_lgb
        test_preds_lgb += model_lgb.predict_proba(X_tst_fold)[:, 1] / folds
        score_lgb = roc_auc_score(y_val, val_preds_lgb)
        print(f"LightGBM AUC: {score_lgb:.6f}")

        # --------------------
        # 2. XGBOOST
        # --------------------
        print("Training XGBoost...")
        model_xgb = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=50)
        model_xgb.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        val_preds_xgb = model_xgb.predict_proba(X_val)[:, 1]
        oof_preds_xgb[val_idx] = val_preds_xgb
        test_preds_xgb += model_xgb.predict_proba(X_tst_fold)[:, 1] / folds
        score_xgb = roc_auc_score(y_val, val_preds_xgb)
        print(f"XGBoost AUC: {score_xgb:.6f}")

        # --------------------
        # 3. CATBOOST
        # --------------------
        # 3. CATBOOST
        # --------------------
        print("Training CatBoost...")
        # Cast categories to integers to prevent CatBoost error and train as numeric
        X_tr_cb = X_tr.copy()
        X_val_cb = X_val.copy()
        X_tst_cb = X_tst_fold.copy()
        for col in ["LE_Driver", "LE_Race", "LE_Compound", "LE_RaceYear"]:
            X_tr_cb[col] = X_tr_cb[col].astype(int)
            X_val_cb[col] = X_val_cb[col].astype(int)
            X_tst_cb[col] = X_tst_cb[col].astype(int)

        train_pool = Pool(X_tr_cb, y_tr, weight=w_tr)
        val_pool = Pool(X_val_cb, y_val)

        model_cat = CatBoostClassifier(**cat_params)
        model_cat.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=50,
            verbose=False
        )
        val_preds_cat = model_cat.predict_proba(X_val_cb)[:, 1]
        oof_preds_cat[val_idx] = val_preds_cat
        test_preds_cat += model_cat.predict_proba(X_tst_cb)[:, 1] / folds
        score_cat = roc_auc_score(y_val, val_preds_cat)
        print(f"CatBoost AUC: {score_cat:.6f}")

        # Memory cleanup
        del X_tr, y_tr, w_tr, X_val, y_val, X_tr_orig, y_tr_orig, w_tr_orig
        del X_tr_te, X_val_te, X_test_te, tr_enc, val_enc, tst_enc
        del X_tst_fold
        del model_lgb, model_xgb, model_cat
        del X_tr_cb, X_val_cb, X_tst_cb, train_pool, val_pool
        gc.collect()

    print("\n======================================")
    print("Cross-Validation Training Completed!")
    print("======================================")

    score_lgb_all = roc_auc_score(y_comp, oof_preds_lgb)
    score_xgb_all = roc_auc_score(y_comp, oof_preds_xgb)
    score_cat_all = roc_auc_score(y_comp, oof_preds_cat)

    print(f"Overall OOF LightGBM AUC: {score_lgb_all:.6f}")
    print(f"Overall OOF XGBoost  AUC: {score_xgb_all:.6f}")
    print(f"Overall OOF CatBoost  AUC: {score_cat_all:.6f}")

    # Ensembling via Rank Normalization to avoid scale mismatch
    print("\nApplying rank normalization to OOF predictions before weight optimization...")
    oof_lgb_ranked = rankdata(oof_preds_lgb) / len(oof_preds_lgb)
    oof_xgb_ranked = rankdata(oof_preds_xgb) / len(oof_preds_xgb)
    oof_cat_ranked = rankdata(oof_preds_cat) / len(oof_preds_cat)

    test_lgb_ranked = rankdata(test_preds_lgb) / len(test_preds_lgb)
    test_xgb_ranked = rankdata(test_preds_xgb) / len(test_preds_xgb)
    test_cat_ranked = rankdata(test_preds_cat) / len(test_preds_cat)

    # --------------------
    # ENSEMBLE OPTIMIZATION
    # --------------------
    print("\nOptimizing ensembling weights on rank-normalized predictions...")
    def objective(weights):
        w1, w2, w3 = weights / np.sum(weights)
        blend = w1 * oof_lgb_ranked + w2 * oof_xgb_ranked + w3 * oof_cat_ranked
        return -roc_auc_score(y_comp, blend)

    bounds = [(0, 1), (0, 1), (0, 1)]
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

    best_score = np.inf
    best_weights = None

    for w0 in [[1/3, 1/3, 1/3], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2], [0.0, 1.0, 0.0], [0.1, 0.8, 0.1]]:
        res = minimize(objective, w0, method='SLSQP', bounds=bounds, constraints=constraints)
        if res.fun < best_score:
            best_score = res.fun
            best_weights = res.x

    print(f"Optimal Blending Weights: LightGBM={best_weights[0]:.4f}, XGBoost={best_weights[1]:.4f}, CatBoost={best_weights[2]:.4f}")

    oof_blend_ranked = best_weights[0] * oof_lgb_ranked + best_weights[1] * oof_xgb_ranked + best_weights[2] * oof_cat_ranked
    score_blend = roc_auc_score(y_comp, oof_blend_ranked)
    print(f"Overall Blended OOF AUC (Rank-Normalized): {score_blend:.6f}")

    # For final outputs, we blend the rank-normalized predictions
    test_blend_ranked = best_weights[0] * test_lgb_ranked + best_weights[1] * test_xgb_ranked + best_weights[2] * test_cat_ranked

    # Also calculate the raw probability blend for comparison/Neural Net pipeline
    oof_blend_raw = best_weights[0] * oof_preds_lgb + best_weights[1] * oof_preds_xgb + best_weights[2] * oof_preds_cat
    test_blend_raw = best_weights[0] * test_preds_lgb + best_weights[1] * test_preds_xgb + best_weights[2] * test_preds_cat

    # Save OOF predictions (matching original names for blend_ensemble_nn.py)
    oof_df = pd.DataFrame({
        'id': comp_ids,
        'oof_lgb': oof_preds_lgb,
        'oof_xgb': oof_preds_xgb,
        'oof_cat': oof_preds_cat,
        'oof_blend': oof_blend_raw,          # raw blend is expected by blend_ensemble_nn.py
        'oof_blend_ranked': oof_blend_ranked,
        'target': y_comp
    })
    oof_df.to_csv('oof_predictions.csv', index=False)
    print("OOF predictions saved to oof_predictions.csv")

    # Save GBDT test predictions
    test_gbdts = pd.DataFrame({
        'id': test_ids,
        'test_lgb': test_preds_lgb,
        'test_xgb': test_preds_xgb,
        'test_cat': test_preds_cat,
        'test_blend': test_blend_raw,
        'test_blend_ranked': test_blend_ranked
    })
    test_gbdts.to_csv('test_gbdts.csv', index=False)
    print("Test GBDT predictions saved to test_gbdts.csv")

    # Generate final test predictions (using rank-normalized blend for better generalization)
    sub = pd.DataFrame({
        'id': test_ids,
        'PitNextLap': test_blend_ranked
    })
    sub.to_csv('submission.csv', index=False)
    print("Final submission file saved to submission.csv")

    print("\nSubmission Head:")
    print(sub.head(10))
    print("\nSubmission Summary:")
    print(sub.describe().T)

if __name__ == '__main__':
    main()
