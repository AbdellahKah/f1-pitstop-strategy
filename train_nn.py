import os
# Limit glibc memory arenas to prevent RSS memory bloat and fragmentation on CPU
os.environ["MALLOC_ARENA_MAX"] = "2"

import gc
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, TargetEncoder
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)

# Limit PyTorch CPU thread count to prevent memory bloat/CPU thrashing
torch.set_num_threads(2)
torch.set_num_interop_threads(2)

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

# Categories for target encoding
combined['Race_Compound'] = (combined['Race'].astype(str) + '_' + combined['Compound'].astype(str))
combined['Race_Year'] = (combined['Race'].astype(str) + '_' + combined['Year'].astype(str))

# Define model categorical features and target encoding features
cat_cols = ['Driver', 'Compound', 'Race']
te_cols = ['Driver', 'Race', 'Compound', 'RaceYear', 'Race_Compound', 'Race_Year']
num_cols = [c for c in combined.columns if c not in cat_cols + te_cols + [ID, TARGET, "is_orig", "is_pseudo", "sample_weight"]]

# Fill NaNs in num cols just in case
for col in num_cols:
    combined[col] = combined[col].fillna(0)

# Global StandardScaler preprocessing for numeric features
print("Scaling numeric features globally...")
scaler = StandardScaler()
combined[num_cols] = scaler.fit_transform(combined[num_cols]).astype('float32')

# Global Label Encoding for Categoricals
print("Label encoding categorical features...")
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
combined[cat_cols] = encoder.fit_transform(combined[cat_cols].astype(str)).astype('int64')

# Shift unknown categories to a separate valid index
cat_dims = []
for i, col in enumerate(cat_cols):
    num_classes = len(encoder.categories_[i])
    combined[col] = np.where(combined[col] == -1, num_classes, combined[col]).astype('int64')
    cat_dims.append(num_classes + 1)

# Embedding dimensions mapping
emb_dims = [(num_classes, min(50, (num_classes + 1) // 2)) for num_classes in cat_dims]

# Split combined dataset back to train, orig, pseudo, and test
print("Splitting datasets back...")

X_comp = combined[(combined[TARGET].notna()) & (combined['is_orig'] == 0) & (combined['is_pseudo'] == 0)].copy()
y_comp = X_comp[TARGET]
comp_ids = X_comp[ID]

X_orig = combined[(combined[TARGET].notna()) & (combined['is_orig'] == 1)].copy()
y_orig = X_orig[TARGET]

X_pseudo = combined[(combined[TARGET].notna()) & (combined['is_pseudo'] == 1)].copy()
y_pseudo = X_pseudo[TARGET]

X_test = combined[combined[TARGET].isna()].copy()
test_ids = X_test[ID]

# Clean up combined DataFrame to free memory
del combined
gc.collect()

# Build ResMLP Neural Network
class ResidualBlock(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.25):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        self.bn = nn.BatchNorm1d(d_out)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.shortcut = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.linear(x)
        out = self.bn(out)
        out = self.act(out)
        out = self.drop(out)
        return out + residual

class ResMLP(nn.Module):
    def __init__(self, emb_dims, num_numeric_features, hidden_dims=[256, 128, 64], dropout=0.25):
        super().__init__()
        # Embeddings for categorical features
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_classes, emb_dim) for num_classes, emb_dim in emb_dims
        ])

        # Calculate total input features
        total_emb_dim = sum(emb_dim for _, emb_dim in emb_dims)
        in_features = total_emb_dim + num_numeric_features

        layers = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(ResidualBlock(prev_dim, dim, dropout))
            prev_dim = dim
        self.mlp = nn.Sequential(*layers)
        self.out_proj = nn.Linear(prev_dim, 1)

    def forward(self, x_cat, x_num):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [x_num], dim=1)

        features = self.mlp(x)
        logits = self.out_proj(features)
        return logits

# 5-Fold Stratified CV setup
folds = 5
skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

oof_preds_nn = np.zeros(len(X_comp))
test_preds_nn = np.zeros(len(X_test))

print("Starting 5-Fold Cross-Validation training of ResMLP...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

for fold, ((tr_idx, val_idx), (or_tr_idx, or_val_idx)) in enumerate(zip(skf.split(X_comp, y_comp), skf.split(X_orig, y_orig)), 1):
    print(f"\n--- FOLD {fold}/{folds} ---")

    # Stratified split on train/orig
    X_tr = X_comp.iloc[tr_idx].copy()
    y_tr = y_comp.iloc[tr_idx].copy()

    X_val = X_comp.iloc[val_idx].copy()
    y_val = y_comp.iloc[val_idx].copy()

    X_tr_orig = X_orig.iloc[or_tr_idx].copy()
    y_tr_orig = y_orig.iloc[or_tr_idx].copy()

    # Concatenate training fold, original data fold, and entire pseudo labeled test rows
    X_tr_all = pd.concat([X_tr, X_tr_orig, X_pseudo], axis=0).reset_index(drop=True)
    y_tr_all = pd.concat([y_tr, y_tr_orig, y_pseudo], axis=0).reset_index(drop=True)

    # 1. Target Encoding fold-by-fold on string columns to prevent target leakage
    TE = TargetEncoder(cv=5, smooth='auto', shuffle=True, random_state=42)
    X_tr_te = X_tr_all[te_cols].astype(str)
    X_val_te = X_val[te_cols].astype(str)
    X_test_te = X_test[te_cols].astype(str)

    tr_enc = TE.fit_transform(X_tr_te, y_tr_all)
    val_enc = TE.transform(X_val_te)
    tst_enc = TE.transform(X_test_te)

    # Scale TE features fold-by-fold
    scaler_te = StandardScaler()
    tr_te_scaled = scaler_te.fit_transform(tr_enc).astype('float32')
    val_te_scaled = scaler_te.transform(val_enc).astype('float32')
    tst_te_scaled = scaler_te.transform(tst_enc).astype('float32')

    # Extract scaled numeric features and stack target encoded ones
    X_tr_num = np.hstack([X_tr_all[num_cols].values, tr_te_scaled]).astype(np.float32)
    X_val_num = np.hstack([X_val[num_cols].values, val_te_scaled]).astype(np.float32)
    X_tst_num = np.hstack([X_test[num_cols].values, tst_te_scaled]).astype(np.float32)

    # Categorical arrays
    X_tr_cat = X_tr_all[cat_cols].values.astype(np.int64)
    X_val_cat = X_val[cat_cols].values.astype(np.int64)
    X_tst_cat = X_test[cat_cols].values.astype(np.int64)

    y_tr_arr = y_tr_all.values.astype(np.float32)
    y_val_arr = y_val.values.astype(np.float32)

    # Create DataLoaders
    train_ds = TensorDataset(
        torch.from_numpy(X_tr_cat),
        torch.from_numpy(X_tr_num),
        torch.from_numpy(y_tr_arr)
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val_cat),
        torch.from_numpy(X_val_num),
        torch.from_numpy(y_val_arr)
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_tst_cat),
        torch.from_numpy(X_tst_num)
    )

    num_numeric_features = X_tr_num.shape[1]

    # Delete temporary arrays to free RAM
    del X_tr_cat, X_tr_num, y_tr_arr, X_val_cat, X_val_num, y_val_arr, X_tst_cat, X_tst_num
    del X_tr, y_tr, X_val, y_val, X_tr_orig, y_tr_orig, X_tr_all, y_tr_all
    del X_tr_te, X_val_te, X_test_te, tr_enc, val_enc, tst_enc
    del tr_te_scaled, val_te_scaled, tst_te_scaled
    gc.collect()

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    # Initialize Model, Optimizer, Loss, Scheduler
    model = ResMLP(emb_dims=emb_dims, num_numeric_features=num_numeric_features, hidden_dims=[256, 128, 64], dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    best_auc = 0.0
    best_val_preds = None
    best_test_preds = None

    epochs = 20
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_cat_b, x_num_b, y_b in train_loader:
            x_cat_b, x_num_b, y_b = x_cat_b.to(device), x_num_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(x_cat_b, x_num_b).squeeze(1)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(x_cat_b)

        train_loss /= len(train_ds)
        scheduler.step()

        # Evaluate
        model.eval()
        val_preds = []
        with torch.no_grad():
            for x_cat_b, x_num_b, _ in val_loader:
                x_cat_b, x_num_b = x_cat_b.to(device), x_num_b.to(device)
                logits = model(x_cat_b, x_num_b).squeeze(1)
                preds = torch.sigmoid(logits).cpu().numpy()
                val_preds.extend(preds)

        val_auc = roc_auc_score(val_ds.tensors[2].numpy(), val_preds)

        if val_auc > best_auc:
            best_auc = val_auc
            best_val_preds = val_preds

            # Predict test set
            test_preds_epoch = []
            with torch.no_grad():
                for x_cat_b, x_num_b in test_loader:
                    x_cat_b, x_num_b = x_cat_b.to(device), x_num_b.to(device)
                    logits = model(x_cat_b, x_num_b).squeeze(1)
                    preds = torch.sigmoid(logits).cpu().numpy()
                    test_preds_epoch.extend(preds)
            best_test_preds = test_preds_epoch

        print(f"Epoch {epoch:2d}/{epochs} - Train Loss: {train_loss:.4f} - Val AUC: {val_auc:.6f}")

    print(f"Fold {fold} Best Val AUC: {best_auc:.6f}")
    oof_preds_nn[val_idx] = best_val_preds
    test_preds_nn += np.array(best_test_preds) / folds

    # Memory cleanup
    del train_ds, val_ds, test_ds, train_loader, val_loader, test_loader
    del model, optimizer, criterion, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

overall_oof_auc = roc_auc_score(y_comp, oof_preds_nn)
print(f"\n======================================")
print(f"Overall OOF ResMLP AUC: {overall_oof_auc:.6f}")
print(f"======================================")

# Save OOF and Test predictions for ensembling/blending
pd.DataFrame({'id': comp_ids, 'PitNextLap_ResMLP': oof_preds_nn}).to_csv('oof_resmlp.csv', index=False)
pd.DataFrame({'id': test_ids, 'PitNextLap_ResMLP': test_preds_nn}).to_csv('test_resmlp.csv', index=False)
print("OOF ResMLP predictions saved to oof_resmlp.csv")
print("Test ResMLP predictions saved to test_resmlp.csv")
