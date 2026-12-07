import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore')

def main():
    print("==================================================")
    print("Blending GBDT Ensemble and PyTorch ResMLP")
    print("==================================================")

    # Load Out-Of-Fold predictions
    print("Loading OOF predictions...")
    gbdt_oof = pd.read_csv('oof_predictions.csv')
    nn_oof = pd.read_csv('oof_resmlp.csv')

    # Merge OOFs on id
    oof = pd.merge(gbdt_oof, nn_oof, on='id')

    y = oof['target']
    oof_gbdt = oof['oof_blend']              # Raw blend from GBDT
    oof_gbdt_ranked = oof['oof_blend_ranked'] # Rank-normalized blend from GBDT
    oof_nn = oof['PitNextLap_ResMLP']
    oof_nn_ranked = rankdata(oof_nn) / len(oof_nn)

    print(f"GBDT Ensemble OOF AUC (Raw): {roc_auc_score(y, oof_gbdt):.6f}")
    print(f"GBDT Ensemble OOF AUC (Ranked): {roc_auc_score(y, oof_gbdt_ranked):.6f}")
    print(f"ResMLP Neural Net OOF AUC: {roc_auc_score(y, oof_nn):.6f}")

    # ---------------------------------------------
    # 1. OPTIMIZE RAW BLENDING
    # ---------------------------------------------
    best_raw_auc = 0.0
    best_raw_w = 1.0

    for w in np.linspace(0.0, 1.0, 1001):
        blend = w * oof_gbdt + (1 - w) * oof_nn
        auc = roc_auc_score(y, blend)
        if auc > best_raw_auc:
            best_raw_auc = auc
            best_raw_w = w

    print(f"\n[Raw Blending] Best w_GBDT: {best_raw_w:.4f} | OOF AUC: {best_raw_auc:.6f}")

    # ---------------------------------------------
    # 2. OPTIMIZE RANK-NORMALIZED BLENDING
    # ---------------------------------------------
    best_ranked_auc = 0.0
    best_ranked_w = 1.0

    for w in np.linspace(0.0, 1.0, 1001):
        blend = w * oof_gbdt_ranked + (1 - w) * oof_nn_ranked
        auc = roc_auc_score(y, blend)
        if auc > best_ranked_auc:
            best_ranked_auc = auc
            best_ranked_w = w

    print(f"[Rank Blending] Best w_GBDT: {best_ranked_w:.4f} | OOF AUC: {best_ranked_auc:.6f}")

    # Load Test Predictions
    print("\nLoading test predictions...")
    nn_test = pd.read_csv('test_resmlp.csv')
    gbdts_test = pd.read_csv('test_gbdts.csv')

    test_merged = pd.merge(gbdts_test, nn_test, on='id')

    # Decide which blending method is superior
    if best_ranked_auc > best_raw_auc:
        print("\n>>> Rank-normalized blending is superior. Applying rank blend...")
        test_gbdt_input = test_merged['test_blend_ranked']
        test_nn_input = rankdata(test_merged['PitNextLap_ResMLP']) / len(test_merged)

        test_blend = best_ranked_w * test_gbdt_input + (1.0 - best_ranked_w) * test_nn_input
        overall_best_auc = best_ranked_auc
    else:
        print("\n>>> Raw probability blending is superior. Applying raw blend...")
        test_gbdt_input = test_merged['test_blend']
        test_nn_input = test_merged['PitNextLap_ResMLP']

        test_blend = best_raw_w * test_gbdt_input + (1.0 - best_raw_w) * test_nn_input
        overall_best_auc = best_raw_auc

    # Generate final test predictions
    sub = pd.DataFrame({
        'id': test_merged['id'],
        'PitNextLap': test_blend
    })

    sub.to_csv('final_submission.csv', index=False)
    print("Final blended submission saved to final_submission.csv")
    print(f"Overall Blended OOF AUC: {overall_best_auc:.6f}")

    print("\nSubmission Head:")
    print(sub.head(10))
    print("\nSubmission Summary:")
    print(sub.describe().T)

if __name__ == '__main__':
    main()
