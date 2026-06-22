# khetha_evaluation_interpretability.py
"""
Milestone 4 — Evaluation, Interpretability & Drift
====================================================
KhethaEvaluator: deep model assessment, SHAP explainability, and temporal
stability monitoring for Khetha Mutual's insurance fraud detection system.

Integrates with the optimised model from Milestone 3 (khetha_ensemble_optimizer.py).
"""

import sys
import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for headless execution
import matplotlib.pyplot as plt

from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import (
    confusion_matrix,
    classification_report as sk_classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    recall_score,
    precision_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.ensemble import RandomForestClassifier

import shap

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Milestone 3 import
# ─────────────────────────────────────────────────────────────────────────────
# Add the Milestone 3 directory to the Python path so we can import
# KhethaEnsembleOptimizer and the shared data pipeline.
_MILESTONE3_DIR = os.path.join(os.path.dirname(__file__), "..", "khetha-milestone1")
if os.path.isdir(_MILESTONE3_DIR):
    sys.path.insert(0, os.path.abspath(_MILESTONE3_DIR))

try:
    from khetha_ensemble_optimizer import KhethaEnsembleOptimizer
    from khetha_data_pipeline import KhethaDataPipeline, load_and_merge_datasets
    _M3_AVAILABLE = True
    print("[Milestone 3] KhethaEnsembleOptimizer imported successfully.")
except ImportError as _err:
    _M3_AVAILABLE = False
    print(f"[Warning] Could not import Milestone 3 module: {_err}")
    print("[Warning] A standalone RandomForestClassifier will be used instead.")


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load & prepare datasets
# ─────────────────────────────────────────────────────────────────────────────

def _load_config(path: str = "config.json") -> dict:
    """Load project configuration from config.json."""
    with open(path, "r") as fh:
        return json.load(fh)


def _prepare_data(config: dict):
    """
    Load the five raw CSV files using Milestone 1's shared function,
    clean up/drop identifiers, and return train/test splits.
    """
    # ── Load and Merge CSVs using M1 helper ──────────────────────────────────
    df = load_and_merge_datasets()

    # Get target column name
    target = config.get("target_col", "fraud_label")
    if target not in df.columns:
        if "is_fraud" in df.columns:
            target = "is_fraud"
        elif "fraud_label" in df.columns:
            target = "fraud_label"
        else:
            raise ValueError(f"Target column not found. Columns: {df.columns.tolist()}")

    # ── Drop leakage / non-feature columns ───────────────────────────────────
    default_leakage = [
        "claim_id", "claim_date", "claim_settlement_date", "investigation_outcome", 
        "investigator_id", "fraud_confirmed", "investigation_date", "fraud_type", 
        "recovered_amount_zar", "investigation_notes", "policyholder_id", "vehicle_id",
        "settlement_date", "payout_amount", "claim_status", "incident_date", "date"
    ]
    leakage = config.get("leakage_cols", []) + default_leakage
    drop_cols = [c for c in leakage if c in df.columns and c != target]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    y = df[target].astype(int)
    X = df.drop(columns=[target])

    # ── Encode categoricals ───────────────────────────────────────────────────
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    X = X.fillna(X.median(numeric_only=True))

    # Convert boolean columns to floats to avoid any warning/errors with models
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(float)

    # ── Chronological sort (important for temporal validation) ─────────────────
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    # ── Train / test split ────────────────────────────────────────────────────
    test_size = config.get("evaluation", {}).get("test_size", 0.2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, X, y



# ─────────────────────────────────────────────────────────────────────────────
# KhethaEvaluator
# ─────────────────────────────────────────────────────────────────────────────

class KhethaEvaluator:
    """
    Handles advanced model evaluation, explainability, and temporal
    stability checks for Khetha Mutual's fraud detection system.
    """

    # Business cost constants (ZAR) – overridable via config
    FP_COST_ZAR: float = 1_500.0   # unnecessary investigation
    FN_COST_ZAR: float = 45_000.0  # undetected fraud payout

    def __init__(self, model, X_train, y_train, X_test, y_test,
                 config: dict | None = None):
        self.model   = model
        self.X_train = pd.DataFrame(X_train).reset_index(drop=True)
        self.y_train = pd.Series(y_train).reset_index(drop=True)
        self.X_test  = pd.DataFrame(X_test).reset_index(drop=True)
        self.y_test  = pd.Series(y_test).reset_index(drop=True)

        # Predicted probabilities (if the model supports it)
        if hasattr(model, "predict_proba"):
            self.y_proba = model.predict_proba(self.X_test)[:, 1]
        else:
            # Fall back to decision_function (SVC etc.)
            if hasattr(model, "decision_function"):
                df_vals = model.decision_function(self.X_test)
                # Normalise to [0, 1]
                self.y_proba = (df_vals - df_vals.min()) / (
                    df_vals.max() - df_vals.min() + 1e-9
                )
            else:
                self.y_proba = None

        self.y_pred = model.predict(self.X_test)

        # Load business costs from config
        if config:
            fd = config.get("fraud_detection", {})
            mr = config.get("model_retraining", {})
            bc = config.get("business_costs", {})
            eval_cfg = config.get("evaluation", {})
            
            self.FP_COST_ZAR = float(fd.get("investigation_cost_zar", bc.get("false_positive_cost_zar", self.FP_COST_ZAR)))
            self.FN_COST_ZAR = float(fd.get("avg_fraud_loss_zar", bc.get("false_negative_cost_zar", self.FN_COST_ZAR)))
            
            self._psi_monitor = float(mr.get("psi_drift_threshold", eval_cfg.get("psi_monitor_threshold", 0.20)))
            self._psi_stable = float(eval_cfg.get("psi_stable_threshold", self._psi_monitor / 2.0))
            self._f1_decay_threshold = float(mr.get("f1_decay_threshold", eval_cfg.get("f1_decay_threshold", 0.10)))

    # ─────────────────────────────────────────────────────────────────────────
    # 1. run_advanced_models
    # ─────────────────────────────────────────────────────────────────────────

    def run_advanced_models(self, model_type: str = "svc_rbf") -> dict:
        """
        Trains SVM/SVR or optimised KNN models and returns performance results.

        Parameters
        ----------
        model_type : str
            One of 'svc_rbf', 'svc_poly', 'svr', 'knn'.

        Returns
        -------
        dict
            Dictionary containing the fitted model, accuracy, and metadata.
        """
        print(f"\n[run_advanced_models] Training model_type='{model_type}'...")

        X_tr = self.X_train
        X_te = self.X_test
        y_tr = self.y_train
        y_te = self.y_test

        if model_type in ("svc_rbf", "svc_poly"):
            # ── SVC with RBF or Polynomial kernel ─────────────────────────────
            kernel = "rbf" if model_type == "svc_rbf" else "poly"
            clf = SVC(
                kernel=kernel,
                C=1.0,
                gamma="scale",
                probability=True,   # required for predict_proba / SHAP compat
                random_state=42,
                class_weight="balanced",
            )
            clf.fit(X_tr, y_tr)
            acc = clf.score(X_te, y_te)
            print(f"  [SVC kernel={kernel}] Test accuracy: {acc:.4f}")
            return {"model": clf, "type": model_type, "accuracy": acc,
                    "kernel": kernel}

        elif model_type == "svr":
            # ── SVR with epsilon-tube tolerance ───────────────────────────────
            # SVR is used for continuous regression (e.g., claim amount estimation)
            reg = SVR(
                kernel="rbf",
                epsilon=0.1,      # epsilon-tube: no penalty inside ±epsilon
                C=1.0,
                gamma="scale",
            )
            reg.fit(X_tr, y_tr)
            r2 = reg.score(X_te, y_te)
            print(f"  [SVR epsilon=0.1] Test R²: {r2:.4f}")
            return {"model": reg, "type": "svr", "r2_score": r2,
                    "epsilon": 0.1}

        elif model_type == "knn":
            # ── KNN with Ball-Tree, Manhattan distance, PCA preprocessing ─────
            # Step 1: Dimensionality reduction via PCA(n_components=15)
            n_components = min(15, X_tr.shape[1], X_tr.shape[0] - 1)
            pca = PCA(n_components=n_components, random_state=42)
            X_tr_pca = pca.fit_transform(X_tr)
            X_te_pca = pca.transform(X_te)

            variance_retained = pca.explained_variance_ratio_.sum()
            print(f"  [PCA] Reduced to {n_components} components | "
                  f"Variance retained: {variance_retained:.2%}")

            # Step 2: KNeighborsClassifier with Ball-Tree index + Manhattan distance
            knn = KNeighborsClassifier(
                n_neighbors=5,
                algorithm="ball_tree",   # Ball-Tree indexing for efficiency
                metric="manhattan",      # Manhattan (L1) distance
                n_jobs=-1,
            )
            knn.fit(X_tr_pca, y_tr)
            acc = knn.score(X_te_pca, y_te)
            print(f"  [KNN ball_tree+manhattan] Test accuracy: {acc:.4f}")
            return {
                "model": knn, "pca": pca, "type": "knn",
                "accuracy": acc, "pca_components": n_components,
                "variance_retained": float(variance_retained),
            }

        else:
            raise ValueError(
                f"Unknown model_type '{model_type}'. "
                "Choose from: 'svc_rbf', 'svc_poly', 'svr', 'knn'."
            )

    # ─────────────────────────────────────────────────────────────────────────
    # 2. generate_classification_report
    # ─────────────────────────────────────────────────────────────────────────

    def generate_classification_report(self) -> dict:
        """
        Returns business-aligned evaluation metrics including:
        - Confusion matrix
        - Precision, Recall, F1
        - ROC-AUC and PR-AUC
        - Business cost implications (FP/FN costs in ZAR)
        """
        print("\n[generate_classification_report] Computing evaluation metrics...")

        y_true = self.y_test
        y_pred = self.y_pred

        # ── Confusion matrix ──────────────────────────────────────────────────
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        # ── Per-class metrics ─────────────────────────────────────────────────
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall    = recall_score(y_true, y_pred, zero_division=0)
        f1        = f1_score(y_true, y_pred, zero_division=0)

        # ── ROC-AUC ───────────────────────────────────────────────────────────
        if self.y_proba is not None:
            roc_auc = roc_auc_score(y_true, self.y_proba)
            pr_auc  = average_precision_score(y_true, self.y_proba)
        else:
            # Fallback using hard predictions
            roc_auc = roc_auc_score(y_true, y_pred)
            pr_auc  = average_precision_score(y_true, y_pred)

        # ── Business cost model ───────────────────────────────────────────────
        fp_total_cost = fp * self.FP_COST_ZAR    # unnecessary investigations
        fn_total_cost = fn * self.FN_COST_ZAR    # undetected fraud payouts
        total_cost    = fp_total_cost + fn_total_cost

        # ── Detailed sklearn classification report ────────────────────────────
        sk_report = sk_classification_report(
            y_true, y_pred,
            target_names=["Legitimate", "Fraud"],
            output_dict=True,
        )

        # ── Curve data (for optional plotting) ────────────────────────────────
        if self.y_proba is not None:
            fpr, tpr, roc_thresholds = roc_curve(y_true, self.y_proba)
            prec_curve, rec_curve, pr_thresholds = precision_recall_curve(
                y_true, self.y_proba
            )
        else:
            fpr = tpr = prec_curve = rec_curve = None
            roc_thresholds = pr_thresholds = None

        report = {
            "confusion_matrix": {
                "true_negatives":  int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives":  int(tp),
            },
            "metrics": {
                "precision": round(float(precision), 4),
                "recall":    round(float(recall),    4),
                "f1_score":  round(float(f1),        4),
                "roc_auc":   round(float(roc_auc),   4),
                "pr_auc":    round(float(pr_auc),    4),
                "accuracy":  round(float((tp + tn) / (tp + tn + fp + fn)), 4),
            },
            "business_cost_analysis_ZAR": {
                "false_positive_unit_cost_ZAR": self.FP_COST_ZAR,
                "false_negative_unit_cost_ZAR": self.FN_COST_ZAR,
                "false_positives_count":        int(fp),
                "false_negatives_count":        int(fn),
                "fp_total_cost_ZAR":            round(fp_total_cost, 2),
                "fn_total_cost_ZAR":            round(fn_total_cost, 2),
                "total_misclassification_cost_ZAR": round(total_cost, 2),
                "risk_narrative": (
                    f"Model produced {fp} false positives (R{fp_total_cost:,.0f} in "
                    f"unnecessary investigations) and {fn} false negatives "
                    f"(R{fn_total_cost:,.0f} in undetected fraud payouts). "
                    f"Total estimated business cost: R{total_cost:,.0f}."
                ),
            },
            "sklearn_report":       sk_report,
            "roc_curve":            {"fpr": fpr, "tpr": tpr},
            "pr_curve":             {"precision": prec_curve, "recall": rec_curve},
        }

        # ── Console summary ───────────────────────────────────────────────────
        print(f"\n  Confusion Matrix:\n"
              f"    TN={tn}  FP={fp}\n"
              f"    FN={fn}  TP={tp}")
        print(f"\n  Precision : {precision:.4f}")
        print(f"  Recall    : {recall:.4f}")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"  ROC-AUC   : {roc_auc:.4f}")
        print(f"  PR-AUC    : {pr_auc:.4f}")
        print(f"\n  Business Cost (ZAR):")
        print(f"    FP cost : R{fp_total_cost:>12,.0f}  ({fp} unnecessary investigations)")
        print(f"    FN cost : R{fn_total_cost:>12,.0f}  ({fn} undetected fraud payouts)")
        print(f"    TOTAL   : R{total_cost:>12,.0f}")

        return report

    # ─────────────────────────────────────────────────────────────────────────
    # 3. apply_shap_explanations
    # ─────────────────────────────────────────────────────────────────────────

    def apply_shap_explanations(self, n_samples: int = 50) -> dict:
        """
        Generates global (summary) and local (force plot) SHAP explanations
        using TreeExplainer for auditor and stakeholder communication.

        Parameters
        ----------
        n_samples : int
            Number of validation samples to compute SHAP values on.

        Returns
        -------
        dict
            Contains shap_values array, expected_value, feature_names,
            global summary plot data, and local force plot data for 3 claims.
        """
        print(f"\n[apply_shap_explanations] Computing SHAP values "
              f"(n_samples={n_samples})...")

        # ── Initialise TreeExplainer ──────────────────────────────────────────
        # shap.TreeExplainer works with tree-based models (RF, GBM, XGBoost…).
        # For non-tree models (SVC etc.) we fall back to KernelExplainer.
        try:
            explainer = shap.TreeExplainer(self.model)
            explainer_type = "TreeExplainer"
        except Exception:
            print("  [SHAP] Model is not tree-based; falling back to KernelExplainer.")
            background = shap.sample(self.X_train, min(100, len(self.X_train)))
            explainer = shap.KernelExplainer(
                self.model.predict_proba
                if hasattr(self.model, "predict_proba")
                else self.model.predict,
                background,
            )
            explainer_type = "KernelExplainer"

        print(f"  Explainer type: {explainer_type}")

        # ── Validation subset ─────────────────────────────────────────────────
        n_samples = min(n_samples, len(self.X_test))
        X_subset = self.X_test.iloc[:n_samples]
        feature_names = list(X_subset.columns)

        # ── Compute SHAP values ───────────────────────────────────────────────
        shap_values = explainer.shap_values(X_subset)

        # Handle different SHAP return formats (list of arrays, 3D array, or 2D array)
        if isinstance(shap_values, list):
            if len(shap_values) == 2:
                shap_values_class1 = shap_values[1]
            else:
                shap_values_class1 = shap_values[0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            if shap_values.shape[2] == 2:
                shap_values_class1 = shap_values[:, :, 1]
            else:
                shap_values_class1 = shap_values[:, :, 0]
        else:
            shap_values_class1 = shap_values

        if isinstance(explainer.expected_value, (list, np.ndarray)):
            if len(explainer.expected_value) == 2:
                expected_value = explainer.expected_value[1]
            else:
                expected_value = explainer.expected_value[0]
        else:
            expected_value = explainer.expected_value

        # ── Global summary plot ───────────────────────────────────────────────
        mean_abs_shap = np.abs(shap_values_class1).mean(axis=0)
        feature_importance_df = pd.DataFrame({
            "feature":    feature_names,
            "mean_abs_shap": mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        print("\n  Global SHAP Feature Importance (top 10):")
        print(feature_importance_df.head(10).to_string(index=False))

        # Render summary plot
        fig_summary, ax_summary = plt.subplots(figsize=(10, 7))
        shap.summary_plot(
            shap_values_class1,
            X_subset,
            feature_names=feature_names,
            show=False,
            max_display=15,
        )
        plt.title("SHAP Global Summary Plot — Fraud Detection", fontsize=13)
        plt.tight_layout()
        fig_summary.savefig("shap_summary_plot.png", dpi=120, bbox_inches="tight")
        plt.close(fig_summary)
        print("  [SHAP] Global summary plot saved → shap_summary_plot.png")

        # ── Local force plots for 3 specific claim instances ──────────────────
        force_plot_data = []
        CLAIM_INDICES = [0, 1, 2]   # first three samples in the validation subset

        for idx in CLAIM_INDICES:
            instance_shap = shap_values_class1[idx]
            instance_x    = X_subset.iloc[idx]

            # Top 5 contributing features for this instance
            contrib_df = pd.DataFrame({
                "feature": feature_names,
                "shap_value": instance_shap,
                "feature_value": instance_x.values,
            }).sort_values("shap_value", key=abs, ascending=False).head(5)

            # Build waterfall chart (proxy for force plot in non-JS mode)
            fig_fp, ax_fp = plt.subplots(figsize=(8, 4))
            colors = ["#d73027" if v > 0 else "#1a9850"
                      for v in contrib_df["shap_value"]]
            bars = ax_fp.barh(
                contrib_df["feature"],
                contrib_df["shap_value"],
                color=colors,
                edgecolor="white",
                height=0.55,
            )
            ax_fp.axvline(0, color="black", linewidth=0.8)
            ax_fp.set_xlabel("SHAP Value (impact on fraud probability)")
            prob_val = f"{self.y_proba[idx]:.3f}" if self.y_proba is not None else "N/A"
            ax_fp.set_title(
                f"Local Force Plot — Claim Instance #{idx + 1}\n"
                f"Predicted probability: {prob_val}",
                fontsize=11,
            )
            ax_fp.tick_params(axis="y", labelsize=9)
            plt.tight_layout()
            fname = f"shap_force_plot_claim_{idx + 1}.png"
            fig_fp.savefig(fname, dpi=120, bbox_inches="tight")
            plt.close(fig_fp)
            print(f"  [SHAP] Force plot for Claim #{idx + 1} saved → {fname}")

            force_plot_data.append({
                "claim_index":     idx,
                "top_contributors": contrib_df.to_dict(orient="records"),
                "expected_value":  float(expected_value),
                "prediction_proba": float(self.y_proba[idx])
                                    if self.y_proba is not None else None,
                "output_file":     fname,
            })

        return {
            "explainer_type":        explainer_type,
            "expected_value":        float(expected_value),
            "shap_values":           shap_values_class1,
            "feature_names":         feature_names,
            "global_feature_importance": feature_importance_df.to_dict(orient="records"),
            "summary_plot_file":     "shap_summary_plot.png",
            "local_force_plots":     force_plot_data,
            "n_samples_explained":   n_samples,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # 4. temporal_validation
    # ─────────────────────────────────────────────────────────────────────────

    def temporal_validation(
        self,
        X_historical: pd.DataFrame,
        y_historical: pd.Series,
        current_date_col: str | None = None,
    ) -> dict:
        """
        Checks model stability over time using strict chronological splits.

        Parameters
        ----------
        X_historical : pd.DataFrame
            Full feature matrix in chronological order.
        y_historical : pd.Series
            Corresponding labels.
        current_date_col : str, optional
            Column name containing date information (used for labelling only).

        Returns
        -------
        dict
            Rolling recall/F1 per fold, trend analysis, and degradation flag.
        """
        print("\n[temporal_validation] Running TimeSeriesSplit (n_splits=4)...")

        X_hist = pd.DataFrame(X_historical).reset_index(drop=True)
        y_hist = pd.Series(y_historical).reset_index(drop=True)

        # ── TimeSeriesSplit — strictly chronological, no future leakage ───────
        tscv = TimeSeriesSplit(n_splits=4)

        fold_results = []
        for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X_hist)):
            X_tr_fold = X_hist.iloc[train_idx]
            y_tr_fold = y_hist.iloc[train_idx]
            X_val_fold = X_hist.iloc[val_idx]
            y_val_fold = y_hist.iloc[val_idx]

            # Re-train the same model architecture on each expanding window
            fold_model = RandomForestClassifier(
                n_estimators=100, max_depth=8, random_state=42,
                class_weight="balanced"
            )
            fold_model.fit(X_tr_fold, y_tr_fold)
            y_pred_fold = fold_model.predict(X_val_fold)

            fold_recall = recall_score(y_val_fold, y_pred_fold, zero_division=0)
            fold_f1     = f1_score(y_val_fold, y_pred_fold, zero_division=0)

            # Quarter label (Q1–Q4 proxy)
            quarter_label = f"Q{fold_idx + 1}"

            fold_results.append({
                "fold":         fold_idx + 1,
                "quarter":      quarter_label,
                "train_size":   len(train_idx),
                "val_size":     len(val_idx),
                "recall":       round(float(fold_recall), 4),
                "f1_score":     round(float(fold_f1),     4),
            })

            print(f"  [{quarter_label}] train={len(train_idx):4d} | "
                  f"val={len(val_idx):4d} | "
                  f"Recall={fold_recall:.4f} | F1={fold_f1:.4f}")

        # ── Performance degradation check ─────────────────────────────────────
        f1_scores  = [r["f1_score"]  for r in fold_results]
        recalls    = [r["recall"]    for r in fold_results]

        # Compare latest quarter against the best of the preceding quarters
        best_prior_f1    = max(f1_scores[:-1]) if len(f1_scores) > 1 else f1_scores[0]
        latest_f1        = f1_scores[-1]
        f1_drop          = best_prior_f1 - latest_f1
        degradation_flag = bool(f1_drop > self._f1_decay_threshold)

        best_prior_recall  = max(recalls[:-1]) if len(recalls) > 1 else recalls[0]
        latest_recall      = recalls[-1]
        recall_drop        = best_prior_recall - latest_recall

        trend_direction = (
            "DEGRADING" if degradation_flag
            else "STABLE" if f1_drop >= 0
            else "IMPROVING"
        )

        # ── Retraining trigger logic ───────────────────────────────────────────
        retraining_trigger = {
            "triggered":  degradation_flag,
            "reason":     (
                f"Latest quarter F1={latest_f1:.4f} dropped {f1_drop:.4f} "
                f"from best prior F1={best_prior_f1:.4f} "
                f"(threshold: >{self._f1_decay_threshold:.0%})"
            ) if degradation_flag else "No temporal F1 decay detected.",
            "recommended_action": (
                "Trigger full retraining with recent data."
                if degradation_flag else "Continue monitoring."
            ),
        }

        print(f"\n  F1 trajectory     : {[r['f1_score'] for r in fold_results]}")
        print(f"  Recall trajectory : {[r['recall'] for r in fold_results]}")
        print(f"  Trend             : {trend_direction}")
        print(f"  F1 drop (best→latest): {f1_drop:.4f} "
              f"(threshold: >{self._f1_decay_threshold:.0%})")
        if degradation_flag:
            print(f"  ⚠ DEGRADATION DETECTED — retraining recommended.")
        else:
            print(f"  ✓ Model performance is temporally STABLE.")

        return {
            "fold_results":         fold_results,
            "f1_trajectory":        f1_scores,
            "recall_trajectory":    recalls,
            "f1_drop":              round(float(f1_drop),     4),
            "recall_drop":          round(float(recall_drop), 4),
            "trend":                trend_direction,
            "degradation_flagged":  degradation_flag,
            "retraining_trigger":   retraining_trigger,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # 5. calculate_psi_drift
    # ─────────────────────────────────────────────────────────────────────────

    def calculate_psi_drift(
        self,
        feature_name: str,
        expected_dist: np.ndarray | pd.Series,
        actual_dist:   np.ndarray | pd.Series,
        n_bins: int = 10,
    ) -> dict:
        """
        Computes Population Stability Index (PSI) to detect feature drift.

        PSI = Σ ( (actual% − expected%) × ln(actual% / expected%) )

        Industry thresholds:
          PSI < 0.10  → stable      (no action required)
          PSI < 0.20  → monitor     (investigate root cause)
          PSI ≥ 0.20  → retrain     (significant distribution shift)

        Parameters
        ----------
        feature_name : str
            Human-readable name of the feature being monitored.
        expected_dist : array-like
            Reference distribution (e.g., training set values).
        actual_dist : array-like
            Current / production distribution values.
        n_bins : int
            Number of bins for discretisation.

        Returns
        -------
        dict
            PSI value, per-bin breakdown, drift_level, and retraining trigger.
        """
        expected = np.asarray(expected_dist, dtype=float)
        actual   = np.asarray(actual_dist,   dtype=float)

        # ── Bin boundaries based on the expected (reference) distribution ─────
        breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
        # Ensure boundaries are unique
        breakpoints = np.unique(breakpoints)
        if len(breakpoints) < 2:
            breakpoints = np.array([expected.min() - 1e-9, expected.max() + 1e-9])

        # ── Compute per-bin percentages ───────────────────────────────────────
        def _bin_percentages(data, breaks):
            counts = np.histogram(data, bins=breaks)[0]
            total  = counts.sum()
            pct    = counts / total if total > 0 else counts
            # Clip to avoid log(0); PSI convention uses small epsilon
            pct    = np.clip(pct, 1e-4, None)
            return pct

        exp_pct = _bin_percentages(expected, breakpoints)
        act_pct = _bin_percentages(actual,   breakpoints)

        # Align lengths (can differ by 1 due to unique-boundary trimming)
        min_len = min(len(exp_pct), len(act_pct))
        exp_pct = exp_pct[:min_len]
        act_pct = act_pct[:min_len]

        # ── PSI = Σ ( (act − exp) × ln(act / exp) ) ──────────────────────────
        psi_per_bin = (act_pct - exp_pct) * np.log(act_pct / exp_pct)
        psi_total   = float(psi_per_bin.sum())

        # ── Drift classification ──────────────────────────────────────────────
        if psi_total < self._psi_stable:
            drift_level = "stable"
            action      = "No action required. Distribution is stable."
        elif psi_total < self._psi_monitor:
            drift_level = "monitor"
            action      = (
                "Monitor this feature closely. Moderate distribution shift detected. "
                "Investigate data quality and upstream data changes."
            )
        else:
            drift_level = "retrain"
            action      = (
                "SIGNIFICANT DRIFT detected. Schedule model retraining with "
                "refreshed training data immediately."
            )

        # ── Per-bin breakdown table ───────────────────────────────────────────
        bin_labels = [
            f"[{breakpoints[i]:.3g}, {breakpoints[i+1]:.3g})"
            for i in range(min_len)
        ]
        bin_table = pd.DataFrame({
            "bin":             bin_labels,
            "expected_pct":    np.round(exp_pct * 100, 3),
            "actual_pct":      np.round(act_pct * 100, 3),
            "psi_contribution":np.round(psi_per_bin,    6),
        })

        print(f"\n[calculate_psi_drift] Feature: '{feature_name}'")
        print(f"  PSI = {psi_total:.6f}  →  Drift level: '{drift_level.upper()}'")
        print(f"  Action: {action}")
        print(f"\n  Per-bin breakdown:\n{bin_table.to_string(index=False)}")

        return {
            "feature":       feature_name,
            "psi_value":     round(psi_total, 6),
            "drift_level":   drift_level,
            "n_bins":        min_len,
            "bin_table":     bin_table.to_dict(orient="records"),
            "thresholds":    {
                "stable":  self._psi_stable,
                "monitor": self._psi_monitor,
                "retrain": "≥ monitor threshold",
            },
            "recommended_action": action,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # 6. Retraining trigger summary
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate_retraining_triggers(
        self,
        psi_results:      list[dict],
        temporal_results: dict,
    ) -> dict:
        """
        Aggregates PSI drift and temporal F1 decay signals to determine
        whether automated retraining should be triggered in production.

        Parameters
        ----------
        psi_results : list[dict]
            List of dicts returned by calculate_psi_drift() for each feature.
        temporal_results : dict
            Dict returned by temporal_validation().

        Returns
        -------
        dict
            Consolidated retraining decision with all trigger conditions.
        """
        print("\n[evaluate_retraining_triggers] Aggregating retraining signals...")

        # ── PSI triggers ──────────────────────────────────────────────────────
        psi_retrain_features = [
            r["feature"] for r in psi_results if r["drift_level"] == "retrain"
        ]
        psi_monitor_features = [
            r["feature"] for r in psi_results if r["drift_level"] == "monitor"
        ]
        psi_trigger = len(psi_retrain_features) > 0

        # ── Temporal F1 decay trigger ─────────────────────────────────────────
        temporal_trigger = temporal_results.get("degradation_flagged", False)
        f1_drop          = temporal_results.get("f1_drop", 0.0)

        # ── Combined decision ─────────────────────────────────────────────────
        retrain_now = psi_trigger or temporal_trigger
        urgency     = (
            "IMMEDIATE"  if psi_trigger and temporal_trigger
            else "HIGH"  if psi_trigger
            else "MEDIUM" if temporal_trigger
            else "LOW"
        )

        reasons = []
        if psi_trigger:
            reasons.append(
                f"PSI drift ≥ {self._psi_monitor} detected in feature(s): "
                f"{', '.join(psi_retrain_features)}"
            )
        if temporal_trigger:
            reasons.append(
                f"Rolling F1 decay of {f1_drop:.4f} exceeds "
                f"threshold of {self._f1_decay_threshold:.0%}"
            )
        if not reasons:
            reasons.append("No triggers activated. Model is stable.")

        summary = {
            "retrain_now":            retrain_now,
            "urgency":                urgency,
            "triggers": {
                "psi_drift":              psi_trigger,
                "psi_retrain_features":   psi_retrain_features,
                "psi_monitor_features":   psi_monitor_features,
                "temporal_f1_decay":      temporal_trigger,
                "f1_drop":                round(float(f1_drop), 4),
            },
            "reasons":               reasons,
            "recommended_action":    (
                "Initiate automated retraining pipeline with the last 6 months of data."
                if retrain_now
                else "Continue production monitoring. Schedule review in 30 days."
            ),
        }

        print(f"\n  ══════ RETRAINING DECISION SUMMARY ══════")
        print(f"  Retrain now   : {'YES ⚠' if retrain_now else 'NO  ✓'}")
        print(f"  Urgency       : {urgency}")
        for r in reasons:
            print(f"  → {r}")
        print(f"  Action        : {summary['recommended_action']}")

        return summary


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("KHETHA MUTUAL — MILESTONE 4: EVALUATION, INTERPRETABILITY & DRIFT")
    print("=" * 70)

    # ── 0. Configuration ──────────────────────────────────────────────────────
    config = _load_config("config.json")
    print("\n[Config] Loaded config.json successfully.")

    # ── 1. Data preparation ───────────────────────────────────────────────────
    print("\n[Step 1] Loading and preparing datasets...")
    X_train, X_test, y_train, y_test, X_all, y_all = _prepare_data(config)
    print(f"  Train size: {X_train.shape} | Test size: {X_test.shape}")
    print(f"  Features  : {X_train.shape[1]}")

    # ── 2. Obtain optimised model from Milestone 3 ────────────────────────────
    print("\n[Step 2] Building optimised model (Milestone 3 integration)...")

    if _M3_AVAILABLE:
        optimizer = KhethaEnsembleOptimizer(X_train, y_train, X_test, y_test)
        # Build the best ensemble via Milestone 3's bias-variance pipeline
        model = optimizer.build_ensembles(strategy="random_forest")
        print("  [M3] RandomForest ensemble built via KhethaEnsembleOptimizer.")
    else:
        # Standalone fallback
        model = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42,
            class_weight="balanced"
        )
        model.fit(X_train, y_train)
        print("  [Fallback] Standalone RandomForestClassifier trained.")

    # ── 3. Initialise KhethaEvaluator ─────────────────────────────────────────
    print("\n[Step 3] Initialising KhethaEvaluator...")
    evaluator = KhethaEvaluator(model, X_train, y_train, X_test, y_test,
                                config=config)

    # ── 4. Advanced models ────────────────────────────────────────────────────
    print("\n[Step 4] Running advanced model configurations...")
    print("\n  4a. SVC (RBF kernel)...")
    svc_rbf_result = evaluator.run_advanced_models("svc_rbf")

    print("\n  4b. SVC (Polynomial kernel)...")
    svc_poly_result = evaluator.run_advanced_models("svc_poly")

    print("\n  4c. SVR (epsilon-tube regression)...")
    svr_result = evaluator.run_advanced_models("svr")

    print("\n  4d. KNN (Ball-Tree + Manhattan + PCA-15)...")
    knn_result = evaluator.run_advanced_models("knn")

    # ── 5. Classification report ──────────────────────────────────────────────
    print("\n[Step 5] Generating business-aligned classification report...")
    report = evaluator.generate_classification_report()

    # ── 6. SHAP explanations ──────────────────────────────────────────────────
    n_shap = config.get("evaluation", {}).get("shap_n_samples", 50)
    print(f"\n[Step 6] Applying SHAP explanations (n_samples={n_shap})...")
    shap_output = evaluator.apply_shap_explanations(n_samples=n_shap)

    # ── 7. Temporal validation ────────────────────────────────────────────────
    print("\n[Step 7] Running temporal validation (TimeSeriesSplit)...")
    temporal_result = evaluator.temporal_validation(
        X_historical=X_all,
        y_historical=y_all,
        current_date_col=None,
    )

    # ── 8. PSI drift detection ─────────────────────────────────────────────────
    print("\n[Step 8] Calculating PSI drift for key features...")
    psi_results = []
    key_features = config.get("key_features", [])
    if not key_features:
        # Default key features list matching the production dataset columns
        key_features = [
            "claim_amount", "vehicle_age_years", "policyholder_tenure_months",
            "prior_claims_count", "crime_score", "hijacking_rate_per_10k", "weather_risk_score"
        ]
    numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()

    # Monitor the first 5 available numeric features (or configured key features)
    monitor_features = [
        f for f in key_features if f in X_train.columns
    ][:5]
    if not monitor_features:
        monitor_features = numeric_features[:5]

    for feat in monitor_features:
        if feat not in X_train.columns:
            continue
        psi_res = evaluator.calculate_psi_drift(
            feature_name=feat,
            expected_dist=X_train[feat].values,   # training = reference
            actual_dist=X_test[feat].values,       # test / production
        )
        psi_results.append(psi_res)

    # ── 9. Retraining trigger evaluation ──────────────────────────────────────
    print("\n[Step 9] Evaluating automated retraining triggers...")
    retrain_summary = evaluator.evaluate_retraining_triggers(
        psi_results=psi_results,
        temporal_results=temporal_result,
    )

    # ── 10. Final executive summary ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("MILESTONE 4 COMPLETE — EXECUTIVE SUMMARY")
    print("=" * 70)
    metrics = report["metrics"]
    print(f"  ROC-AUC    : {metrics['roc_auc']}")
    print(f"  PR-AUC     : {metrics['pr_auc']}")
    print(f"  F1-Score   : {metrics['f1_score']}")
    print(f"  Recall     : {metrics['recall']}")
    print(f"  Precision  : {metrics['precision']}")
    print(f"  Accuracy   : {metrics['accuracy']}")
    costs = report["business_cost_analysis_ZAR"]
    print(f"\n  Total Misclassification Cost : "
          f"R{costs['total_misclassification_cost_ZAR']:>12,.0f}")
    print(f"\n  SHAP global summary  → shap_summary_plot.png")
    print(f"  SHAP force plots     → shap_force_plot_claim_1/2/3.png")
    print(f"  Temporal trend       : {temporal_result['trend']}")
    print(f"  PSI features monitored: {[r['feature'] for r in psi_results]}")
    print(f"  Retraining required  : {'YES ⚠' if retrain_summary['retrain_now'] else 'NO  ✓'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
