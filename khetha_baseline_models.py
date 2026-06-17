# khetha_baseline_models.py
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from khetha_data_pipeline import KhethaDataPipeline, load_and_merge_datasets

class KhethaBaselineEngine:
    """Builds and validates baseline models using decision trees and logistic regression."""
    
    def __init__(self, X_train, y_train, X_test, y_test, task_type):
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.task_type = task_type
        self.best_model = None

    def build_tree_baseline(self, task_type, max_depth=None, ccp_alpha=0.0):
        """Trains a single decision tree with complexity controls."""
        if task_type == 'classification':
            model = DecisionTreeClassifier(
                max_depth=max_depth,
                ccp_alpha=ccp_alpha,
                random_state=42
            )
        elif task_type == 'regression':
            model = DecisionTreeRegressor(
                max_depth=max_depth,
                ccp_alpha=ccp_alpha,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown task type: {task_type}")
            
        model.fit(self.X_train, self.y_train)
        return model

    def build_logistic_baseline(self, multi_class=False):
        """Trains logistic regression for classification tasks."""
        if multi_class:
            model = LogisticRegression(
                solver='lbfgs',
                max_iter=1000,
                class_weight='balanced',
                multi_class='multinomial',
                random_state=42
            )
        else:
            model = LogisticRegression(
                solver='lbfgs',
                max_iter=1000,
                class_weight='balanced',
                random_state=42
            )
            
        model.fit(self.X_train, self.y_train)
        return model

    def run_cross_validation(self, model, cv_folds=5):
        """Executes K-Fold or StratifiedKFold and returns aggregated metrics."""
        if self.task_type == 'classification':
            # StratifiedKFold is required for classification tasks to preserve class proportions
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            scoring = 'accuracy'
        else:
            # KFold is appropriate for regression tasks
            cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            scoring = 'r2'
            
        scores = cross_val_score(model, self.X_train, self.y_train, cv=cv, scoring=scoring)
        return {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'scores': scores
        }

    def control_tree_complexity(self, max_candidates=10):
        """Finds optimal ccp_alpha to balance bias-variance."""
        # Train a deep unpruned tree to get the cost-complexity pruning path
        if self.task_type == 'classification':
            base_model = DecisionTreeClassifier(random_state=42)
        else:
            base_model = DecisionTreeRegressor(random_state=42)
            
        base_model.fit(self.X_train, self.y_train)
        path = base_model.cost_complexity_pruning_path(self.X_train, self.y_train)
        ccp_alphas = path.ccp_alphas
        
        # Exclude negative alphas
        ccp_alphas = ccp_alphas[ccp_alphas >= 0]
        
        # Subsample ccp_alphas to max_candidates to control runtime
        if len(ccp_alphas) > max_candidates:
            indices = np.linspace(0, len(ccp_alphas) - 1, max_candidates, dtype=int)
            ccp_alphas = ccp_alphas[indices]
            
        # Split self.X_train/y_train to validate the performance of pruning candidates
        if self.task_type == 'classification':
            X_tr, X_val, y_tr, y_val = train_test_split(
                self.X_train, self.y_train, test_size=0.2, random_state=42, stratify=self.y_train
            )
        else:
            X_tr, X_val, y_tr, y_val = train_test_split(
                self.X_train, self.y_train, test_size=0.2, random_state=42
            )
            
        best_score = -np.inf
        best_alpha = 0.0
        
        for alpha in ccp_alphas:
            if self.task_type == 'classification':
                model = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42)
            else:
                model = DecisionTreeRegressor(ccp_alpha=alpha, random_state=42)
                
            model.fit(X_tr, y_tr)
            score = model.score(X_val, y_val)
            
            if score > best_score:
                best_score = score
                best_alpha = alpha
                
        # Re-train best model on the entire training set
        if self.task_type == 'classification':
            best_model = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=42)
        else:
            best_model = DecisionTreeRegressor(ccp_alpha=best_alpha, random_state=42)
            
        best_model.fit(self.X_train, self.y_train)
        self.best_model = best_model
        return best_alpha, best_model

    def visualize_top_splits(self, model, max_depth=3):
        """Plots first 3 levels of the tree for interpretability review."""
        fig, ax = plt.subplots(figsize=(12, 8))
        feature_names = list(self.X_train.columns)
        plot_tree(
            model,
            max_depth=max_depth,
            feature_names=feature_names,
            filled=True,
            ax=ax
        )
        plt.title(f"Khetha Decision Tree splits - Max Depth: {max_depth}")
        plt.savefig("decision_tree_splits.png", bbox_inches='tight')
        plt.close(fig)
        return fig

    def diagnose_model_fit(self, model, model_name="Baseline Model"):
        """Flags overfitting (>15% absolute train-val difference) or underfitting (<0.7 score)."""
        train_score = model.score(self.X_train, self.y_train)
        val_score = model.score(self.X_test, self.y_test)
        
        print(f"[{model_name} Evaluation Summary]")
        print(f"  Train Set Score: {train_score:.4f}")
        print(f"  Validation Set Score: {val_score:.4f}")
        
        # Check for overfitting (train score > validation score by >0.15 absolute)
        if (train_score - val_score) > 0.15:
            print(f"  [Warning] Overfitting detected: Train score ({train_score:.2%}) is >15% higher than Validation score ({val_score:.2%})")
            
        # Check for underfitting (both scores < 0.7)
        if train_score < 0.7 and val_score < 0.7:
            print(f"  [Warning] Underfitting detected: Both Train ({train_score:.2%}) and Validation ({val_score:.2%}) scores are below 0.70")
            
        return train_score, val_score


def compare_linear_vs_tree_on_nonlinear_subset(X_train, y_train, X_test, y_test):
    """Compares Linear Regression vs. Decision Tree Regressor on non-linear subsets of claim cost."""
    # Train standard Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_train = lr.score(X_train, y_train)
    lr_test = lr.score(X_test, y_test)
    
    # Train standard DecisionTreeRegressor (max_depth=5)
    dt = DecisionTreeRegressor(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    dt_train = dt.score(X_train, y_train)
    dt_test = dt.score(X_test, y_test)
    
    print("\n--- Model Comparison on Non-linear Claim Cost Subset ---")
    print(f"Linear Regression R^2: Train = {lr_train:.4f}, Test = {lr_test:.4f}")
    print(f"Decision Tree Regressor R^2: Train = {dt_train:.4f}, Test = {dt_test:.4f}")
    
    if dt_test > lr_test:
        print(f"  Observation: Decision Tree outperforms Linear Regression by {dt_test - lr_test:.4f} in R^2, capturing non-linear relationships.")
    else:
        print(f"  Observation: Models exhibit similar performance on this subset.")


if __name__ == "__main__":
    # Load configuration
    with open("config.json", "r") as f:
        config = json.load(f)
        
    target_col = config["target_col"]
    leakage_cols = config["leakage_cols"]
    key_features = config["key_features"]
    
    # Load raw data and run pipeline from Milestone 1
    raw_df = load_and_merge_datasets()
    pipeline = KhethaDataPipeline(raw_df, leakage_cols=leakage_cols)
    X_train, X_test, y_train, y_test = pipeline.run(target_col, key_features)
    
    # Preprocess splits to turn categorical attributes into dummies
    cat_cols = ["province", "policy_type"]
    X_train_clean = X_train.drop(columns=["incident_date"], errors="ignore")
    X_test_clean = X_test.drop(columns=["incident_date"], errors="ignore")
    
    X_train_enc = pd.get_dummies(X_train_clean, columns=cat_cols, drop_first=True)
    X_test_enc = pd.get_dummies(X_test_clean, columns=cat_cols, drop_first=True)
    X_train_enc, X_test_enc = X_train_enc.align(X_test_enc, join="left", axis=1, fill_value=0)
    
    print("\n==================================================================")
    print("RUNNING MILESTONE 2: CLASSIFICATION BASELINE (FRAUD DETECTION)")
    print("==================================================================")
    
    engine_class = KhethaBaselineEngine(X_train_enc, y_train, X_test_enc, y_test, 'classification')
    
    # 1. Build Single Tree Baseline & Plot
    print("\n1. Building Decision Tree Classifier Baseline...")
    tree_clf = engine_class.build_tree_baseline('classification', max_depth=3)
    engine_class.diagnose_model_fit(tree_clf, "Decision Tree Classifier (max_depth=3)")
    engine_class.visualize_top_splits(tree_clf, max_depth=3)
    print("  Visualisation of tree splits saved to 'decision_tree_splits.png'")
    
    # 2. Build Logistic Regression Baseline
    print("\n2. Building Logistic Regression Baseline...")
    log_reg = engine_class.build_logistic_baseline(multi_class=False)
    engine_class.diagnose_model_fit(log_reg, "Logistic Regression")
    
    # 3. Cross Validation Wrapper
    print("\n3. Running Stratified K-Fold Cross Validation on Logistic Regression...")
    cv_res = engine_class.run_cross_validation(log_reg, cv_folds=5)
    print(f"  CV Results (Accuracy): Mean = {cv_res['mean']:.4f} | Std = {cv_res['std']:.4f}")
    
    # 4. Tree Complexity Control
    print("\n4. Running Cost-Complexity Pruning on Decision Tree Classifier...")
    best_alpha, pruned_tree = engine_class.control_tree_complexity(max_candidates=10)
    print(f"  Optimal ccp_alpha found: {best_alpha:.6f}")
    engine_class.diagnose_model_fit(pruned_tree, "Pruned Decision Tree")
    
    print("\n==================================================================")
    print("RUNNING MILESTONE 2: REGRESSION BASELINE (CLAIM COST ESTIMATION)")
    print("==================================================================")
    
    # Run the pipeline targeting continuous claim amount
    pipeline_reg = KhethaDataPipeline(raw_df, leakage_cols=leakage_cols)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = pipeline_reg.run("claim_amount", key_features)
    
    X_train_reg_clean = X_train_reg.drop(columns=["incident_date"], errors="ignore")
    X_test_reg_clean = X_test_reg.drop(columns=["incident_date"], errors="ignore")
    X_train_reg_enc = pd.get_dummies(X_train_reg_clean, columns=cat_cols, drop_first=True)
    X_test_reg_enc = pd.get_dummies(X_test_reg_clean, columns=cat_cols, drop_first=True)
    X_train_reg_enc, X_test_reg_enc = X_train_reg_enc.align(X_test_reg_enc, join="left", axis=1, fill_value=0)
    
    engine_reg = KhethaBaselineEngine(X_train_reg_enc, y_train_reg, X_test_reg_enc, y_test_reg, 'regression')
    
    # 1. Build Single Tree Baseline
    print("\n1. Building Decision Tree Regressor Baseline...")
    tree_reg = engine_reg.build_tree_baseline('regression', max_depth=3)
    engine_reg.diagnose_model_fit(tree_reg, "Decision Tree Regressor")
    
    # 2. Linear Regression vs Decision Tree Regressor
    compare_linear_vs_tree_on_nonlinear_subset(X_train_reg_enc, y_train_reg, X_test_reg_enc, y_test_reg)
