# khetha_ensemble_optimizer.py
import json
import pandas as pd
import numpy as np
from scipy.stats import randint, loguniform
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score
import optuna
from khetha_data_pipeline import KhethaDataPipeline, load_and_merge_datasets

# Disable optuna logs to keep the terminal output clean unless warnings occur
optuna.logging.set_verbosity(optuna.logging.WARNING)

class KhethaEnsembleOptimizer:
    """Manages ensemble training, hyperparameter search, and nested validation."""
    
    def __init__(self, X_train, y_train, X_test, y_test):
        # Convert inputs to pandas DataFrames/Series if they aren't already, for consistency
        self.X_train = pd.DataFrame(X_train).reset_index(drop=True)
        self.y_train = pd.Series(y_train).reset_index(drop=True)
        self.X_test = pd.DataFrame(X_test).reset_index(drop=True)
        self.y_test = pd.Series(y_test).reset_index(drop=True)
        self.tuned_model = None

    def build_ensembles(self, strategy='random_forest'):
        """Initialises RF, GBM, or AdaBoost based on bias-variance diagnosis."""
        if strategy == 'random_forest':
            # Configure RandomForest (n_estimators, oob_score=True, max_features)
            model = RandomForestClassifier(
                n_estimators=100,
                oob_score=True,
                max_features='sqrt',
                random_state=42
            )
            model.fit(self.X_train, self.y_train)
            print(f"[Random Forest] OOB Score: {model.oob_score_:.4f}")
            return model
            
        elif strategy == 'gradient_boosting':
            # Configure GradientBoosting (learning_rate, n_estimators, subsample)
            # Implements early stopping via staged_predict() monitoring on an internal split
            X_tr, X_val, y_tr, y_val = self._validation_split(self.X_train, self.y_train, test_size=0.2)
            
            model = GradientBoostingClassifier(
                learning_rate=0.1,
                n_estimators=200,
                subsample=0.8,
                random_state=42
            )
            model.fit(X_tr, y_tr)
            
            # Monitor validation error across stages
            val_errors = []
            for y_pred in model.staged_predict(X_val):
                val_errors.append(1.0 - accuracy_score(y_val, y_pred))
                
            best_n_estimators = int(np.argmin(val_errors) + 1)
            print(f"[Gradient Boosting] Staged early stopping found best n_estimators = {best_n_estimators} (Val Error = {val_errors[best_n_estimators-1]:.4f})")
            
            # Re-train on the full training set using optimal estimator count
            best_model = GradientBoostingClassifier(
                learning_rate=0.1,
                n_estimators=best_n_estimators,
                subsample=0.8,
                random_state=42
            )
            best_model.fit(self.X_train, self.y_train)
            return best_model
            
        elif strategy == 'adaboost':
            # Configure AdaBoost (base_estimator=DecisionTreeClassifier(max_depth=1))
            # Handled compatibly for older/newer scikit-learn versions (base_estimator vs estimator)
            base_estimator = DecisionTreeClassifier(max_depth=1, random_state=42)
            try:
                model = AdaBoostClassifier(
                    estimator=base_estimator,
                    n_estimators=50,
                    random_state=42
                )
            except TypeError:
                model = AdaBoostClassifier(
                    base_estimator=base_estimator,
                    n_estimators=50,
                    random_state=42
                )
                
            model.fit(self.X_train, self.y_train)
            
            # Track weight trajectories of base estimators
            weights = model.estimator_weights_
            print(f"[AdaBoost] Base estimator weights trajectory (first 5): {weights[:5]}")
            return model
        else:
            raise ValueError(f"Unknown ensemble strategy: {strategy}")

    def diagnose_bias_variance(self, train_score, val_score, noise_level=0.0):
        """Diagnoses ensemble strategy selection based on bias/variance profile."""
        gap = train_score - val_score
        
        print(f"[Diagnosis Profile] Train: {train_score:.4f} | Val: {val_score:.4f} | Gap: {gap:.4f}")
        if gap > 0.15:
            print("  -> High Variance Profile detected. Bagging (Random Forest) is recommended.")
            return 'random_forest'
        elif train_score < 0.70:
            print("  -> High Bias Profile detected. Boosting (Gradient Boosting / AdaBoost) is recommended.")
            return 'gradient_boosting'
        else:
            if noise_level > 0.1:
                print("  -> Balanced Profile with high noise. Bagging is selected for robustness.")
                return 'random_forest'
            else:
                print("  -> Balanced Profile with low noise. Boosting is selected for sequential correction.")
                return 'gradient_boosting'

    def run_grid_search(self, param_grid, cv=5):
        """Exhaustively searches hyperparameter space."""
        estimator = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1
        )
        grid_search.fit(self.X_train, self.y_train)
        return grid_search.best_params_, grid_search.best_score_, grid_search.cv_results_

    def run_randomized_search(self, param_distributions, n_iter=20, cv=5):
        """Samples distributions to reduce compute while finding near-optimal configs."""
        estimator = RandomForestClassifier(random_state=42)
        rand_search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring='accuracy',
            random_state=42,
            n_jobs=-1
        )
        rand_search.fit(self.X_train, self.y_train)
        
        # Track convergence trajectory
        cv_results = rand_search.cv_results_
        mean_scores = cv_results['mean_test_score']
        trajectory = [np.max(mean_scores[:i+1]) for i in range(len(mean_scores))]
        
        return rand_search.best_params_, rand_search.best_score_, trajectory

    def run_bayesian_optimization(self, n_trials=20):
        """Uses Optuna TPE sampler to intelligently guide search."""
        def objective(trial):
            n_estimators = trial.suggest_int('n_estimators', 10, 100)
            max_depth = trial.suggest_int('max_depth', 2, 8)
            min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
            
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=42,
                n_jobs=-1
            )
            
            # Using 3-fold cross validation for speed
            scores = cross_val_score(model, self.X_train, self.y_train, cv=3, scoring='accuracy')
            return float(np.mean(scores))
            
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)
        return study.best_params, study.best_value

    def nested_cross_validation(self, outer_cv=5, inner_cv=3):
        """Provides unbiased performance estimate by separating tuning from evaluation."""
        outer_skf = StratifiedKFold(n_splits=outer_cv, shuffle=True, random_state=42)
        outer_scores = []
        
        # Outer Loop
        for fold, (train_idx, val_idx) in enumerate(outer_skf.split(self.X_train, self.y_train)):
            X_tr_out, X_val_out = self.X_train.iloc[train_idx], self.X_train.iloc[val_idx]
            y_tr_out, y_val_out = self.y_train.iloc[train_idx], self.y_train.iloc[val_idx]
            
            # Inner Loop hyperparameter tuning
            # GridSearchCV inside outer training folds to prevent information leakage
            inner_estimator = RandomForestClassifier(random_state=42)
            param_grid = {
                'n_estimators': [30, 60],
                'max_depth': [3, 5]
            }
            grid_search = GridSearchCV(
                estimator=inner_estimator,
                param_grid=param_grid,
                cv=inner_cv,
                scoring='accuracy',
                n_jobs=-1
            )
            grid_search.fit(X_tr_out, y_tr_out)
            
            # Evaluate the best inner model on the outer validation fold
            best_model = grid_search.best_estimator_
            score = best_model.score(X_val_out, y_val_out)
            outer_scores.append(score)
            
        # Calculate mean score and 95% Confidence Interval using standard error
        mean_score = np.mean(outer_scores)
        std_err = np.std(outer_scores, ddof=1) / np.sqrt(outer_cv) if outer_cv > 1 else 0.0
        margin_of_error = 1.96 * std_err
        ci_lower = mean_score - margin_of_error
        ci_upper = mean_score + margin_of_error
        
        return {
            'mean_score': float(mean_score),
            'ci_95': (float(ci_lower), float(ci_upper))
        }

    def _validation_split(self, X, y, test_size=0.2):
        """Helper to create stratified split for early stopping validation."""
        return train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)


if __name__ == "__main__":
    # Load configuration
    with open("config.json", "r") as f:
        config = json.load(f)
        
    target_col = config["target_col"]
    leakage_cols = config["leakage_cols"]
    key_features = config["key_features"]
    
    # Run Milestone 1 data pipeline
    raw_df = load_and_merge_datasets()
    pipeline = KhethaDataPipeline(raw_df, leakage_cols=leakage_cols)
    X_train, X_test, y_train, y_test = pipeline.run(target_col, key_features)
    
    # Preprocess splits to dummy-encode categorical columns
    cat_cols = ["province", "policy_type"]
    X_train_clean = X_train.drop(columns=["incident_date"], errors="ignore")
    X_test_clean = X_test.drop(columns=["incident_date"], errors="ignore")
    
    X_train_enc = pd.get_dummies(X_train_clean, columns=cat_cols, drop_first=True)
    X_test_enc = pd.get_dummies(X_test_clean, columns=cat_cols, drop_first=True)
    X_train_enc, X_test_enc = X_train_enc.align(X_test_enc, join="left", axis=1, fill_value=0)
    
    print("\n==================================================================")
    print("RUNNING MILESTONE 3: ENSEMBLE OPTIMISATION & NESTED TUNING")
    print("==================================================================")
    
    optimizer = KhethaEnsembleOptimizer(X_train_enc, y_train, X_test_enc, y_test)
    
    # 1. Ensembles
    print("\n1. Building RandomForestClassifier (Bagging)...")
    rf_model = optimizer.build_ensembles('random_forest')
    
    print("\n2. Building GradientBoostingClassifier (Boosting)...")
    gbm_model = optimizer.build_ensembles('gradient_boosting')
    
    print("\n3. Building AdaBoostClassifier (Boosting)...")
    ada_model = optimizer.build_ensembles('adaboost')
    
    # 2. Bias-Variance Diagnosis
    print("\n4. Running Bias-Variance Selection Diagnosis...")
    # Simulate scores for diagnosis
    optimizer.diagnose_bias_variance(train_score=0.98, val_score=0.82, noise_level=0.05)
    optimizer.diagnose_bias_variance(train_score=0.64, val_score=0.62, noise_level=0.02)
    
    # 3. Grid Search
    print("\n5. Running Grid Search...")
    param_grid = {
        'n_estimators': [20, 50],
        'max_depth': [3, 5]
    }
    best_params, best_score, cv_results = optimizer.run_grid_search(param_grid, cv=3)
    print(f"  Best Grid Params: {best_params} | Best CV Score: {best_score:.4f}")
    
    # 4. Randomized Search
    print("\n6. Running Randomized Search...")
    param_dist = {
        'n_estimators': randint(10, 80),
        'max_depth': randint(2, 6)
    }
    best_params_r, best_score_r, trajectory = optimizer.run_randomized_search(param_dist, n_iter=10, cv=3)
    print(f"  Best Rand Params: {best_params_r} | Best CV Score: {best_score_r:.4f}")
    print(f"  Convergence trajectory (best score at each step): {['%.4f' % score for score in trajectory]}")
    
    # 5. Bayesian Optimization
    print("\n7. Running Bayesian Optimisation via Optuna...")
    best_params_b, best_value_b = optimizer.run_bayesian_optimization(n_trials=15)
    print(f"  Best Bayesian Params: {best_params_b} | Best Value: {best_value_b:.4f}")
    
    # 6. Nested Cross Validation
    print("\n8. Executing Nested Cross Validation (evaluating generalisation)...")
    nested_res = optimizer.nested_cross_validation(outer_cv=5, inner_cv=3)
    print(f"  Nested CV Mean Accuracy: {nested_res['mean_score']:.4f}")
    print(f"  95% Confidence Interval: ({nested_res['ci_95'][0]:.4f}, {nested_res['ci_95'][1]:.4f})")
