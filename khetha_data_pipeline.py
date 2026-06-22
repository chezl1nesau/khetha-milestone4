# khetha_data_pipeline.py
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split

class KhethaDataPipeline:
    """Handles data loading, leakage removal, and stratified splitting for Khetha Mutual."""
    
    def __init__(self, raw_df, task_type=None, leakage_cols=None):
        self.raw_df = raw_df.copy()
        self.task_type = task_type
        self.leakage_cols = leakage_cols or []
        self.X = None
        self.y = None
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None

    def detect_task_type(self, target_col):
        """Determines if the problem is regression or classification."""
        target = self.raw_df[target_col]
        
        # Use .nunique() and .describe() to infer task type
        n_unique = target.nunique()
        desc = target.describe()
        
        # If target has a non-numeric/object type, it is classification
        if not pd.api.types.is_numeric_dtype(target):
            return 'classification'
            
        # For numeric targets: classification if unique count is small (e.g. <= 10)
        # and regression if it has a wide continuous spread
        if n_unique <= 10:
            return 'classification'
        else:
            return 'regression'

    def isolate_features(self, target_col):
        """Separates predictors (X) from outcome (y) and removes leakage."""
        # Drop leakage_cols and target from raw_df to create X
        cols_to_drop = [target_col] + [col for col in self.leakage_cols if col in self.raw_df.columns]
        self.X = self.raw_df.drop(columns=cols_to_drop, errors='ignore')
        
        # Extract y from raw_df
        self.y = self.raw_df[target_col]
        
        # Assertions:
        # 1. No nulls in target
        assert self.y.isnull().sum() == 0, f"Data validation error: Target column '{target_col}' contains null values"
        
        # 2. Consistent index alignment
        assert self.X.shape[0] == len(self.y), "Data validation error: X and y lengths do not match"
        assert (self.X.index == self.y.index).all(), "Data validation error: X and y indices do not align exactly"
        
        # 3. Correct dtypes
        if self.task_type == 'classification':
            assert (pd.api.types.is_integer_dtype(self.y) or 
                    pd.api.types.is_bool_dtype(self.y) or 
                    pd.api.types.is_categorical_dtype(self.y) or 
                    pd.api.types.is_object_dtype(self.y)), f"Data validation error: Classification target '{target_col}' must be discrete"
        elif self.task_type == 'regression':
            assert pd.api.types.is_numeric_dtype(self.y), f"Data validation error: Regression target '{target_col}' must be numeric"

    def split_with_stratification(self, test_size=0.2, random_state=42):
        """Splits data while preserving class/regression distributions."""
        if self.task_type == 'classification':
            # Apply stratify=self.y for classification tasks
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        else:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state
            )
            
        # Verify no index overlap between train and test
        train_indices = set(self.X_train.index)
        test_indices = set(self.X_test.index)
        assert len(train_indices.intersection(test_indices)) == 0, "Data validation error: Overlapping indices found between train and test splits"

    def check_representativeness(self, key_features):
        """Validates that train/test distributions mirror the original data."""
        for feature in key_features:
            if feature not in self.X.columns:
                print(f"[Warning] Feature '{feature}' not found in dataset for representativeness checks.")
                continue
                
            if pd.api.types.is_numeric_dtype(self.X[feature]):
                # Compare mean/std for numeric features
                mean_train = self.X_train[feature].mean()
                mean_test = self.X_test[feature].mean()
                std_train = self.X_train[feature].std()
                std_test = self.X_test[feature].std()
                
                denom_mean = mean_train if mean_train != 0 else 1.0
                mean_diff = abs(mean_train - mean_test) / abs(denom_mean)
                
                denom_std = std_train if (std_train != 0 and not np.isnan(std_train)) else 1.0
                std_diff = abs(std_train - std_test) / abs(denom_std)
                
                if mean_diff > 0.05:
                    print(f"[Warning] Mean of numeric key feature '{feature}' deviates by {mean_diff:.2%} (> 5% threshold) between train/test splits.")
                if std_diff > 0.05:
                    print(f"[Warning] Std of numeric key feature '{feature}' deviates by {std_diff:.2%} (> 5% threshold) between train/test splits.")
            else:
                # Compare proportions for categorical features
                prop_train = self.X_train[feature].value_counts(normalize=True)
                prop_test = self.X_test[feature].value_counts(normalize=True)
                
                all_categories = set(prop_train.index).union(set(prop_test.index))
                for cat in all_categories:
                    p_train = prop_train.get(cat, 0.0)
                    p_test = prop_test.get(cat, 0.0)
                    prop_diff = abs(p_train - p_test)
                    
                    if prop_diff > 0.05:
                        print(f"[Warning] Proportion of class '{cat}' in key feature '{feature}' deviates by {prop_diff:.2%} (> 5% threshold) between train/test splits.")

    def diagnose_class_imbalance(self):
        """Computes imbalance ratio and flags if minority class < 5%."""
        if self.task_type == 'classification':
            counts = self.y.value_counts()
            if len(counts) < 2:
                print("[Warning] Diagnostics: Target has less than two classes.")
                return 1.0, 1.0
                
            minority_count = counts.min()
            majority_count = counts.max()
            minority_proportion = minority_count / len(self.y)
            imbalance_ratio = minority_count / majority_count
            
            print(f"Class Imbalance Diagnostics:")
            print(f"  Minority Class Count: {minority_count} ({minority_proportion:.2%})")
            print(f"  Majority Class Count: {majority_count} ({1 - minority_proportion:.2%})")
            print(f"  Imbalance Ratio (Minority/Majority): {imbalance_ratio:.4f}")
            
            if minority_proportion < 0.05:
                print(f"[Warning] Class Imbalance Alert: Minority class represents only {minority_proportion:.2%} (< 5% threshold) of the dataset.")
                
            return imbalance_ratio, minority_proportion
        else:
            print("Class imbalance diagnostics are only computed for classification tasks.")
            return None, None

    def run(self, target_col, key_features):
        """Orchestrates the pipeline."""
        self.task_type = self.detect_task_type(target_col)
        self.isolate_features(target_col)
        self.split_with_stratification()
        self.check_representativeness(key_features)
        self.diagnose_class_imbalance()
        print(f"Pipeline Complete | Task: {self.task_type} | Train: {len(self.X_train)}, Test: {len(self.X_test)}")
        return self.X_train, self.X_test, self.y_train, self.y_test

def load_and_merge_datasets():
    """Loads all five raw CSV files and merges them into a single raw DataFrame."""
    try:
        policyholders = pd.read_csv("policyholders.csv")
        vehicles = pd.read_csv("vehicles.csv")
        claims = pd.read_csv("claims_data.csv")
        fraud_labels = pd.read_csv("fraud_labels.csv")
        geo_risks = pd.read_csv("geographic_risks.csv")
        
        # 1. Merge policyholders and vehicles on policyholder_id if possible
        if "policyholder_id" in policyholders.columns and "policyholder_id" in vehicles.columns:
            ph_veh = pd.merge(policyholders, vehicles, on="policyholder_id", how="left")
        else:
            ph_veh = policyholders

        # 2. Merge claims with policyholder/vehicle data
        if "policyholder_id" in claims.columns and "policyholder_id" in ph_veh.columns:
            df = pd.merge(claims, ph_veh, on="policyholder_id", how="left")
        else:
            df = claims.copy()
            # If policyholder_id is not in claims, we can merge on province/postal_code
            if "province" in claims.columns and "province" in ph_veh.columns:
                ph_prov = ph_veh.groupby("province").mean(numeric_only=True).reset_index()
                df = pd.merge(df, ph_prov, on="province", how="left")

        # 3. Merge fraud labels on claim_id
        if "claim_id" in df.columns and "claim_id" in fraud_labels.columns:
            # Avoid duplicate target column names if claims already has it
            labels_to_merge = fraud_labels
            if "is_fraud" in df.columns and "is_fraud" in fraud_labels.columns:
                labels_to_merge = fraud_labels.drop(columns=["is_fraud"])
            df = pd.merge(df, labels_to_merge, on="claim_id", how="left")

        # 4. Merge geographic risks on province/postal_code
        if "province" in df.columns and "province" in geo_risks.columns:
            geo_grouped = geo_risks.groupby("province").mean(numeric_only=True).reset_index()
            df = pd.merge(df, geo_grouped, on="province", how="left")
            
        return df
    except FileNotFoundError as e:
        print(f"Error loading datasets: {e}")
        raise

if __name__ == "__main__":
    print("Loading pipeline configuration...")
    with open("config.json", "r") as f:
        config = json.load(f)
        
    target_col = config["target_col"]
    leakage_cols = config["leakage_cols"]
    key_features = config["key_features"]
    
    print("Loading and merging raw datasets...")
    raw_df = load_and_merge_datasets()
    
    print("\n--- Running Pipeline for Classification Task (Fraud Detection) ---")
    pipeline_class = KhethaDataPipeline(raw_df, leakage_cols=leakage_cols)
    X_train_c, X_test_c, y_train_c, y_test_c = pipeline_class.run(target_col, key_features)
    
    print("\n--- Running Pipeline for Regression Task (Claim Cost Estimation) ---")
    # For demonstration of regression task detection, use 'claim_amount' as the target
    pipeline_reg = KhethaDataPipeline(raw_df, leakage_cols=leakage_cols)
    X_train_r, X_test_r, y_train_r, y_test_r = pipeline_reg.run("claim_amount", key_features)
