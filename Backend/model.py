from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np
import joblib
import os
import shap
from xgboost import XGBClassifier
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

FILE_PATH = 'clinvar_conflicting.csv'

def preprocess_data(file_path=FILE_PATH):
    logger.info("Loading dataset...")
    df = pd.read_csv(file_path, low_memory=False)
    logger.info(f"Shape: {df.shape}")

    missing_percent = df.isnull().mean() * 100
    bad_columns = missing_percent[missing_percent > 70].index.tolist()
    if bad_columns:
        logger.info(f"Dropping >70% missing: {bad_columns}")
        df = df.drop(columns=bad_columns)

    numeric_cols = df.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    text_cols = df.select_dtypes(include='object').columns
    df[text_cols] = df[text_cols].fillna('missing')

    score_keywords = ['af_', 'cadd', 'sift', 'polyphen', 'revel']
    score_columns = [col for col in df.columns if any(kw in col.lower() for kw in score_keywords)]
    for col in score_columns:
        if col in df.columns and np.issubdtype(df[col].dtype, np.number):
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            df[col] = df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)

    if 'REF' in df.columns and 'ALT' in df.columns:
        df['ref_length'] = df['REF'].astype(str).str.len()
        df['alt_length'] = df['ALT'].astype(str).str.len()
        df['is_insertion'] = (df['alt_length'] > df['ref_length']).astype(int)
        df['is_deletion']  = (df['alt_length'] < df['ref_length']).astype(int)

    if 'CLASS' not in df.columns:
        raise ValueError("CLASS column missing!")
    y = df['CLASS'].astype(int)
    logger.info(f"CLASS distribution:\n{y.value_counts(normalize=True)}")

    drop_cols = ['CLASS', 'REF', 'ALT', 'CHROM', 'POS', 'AlleleID', 'RS', 'CLNHGVS', 'CLNVI']
    drop_cols += [col for col in df.columns if col.startswith('CLN') and 'SIG' not in col.upper()]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    possible_cats = ['SYMBOL', 'Consequence', 'IMPACT', 'CLNVC']
    cats_to_encode = [col for col in possible_cats if col in df.columns and df[col].nunique() < 25]

    if cats_to_encode:
        logger.info(f"One-hot encoding: {cats_to_encode}")
        df = pd.get_dummies(df, columns=cats_to_encode, drop_first=True)

    X = df.select_dtypes(include=[np.number, bool])

    logger.info(f"Final X shape: {X.shape}, y shape: {y.shape}")
    return X, y


if __name__ == "__main__":
    try:
        os.makedirs('models', exist_ok=True)
        logger.info("Starting preprocessing...")
        X, y = preprocess_data()

        logger.info("Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        logger.info("Training XGBoost...")
        model = XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
            tree_method='hist',
            learning_rate=0.1,
            max_depth=6,
            n_estimators=200,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum() if (y_train == 1).sum() > 0 else 1
        )
        model.fit(X_train, y_train)

        logger.info("Evaluating...")
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        logger.info(f"Accuracy: {acc:.4f}")
        logger.info("\n" + classification_report(y_test, y_pred))

        # ── SHAP Explainer (corrected) ─────────────────────────────────────────
        logger.info("Preparing background data for SHAP...")

        X_train_clean = X_train.copy()
        X_train_clean = X_train_clean.apply(pd.to_numeric, errors='coerce')
        X_train_clean = X_train_clean.fillna(0)

        X_train_np = X_train_clean.to_numpy(dtype=np.float64)

        n_samples = min(400, len(X_train_np))
        indices = np.random.choice(len(X_train_np), size=n_samples, replace=False)
        background_np = X_train_np[indices]

        explainer = shap.TreeExplainer(model, background_np)
        logger.info(f"SHAP explainer created successfully with {n_samples} background samples!")

        logger.info("Saving artifacts...")
        joblib.dump(model, 'models/xgb_model.pkl')
        joblib.dump(explainer, 'models/shap_explainer.pkl')
        joblib.dump(list(X.columns), 'models/feature_columns.pkl')

        logger.info("Done! Check 'models/' folder.")

    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)