import os, json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from utils import clean_text

ART = "artifacts"
os.makedirs(ART, exist_ok=True)

def train_email_baseline(df_email: pd.DataFrame, random_state=42):
    df_email = df_email.copy()
    df_email["text_clean"] = df_email["text"].astype(str).apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        df_email["text_clean"], df_email["label"], test_size=0.2, stratify=df_email["label"], random_state=random_state
    )
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(min_df=2, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=300))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    joblib.dump(pipe, os.path.join(ART, "email_baseline.joblib"))
    with open(os.path.join(ART, "email_baseline_meta.json"), "w") as f:
        json.dump({"model":"TFIDF+LogReg","test_report":report, "cm": cm.tolist()}, f, indent=2)
    return report, cm

def email_predict_texts(texts: list):
    model_path = os.path.join(ART, "email_baseline.joblib")
    if not os.path.exists(model_path):
        raise RuntimeError("Email model not found. Train it first.")
    model = joblib.load(model_path)
    texts_clean = [clean_text(t) for t in texts]
    proba = model.predict_proba(texts_clean)[:,1]
    preds = (proba >= 0.5).astype(int)
    return preds.tolist(), proba.tolist()

def train_fb_baseline(X: pd.DataFrame, y: pd.Series, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight="balanced")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    joblib.dump(clf, os.path.join(ART, "fb_baseline.joblib"))
    with open(os.path.join(ART, "fb_baseline_meta.json"), "w") as f:
        json.dump({"model":"RandomForest","test_report":report, "cm": cm.tolist(), "features": list(X.columns)}, f, indent=2)
    return report, cm

def fb_predict_rows(df_numeric: pd.DataFrame):
    meta_path = os.path.join(ART, "fb_baseline_meta.json")
    model_path = os.path.join(ART, "fb_baseline.joblib")
    if not (os.path.exists(meta_path) and os.path.exists(model_path)):
        raise RuntimeError("Facebook model not found. Train it first.")
    meta = json.load(open(meta_path))
    feats = meta["features"]
    model = joblib.load(model_path)
    X = df_numeric[feats].copy()
    X = X.fillna(X.median(numeric_only=True))
    proba = model.predict_proba(X)[:,1] if hasattr(model, "predict_proba") else np.zeros(len(X))
    preds = (proba >= 0.5).astype(int)
    return preds.tolist(), proba.tolist()
