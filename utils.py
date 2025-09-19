import re
import pandas as pd

def clean_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"(https?://\S+|www\.\S+)", " <URL> ", s)
    s = re.sub(r"\b[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}\b", " <EMAIL> ", s)
    s = re.sub(r"\b\+?\d[\d\s\-]{7,}\b", " <PHONE> ", s)
    s = re.sub(r"\d+", " <NUM> ", s)
    s = re.sub(r"[^\w\s<>]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_label_series(s):
    def _map(x):
        if pd.isna(x): return None
        t = str(x).strip().lower()
        if t in ("1","spam","true","yes"): return 1
        if t in ("0","ham","false","no"): return 0
        return None
    y = s.map(_map)
    if y.isna().any():
        raise ValueError("Label column must be spam/ham or 1/0.")
    return y.astype(int)

def validate_email_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower(): c for c in df.columns}
    if "text" in cols:
        text_col = cols["text"]
        text = df[text_col].astype(str)
    elif "subject" in cols and "body" in cols:
        text = (df[cols["subject"]].astype(str) + " " + df[cols["body"]].astype(str)).str.strip()
    else:
        raise ValueError("Email CSV must contain either 'text' or both 'subject' and 'body'.")
    if "label" not in cols:
        raise ValueError("Email CSV must contain a 'label' column (spam/ham or 1/0).")
    y = normalize_label_series(df[cols["label"]])
    return pd.DataFrame({"text": text, "label": y})

def validate_fb_df(df: pd.DataFrame):
    if "label" not in df.columns and "Label" in df.columns:
        df = df.rename(columns={"Label":"label"})
    if "label" not in df.columns:
        raise ValueError("Facebook CSV must contain a 'label' column.")
    y = normalize_label_series(df["label"])
    X = df.drop(columns=["label"])
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    if not num_cols:
        raise ValueError("Facebook CSV must have numeric feature columns.")
    X = X[num_cols].copy()
    X = X.fillna(X.median(numeric_only=True))
    return X, y
