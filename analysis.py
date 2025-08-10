# analysis.py
import pandas as pd
import numpy as np
import io
import base64
import matplotlib.pyplot as plt
from typing import Optional, List, Dict, Any
from sklearn.linear_model import LinearRegression
from PIL import Image

# ------- column inference helper -------
import difflib, re
def normalize_name(s: str) -> str:
    return re.sub(r'[_\-\s]+', ' ', s.lower().strip())

def infer_column_name(hint: str, columns: List[str], cutoff: float = 0.5) -> Optional[str]:
    """
    Return best matching column from columns for hint (string).
    """
    hint_n = normalize_name(hint)
    scores = []
    for col in columns:
        col_n = normalize_name(col)
        # similarity ratio
        ratio = difflib.SequenceMatcher(None, hint_n, col_n).ratio()
        # token overlap
        hint_tokens = set(hint_n.split())
        col_tokens = set(col_n.split())
        jaccard = len(hint_tokens & col_tokens) / (len(hint_tokens | col_tokens) or 1)
        score = max(ratio, jaccard)
        scores.append((score, col))
    scores.sort(reverse=True)
    if scores and scores[0][0] >= cutoff:
        return scores[0][1]
    return None

# ------- plotting and image helper -------
def fig_to_b64(fig, max_bytes: int = 100_000):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight', dpi=120)
    plt.close(fig)
    img_bytes = buf.getvalue()
    if len(img_bytes) <= max_bytes:
        return "data:image/png;base64," + base64.b64encode(img_bytes).decode('utf-8')
    # try lower DPI
    for dpi in (100, 80, 60, 40, 20):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches='tight', dpi=dpi)
        plt.close(fig)
        img_bytes = buf.getvalue()
        if len(img_bytes) <= max_bytes:
            return "data:image/png;base64," + base64.b64encode(img_bytes).decode('utf-8')
    # fallback convert to webp with PIL, quality reductions
    buf = io.BytesIO()
    # ensure fig is saved to PNG first
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=80)
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    for q in (80, 60, 40, 30):
        webp_buf = io.BytesIO()
        img.save(webp_buf, format='WEBP', quality=q, method=6)
        data = webp_buf.getvalue()
        if len(data) <= max_bytes:
            return "data:image/webp;base64," + base64.b64encode(data).decode('utf-8')
    raise ValueError("Unable to compress image under {} bytes".format(max_bytes))

# ------- main executor -------
def analyze_dynamic(df: pd.DataFrame, instructions: Dict[str, Any]) -> Dict[str, Any]:
    """
    instructions: parsed output from LLM with keys 'steps' (list) and 'response_format' (dict)
    """
    steps = instructions.get("steps", [])
    response_format = instructions.get("response_format", {})
    columns = list(df.columns)
    results: Dict[str, Any] = {}

    for step in steps:
        action = step.get("action")
        cols = step.get("columns", [])
        out_key = step.get("output_name")
        params = step.get("params", {}) or {}

        # Map requested cols (if they aren't exact) to dataframe columns
        mapped_cols = []
        for c in cols:
            if c in columns:
                mapped_cols.append(c)
            else:
                inferred = infer_column_name(c, columns)
                mapped_cols.append(inferred if inferred else c)

        try:
            if action in ("mean", "average"):
                c = mapped_cols[0]
                results[out_key] = float(df[c].dropna().astype(float).mean())
            elif action == "sum":
                c = mapped_cols[0]
                results[out_key] = float(df[c].dropna().astype(float).sum())
            elif action == "max":
                c = mapped_cols[0]
                results[out_key] = float(df[c].dropna().astype(float).max())
            elif action == "min":
                c = mapped_cols[0]
                results[out_key] = float(df[c].dropna().astype(float).min())
            elif action == "count":
                c = mapped_cols[0]
                results[out_key] = int(df[c].count())
            elif action == "argmax":
                c = mapped_cols[0]
                idx = df[c].astype(float).idxmax()
                # if second column requested, return its value at idx, else return index/row
                if len(mapped_cols) > 1 and mapped_cols[1] in df.columns:
                    val = df.loc[idx, mapped_cols[1]]
                else:
                    val = df.loc[idx].to_dict()
                results[out_key] = val
            elif action == "correlation":
                c1, c2 = mapped_cols[0], mapped_cols[1]
                results[out_key] = float(df[c1].astype(float).corr(df[c2].astype(float)))
            elif action == "regression":
                # basic linear regression slope between two columns
                c1, c2 = mapped_cols[0], mapped_cols[1]
                X = df[c1].astype(float).dropna().values.reshape(-1,1)
                y = df.loc[X.index, c2].astype(float).values if hasattr(X, 'index') else df[c2].astype(float).dropna().values
                # To avoid complexity, align by dropping NaNs across both columns
                tmp = df[[c1, c2]].dropna()
                if tmp.shape[0] < 2:
                    results[out_key] = None
                else:
                    X = tmp[c1].astype(float).values.reshape(-1,1)
                    y = tmp[c2].astype(float).values
                    lr = LinearRegression().fit(X, y)
                    results[out_key] = float(lr.coef_[0])
            elif action == "plot_line":
                xcol, ycol = mapped_cols[0], mapped_cols[1]
                fig, ax = plt.subplots(figsize=(4,3))
                ax.scatter(df[xcol], df[ycol], s=10)
                # regression line if requested
                if params.get("regression", False):
                    tmp = df[[xcol,ycol]].dropna()
                    if tmp.shape[0] >= 2:
                        X = tmp[xcol].astype(float).values.reshape(-1,1)
                        y = tmp[ycol].astype(float).values
                        lr = LinearRegression().fit(X,y)
                        xs = np.linspace(X.min(), X.max(), 100).reshape(-1,1)
                        ys = lr.predict(xs)
                        ax.plot(xs, ys, linestyle=':', color=params.get("reg_color","red"), linewidth=1.5)
                ax.set_xlabel(params.get("xlabel", xcol))
                ax.set_ylabel(params.get("ylabel", ycol))
                ax.set_title(params.get("title", f"{ycol} vs {xcol}"))
                img_uri = fig_to_b64(fig)
                results[out_key] = img_uri
            elif action == "plot_histogram":
                col = mapped_cols[0]
                fig, ax = plt.subplots(figsize=(4,3))
                ax.hist(df[col].dropna().astype(float), bins=params.get("bins", 20))
                ax.set_xlabel(col)
                ax.set_ylabel("Frequency")
                ax.set_title(params.get("title", f"Histogram of {col}"))
                img_uri = fig_to_b64(fig)
                results[out_key] = img_uri
            else:
                results[out_key] = f"Unsupported action: {action}"
        except Exception as e:
            results[out_key] = f"Error executing action {action} on {mapped_cols}: {e}"

    # Enforce types per response_format
    for key, expected in response_format.items():
        val = results.get(key)
        if expected == "number":
            try:
                results[key] = float(val) if val is not None else None
            except Exception:
                # keep original or set None
                results[key] = None
        elif expected == "string":
            results[key] = str(val) if val is not None else None
        elif expected == "base64_image":
            # already a data URI
            results[key] = val
    return results
