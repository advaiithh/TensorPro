"""Analysis-ready tables for LLM-written code (hybrid mode).

Standalone (pandas/numpy/stdlib only): its source is embedded verbatim into every LLM-written script, right
after cleaning.py, so each script still re-runs anywhere. The LLM only ever sees these tables' column names,
types and non-free-text example values; it never sees raw text cells.
"""
import numpy as np
import pandas as pd


def llm_tables(d):
    """Cleaned tables the model may use. `rates` covers every month (missing FX months already carried forward)."""
    payments = d["payments"].copy()
    payments["paid_month"] = payments["paid_date"].astype(str).str[:7]
    payments["paid_year"] = payments["paid_month"].str[:4].astype(int)
    rates = pd.DataFrame({"month": list(d["rates"]), "usd_per_eur": [float(v) for v in d["rates"].values()]})
    return {"orders": d["orders"].copy(), "customers": d["customers"].copy(), "products": d["products"].copy(),
            "payments": payments, "rates": rates, "finance": d["finance"].copy()}


def to_sqlite(con, tables):
    """Load the tables into sqlite with ISO text dates, 0/1 booleans and NULL for missing values."""
    for name, df in tables.items():
        df = df.copy()
        for col in df.columns:
            if str(df[col].dtype).startswith("datetime64"):
                df[col] = df[col].dt.strftime("%Y-%m-%d")
            elif str(df[col].dtype) == "bool":
                df[col] = df[col].astype(int)
            df[col] = df[col].astype(object).where(df[col].notna(), None)
        df.to_sql(name, con, index=False)


def one_number(value, unit=None):
    """Turn whatever the model's code returned into one number, or raise an error the model can act on."""
    if hasattr(value, "shape") and getattr(value, "size", 2) == 1:
        value = value.squeeze()
        if hasattr(value, "item"):
            value = value.item()
    if value is None:
        raise ValueError("the result is empty (None/NULL): check the filters and joins")
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"the answer must be ONE number, got {type(value).__name__}")
    value = float(value)
    if value != value:
        raise ValueError("the result is NaN: check the filters and joins")
    if unit == "count" and value.is_integer():
        return int(value)
    return value
