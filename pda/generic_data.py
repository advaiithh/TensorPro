"""Light, schema-agnostic cleaning for uploaded CSV files in any format (generic upload mode).

Standalone (pandas/numpy/stdlib only): its source is embedded verbatim into every AI-written script for such
data, so each script re-runs from the raw files. Only universal fixes are applied, every change is counted and
reported, and nothing domain-specific is guessed (for example 'F' is never assumed to mean 'Female').
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "missing", "not_a_date", "not available", "-", "--", "?"}
SENTINELS = [-999.0, -9999.0, -99999.0]
ID_LIKE = re.compile(r"(^|_)(id|phone|mobile|zip|pin|postal|code|email|mail|number|no)$")
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d.%m.%Y"]


def snake(name):
    """'CustomerID' -> 'customer_id', 'Signup Date' -> 'signup_date'."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name).strip())
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()
    return s or "column"


def _unique(names):
    out, seen = [], {}
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


def _issue(issues, file, issue, count, severity, how):
    if count:
        issues.append({"file": file, "issue": issue, "count": int(count), "severity": severity, "how_handled": how})


def _as_dates(vals, issues, file, col):
    """Parse with the single format that fits most values; None if the column is not a date column."""
    best, best_n, counts = None, 0, {}
    for fmt in DATE_FORMATS:
        n = int(pd.to_datetime(vals, format=fmt, errors="coerce").notna().sum())
        counts[fmt] = n
        if n > best_n:
            best, best_n = fmt, n
    if best is None or best_n < 0.6 * len(vals):
        return None
    other = {"%d/%m/%Y": "%m/%d/%Y", "%m/%d/%Y": "%d/%m/%Y"}.get(best)
    if other and counts[other] == best_n:
        _issue(issues, file, f"{col}: ambiguous dates", best_n, "high",
               f"every value fits both day/month and month/day; read as {best} - check this")
    return best


def clean_table(raw, file, issues):
    """Clean one table; append one issue dict per kind of change."""
    df = raw.copy()
    new = _unique([snake(c) for c in df.columns])
    renamed = sum(1 for a, b in zip(df.columns, new) if a != b)
    _issue(issues, file, "column names normalised", renamed, "low", "lower_snake_case (e.g. CustomerID -> customer_id)")
    df.columns = new
    for c in df.columns:
        s = df[c].astype("object").where(df[c].notna(), None)
        s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        miss = s.map(lambda v: isinstance(v, str) and v.lower() in MISSING_TOKENS)
        _issue(issues, file, f"{c}: missing values", int(miss.sum()), "medium",
               "empty cells and words like N/A, missing, not_a_date treated as missing")
        df[c] = s.mask(miss)
    dups = int(df.duplicated().sum())
    _issue(issues, file, "exact duplicate rows", dups, "high", "removed (first copy kept)")
    df = df.drop_duplicates().reset_index(drop=True)

    for c in df.columns:
        vals = df[c].dropna().astype(str)
        if vals.empty:
            continue
        if not ID_LIKE.search(c):
            num = pd.to_numeric(vals.str.replace(",", "", regex=False), errors="coerce")
            if num.notna().mean() >= 0.8:
                col = pd.to_numeric(df[c].astype("object").map(lambda v: v.replace(",", "") if isinstance(v, str) else v),
                                    errors="coerce")
                _issue(issues, file, f"{c}: non-numeric values in a number column", int(num.isna().sum()), "medium",
                       "treated as missing")
                sent = int(col.isin(SENTINELS).sum())
                _issue(issues, file, f"{c}: placeholder codes like -999", sent, "high", "treated as missing")
                col = col.mask(col.isin(SENTINELS))
                known = col.dropna()
                for edge in sorted({known.min(), known.max()}) if len(known) else []:
                    share = int((known == edge).sum())
                    if share >= max(5, 0.1 * len(known)) and known.nunique() > 2:
                        _issue(issues, file, f"{c}: value {edge:g} repeats in {share} rows at the edge of the range",
                               share, "high", "kept as it is - possibly a placeholder; exclude it if it is not real")
                neg = int((known < 0).sum())
                _issue(issues, file, f"{c}: negative values", neg, "medium", "kept as they are - check they are valid")
                df[c] = col
                continue
        fmt = _as_dates(vals, issues, file, c)
        if fmt:
            parsed = pd.to_datetime(df[c], format=fmt, errors="coerce")
            _issue(issues, file, f"{c}: unparseable dates", int((parsed.isna() & df[c].notna()).sum()), "medium",
                   f"treated as missing (format {fmt})")
            df[c] = parsed
            continue
        if vals.nunique() <= 50:
            lower = vals.str.lower()
            variants = vals.groupby(lower).agg(lambda x: x.value_counts().index[0])
            if lower.nunique() < vals.nunique():
                changed = int((vals != lower.map(variants)).sum())
                _issue(issues, file, f"{c}: same value in different letter case", changed, "low",
                       "unified to the most common spelling")
                df[c] = df[c].map(lambda v: variants.get(v.lower(), v) if isinstance(v, str) else v)
    return df


def load_tables(data_dir):
    """All CSV files in data_dir as cleaned DataFrames keyed by a snake_case table name, plus the issue list."""
    tables, issues = {}, []
    for path in sorted(Path(data_dir).glob("*.csv")):
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
        name = snake(path.stem)
        while name in tables:
            name += "_2"
        tables[name] = clean_table(raw, path.name, issues)
        pii = pii_columns(tables[name])
        _issue(issues, path.name, f"personal data columns: {', '.join(pii)}", len(pii), "low",
               "values are never shown to the AI model (masked); it sees only the column names")
    return tables, issues


PII_NAME = re.compile(r"(^|_)(name|names|surname|email|mail|phone|mobile|contact|address|street|"
                      r"ssn|aadhaar|pan|passport|dob|birth|birthday|ip)(_|$)")
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
PHONE = re.compile(r"^\+?[\d\s()-]{8,}$")


def pii_columns(df):
    """Columns holding personal data: found by column name, or because 30% or more of the values look like
    e-mail addresses or phone numbers."""
    out = []
    for c in df.columns:
        if PII_NAME.search(str(c)):
            out.append(c)
            continue
        if not str(df[c].dtype).startswith(("str", "object", "string")):
            continue   # numbers and parsed dates are never treated as phone numbers
        vals = df[c].dropna().astype(str).head(500)
        phone = vals.str.match(PHONE) & (vals.str.count(r"\d") >= 10)
        if len(vals) and (vals.str.match(EMAIL).mean() >= 0.3 or phone.mean() >= 0.3):
            out.append(c)
    return out


def issue_lines(issues):
    return [f"{i['file']}: {i['issue']} ({i['count']}) - {i['how_handled']}" for i in issues]


def emit_result(value, unit=None, details=None):
    """Print the single final JSON line (same contract as cleaning.emit_result)."""
    import json
    import sys

    v = round(float(value), 2) if isinstance(value, float) else value
    sys.stdout.write(json.dumps({"value": v, "unit": unit, "details": details or {}}, sort_keys=True, default=str,
                                ensure_ascii=True) + "\n")
    sys.stdout.flush()
