"""A naive deterministic baseline that imitates common agent mistakes (NOT a real LLM or any named product).

Mistakes imitated: reads raw files, no deduplication, case-sensitive status, one default date parser for every
source, currency ignored, missing prices skipped, never refuses or asks, unknown filters ignored.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
COUNTRY_WORDS = {"germany": "DE", "france": "FR", "india": "IN", "united states": "US", "usa": "US",
                 "united kingdom": "GB", "britain": "GB", "uk": "GB", "us": "US"}
CATEGORIES = ["Electronics", "Home", "Toys", "Sports", "Books"]
SEGMENTS = ["Consumer", "SMB", "Enterprise"]
PERIOD_RE = re.compile(r"q([1-4])\s*(20\d\d)|\b(" + "|".join(MONTHS) + r")\b\s*(20\d\d)?|\b(20\d\d)-(\d\d)\b|\b(20\d\d)\b")


def _round(v):
    return None if v is None or pd.isna(v) else round(float(v), 2)


class NaiveAgent:
    """Simple regex agent over the raw CSV files."""

    def __init__(self, data_dir):
        d = Path(data_dir)
        rd = lambda n: pd.read_csv(d / n, encoding="utf-8")  # noqa: E731
        self.orders, self.customers, self.products = rd("orders.csv"), rd("customers.csv"), rd("products.csv")
        self.payments, self.finance = rd("payments.csv"), rd("finance_summary.csv")
        o = self.orders
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the naive default parser guesses silently; that is the point
            o["date"] = o["order_date"].apply(lambda s: pd.to_datetime(s, errors="coerce"))
        o["revenue"] = o["quantity"] * o["unit_price"]
        cmap = self.customers.drop_duplicates("customer_id").set_index("customer_id")
        o["country"] = o["customer_id"].map(cmap["country"])
        o["segment"] = o["customer_id"].map(cmap["segment"])
        pmap = self.products.set_index("product_id")
        o["category"] = o["product_id"].map(pmap["category"])
        o["product_name"] = o["product_id"].map(pmap["product_name"])

    # ---------- parsing ----------

    @staticmethod
    def periods(t: str) -> list[dict]:
        out = []
        for m in PERIOD_RE.finditer(t):
            if m.group(1):
                out.append({"q": int(m.group(1)), "year": int(m.group(2))})
            elif m.group(3):
                out.append({"month": MONTHS.index(m.group(3)) + 1, "year": int(m.group(4)) if m.group(4) else None})
            elif m.group(5):
                out.append({"month": int(m.group(6)), "year": int(m.group(5))})
            else:
                out.append({"year": int(m.group(7))})
        return out

    def scope(self, p: dict | None, o: pd.DataFrame | None = None) -> pd.DataFrame:
        o = self.orders if o is None else o
        if not p:
            return o
        m = pd.Series(True, index=o.index)
        if p.get("year"):
            m &= o["date"].dt.year == p["year"]
        if p.get("q"):
            m &= (o["date"].dt.month - 1) // 3 + 1 == p["q"]
        if p.get("month"):
            m &= o["date"].dt.month == p["month"]
        return o[m]

    def _filters(self, t: str, o: pd.DataFrame) -> pd.DataFrame:
        for w, c in sorted(COUNTRY_WORDS.items()):
            if re.search(r"\b" + w + r"\b", t):
                o = o[o["country"] == c]
                break
        for c in CATEGORIES:
            if re.search(r"\b" + c.lower() + r"\b", t):
                o = o[o["category"] == c]
        for s in SEGMENTS:
            if re.search(r"\b" + s.lower() + r"\b", t):
                o = o[o["segment"] == s]
        return o

    @staticmethod
    def _rank(s: pd.Series) -> list:
        items = sorted(((str(k), float(v)) for k, v in s.items()), key=lambda kv: (-kv[1], kv[0]))
        return [[k, round(v, 2)] for k, v in items]

    # ---------- answering ----------

    def answer(self, text: str) -> dict:
        try:
            return {"status": "answered", "answer_value": self._answer(str(text).lower().replace("?", " "))}
        except Exception:  # noqa: BLE001 - a naive agent still always answers something
            return {"status": "answered", "answer_value": 0}

    def _answer(self, t: str):
        o, ps = self.orders, self.periods(t)
        done = lambda x: x[x["status"] == "completed"]  # noqa: E731
        has = lambda *w: any(re.search(r"\b" + k + r"\b", t) for k in w)  # noqa: E731
        if has("customers") and has("many", "number") and not has("orders", "revenue", "top"):
            c = self.customers
            for w, code in COUNTRY_WORDS.items():
                if re.search(r"\b" + w + r"\b", t):
                    c = c[c["country"] == code]
                    break
            return int(len(c))
        if has("duplicate"):
            return int(o.duplicated().sum())
        if has("unknown") or "no customer" in t:
            return int(o["customer_id"].isna().sum())
        if has("weight"):
            p = self.products
            for c in CATEGORIES:
                if c.lower() in t:
                    p = p[p["category"] == c]
            return _round(p["weight"].mean())
        if has("underpaid"):
            pay = self.payments.groupby("order_id")["amount"].sum()
            c = done(o).drop_duplicates("order_id")
            return int(((c["revenue"] - c["order_id"].map(pay)) > 0.01).sum())
        if "payment" in t:
            c = done(o).drop_duplicates("order_id")
            return int((~c["order_id"].isin(self.payments["order_id"])).sum())
        if "finance" in t:
            f = self.finance
            for p in ps:
                if p.get("month") and p.get("year"):
                    key = f"{p['year']}-{p['month']:02d}"
                    hit = f[f["month"] == key]
                    if len(hit):
                        return _round(hit["reported_revenue_usd"].iloc[0])
            return _round(done(o)["revenue"].sum())
        if has("growth") or "percent" in t:
            if len(ps) >= 2:
                a, b = done(self.scope(ps[0]))["revenue"].sum(), done(self.scope(ps[1]))["revenue"].sum()
                return _round((b - a) / a * 100) if a else 0
        if has("compare") and len(ps) >= 2:
            return _round(done(self.scope(ps[1]))["revenue"].sum() - done(self.scope(ps[0]))["revenue"].sum())
        s = self.scope(ps[0] if ps else None)
        m = re.search(r"top\s+(\d+)", t)
        if m and has("customers"):
            r = done(s).groupby("customer_id")["revenue"].sum()
            return self._rank(r)[: int(m.group(1))]
        if has("best") and has("product"):
            col = "quantity" if has("units") else "revenue"
            return self._rank(done(s).groupby("product_name")[col].sum())[0]
        for g, col in (("country", "country"), ("category", "category"), ("segment", "segment")):
            if re.search(r"\b" + g + r"\b", t) and (has("by", "per", "which", "highest")):
                r = self._rank(done(s).groupby(col)["revenue"].sum())
                return r[0] if has("highest", "which") else r
        if has("month") and has("highest"):
            r = done(s).groupby(s["date"].dt.strftime("%Y-%m"))["revenue"].sum()
            return self._rank(r)[0]
        s = self._filters(t, s)
        if has("average", "aov"):
            d = done(s)
            return _round(d["revenue"].sum() / len(d)) if len(d) else 0
        if has("orders") and has("many", "number"):
            for st in ("completed", "refunded", "cancelled"):
                if st in t:
                    s = s[s["status"] == st]
                    break
            return int(len(s))
        return _round(done(s)["revenue"].sum())
