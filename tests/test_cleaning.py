from pathlib import Path

import pandas as pd

from pda import cleaning, config
from pda.cleaning import (apply_filters, finance_conflicts, load_clean, next_rate_table, parse_dates,
                          period_mask, rate_table)
from pda.datagen import TRUTH_DIRNAME

STATS_KEYS = ["raw_order_rows", "dup_order_rows", "clean_order_rows", "dup_customer_rows",
              "status_normalized_rows", "price_filled_rows", "price_unfilled_rows", "missing_customer_rows",
              "unparseable_date_rows", "fx_missing_months", "mixed_weight_unit_products"]


def test_reproduces_truth_per_order(data_dir, clean):
    truth = pd.read_csv(data_dir / TRUTH_DIRNAME / "orders_true.csv", dtype={"customer_id": str},
                        keep_default_na=False, encoding="utf-8")
    orders = clean["orders"]
    assert len(orders) == len(truth)
    m = orders.merge(truth, on="order_id", suffixes=("", "_t"))
    assert len(m) == len(truth)
    assert ((m["revenue_usd"] - m["revenue_usd_t"]).abs() <= 0.01).all()
    assert (m["order_date"].dt.strftime("%Y-%m-%d") == m["order_date_t"]).all()
    assert (m["status"] == m["status_t"]).all()
    assert ((m["usd_rate"] - m["usd_rate_t"]).abs() < 1e-12).all()
    assert (m["customer_id"].fillna("") == m["customer_id_t"]).all()


def test_dedupe_and_status(clean):
    o = clean["orders"]
    assert o["order_id"].is_unique
    assert set(o["status"]) == {"completed", "refunded", "cancelled"}
    s = clean["stats"]
    assert s["dup_order_rows"] > 0 and s["status_normalized_rows"] > 0
    assert s["raw_order_rows"] - s["dup_order_rows"] == s["clean_order_rows"]
    assert clean["customers"]["customer_id"].is_unique
    assert s["dup_customer_rows"] > 0


def test_ambiguous_dates():
    dates = pd.Series(["03/04/2025", "03/04/2025", "2025-03-04", "31/02/2025"])
    sources = pd.Series(["US_SHOP", "EU_SHOP", "WEB", "EU_SHOP"])
    parsed = parse_dates(dates, sources)
    assert parsed[0] == pd.Timestamp("2025-03-04")
    assert parsed[1] == pd.Timestamp("2025-04-03")
    assert parsed[2] == pd.Timestamp("2025-03-04")
    assert pd.isna(parsed[3])


def test_unparseable_dates_do_not_crash(tmp_path, data_dir):
    import shutil

    for f in Path(data_dir).glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    raw = pd.read_csv(tmp_path / "orders.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    raw.loc[0, "order_date"] = "not a date"
    raw.to_csv(tmp_path / "orders.csv", index=False, encoding="utf-8")
    d = load_clean(tmp_path)
    assert d["stats"]["unparseable_date_rows"] == 1
    assert any("unparseable" in n for n in d["notes"])
    assert d["orders"]["order_date"].notna().all()


def test_weight_conversion(clean):
    p = clean["products"]
    lb = p[p["weight_unit"] == "lb"].iloc[0]
    assert abs(lb["weight_kg"] - lb["weight"] * 0.45359237) < 1e-12
    kg = p[p["weight_unit"] == "kg"].iloc[0]
    assert kg["weight_kg"] == kg["weight"]
    assert clean["stats"]["mixed_weight_unit_products"] == 20


def test_fx_carry_forward(clean):
    rates = rate_table(clean["fx"])
    assert len(rates) == 24
    assert rates["2024-08"] == rates["2024-07"]
    assert rates["2025-05"] == rates["2025-04"]
    nxt = next_rate_table(clean["fx"])
    assert nxt["2024-08"] == rates["2024-09"]
    o = clean["orders"]
    carried = o[o["fx_carried"]]
    assert len(carried) >= 6
    assert set(carried["order_month"]) == set(config.FX_MISSING_MONTHS)
    assert o["usd_rate"].notna().all()
    assert clean["stats"]["fx_missing_months"] == config.FX_MISSING_MONTHS


def test_price_fill(clean):
    o = clean["orders"]
    assert clean["stats"]["price_filled_rows"] > 0
    assert (o.loc[o["price_filled"], "currency"] == "USD").all()
    assert o["unit_price"].notna().all()


def test_stats_and_notes(clean):
    for k in STATS_KEYS:
        assert k in clean["stats"], k
    assert all(n.isascii() for n in clean["notes"])


def test_finance_conflicts(clean):
    assert finance_conflicts(clean["orders"], clean["finance"]) == sorted(config.FINANCE_ALTERED)


def test_period_mask_and_filters(clean):
    o = clean["orders"]
    y = period_mask(o, {"kind": "year", "year": 2025})
    q = period_mask(o, {"kind": "quarter", "year": 2025, "q": 2})
    m = period_mask(o, {"kind": "month", "year": 2025, "month": 3})
    a = period_mask(o, {"kind": "all"})
    assert a.all() and y.sum() > q.sum() > m.sum() > 0
    assert (o.loc[q, "order_month"].isin(["2025-04", "2025-05", "2025-06"])).all()
    f = apply_filters(o, {"country": "DE", "category": "Toys"})
    assert ((o.loc[f, "country"] == "DE") & (o.loc[f, "category"] == "Toys")).all()
    assert apply_filters(o, {}).all()


def test_emit_result(capsys):
    import numpy as np

    cleaning.emit_result(np.float64(1.23456), "USD", {"n": np.int64(3), "x": float("nan"), "l": (1.005, "a")})
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    import json

    payload = json.loads(out[0])
    assert payload["value"] == 1.23 and payload["details"]["n"] == 3 and payload["details"]["x"] is None


def test_source_is_standalone():
    src = Path(cleaning.__file__).read_text(encoding="utf-8")
    assert "from __future__" not in src
    assert "import pda" not in src and "from pda" not in src
    assert "_tr" + "uth" not in src


def _copy_with_order_edit(data_dir, tmp_path, column, value):
    import shutil

    d = tmp_path / "data"
    shutil.copytree(data_dir, d, ignore=shutil.ignore_patterns("_truth"))
    lines = (d / "orders.csv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    row = lines[1].split(",")
    row[header.index("order_id")] = "OEDIT1"
    row[header.index(column)] = value
    (d / "orders.csv").write_text("\n".join(lines + [",".join(row)]) + "\n", encoding="utf-8")
    return d


def test_unknown_currency_is_never_counted_as_dollars(data_dir, tmp_path):
    from pda.cleaning import load_clean

    d = load_clean(_copy_with_order_edit(data_dir, tmp_path, "currency", "GBP"))
    row = d["orders"][d["orders"]["order_id"] == "OEDIT1"].iloc[0]
    assert row["revenue_usd"] != row["revenue_usd"]          # NaN: excluded from money sums
    assert d["stats"]["unknown_currency_rows"] == 1
    assert any("unsupported currencies (GBP)" in n for n in d["notes"])


def test_blank_quantity_drops_the_row_instead_of_crashing(data_dir, tmp_path):
    from pda.cleaning import load_clean

    d = load_clean(_copy_with_order_edit(data_dir, tmp_path, "quantity", ""))
    assert "OEDIT1" not in set(d["orders"]["order_id"])
    assert d["stats"]["bad_quantity_rows"] == 1
