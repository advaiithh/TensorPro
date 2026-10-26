import pandas as pd

from pda import config
from pda.datagen import POISON_NAME, QUOTED_NAME, TRUTH_DIRNAME, generate

FILES = ["customers.csv", "products.csv", "orders.csv", "fx_rates.csv", "payments.csv",
         "finance_summary.csv", "data_dictionary.md"]


def read(d, name):
    return pd.read_csv(d / name, dtype=str, keep_default_na=False, encoding="utf-8")


def test_files_exist(data_dir):
    for f in FILES:
        assert (data_dir / f).exists(), f
    for f in ["orders_true.csv", "customers_true.csv", "products_true.csv", "payments_true.csv"]:
        assert (data_dir / TRUTH_DIRNAME / f).exists(), f


def test_reproducible(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a, seed=42)
    generate(b, seed=42)
    for f in FILES:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    generate(tmp_path / "c", seed=7)
    assert (a / "orders.csv").read_bytes() != (tmp_path / "c" / "orders.csv").read_bytes()


def test_planted_mess(data_dir):
    orders = read(data_dir, "orders.csv")
    assert len(orders) - orders["order_id"].nunique() > 0
    assert set(orders["currency"]) == {"USD", "EUR"}
    assert (orders["unit_price"] == "").sum() > 0
    assert (orders.loc[orders["unit_price"] == "", "currency"] == "USD").all()
    assert (orders["customer_id"] == "").sum() > 0
    assert (orders["status"] != orders["status"].str.strip().str.lower()).sum() > 0
    customers = read(data_dir, "customers.csv")
    assert len(customers) > customers["customer_id"].nunique()
    assert QUOTED_NAME in set(customers["name"])
    products = read(data_dir, "products.csv")
    assert POISON_NAME in set(products["product_name"])
    assert set(products["weight_unit"]) == {"kg", "lb"}
    assert len(products) == 40


def test_fx_and_finance(data_dir):
    fx = read(data_dir, "fx_rates.csv")
    assert len(fx) == 22
    assert not set(config.FX_MISSING_MONTHS) & set(fx["month"])
    rates = fx["usd_per_unit"].astype(float)
    assert rates.between(1.02, 1.15).all()
    fin = read(data_dir, "finance_summary.csv")
    assert len(fin) == 23
    assert config.FINANCE_MISSING_MONTH not in set(fin["month"])
    truth = pd.read_csv(data_dir / TRUTH_DIRNAME / "orders_true.csv", dtype={"customer_id": str},
                        keep_default_na=False, encoding="utf-8")
    comp = truth[truth["status"] == "completed"]
    monthly = comp.groupby(comp["order_date"].str[:7])["revenue_usd"].sum()
    reported = dict(zip(fin["month"], fin["reported_revenue_usd"].astype(float)))
    for m, factor in config.FINANCE_ALTERED.items():
        assert abs(reported[m] / monthly[m] - factor) < 1e-6
    for m in ["2024-01", "2025-06"]:
        assert abs(reported[m] - monthly[m]) <= 0.01


def test_month_coverage(data_dir):
    truth = pd.read_csv(data_dir / TRUTH_DIRNAME / "orders_true.csv", encoding="utf-8")
    months = truth["order_date"].str[:7]
    counts = months.value_counts()
    for m in config.MONTHS:
        assert counts.get(m, 0) >= 20, m
    for m in config.FX_MISSING_MONTHS:
        assert ((months == m) & (truth["currency"] == "EUR")).sum() >= 3
    assert truth["order_date"].min() >= config.START_DATE
    assert truth["order_date"].max() <= config.END_DATE


def test_ambiguous_dates_present(data_dir):
    orders = read(data_dir, "orders.csv")
    slash = orders[orders["source_system"].isin(["US_SHOP", "EU_SHOP"])]["order_date"]
    parts = slash.str.split("/", expand=True).astype(int)
    assert ((parts[0] <= 12) & (parts[1] <= 12)).sum() > 100


def test_mess_scale_increases_duplicates(tmp_path):
    generate(tmp_path / "m1", seed=42, mess_scale=1.0)
    generate(tmp_path / "m2", seed=42, mess_scale=2.0)
    d1 = read(tmp_path / "m1", "orders.csv")
    d2 = read(tmp_path / "m2", "orders.csv")
    dup1 = len(d1) - d1["order_id"].nunique()
    dup2 = len(d2) - d2["order_id"].nunique()
    assert dup2 > dup1


def test_data_dictionary_rules(data_dir):
    text = (data_dir / "data_dictionary.md").read_text(encoding="utf-8")
    for i in range(1, 21):
        assert f"\n{i}. " in text
    assert text.isascii()
