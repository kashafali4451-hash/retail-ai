import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .common import load, OUT

class DataAnalystAgent:
    def __init__(self):
        o = load("orders.csv", ["product_id","quantity"], ["order_id","order_date","unit_price","discount","city","status"])
        p = load("products.csv", ["product_id","product_name"], ["unit_price"])
        raw = len(o)
        o = o.drop_duplicates()
        dups = raw - len(o)
        if "unit_price" not in o: o = o.merge(p[["product_id","unit_price"]], on="product_id", how="left")
        for c in ["quantity","unit_price","discount"]:
            if c in o: o[c] = pd.to_numeric(o[c].astype(str).str.replace(r"[^\d.\-]","",regex=True), errors="coerce")
        missing = o.isna().sum()
        o["discount"] = o["discount"].fillna(0) if "discount" in o else 0
        if o["discount"].max() > 1: o["discount"] /= 100      # treated as percentage
        o["unit_price"] = o["unit_price"].fillna(o.groupby("product_id")["unit_price"].transform("median"))
        before = len(o)
        o = o[(o.quantity > 0) & (o.unit_price > 0) & o.discount.between(0,1)].copy()
        invalid = before - len(o)
        self.all_orders = o.merge(p[["product_id","product_name"]], on="product_id", how="left")
        if "status" in o: o = o[~o.status.astype(str).str.strip().str.lower().isin(["cancelled","returned"])].copy()
        if "city" in o: o["city"] = o.city.astype(str).str.strip().str.title()
        o["gross"] = o.quantity * o.unit_price
        o["revenue"] = o.gross * (1 - o.discount)
        self.orders = o.merge(p[["product_id","product_name"]], on="product_id", how="left")
        self.report = (f"Rows: {raw}\nDuplicates removed: {dups}\nInvalid rows removed: {invalid}\n"
                       f"Cancelled/returned excluded: {before-invalid-len(o)}\nMissing values before cleaning:\n{missing[missing>0].to_string() if missing.any() else 'none'}")

    def products(self):
        return self.orders.groupby("product_name")[["quantity","gross","revenue"]].sum().sort_values("revenue",ascending=False)

    def monthly(self):
        if "order_date" not in self.orders: return pd.Series(dtype=float)
        d = pd.to_datetime(self.orders.order_date, errors="coerce", format="mixed")
        return self.orders.groupby(d.dt.to_period("M")).revenue.sum()

    def summary(self):
        t = self.products(); m = self.monthly()
        s = (f"Total revenue after discounts: PKR {t.revenue.sum():,.0f} (before: PKR {t.gross.sum():,.0f})\n"
             f"Highest revenue product: {t.index[0]} (PKR {t.revenue.iloc[0]:,.0f})\n\nTop 5:\n{t.head().round(0).to_string()}")
        if len(m): s += f"\n\nMonthly revenue (PKR):\n{m.round(0).to_string()}"
        return s

    def charts(self):
        def save(series, kind, title, file):
            plt.figure(figsize=(10,5)); series.plot(kind=kind, title=title); plt.ylabel("PKR")
            plt.tight_layout(); plt.savefig(OUT/file, dpi=120); plt.close()
        save(self.products().revenue, "bar", "Revenue by product", "revenue_by_product.png")
        if len(self.monthly()): save(self.monthly(), "line", "Monthly revenue", "monthly_trend.png")
        if "city" in self.orders: save(self.orders.groupby("city").revenue.sum(), "bar", "Revenue by city", "revenue_by_city.png")
        (OUT/"cleaning_report.txt").write_text(self.report)
