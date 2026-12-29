from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
DATA, DOCS, OUT = ROOT/"data", ROOT/"docs", ROOT/"outputs"
OUT.mkdir(exist_ok=True)
# If your CSV uses a different column name, add it here.
ALIASES = {
 "order_id":["order_id","orderid"], "order_date":["order_date","date"],
 "product_id":["product_id","productid","sku"], "product_name":["product_name","name","product"],
 "quantity":["quantity","qty","units"], "unit_price":["unit_price","unit_price_pkr","price","price_pkr"],
 "discount":["discount","discount_pct","discount_percent","discount_percentage","discount_rate"],
 "city":["city"], "status":["status","order_status"],
 "review":["review","review_text","text","comment","feedback"],
 "label":["label","category","classification","class"],
}

def load(name, needed=(), optional=()):
    path = DATA/name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Copy your files into data/ or run: python make_sample_data.py")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
    for key in [*needed, *optional]:
        hit = next((a for a in ALIASES[key] if a in df.columns), None)
        if hit: df = df.rename(columns={hit:key})
        elif key in needed:
            raise SystemExit(f"{name}: no '{key}' column. Found {list(df.columns)}. Edit ALIASES in agents/common.py")
    return df
