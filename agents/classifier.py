import re
import matplotlib.pyplot as plt
import pandas as pd
from .common import load, DATA, OUT

KEYWORDS = {
 "Delivery":["deliver","late","delay","postponed","courier","rider","shipping","tracking","parcel","wrong address"],
 "Product Defect":["defect","broken","damaged","not working","stopped working","faulty","crack","overheat","switching off"],
 "Billing":["bill","charged","payment","refund","invoice","fee","discount","deducted"],
 "Order Fulfillment":["wrong product","wrong item","missing","empty","incomplete","different col","not received"],
 "Positive Feedback":["great","excellent","love","good","happy","perfect","satisfied","purchase again","recommend"],
}
STOP = set("the a an is was it i my and to of for this on in very but with me".split())
words = lambda t: set(re.findall(r"[a-z']+", t.lower())) - STOP

class ClassificationAgent:
    def __init__(self, analyst):
        self.analyst = analyst
        r = load("reviews.csv", ["review"], ["product_id","order_id"])
        ex = load("examples.csv", ["review","label"]) if (DATA/"examples.csv").exists() else pd.DataFrame(columns=["review","label"])
        self.examples = [(words(t), l.strip()) for t,l in zip(ex.review.astype(str), ex.label.astype(str))]
        res = [self.classify(t) for t in r.review.fillna("")]
        r["category"], r["needs_check"] = [x[0] for x in res], [x[1] for x in res]
        if "product_id" not in r and "order_id" in r:
            r = r.merge(analyst.all_orders[["order_id","product_id"]].drop_duplicates("order_id"), on="order_id", how="left")
        if "product_id" in r:
            names = analyst.all_orders[["product_id","product_name"]].drop_duplicates("product_id")
            r = r.merge(names, on="product_id", how="left")
        self.reviews = r
        r.to_csv(OUT/"classified_reviews.csv", index=False)

    def classify(self, text):
        """Keyword hits plus word overlap with the labelled examples."""
        low, w = text.lower(), words(text)
        score = {c: sum(bool(re.search(r"\b"+re.escape(k), low)) for k in ks) for c,ks in KEYWORDS.items()}
        for ew, label in self.examples:
            if label in score and w|ew: score[label] += 2*len(w&ew)/len(w|ew)
        if any(v for c,v in score.items() if c!="Positive Feedback"): score["Positive Feedback"] *= 0.5
        best = max(score, key=score.get)
        return best, score[best] < 0.5      # True = weak evidence, review by hand

    def defects(self):
        r = self.reviews
        if "product_name" not in r: return None
        t = r.assign(d=r.category.eq("Product Defect")).groupby("product_name").d.agg(["sum","count"])
        t.columns = ["defects","reviews"]
        t["defect_rate_%"] = (100*t.defects/t.reviews).round(1)
        t["per_100_units"] = (100*t.defects/self.analyst.orders.groupby("product_name").quantity.sum()).round(2)
        return t.sort_values(["defect_rate_%","defects"], ascending=False)

    def summary(self):
        s = "Review categories:\n" + self.reviews.category.value_counts().to_string()
        d = self.defects()
        if d is None: return s + "\n\nReviews have no product link, so defect rates per product cannot be computed."
        return s + f"\n\nMost defect complaints: {d.defects.idxmax()} ({int(d.defects.max())})\nHighest defect rates:\n{d.head().to_string()}\n\nWeak classifications to check: {int(self.reviews.needs_check.sum())}"

    def charts(self):
        def save(s, title, file):
            plt.figure(figsize=(10,5)); s.plot(kind="bar", title=title); plt.tight_layout(); plt.savefig(OUT/file, dpi=120); plt.close()
        save(self.reviews.category.value_counts(), "Reviews by category", "review_categories.png")
        if self.defects() is not None: save(self.defects()["defect_rate_%"], "Defect rate (% of reviews)", "defect_rates.png")
