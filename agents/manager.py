import os, re
from .analyst import DataAnalystAgent
from .classifier import ClassificationAgent
from .knowledge import KnowledgeAgent

def llm(question, evidence):
    """Optional: with ANTHROPIC_API_KEY set, Claude writes the final answer from the evidence."""
    if not os.getenv("ANTHROPIC_API_KEY"): return evidence
    try:
        import anthropic
        m = anthropic.Anthropic().messages.create(model="claude-sonnet-5-6", max_tokens=1500,
            system="Answer only from the evidence. Cite policy sources as [file, chunk]. If the evidence is not enough, say so.",
            messages=[{"role":"user","content":f"Question: {question}\n\nEvidence:\n{evidence}"}])
        return "".join(b.text for b in m.content if b.type=="text")
    except Exception as e:
        return f"(LLM unavailable: {e})\n{evidence}"

class RecommendationAgent:
    def __init__(self, analyst, clf, kb): self.a, self.c, self.k = analyst, clf, kb
    def run(self):
        d, rev = self.c.defects(), self.a.products().revenue
        out = []
        if d is not None:
            risk = d["defect_rate_%"].head(3)
            out.append("Investigate first (ranked by defect complaint rate):")
            out += [f"{i}. {n}: defect rate {d.loc[n,'defect_rate_%']}%, revenue PKR {rev[n]:,.0f}" for i,n in enumerate(risk.index,1)]
        actions = {"Delivery":("delayed orders courier","Track courier performance by city and warn customers of delays."),
                   "Product Defect":("manufacturing defects replacement","Inspect top defect products and raise it with suppliers."),
                   "Billing":("duplicate charges refunds","Reconcile payments and speed up refunds."),
                   "Order Fulfillment":("missing or incorrect products","Add a packing check before dispatch.")}
        counts = self.c.reviews.category.value_counts().drop("Positive Feedback", errors="ignore")
        out.append("\nRecommended actions:")
        for cat,n in counts.items():
            if cat not in actions: continue
            query, action = actions[cat]
            hit = self.k.retrieve(query, 1)
            cite = f' Policy: "{hit[0][0][:160]}..." [{hit[0][1]["source"]}, chunk {hit[0][1]["chunk"]}]' if hit else " (No matching policy found.)"
            out.append(f"- {cat} ({n} complaints): {action}{cite}")
        return "\n".join(out)

class ManagerAgent:
    def __init__(self):
        self.analyst = DataAnalystAgent()
        self.classifier = ClassificationAgent(self.analyst)
        self.knowledge = KnowledgeAgent()
        self.recommender = RecommendationAgent(self.analyst, self.classifier, self.knowledge)

    def route(self, q):
        q = q.lower()
        if re.search(r"recommend|improve|investigate|should management|priorit", q): return "Recommendation Agent"
        if re.search(r"policy|can a customer|can i|warranty|replace|return|refund", q): return "Knowledge Agent"
        if re.search(r"complain|defect|review|feedback", q): return "Classification Agent"
        if re.search(r"revenue|sales|sold|top|month|trend|city|product", q): return "Data Analyst Agent"
        return "Knowledge Agent"

    def ask(self, q):
        agent = self.route(q)
        evidence = {"Recommendation Agent":self.recommender.run, "Classification Agent":self.classifier.summary,
                    "Data Analyst Agent":self.analyst.summary, "Knowledge Agent":lambda: self.knowledge.answer(q)}[agent]()
        return f"[Manager -> {agent}]\n{llm(q, evidence)}"
