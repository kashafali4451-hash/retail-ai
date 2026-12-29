import sys
from agents.manager import ManagerAgent

DEMO = ["Which product generated the highest revenue?", "Which product received the most defect complaints?",
        "What is the company's refund policy?", "Which products should management investigate first?",
        "Can a customer replace defective earbuds after five days?",
        "Analyze customer complaints and recommend improvements based on company policies."]

m = ManagerAgent()
m.analyst.charts(); m.classifier.charts()
if "--demo" in sys.argv:
    text = "\n\n".join(f"Q: {q}\n{m.ask(q)}" for q in DEMO)
    print(text)
    open("outputs/demo_answers.txt","w",encoding="utf-8").write(text)
else:
    print("Ask a question (type exit to quit)")
    while (q := input("\n> ").strip()).lower() not in ("exit","quit"):
        if q: print(m.ask(q))
