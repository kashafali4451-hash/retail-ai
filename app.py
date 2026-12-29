import pandas as pd
import streamlit as st
from agents.manager import ManagerAgent

st.set_page_config(page_title="Retail AI Assistant", page_icon="🛍️", layout="wide")

@st.cache_resource(show_spinner="Loading data and agents...")
def system():
    m = ManagerAgent(); m.analyst.charts(); m.classifier.charts(); return m

m = system()
products, monthly, reviews = m.analyst.products(), m.analyst.monthly(), m.classifier.reviews
defects = m.classifier.defects()

st.title("🛍️ Retail Multi-Agent AI")
st.caption("Sales analysis · Review classification · Company policies · Recommendations")

a, b, c, d = st.columns(4)
a.metric("Revenue after discounts", f"PKR {products.revenue.sum()/1e6:.1f}M", border=True)
b.metric("Top product", products.index[0], border=True)
c.metric("Most defect complaints", defects.defects.idxmax(), border=True)
d.metric("Reviews classified", f"{len(reviews):,}", border=True)

EXAMPLES = ["Which product generated the highest revenue?",
            "Which product received the most defect complaints?",
            "What is the company's refund policy?",
            "Which products should management investigate first?",
            "Can a customer replace defective earbuds after five days?",
            "Analyze customer complaints and recommend improvements based on company policies."]

with st.sidebar:
    st.header("Try a question")
    picked = next((q for q in EXAMPLES if st.button(q, width='stretch')), None)
    st.divider()
    if st.button("🗑️ Clear chat", width='stretch'):
        st.session_state.chat = []

chat_tab, dash_tab, review_tab = st.tabs(["💬 Assistant", "📊 Dashboard", "📝 Reviews"])

with chat_tab:
    st.session_state.setdefault("chat", [])
    typed = st.chat_input("Ask about sales, complaints or policies")
    question = typed or picked
    if question:
        with st.spinner("Agents are working..."):
            st.session_state.chat.insert(0, (question, m.ask(question)))
    if not st.session_state.chat:
        st.info("Type a question below or pick one from the sidebar.")
    for q, answer in st.session_state.chat:          # newest first
        head, _, body = answer.partition("\n")
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.badge(head.strip("[]"), color="blue")
            st.code(body, language=None, wrap_lines=True)

with dash_tab:
    left, right = st.columns(2)
    left.subheader("Revenue by product (PKR)")
    left.bar_chart(products.revenue)
    right.subheader("Monthly revenue (PKR)")
    right.line_chart(pd.Series(monthly.values, index=monthly.index.astype(str), name="revenue"))
    left.subheader("Revenue by city (PKR)")
    left.bar_chart(m.analyst.orders.groupby("city").revenue.sum())
    right.subheader("Defect rate (% of reviews)")
    right.bar_chart(defects["defect_rate_%"])
    st.subheader("Product performance")
    st.dataframe(products.join(defects).round(1), width='stretch')

with review_tab:
    st.bar_chart(reviews.category.value_counts())
    choice = st.selectbox("Category", ["All", *sorted(reviews.category.unique())])
    shown = reviews if choice == "All" else reviews[reviews.category == choice]
    st.dataframe(shown, width='stretch', hide_index=True)
    st.download_button("⬇️ Download classified reviews",
                       reviews.to_csv(index=False), "classified_reviews.csv", "text/csv")
