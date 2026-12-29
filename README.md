# Retail Multi-Agent AI System

## Setup (Python 3.10 - 3.12)

    python -m venv venv
    venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt

## Data

`data/` has the orders, products and reviews CSVs. `docs/` has the six policy documents.
If you have `examples.csv`, put it in `data/` (optional, used by the classifier).

## Run

    python main.py --demo     # six example queries, saved to outputs/demo_answers.txt
    python main.py            # live chat in terminal
    streamlit run app.py      # web demo

Outputs (in `outputs/`): classified_reviews.csv, charts (PNG), cleaning_report.txt.

Optional: set ANTHROPIC_API_KEY for LLM-written answers (paid API). The project works without it.
The first run downloads the embedding model, so it needs internet.
##APP LINK
https://retail-ai-gmw3b5tobj4fapoydgsq9n.streamlit.app/

## Design

- Manager Agent: keyword-based routing
- Data Analyst Agent: cleaning, revenue = qty x price x (1 - discount), trends, charts
- Classification Agent: keywords + similarity to labelled examples (no model training)
- Knowledge Agent: chunking (80 words, 20 overlap), MiniLM embeddings, ChromaDB, citations
- Recommendation Agent: combines defect rate, revenue, complaints and policies

## Assumptions

Discount above 1 is a percentage. Cancelled and returned orders are excluded from revenue.
Defect rate = defect reviews / all reviews of that product.
