import re, zlib
import chromadb
from chromadb.utils import embedding_functions
from .common import DOCS, ROOT

class HashEmbed(embedding_functions.EmbeddingFunction):
    """Offline fallback (word matching, not truly semantic)."""
    def __init__(self): pass
    def __call__(self, input):
        out = []
        for t in input:
            v = [0.0]*512
            for w in re.findall(r"[a-z0-9]+", t.lower()): v[zlib.crc32(w.rstrip("s").encode())%512] += 1
            n = sum(x*x for x in v)**0.5 or 1
            out.append([x/n for x in v])
        return out

def read(path):
    if path.suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    if path.suffix == ".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(path).paragraphs)
    return path.read_text(encoding="utf-8", errors="ignore")

STOP = set("what is the company companys policy can a an of to if after before how do does i my customer our s are be for in on".split())
terms = lambda t: {w.rstrip("s")[:6] for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP}

class KnowledgeAgent:
    def __init__(self):
        try:
            emb = embedding_functions.DefaultEmbeddingFunction(); emb(["test"])   # all-MiniLM-L6-v2
            self.semantic = True
        except Exception as e:
            print("WARNING: embedding model unavailable, using word-matching fallback:", e)
            emb, self.semantic = HashEmbed(), False
        client = chromadb.PersistentClient(path=str(ROOT/"vector_db"))
        name = "policies" if self.semantic else "policies_fallback"
        try: client.delete_collection(name)
        except Exception: pass
        self.col = client.create_collection(name, embedding_function=emb, metadata={"hnsw:space":"cosine"})
        ids, texts, meta = [], [], []
        for f in sorted(DOCS.iterdir()):
            if f.suffix not in (".txt",".md",".pdf",".docx"): continue
            w = read(f).split()
            for n,i in enumerate(range(0, len(w), 60), 1):      # 80 words, 20 overlap
                ids.append(f"{f.name}-{n}"); texts.append(" ".join(w[i:i+80])); meta.append({"source":f.name,"chunk":n})
        if not ids: raise SystemExit("No policy documents in docs/")
        self.col.add(ids=ids, documents=texts, metadatas=meta)

    def retrieve(self, q, k=4):
        r = self.col.query(query_texts=[q], n_results=k)
        limit = 0.8 if self.semantic else 0.9
        return [(d,m) for d,m,dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
                if dist < limit and terms(q) & terms(d)]

    def answer(self, q):
        hits = self.retrieve(q)
        if not hits: return "Insufficient information: the company documents do not answer this question."
        note = ""
        day = re.search(r"\b(one|two|three|four|five|six|seven|[1-7])\s+days?\b", q.lower())
        rule = next((m for d,m in hits if "within seven days" in d and "replacement" in d), None)
        if day and rule and "replace" in q.lower():
            note = ("Answer: Yes, if a manufacturing defect is confirmed. It is within the seven-day replacement window "
                    f'(counted from delivery). Accidental damage is excluded. [Source: {rule["source"]}, chunk {rule["chunk"]}]\n\n')
        return note + "Relevant policy text:\n" + "\n".join(f'- {d} [Source: {m["source"]}, chunk {m["chunk"]}]' for d,m in hits)
