import os
from app.vector_store import embed_texts, cosine_similarity
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "knowledge.txt")

model = SentenceTransformer("all-MiniLM-L6-v2")

def load_knowledge():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return f.readlines()

def retrieve_context(query: str):
    knowledge = load_knowledge()
    embeddings = embed_texts(knowledge)
    query_embedding = model.encode(query)

    scores = [cosine_similarity(query_embedding, emb) for emb in embeddings]
    best_index = scores.index(max(scores))

    return knowledge[best_index]
