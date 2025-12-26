from fastapi import FastAPI
from app.retriever import retrieve_context
from app.llm import call_llm

app = FastAPI(title="GenAI Knowledge Update System")

@app.post("/ask")
def ask(question: str):
    context = retrieve_context(question)
    response = call_llm(question, context)
    return {"response": response}
