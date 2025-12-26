def call_llm(question: str, context: str):
    return f"""
Answer (without retraining):

Question: {question}
Context used: {context}

Final Answer:
{context}
"""
