
from groq import Groq
from chromadb import Client
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from flashrank import Ranker, RerankRequest
from dotenv import load_dotenv
import os
import re

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class SemanticChunker:
    def __init__(self, sentences_per_chunk=3):
        self.sentences_per_chunk = sentences_per_chunk

    def chunk(self, text):
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        chunks = []
        for i in range(0, len(sentences), self.sentences_per_chunk):
            chunks.append(" ".join(sentences[i:i+self.sentences_per_chunk]))
        return chunks

class VectorStore:
    def __init__(self, collection_name="buildicy_rag"):
        self.client = Client()
        emb = SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=emb
        )

    def add_documents(self, docs):
        self.collection.add(
            ids=[f"chunk_{i}" for i in range(len(docs))],
            documents=docs
        )

    def search(self, query, top_k=5):
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        return results["documents"][0]

class RAGPipeline:
    def __init__(self):
        self.store = VectorStore()
        self.reranker = Ranker()

    def ingest(self, text):
        chunks = SemanticChunker().chunk(text)
        self.store.add_documents(chunks)
        print(f"Indexed {len(chunks)} chunks")

    def retrieve(self, query):
        retrieved = self.store.search(query, top_k=5)

        passages = [
            {"id": i, "text": doc}
            for i, doc in enumerate(retrieved)
        ]

        rerank_request = RerankRequest(
            query=query,
            passages=passages
        )

        ranked = self.reranker.rerank(rerank_request)

        return [passages[r["id"]]["text"] for r in ranked[:3]]

    def answer(self, query):
        context = "\n\n".join(self.retrieve(query))

        prompt = f'''
You are a RAG assistant.

Answer ONLY from the context below.
If information is unavailable, say:
"I don't have that information."

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
'''

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        return response.choices[0].message.content

if __name__ == "__main__":
    knowledge_base = open("knowledge_base.txt", "r", encoding="utf-8").read()

    rag = RAGPipeline()
    rag.ingest(knowledge_base)

    while True:
        q = input("\nAsk Question (or 'exit'): ")
        if q.lower() == "exit":
            break

        print("\nAnswer:\n")
        print(rag.answer(q))
