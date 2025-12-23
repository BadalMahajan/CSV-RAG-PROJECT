import os
import requests
from src.loader import load_data
from src.formatter import format_parent_chunk, format_child_chunks
from src.embeddings import EmbeddingGenerator
from src.retriever import Retriever, filter_rows
from dotenv import load_dotenv
from src.query_parser import extract_filters_from_query

load_dotenv()

class AdvancedRAG:
    def __init__(self, rows, embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
        self.rows = rows
        self.embedder = EmbeddingGenerator(embedding_model)

        # Parent chunks
        self.parent_docs = [format_parent_chunk(row) for row in rows]
        self.parent_embeddings = self.embedder.embed_documents(self.parent_docs)

        # Child chunks
        self.child_docs = []
        self.child_map = []
        for idx, row in enumerate(rows):
            children = format_child_chunks(row)
            self.child_docs.extend(children)
            self.child_map.extend([idx] * len(children))
        self.child_embeddings = self.embedder.embed_documents(self.child_docs)

        # Retrievers
        self.parent_retriever = Retriever(self.parent_docs, self.parent_embeddings)
        self.child_retriever = Retriever(self.child_docs, self.child_embeddings)

        # Hugging Face Chat API
        self.hf_api_key = os.environ.get("HUGGINGFACE_API_KEY")
        self.hf_api_url = "https://router.huggingface.co/v1/chat/completions"
        if not self.hf_api_key:
            raise ValueError("Please set HF_TOKEN environment variable with your Hugging Face API key")

    def _hf_generate(self, prompt: str, model="openai/gpt-oss-120b:groq") -> str:
        headers = {
            "Authorization": f"Bearer {self.hf_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }
        response = requests.post(self.hf_api_url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        # The HF chat API returns message content here:
        return data["choices"][0]["message"]["content"]

    def query(self, user_query: str, filters: dict = None, top_k_parent=3, top_k_child=5):
        
        # 🔥 NEW: auto-extract filters from user query
        auto_filters = extract_filters_from_query(user_query)
        print("AUTO FILTERS:", auto_filters)
        # Merge manual + auto (manual overrides)
        if filters:
            auto_filters.update(filters)

        filtered_rows = filter_rows(self.rows, auto_filters)
        
        # Step 1: Metadata filtering
        # filtered_rows = filter_rows(self.rows, filters) if filters else self.rows
        filtered_parent_docs = [format_parent_chunk(row) for row in filtered_rows]
        filtered_parent_embeddings = self.embedder.embed_documents(filtered_parent_docs)
        parent_retriever = Retriever(filtered_parent_docs, filtered_parent_embeddings)

        # Step 2: Parent retrieval
        query_emb = self.embedder.embed_query(user_query)
        top_parents = parent_retriever.retrieve(query_emb, top_k=top_k_parent)

        # Step 3: Child retrieval within top parents
        child_candidates = []
        for doc, score in top_parents:
            parent_idx = self.parent_docs.index(doc)
            child_indices = [i for i, p_idx in enumerate(self.child_map) if p_idx == parent_idx]
            child_docs_subset = [self.child_docs[i] for i in child_indices]
            child_emb_subset = [self.child_embeddings[i] for i in child_indices]
            child_ret = Retriever(child_docs_subset, child_emb_subset).retrieve(query_emb, top_k=top_k_child)
            child_candidates.extend(child_ret)

        # Step 4: Build context
        context = "\n\n".join([doc for doc, score in child_candidates])
        prompt = f"""
You are an AI assistant. Answer the question based on the context below.
List down relevant jobs only.
Give only 5 concise bullet points as answer.
No duplicates. 
If doesn't found any relevant job, say "No relevant jobs found." only once.
Context:
{context}

Question:
{user_query}
"""

        # Step 5: Hugging Face Chat API call
        return self._hf_generate(prompt)
