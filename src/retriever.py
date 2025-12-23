# def filter_rows(rows: list[dict], filters: dict) -> list[dict]:
#     """
#     Filter rows based on metadata before semantic retrieval.
#     filters: e.g. {"Location": "Remote", "Job Title": "Product Manager"}
#     """
#     filtered = rows
#     for key, value in filters.items():
#         filtered = [row for row in filtered if row.get(key) and value.lower() in str(row[key]).lower()]
#     return filtered


from typing import List, Tuple
import numpy as np

from rapidfuzz import fuzz

def filter_rows(rows, filters, threshold=80):
    if not filters:
        return rows

    filtered = []

    for row in rows:
        match = True
        for key, value in filters.items():

            if key not in row:
                continue

            if isinstance(value, list):  # skills
                row_val = str(row.get(key, "")).lower()
                if not any(fuzz.partial_ratio(v, row_val) >= threshold for v in value):
                    match = False
                    break
            else:
                if fuzz.partial_ratio(str(value).lower(), str(row[key]).lower()) < threshold:
                    match = False
                    break

        if match:
            filtered.append(row)

    # SAFETY FALLBACK
    return filtered if filtered else rows



class Retriever:
    """
    Simple in-memory retriever using cosine similarity.
    """

    def __init__(self, documents: List[str], embeddings: List[List[float]]):
        if not documents or not embeddings:
            raise ValueError("Documents and embeddings must not be empty.")

        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings size mismatch.")

        self.documents = documents
        self.embeddings = np.array(embeddings)

    def _cosine_similarity(self, query_embedding: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query embedding and all document embeddings.
        """
        doc_norms = np.linalg.norm(self.embeddings, axis=1)
        query_norm = np.linalg.norm(query_embedding)

        if query_norm == 0:
            raise ValueError("Query embedding norm is zero.")

        similarities = np.dot(self.embeddings, query_embedding) / (
            doc_norms * query_norm
        )
        return similarities

    def retrieve(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Retrieve top-k most similar documents.

        Args:
            query_embedding (List[float]): Embedding of the query
            top_k (int): Number of documents to retrieve

        Returns:
            List[Tuple[str, float]]: (document, similarity score)
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = np.array(query_embedding)

        scores = self._cosine_similarity(query_embedding)
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [(self.documents[i], float(scores[i])) for i in top_indices]
