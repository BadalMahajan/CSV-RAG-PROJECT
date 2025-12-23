from typing import List
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Wrapper class for generating text embeddings using
    Sentence-Transformers models.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, documents: List[str]) -> List[list]:
        """
        Generate embeddings for a list of documents.

        Args:
            documents (List[str]): List of text documents

        Returns:
            List[list]: List of embeddings
        """
        if not documents:
            raise ValueError("No documents provided for embedding.")

        return self.model.encode(documents, convert_to_numpy=False)

    def embed_query(self, query: str) -> list:
        """
        Generate embedding for a single query string.

        Args:
            query (str): User query

        Returns:
            list: Query embedding
        """
        if not query:
            raise ValueError("Query string is empty.")

        return self.model.encode(query, convert_to_numpy=False).tolist()
