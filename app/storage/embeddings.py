from langchain_huggingface import HuggingFaceEmbeddings
from chromadb import EmbeddingFunction
from chromadb.api.types import Documents, Embeddings

_embeddings_instance = None

def get_shared_embeddings(model_name="intfloat/multilingual-e5-base"):
    """
    Returns a shared singleton instance of HuggingFaceEmbeddings.
    This ensures the 1.1GB embedding model is loaded exactly once in memory, avoiding OOM.
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        try:
            print(f"[SharedEmbeddings] Loading embedding model '{model_name}' (First time initialization)...")
        except OSError:
            pass
        _embeddings_instance = HuggingFaceEmbeddings(model_name=model_name)
    return _embeddings_instance

class LangChainChromaEmbeddingFunction(EmbeddingFunction):
    """
    A custom embedding function wrapper for ChromaDB that delegates to the shared
    LangChain HuggingFaceEmbeddings model. This allows ChromaDB to reuse the exact
    same model instance loaded by LangChain, preventing double memory allocation.
    """
    def __init__(self, langchain_embeddings):
        self.embeddings = langchain_embeddings

    def __call__(self, input: Documents) -> Embeddings:
        # ChromaDB expects a list of list of floats (embeddings)
        return self.embeddings.embed_documents(input)

    def name(self) -> str:
        """
        Returns the custom embedding function name required by ChromaDB for collection configuration validation.
        """
        return "LangChainChromaEmbeddingFunction"
