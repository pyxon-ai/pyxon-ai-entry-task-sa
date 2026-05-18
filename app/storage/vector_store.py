import chromadb
from app.storage.embeddings import get_shared_embeddings, LangChainChromaEmbeddingFunction

class VectorStore:
    """
    Manages semantic vector embeddings for the RAG system.
    Utilizes ChromaDB as a fast, local vector database.
    """

    def __init__(self, persist_directory="./chroma_db", model_name="intfloat/multilingual-e5-base"):
        """
        Initializes ChromaDB client and configures the embedding model.
        
        Args:
            persist_directory (str): Local path to persist vector data.
            model_name (str): The embedding model. We default to 'multilingual-e5-base' 
                              because of its superior performance on Arabic texts and diacritics.
        """
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # DECISION POINT:
        # We reuse the shared HuggingFaceEmbeddings instance loaded via the get_shared_embeddings singleton.
        # We wrap it in a custom LangChainChromaEmbeddingFunction so ChromaDB can reuse it,
        # completely preventing double memory allocation for the 1.1GB model.
        self.embeddings = get_shared_embeddings(model_name)
        self.embedding_fn = LangChainChromaEmbeddingFunction(self.embeddings)
        
        self.collection = self.client.get_or_create_collection(
            name="document_chunks",
            embedding_function=self.embedding_fn
        )

    def clear(self):
        """
        Clears the entire vector collection.
        This ensures session isolation so that new queries only match against the currently 
        uploaded document, eliminating context leakage from previously uploaded files.
        """
        try:
            self.client.delete_collection("document_chunks")
            self.collection = self.client.create_collection(
                name="document_chunks",
                embedding_function=self.embedding_fn
            )
        except ValueError:
            # Collection might not exist yet
            pass

    def add_chunks(self, chunks: list[str], chunk_ids: list[str], metadatas: list[dict]):
        """
        Ingests raw text chunks, converts them to vectors, and stores them alongside metadata.
        
        Args:
            chunks (list[str]): The text chunks to store.
            chunk_ids (list[str]): Unique UUIDs for each chunk.
            metadatas (list[dict]): Document-level metadata (e.g., filename, chunk index) 
                                    to allow for future hybrid search filtering.
        """
        if not chunks:
            return
            
        self.collection.add(
            documents=chunks,
            ids=chunk_ids,
            metadatas=metadatas
        )
        
        # Debug Print to confirm chunks were successfully embedded and stored
        try:
            print(f"Successfully embedded {len(chunks)} chunks into ChromaDB.")
        except OSError:
            pass

    def count(self) -> int:
        """Returns the number of chunks currently stored in the collection."""
        try:
            return self.collection.count()
        except Exception:
            return 0

    def search(self, query: str, top_k: int = 3) -> list:
        """
        Performs a semantic similarity search using the embedded query.
        
        Args:
            query (str): The raw text query.
            top_k (int): Number of most similar chunks to retrieve.
            
        Returns:
            list: The raw text of the closest matching chunks.
        """
        try:
            # CRITICAL FIX: ChromaDB raises an error if n_results > collection size.
            # We cap top_k to the actual number of stored chunks to prevent silent failures.
            actual_count = self.collection.count()
            if actual_count == 0:
                return []
            
            n = min(top_k, actual_count)
            results = self.collection.query(
                query_texts=[query],
                n_results=n
            )
            
            if not results['documents'] or len(results['documents'][0]) == 0:
                return []
                
            return results['documents'][0]
        except Exception as e:
            try:
                print(f"[VectorStore] Search error: {e}")
            except OSError:
                pass
            return []
