from langchain_experimental.text_splitter import SemanticChunker
from app.storage.embeddings import get_shared_embeddings
import warnings
warnings.filterwarnings("ignore")

class DynamicChunker:
    """
    Implements a semantic (dynamic) chunking strategy.
    Unlike fixed length chunking, this reads embeddings of sentences and splits 
    the text when a significant semantic shift occurs.
    """

    def __init__(self, embeddings_model_name="intfloat/multilingual-e5-base"):
        """
        Initializes the semantic chunker.
        
        Args:
            embeddings_model_name (str): The embedding model to evaluate semantic shifts.
        """
        # DECISION POINT:
        # We reuse the shared embedding model singleton here. This avoids loading the
        # massive 1.1GB model multiple times, preventing memory duplication and OOM issues.
        self.embeddings = get_shared_embeddings(embeddings_model_name)
        
        self.splitter = SemanticChunker(
            self.embeddings, breakpoint_threshold_type="percentile"
        )

    def chunk(self, text: str) -> list[str]:
        """
        Splits text into semantically cohesive chunks.
        
        Args:
            text (str): The complete Arabic text.
            
        Returns:
            list[str]: Semantically coherent text segments.
        """
        docs = self.splitter.create_documents([text])
        return [doc.page_content for doc in docs]
