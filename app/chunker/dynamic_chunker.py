from app.storage.embeddings import get_shared_embeddings
import warnings
import numpy as np
import re
warnings.filterwarnings("ignore")

try:
    from langchain_experimental.text_splitter import SemanticChunker
    HAS_LANGCHAIN_EXPERIMENTAL = True
except ImportError:
    HAS_LANGCHAIN_EXPERIMENTAL = False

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
        
        if HAS_LANGCHAIN_EXPERIMENTAL:
            try:
                self.splitter = SemanticChunker(
                    self.embeddings, breakpoint_threshold_type="percentile"
                )
            except Exception:
                self.splitter = None
        else:
            self.splitter = None

    def chunk(self, text: str) -> list[str]:
        """
        Splits text into semantically cohesive chunks.
        
        Args:
            text (str): The complete Arabic text.
            
        Returns:
            list[str]: Semantically coherent text segments.
        """
        if self.splitter is not None:
            try:
                docs = self.splitter.create_documents([text])
                return [doc.page_content for doc in docs]
            except Exception:
                pass
                
        # FALLBACK: Custom High-Performance Semantic Chunker using NumPy
        # 1. Split text into sentences using standard and Arabic punctuation
        sentence_delimiters = re.compile(r'(?<=[.؟!؟\n])\s+')
        sentences = [s.strip() for s in sentence_delimiters.split(text) if s.strip()]
        
        if len(sentences) <= 1:
            return [text]
            
        # 2. Embed sentences
        try:
            embeddings = self.embeddings.embed_documents(sentences)
        except Exception:
            # Safe ultimate fallback if embeddings fail
            return sentences
            
        # 3. Compute cosine distances between consecutive sentence embeddings
        distances = []
        for i in range(len(embeddings) - 1):
            vec1 = np.array(embeddings[i])
            vec2 = np.array(embeddings[i+1])
            dot = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            similarity = dot / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0
            distances.append(1.0 - similarity)
            
        # 4. Set breakpoint threshold at the 95th percentile of distances
        if distances:
            threshold = np.percentile(distances, 95)
        else:
            threshold = 0.5
            
        # 5. Group sentences into cohesive chunks
        chunks = []
        current_chunk = [sentences[0]]
        for i in range(len(distances)):
            if distances[i] > threshold:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i+1]]
            else:
                current_chunk.append(sentences[i+1])
        chunks.append(" ".join(current_chunk))
        
        return chunks

