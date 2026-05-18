from langchain_text_splitters import RecursiveCharacterTextSplitter

class FixedChunker:
    """
    Implements a fixed-size chunking strategy with overlap.
    Ideal for uniformly structured documents where semantic layout isn't strictly narrative.
    """

    def __init__(self, chunk_size=1000, chunk_overlap=200):
        """
        Initializes the fixed recursive character splitter.
        
        Args:
            chunk_size (int): Max characters per chunk.
            chunk_overlap (int): Number of overlapping characters to preserve boundary context.
        """
        # DECISION POINT:
        # We use RecursiveCharacterTextSplitter instead of simple string splitting.
        # This prevents words or Arabic diacritics from being sliced in half by prioritizing 
        # natural paragraph ("\n\n") and sentence (".", " ") boundaries. 
        # The 20% overlap ensures that entities split across boundaries maintain their context.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def chunk(self, text: str) -> list[str]:
        """
        Splits text based on fixed character length constraints.
        
        Args:
            text (str): The document text.
            
        Returns:
            list[str]: The resulting chunked texts.
        """
        return self.splitter.split_text(text)
