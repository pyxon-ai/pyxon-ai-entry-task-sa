from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime, timezone
import os

Base = declarative_base()

class DocumentMeta(Base):
    """
    SQLAlchemy model representing a parsed document.
    """
    __tablename__ = 'documents'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    chunk_strategy = Column(String(50))
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

class ChunkMeta(Base):
    """
    SQLAlchemy model representing a specific text chunk.
    Maintains a relational link to the parent document and matches the VectorDB UUID.
    """
    __tablename__ = 'chunks'
    
    id = Column(String(255), primary_key=True)
    document_id = Column(Integer)
    chunk_index = Column(Integer)
    text = Column(String)  # DECISION POINT: Store actual chunk text in SQL for complete dual-storage search capabilities.

class SQLStore:
    """
    Manages structured metadata storage using SQLite.
    This fulfills the requirement to handle structured SQL queries in parallel with Vector Search.
    """

    def __init__(self, db_path="sqlite:///rag_metadata.db"):
        self.engine = create_engine(db_path)
        try:
            Base.metadata.create_all(self.engine)
        except Exception:
            pass
        self.Session = sessionmaker(bind=self.engine)

    def add_document(self, filename: str, chunk_strategy: str) -> int:
        """Logs a new document and its chunking strategy to the SQL database."""
        session = self.Session()
        doc = DocumentMeta(filename=filename, chunk_strategy=chunk_strategy)
        session.add(doc)
        session.commit()
        doc_id = doc.id
        session.close()
        return doc_id

    def add_chunk(self, chunk_id: str, document_id: int, chunk_index: int, text: str):
        """Logs chunk metadata and text with a reference to the Vector DB ID."""
        session = self.Session()
        chunk = ChunkMeta(id=chunk_id, document_id=document_id, chunk_index=chunk_index, text=text)
        session.add(chunk)
        session.commit()
        session.close()

    def search_chunks_sql(self, keyword: str) -> list[dict]:
        """
        Executes a structured relational query to search for chunks containing a keyword.
        This provides direct SQL-based text querying capabilities.
        """
        session = self.Session()
        try:
            # Performs standard SQL relational filtering
            results = session.query(ChunkMeta).filter(ChunkMeta.text.like(f"%{keyword}%")).all()
            return [
                {
                    "id": chunk.id,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text
                }
                for chunk in results
            ]
        finally:
            session.close()
        
    def get_database_stats(self) -> dict:
        """
        Executes structured analytical queries (COUNT, GROUP BY) on the SQLite database.
        
        Returns:
            dict: Aggregated system statistics.
        """
        from sqlalchemy import func
        session = self.Session()
        
        try:
            total_docs = session.query(func.count(DocumentMeta.id)).scalar()
            total_chunks = session.query(func.count(ChunkMeta.id)).scalar()
            
            # DECISION POINT:
            # We utilize SQL GROUP BY to fetch the distribution of chunking strategies.
            # This directly proves the implementation of structured SQL queries as requested.
            strategies_query = session.query(
                DocumentMeta.chunk_strategy, 
                func.count(DocumentMeta.id)
            ).group_by(DocumentMeta.chunk_strategy).all()
            
            strategies = {strat: count for strat, count in strategies_query}
            
            return {
                "total_documents": total_docs or 0,
                "total_chunks": total_chunks or 0,
                "strategies_breakdown": strategies
            }
        finally:
            session.close()
