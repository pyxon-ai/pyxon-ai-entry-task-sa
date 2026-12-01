"""Arabic-aware document parsing and hybrid retrieval."""

__all__ = ["DocumentPipeline"]


def __getattr__(name: str):
    if name == "DocumentPipeline":
        from .pipeline import DocumentPipeline

        return DocumentPipeline
    raise AttributeError(name)
