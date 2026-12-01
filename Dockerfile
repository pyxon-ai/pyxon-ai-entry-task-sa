FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=false \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HF_HOME=/app/.cache/huggingface \
    EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    SEMANTIC_BLOCK_PRIVATE_HOSTS=1
# The image is the deployment artifact, so it refuses private/loopback model endpoints by
# default. Set SEMANTIC_BLOCK_PRIVATE_HOSTS=0 (or allow-list a host) for a local Ollama.

RUN apt-get update \
    && apt-get install -y --no-install-recommends antiword curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# CPU-only PyTorch: the default Linux wheel pulls ~3 GB of CUDA libraries that a
# CPU host never uses. Installing it first makes `pip install .` reuse it.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install .

# Bake the embedding model into the image so the first upload does not stall on a
# download (and the container still works when the Hub is unreachable).
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBEDDING_MODEL'])"

COPY app.py ./
COPY samples ./samples
# Benchmark inputs only (datasets + corpus); result JSON stays out of the image.
COPY benchmarks/datasets ./benchmarks/datasets
COPY benchmarks/corpus ./benchmarks/corpus
# UID 1000 is what Hugging Face Spaces runs containers as; it works on any other host too.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app/data /app/.cache /app/benchmarks

USER appuser

EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "app.py"]
