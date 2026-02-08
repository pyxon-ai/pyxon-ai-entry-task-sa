import logging
from functools import lru_cache

from pymilvus import (
    CollectionSchema,
    DataType,
    FieldSchema,
    Function,
    FunctionType,
    MilvusClient,
)

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_milvus_client() -> MilvusClient:
    settings = get_settings()
    return MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)


def ensure_collection() -> None:
    settings = get_settings()
    client = get_milvus_client()
    collection_name = settings.milvus_collection

    if client.has_collection(collection_name):
        logger.info("Collection '%s' already exists", collection_name)
        return

    logger.info("Creating collection '%s'", collection_name)

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="document_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="chunk_index", dtype=DataType.INT32),
        FieldSchema(name="chunk_type", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(
            name="text",
            dtype=DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
            analyzer_params={"type": "standard"},
        ),
        FieldSchema(
            name="dense_vector",
            dtype=DataType.FLOAT_VECTOR,
            dim=settings.jina_dimensions,
        ),
        FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
    ]

    schema = CollectionSchema(fields=fields, enable_dynamic_field=False)

    bm25_function = Function(
        name="text_bm25",
        input_field_names=["text"],
        output_field_names=["sparse_vector"],
        function_type=FunctionType.BM25,
    )
    schema.add_function(bm25_function)

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
    )

    index_params = client.prepare_index_params()

    index_params.add_index(
        field_name="dense_vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )

    index_params.add_index(
        field_name="sparse_vector",
        index_type="AUTOINDEX",
        metric_type="BM25",
    )

    client.create_index(
        collection_name=collection_name,
        index_params=index_params,
    )

    client.load_collection(collection_name)

    logger.info("Collection '%s' created and loaded", collection_name)
