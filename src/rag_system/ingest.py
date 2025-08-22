import os
import time
import logging
from pathlib import Path
from typing import Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import chromadb
from urllib.parse import urlparse

DEFAULT_EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

logger = logging.getLogger("rag_system.ingest")


def ingest_corpus(
    source_dir: str = "data",
    persist_dir: str = ".chroma",
    glob: str = "**/*.txt",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    embedding_model: Optional[str] = None,
    chroma_url: Optional[str] = None,
    collection_name: str = "corpus",
) -> str:
    """
    Ingests text files from source_dir into a Chroma vector store.

    If chroma_url is provided, connects to a Chroma Server (HTTP) and writes to the given collection.
    Otherwise, persists to a local directory.

    Returns either the persist_dir path used for local Chroma, or the chroma_url when using server mode.
    """
    start_time = time.time()
    src = Path(source_dir)
    src.mkdir(parents=True, exist_ok=True)
    logger.info("Starting ingestion from '%s' | glob='%s' | chunk_size=%d | chunk_overlap=%d | collection=%s | chroma_url=%s",
                src, glob, chunk_size, chunk_overlap, collection_name, chroma_url or "<local>")

    # Load documents recursively
    loader = DirectoryLoader(
        str(src),
        glob=glob,
        loader_cls=TextLoader,
        show_progress=True,
        use_multithreading=True,
    )
    docs = loader.load()
    num_docs = len(docs)
    logger.info("Loaded %d document(s) from %s", num_docs, src)
    if not docs:
        raise FileNotFoundError(
            f"No documents found under {src} matching pattern '{glob}'. Add .txt files and retry."
        )

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    split_docs = splitter.split_documents(docs)
    num_chunks = len(split_docs)
    if num_chunks:
        avg_len = sum(len(d.page_content) for d in split_docs) / num_chunks
    else:
        avg_len = 0
    logger.info("Split into %d chunk(s). avg_len=%.1f chars", num_chunks, avg_len)

    # Build embeddings
    model_name = embedding_model or DEFAULT_EMBED_MODEL
    logger.info("Initializing embeddings model: %s", model_name)
    # Ensure numpy is available with a clear error if missing
    try:
        import numpy as _np  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "NumPy is required but not available. Please install it first, e.g.,\n"
            "  python -m pip install --upgrade pip setuptools wheel\n"
            "  python -m pip install 'numpy>=1.26,<2.1'\n"
            "If you are on macOS with Apple Silicon, ensure you are using a recent Python (3.10+) and pip."
        ) from e
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    # Write to Chroma (server or local)
    if chroma_url:
        parsed = urlparse(chroma_url)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "https" else 8000)
        ssl = parsed.scheme == "https"
        logger.info(
            "Writing %d chunk(s) to Chroma Server: host=%s port=%s ssl=%s collection=%s",
            num_chunks, host, port, ssl, collection_name,
        )
        client = chromadb.HttpClient(host=host, port=port, ssl=ssl)
        Chroma.from_documents(
            documents=split_docs,
            embedding=embeddings,
            client=client,
            collection_name=collection_name,
        )
        elapsed = time.time() - start_time
        logger.info("Ingestion completed in %.2f sec (server mode).", elapsed)
        return chroma_url
    else:
        persist_path = Path(persist_dir)
        persist_path.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Writing %d chunk(s) to local Chroma directory '%s' (collection=%s)",
            num_chunks, persist_path, collection_name,
        )
        Chroma.from_documents(
            documents=split_docs,
            embedding=embeddings,
            persist_directory=str(persist_path),
            collection_name=collection_name,
        )
        elapsed = time.time() - start_time
        logger.info("Ingestion completed in %.2f sec (local mode).", elapsed)
        return str(persist_path)
