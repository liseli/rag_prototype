import argparse
import os
import logging
from pathlib import Path

from src.rag_system.ingest import ingest_corpus
from src.rag_system.graph import build_graph, RAGConfig
from src.rag_system.ocr_extract import extract_dir
from src.rag_system.ui import launch_gradio


def main():
    parser = argparse.ArgumentParser(description="RAG Search System (LangChain + LangGraph + Chroma)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # XML OCR extraction
    p_extract = sub.add_parser("extract_ocr", help="Extract OCR text from XML files into .txt")
    p_extract.add_argument("--input", required=True, help="Directory containing XML files (e.g., data_sample)")
    p_extract.add_argument("--output", default="data", help="Directory to write .txt files (defaults to data)")
    p_extract.add_argument("--glob", default="**/*.xml", help="Glob pattern for XML files (default: **/*.xml)")
    p_extract.add_argument("--xpath", default=None, help="Optional XPath to nodes containing OCR text")
    p_extract.add_argument("--encoding", default="utf-8", help="Text encoding for output files")

    # Ollama model pulling
    p_pull = sub.add_parser("ollama_pull", help="Pull an Ollama model from an Ollama server")
    p_pull.add_argument("--model", required=True, help="Model name/tag to pull (e.g., llama3.1:8b)")
    p_pull.add_argument("--base_url", default=os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or "http://localhost:11434", help="Ollama base URL (default: http://localhost:11434)")

    p_ingest = sub.add_parser("ingest", help="Ingest text files into the vector store")
    p_ingest.add_argument("--source", default="data", help="Directory with .txt files")
    p_ingest.add_argument("--persist", default=".chroma", help="Directory to persist Chroma DB (ignored if --chroma_url is set)")
    p_ingest.add_argument("--chroma_url", default=os.environ.get("CHROMA_URL"), help="Chroma Server URL (e.g., http://localhost:8000). If set, uses server mode.")
    p_ingest.add_argument("--collection", default="corpus", help="Chroma collection name")
    p_ingest.add_argument("--glob", default="**/*.txt", help="Glob pattern for files")
    p_ingest.add_argument("--chunk_size", type=int, default=800)
    p_ingest.add_argument("--chunk_overlap", type=int, default=120)
    p_ingest.add_argument("--embed_model", default=os.environ.get("EMBED_MODEL"))
    p_ingest.add_argument("--log_level", default=os.environ.get("LOG_LEVEL", "INFO"), help="Logging level (e.g., DEBUG, INFO, WARNING)")

    p_query = sub.add_parser("query", help="Query the RAG graph")
    p_query.add_argument("question", help="Your question to ask the corpus")
    p_query.add_argument("--persist", default=".chroma", help="Local Chroma directory (ignored if --chroma_url is set)")
    p_query.add_argument("--chroma_url", default=os.environ.get("CHROMA_URL"), help="Chroma Server URL (e.g., http://localhost:8000). If set, uses server mode.")
    p_query.add_argument("--k", type=int, default=5)
    p_query.add_argument("--provider", choices=["ollama", "openai", "github_models"], default=os.environ.get("LLM_PROVIDER", "ollama"), help="LLM provider to use")
    p_query.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), help="OpenAI model (when provider=openai)")
    p_query.add_argument("--ollama_model", default=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"), help="Ollama model name/tag (when provider=ollama)")
    p_query.add_argument("--ollama_base_url", default=os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST"), help="Ollama base URL, e.g., http://localhost:11434")
    p_query.add_argument("--github_model", default=os.environ.get("GITHUB_MODEL", "meta-llama/Llama-3.1-8B-Instruct"), help="GitHub Models model name (when provider=github_models)")
    p_query.add_argument("--github_token", default=os.environ.get("GITHUB_TOKEN"), help="GitHub personal access token for GitHub Models API")
    p_query.add_argument("--temperature", type=float, default=0.0)
    p_query.add_argument("--embed_model", default=os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))

    # UI launcher
    p_ui = sub.add_parser("ui", help="Launch Gradio UI")
    p_ui.add_argument("--host", default=os.environ.get("UI_HOST", "127.0.0.1"))
    p_ui.add_argument("--port", type=int, default=int(os.environ.get("UI_PORT", 7860)))
    p_ui.add_argument("--share", action="store_true", help="Enable Gradio share link")

    # Langflow launcher
    p_lf = sub.add_parser("langflow", help="Launch Langflow UI")
    p_lf.add_argument("--host", default=os.environ.get("LF_HOST", "127.0.0.1"))
    p_lf.add_argument("--port", type=int, default=int(os.environ.get("LF_PORT", 7861)))
    p_lf.add_argument("--open-browser", action="store_true")

    args = parser.parse_args()

    # Configure logging for the app
    log_level = getattr(args, "log_level", None)
    level = getattr(logging, str(log_level).upper(), logging.INFO) if log_level else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")

    if args.cmd == "extract_ocr":
        in_dir = Path(args.input)
        out_dir = Path(args.output)
        if not in_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {in_dir}")
        results = extract_dir(in_dir, out_dir, glob=args.glob, xpath=args.xpath, encoding=args.encoding)
        total = len(results)
        errors = [r for r in results if r[1] is not None]
        print(f"Processed {total} XML files. Written .txt to: {out_dir}")
        if errors:
            print(f"Warnings/Errors for {len(errors)} files:")
            for path, err in errors[:20]:
                print(f" - {path}: {err}")
            if len(errors) > 20:
                print(f" ... and {len(errors) - 20} more")

    elif args.cmd == "ollama_pull":
        try:
            import ollama
        except ImportError:
            print("The 'ollama' package is not installed. Run: pip install ollama")
            return
        client = ollama.Client(host=args.base_url)
        print(f"Pulling model '{args.model}' from {args.base_url} ...")
        try:
            for chunk in client.pull(model=args.model, stream=True):
                status = chunk.get('status') or ''
                progress = chunk.get('completed') or chunk.get('digest') or ''
                if 'error' in chunk:
                    print(f"Error: {chunk['error']}")
                else:
                    if 'total' in chunk and 'completed' in chunk:
                        # Show bytes progress if available
                        comp = chunk['completed']
                        tot = chunk['total'] or 0
                        pct = (comp / tot * 100) if tot else 0
                        print(f" - {status}: {comp}/{tot} bytes ({pct:.1f}%)")
                    else:
                        print(f" - {status} {progress}")
            print("Model pull completed.")
        except Exception as e:
            print(f"Failed to pull model '{args.model}': {e}")

    elif args.cmd == "ingest":
        location = ingest_corpus(
            source_dir=args.source,
            persist_dir=args.persist,
            glob=args.glob,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_model=args.embed_model,
            chroma_url=args.chroma_url,
            collection_name=args.collection,
        )
        if args.chroma_url:
            print(f"Ingestion completed. Chroma Server collection='{args.collection}' at: {location}")
        else:
            print(f"Ingestion completed. Chroma persisted at: {location}")

    elif args.cmd == "query":
        cfg = RAGConfig(
            persist_dir=args.persist,
            k=args.k,
            provider=args.provider,
            model=args.model,
            ollama_model=args.ollama_model,
            ollama_base_url=args.ollama_base_url,
            github_model=args.github_model,
            github_token=args.github_token,
            temperature=args.temperature,
            embed_model=args.embed_model,
            chroma_url=args.chroma_url,
        )
        try:
            app = build_graph(cfg)
            ans = app.invoke(args.question)
            print("\n=== Answer ===\n")
            print(ans)
        except Exception as e:
            msg = str(e)
            if "Trying to instantiate configuration of type" in msg and "from JSON with type" in msg:
                print("Configuration deserialization error detected.\n" 
                      "This typically occurs when a LangChain/LangGraph component is loaded from JSON that includes a '_type' field "
                      "which does not match the expected Python class. Possible causes include: \n"
                      " - Passing a JSON/dict where the code expects a live object instance.\n"
                      " - A saved configuration exported with a different library version.\n"
                      " - Version mismatch among langchain, langgraph, or related packages.\n\n"
                      "How to fix: \n"
                      " 1) Do not pass raw JSON configs to this CLI; use command-line flags instead.\n"
                      " 2) Ensure your dependencies are compatible (pip install -r requirements.txt).\n"
                      " 3) If you are loading configs from files, ensure the '_type' matches the expected class for your version.")
            else:
                # Re-raise for unexpected errors to keep default behavior
                raise

    elif args.cmd == "ui":
        launch_gradio(host=args.host, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
