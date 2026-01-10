import os
from typing import Any, Dict, Optional

import gradio as gr

from .graph import RAGConfig, build_graph


def _cfg_from_inputs(
    persist_dir: str,
    chroma_url: Optional[str],
    collection_name: str,
    k: int,
    provider: str,
    openai_model: str,
    ollama_model: str,
    ollama_base_url: Optional[str],
    github_model: str,
    github_token: Optional[str],
    temperature: float,
    embed_model: str,
) -> RAGConfig:
    return RAGConfig(
        persist_dir=persist_dir or ".chroma",
        chroma_url="http://localhost:8000" or os.environ.get("CHROMA_URL"),
        collection_name=collection_name or "corpus",
        k=int(k) if k else 5,
        provider=provider or os.environ.get("LLM_PROVIDER", "ollama"),
        model=openai_model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        ollama_model=ollama_model or os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        ollama_base_url=ollama_base_url or os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST"),
        github_model=github_model or os.environ.get("GITHUB_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
        github_token=github_token or os.environ.get("GITHUB_TOKEN"),
        temperature=float(temperature) if temperature is not None else 0.0,
        embed_model=embed_model or os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    )


def launch_gradio(host: str = "127.0.0.1", port: int = 7860, share: bool = False):
    """Launch a simple Gradio UI to query the RAG pipeline."""

    with gr.Blocks(title="RAG Prototype") as demo:
        gr.Markdown("""
        # RAG Prototype UI
        - Ingest your data with the CLI first (see README):
          - python -m src.rag_system.cli ingest --source data
        - Then ask questions below. Configure provider/models if needed.
        """)

        with gr.Accordion("Settings", open=False):
            with gr.Row():
                persist_dir = gr.Textbox(label="Persist Dir (local Chroma)", value=".chroma")
                chroma_url = gr.Textbox(label="Chroma Server URL (optional)", value=os.environ.get("CHROMA_URL") or "")
                collection_name = gr.Textbox(label="Collection Name", value="corpus")
                embed_model = gr.Textbox(label="Embedding Model", value=os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
            with gr.Row():
                provider = gr.Dropdown(label="LLM Provider", choices=["ollama", "openai", "github_models"], value=os.environ.get("LLM_PROVIDER", "ollama"))
                openai_model = gr.Textbox(label="OpenAI Model", value=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
                ollama_model = gr.Textbox(label="Ollama Model", value=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"))
                ollama_base_url = gr.Textbox(label="Ollama Base URL", value=os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or "")
            with gr.Row():
                github_model = gr.Textbox(label="GitHub Models Model", value=os.environ.get("GITHUB_MODEL", "meta-llama/Llama-3.1-8B-Instruct"))
                github_token = gr.Textbox(label="GitHub Token", value=os.environ.get("GITHUB_TOKEN", ""), type="password")
            with gr.Row():
                k = gr.Slider(label="Top-K", minimum=1, maximum=20, step=1, value=5)
                temperature = gr.Slider(label="Temperature", minimum=0.0, maximum=1.5, step=0.1, value=0.0)
            rebuild_btn = gr.Button("Apply Settings")
            status = gr.Markdown("Settings loaded.")

        question = gr.Textbox(label="Question", placeholder="Ask a question about your corpus...")
        ask_btn = gr.Button("Ask")
        answer = gr.Markdown()

        # App state
        app_state: Dict[str, Any] = {"app": None, "cfg": None}

        def do_rebuild(
            _persist_dir, _chroma_url, _collection_name, _k, _provider, _openai_model,
            _ollama_model, _ollama_base_url, _github_model, _github_token, _temperature, _embed_model
        ):
            try:
                cfg = _cfg_from_inputs(
                    _persist_dir, _chroma_url or None, _collection_name, int(_k), _provider,
                    _openai_model, _ollama_model, _ollama_base_url or None,
                    _github_model, _github_token or None, float(_temperature), _embed_model,
                )
                app = build_graph(cfg)
                app_state["app"] = app
                app_state["cfg"] = cfg
                return "✅ Settings applied. You can ask questions now."
            except Exception as e:
                msg = str(e)
                if "Trying to instantiate configuration of type" in msg and "from JSON with type" in msg:
                    return (
                        "❌ Failed to apply settings: Configuration deserialization error.\n"
                        "This usually means a LangChain/LangGraph component was loaded from JSON with a '_type' that doesn't "
                        "match the expected class. Ensure dependencies are compatible and avoid passing raw JSON configs."
                    )
                return f"❌ Failed to apply settings: {e}"

        def do_ask(q):
            if not q or not str(q).strip():
                return "Please enter a question."
            if not app_state.get("app"):
                # build with current controls if not built
                cfg = _cfg_from_inputs(
                    persist_dir.value, chroma_url.value or None, collection_name.value,
                    int(k.value), provider.value, openai_model.value, ollama_model.value,
                    ollama_base_url.value or None, github_model.value, github_token.value or None,
                    float(temperature.value), embed_model.value,
                )
                app_state["app"] = build_graph(cfg)
                app_state["cfg"] = cfg
            try:
                ans = app_state["app"].invoke(q)
                return ans
            except Exception as e:
                msg = str(e)
                if "Trying to instantiate configuration of type" in msg and "from JSON with type" in msg:
                    return (
                        "❌ Query failed: Configuration deserialization error.\n"
                        "This usually indicates a mismatch between a JSON '_type' and the expected component class. "
                        "Update/align dependencies and avoid loading incompatible saved configs."
                    )
                return f"❌ Query failed: {e}"

        rebuild_btn.click(
            do_rebuild,
            inputs=[persist_dir, chroma_url, collection_name, k, provider, openai_model, ollama_model, ollama_base_url, github_model, github_token, temperature, embed_model],
            outputs=[status],
        )
        ask_btn.click(do_ask, inputs=[question], outputs=[answer])
        question.submit(do_ask, inputs=[question], outputs=[answer])

    demo.launch(server_name=host, server_port=port, share=share)


def main():
    # Allow running as a module: python -m src.rag_system.ui
    import argparse

    parser = argparse.ArgumentParser(description="Launch Gradio UI for the RAG system")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    launch_gradio(host=args.host, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
