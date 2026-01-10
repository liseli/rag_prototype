import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict
from urllib.parse import urlparse

from langchain_core.runnables import RunnableLambda
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

import chromadb  # Chroma client (HTTP/server or local)

# Optional LLM (OpenAI/Ollama) with graceful fallback
from langchain_openai import ChatOpenAI  # type: ignore
from langchain_ollama import ChatOllama  # type: ignore

@dataclass
class RAGConfig:
    persist_dir: str = ".chroma"
    collection_name: str = "corpus"
    embed_model: str = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    # Chroma connection (optional: use server via Docker)
    chroma_url: Optional[str] = os.environ.get("CHROMA_URL")  # e.g., http://localhost:8000

    # LLM provider settings
    provider: str = os.environ.get("LLM_PROVIDER", "ollama")  # 'ollama', 'openai', or 'github_models'
    # OpenAI settings
    model: str = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    # Ollama settings
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
    ollama_base_url: Optional[str] = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST")
    # GitHub Models settings
    github_model: str = os.environ.get("GITHUB_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    github_token: Optional[str] = os.environ.get("GITHUB_TOKEN")

    temperature: float = 0.0
    k: int = 5


class GraphState(TypedDict):
    question: str
    context_docs: List[str]
    answer: Optional[str]


def _load_retriever(cfg: RAGConfig):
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

    embeddings = HuggingFaceEmbeddings(model_name=cfg.embed_model)

    # If a Chroma Server URL is provided, connect via HTTP client; otherwise use local persisted DB
    if cfg.chroma_url:
        parsed = urlparse(cfg.chroma_url)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "https" else 8000)
        ssl = parsed.scheme == "https"
        client = chromadb.HttpClient(host=host, port=port, ssl=ssl)
        vs = Chroma(
            client=client,
            collection_name=cfg.collection_name,
            embedding_function=embeddings,
        )
    else:
        vs = Chroma(
            persist_directory=cfg.persist_dir,
            collection_name=cfg.collection_name,
            embedding_function=embeddings,
        )
    return vs.as_retriever(search_kwargs={"k": cfg.k})


def _llm_or_fallback(cfg: RAGConfig):
    # Prefer Ollama if provider is 'ollama' or OLLAMA_MODEL is set
    use_ollama = (cfg.provider.lower() == "ollama") or bool(os.environ.get("OLLAMA_MODEL"))
    if use_ollama:
        try:
            kwargs: Dict[str, Any] = {"model": cfg.ollama_model, "temperature": cfg.temperature}
            if cfg.ollama_base_url:
                kwargs["base_url"] = cfg.ollama_base_url
            return ChatOllama(**kwargs)
        except Exception:
            # If Ollama instantiation fails, fall through to other providers
            pass

    # Try GitHub Models if configured
    if cfg.provider.lower() == "github_models" and cfg.github_token:
        try:
            return ChatOpenAI(
                api_key=cfg.github_token,
                base_url="https://models.inference.ai.azure.com/",
                model=cfg.github_model,
                temperature=cfg.temperature,
            )
        except Exception:
            # If GitHub Models fails, fall through to OpenAI or fallback
            pass

    # Next, try OpenAI if configured
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key and cfg.provider.lower() in ("openai", "auto", "ollama", "github_models"):
        try:
            return ChatOpenAI(api_key=api_key, model=cfg.model, temperature=cfg.temperature)
        except Exception:
            pass

    # Last resort: simple extractive answer by concatenation
    def fallback_answer(inputs: Dict[str, Any]):
        question = inputs["question"]
        docs = inputs.get("context", [])
        snippet = "\n\n".join(d.page_content for d in docs)[:2000]
        return f"Answer (extractive fallback): Based on the following context, here is a synthesized response to '{question}':\n\n{snippet}"

    return RunnableLambda(fallback_answer)


def build_graph(cfg: Optional[RAGConfig] = None):
    cfg = cfg or RAGConfig()

    retriever = _load_retriever(cfg)
    llm = _llm_or_fallback(cfg)

    # Prompt for the LLM path
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use ONLY the provided context to answer. If the answer is not in the context, say you don't know.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ])

    # Create chain that stuffs documents into the prompt for the LLM
    rag_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)

    # Node: retrieve
    def retrieve_node(state: GraphState) -> GraphState:
        docs = retriever.invoke(state["question"])  # type: ignore
        return {**state, "context_docs": [d.page_content for d in docs]}

    # Node: synthesize (LLM or fallback)
    def synthesize_node(state: GraphState) -> GraphState:
        # For the LLM path, we need Document objects; recreate minimal wrappers
        from langchain.schema import Document

        docs = [Document(page_content=txt) for txt in state.get("context_docs", [])]
        result = rag_chain.invoke({"context": docs, "question": state["question"]})
        if isinstance(result, str):
            answer_text = result
        elif hasattr(result, "content"):
            answer_text = result.content  # AIMessage from LLM
        else:
            answer_text = str(result)
        return {**state, "answer": answer_text}

    # Build a real LangGraph state machine
    graph = StateGraph(GraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("synthesize", synthesize_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "synthesize")
    graph.add_edge("synthesize", END)
    compiled = graph.compile()

    class RAGApp:
        def invoke(self, question: str) -> str:
            final_state: GraphState = compiled.invoke({"question": question, "context_docs": [], "answer": None})
            return final_state.get("answer", "")

    return RAGApp()
