"""
RAG local — Streamlit + LangChain + ChromaDB + Ollama (Llama 3.1)
Fredy Reyes 090-22-9800
"""
from __future__ import annotations

import time
import requests
from pathlib import Path
from typing import Generator, List, Optional, Tuple

import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# ── Constantes ────────────────────────────────────────────────────────────────

SOURCES_DIR: Path = Path("fuentes")
CHROMA_DIR: Path = Path("chroma_db")
COLLECTION_NAME: str = "rag_docs"
EMBEDDING_MODEL: str = "nomic-embed-text"
LLM_MODEL: str = "llama3.1"
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50
TOP_K: int = 5
SIMILARITY_THRESHOLD: float = 0.30
OLLAMA_URL: str = "http://localhost:11434"

# ── Salud de Ollama ───────────────────────────────────────────────────────────


def check_ollama() -> bool:
    """Devuelve True si el servidor Ollama responde."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ── Gestión de archivos ───────────────────────────────────────────────────────


def save_uploaded_files(uploaded_files: list) -> List[Path]:
    """Guarda los archivos subidos en ./fuentes/ y devuelve sus rutas."""
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for uf in uploaded_files:
        dest = SOURCES_DIR / uf.name
        dest.write_bytes(uf.getbuffer())
        paths.append(dest)
    return paths


# ── Carga de documentos ───────────────────────────────────────────────────────


def _load_single(path: Path) -> List[Document]:
    """Carga un archivo según su extensión."""
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            return PyMuPDFLoader(str(path)).load()
        if ext in {".txt", ".pl"}:
            return TextLoader(str(path), encoding="utf-8").load()
    except Exception as exc:
        st.warning(f"No se pudo leer **{path.name}**: {exc}")
    return []


def load_documents(paths: List[Path]) -> List[Document]:
    """Carga todos los documentos de una lista de rutas."""
    docs: List[Document] = []
    for p in paths:
        docs.extend(_load_single(p))
    return docs


# ── Chunking ──────────────────────────────────────────────────────────────────


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Divide los documentos en fragmentos solapados."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    return splitter.split_documents(docs)


# ── Embeddings y vector store ─────────────────────────────────────────────────


def _get_embeddings() -> OllamaEmbeddings:
    """Devuelve la instancia de embeddings de Ollama."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL)


def index_documents(
    chunks: List[Document],
    on_progress: Optional[callable] = None,
) -> int:
    """Genera embeddings para los fragmentos y los persiste en ChromaDB."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    emb = _get_embeddings()
    batch_size = 10
    total = len(chunks)

    store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=emb,
        collection_metadata={"hnsw:space": "cosine"},
    )

    for i in range(0, total, batch_size):
        store.add_documents(chunks[i : i + batch_size])
        if on_progress:
            on_progress(min((i + batch_size) / total, 1.0))

    return total


def get_vectorstore() -> Optional[Chroma]:
    """Carga el vector store persistido, o None si no existe."""
    if not CHROMA_DIR.exists():
        return None
    try:
        return Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(CHROMA_DIR),
            embedding_function=_get_embeddings(),
            collection_metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        st.error(f"Error al cargar la base de datos vectorial: {exc}")
        return None


# ── Recuperación ──────────────────────────────────────────────────────────────


def retrieve_context(
    query: str, store: Chroma
) -> Tuple[List[Document], bool]:
    """
    Busca los fragmentos más relevantes para la consulta.
    Usa distancia coseno: valores más bajos = más similares (rango 0-1).
    Devuelve (docs, encontrado) donde encontrado=True si algún fragmento
    tiene distancia menor al umbral (1 - SIMILARITY_THRESHOLD).
    """
    # similarity_search_with_score devuelve distancia coseno (0=idéntico, 1=opuesto)
    results: List[Tuple[Document, float]] = store.similarity_search_with_score(
        query, k=TOP_K
    )
    distance_threshold = 1.0 - SIMILARITY_THRESHOLD  # 0.70
    relevant = [doc for doc, dist in results if dist <= distance_threshold]
    return relevant, bool(relevant)


# ── Generación ────────────────────────────────────────────────────────────────

_PROMPT_TEMPLATE = """\
Eres un asistente que responde preguntas usando ÚNICAMENTE el contexto proporcionado.
Si la respuesta no está en el contexto, indícalo claramente.

Contexto:
{context}

Pregunta: {question}

Respuesta:"""


def _build_prompt(question: str, docs: List[Document]) -> str:
    """Construye el prompt aumentado con el contexto recuperado."""
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    return _PROMPT_TEMPLATE.format(context=context, question=question)


def stream_response(
    question: str, docs: List[Document]
) -> Generator[str, None, None]:
    """Genera tokens de respuesta desde llama3.1 en modo streaming."""
    llm = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_URL)
    prompt = _build_prompt(question, docs)
    yield from llm.stream(prompt)


# ── Interfaz Streamlit ────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(
        page_title="RAG Local · Llama 3.1",
        page_icon="🦙",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages: List[dict] = []

    # ── Verificación de Ollama ────────────────────────────────────────────────
    if not check_ollama():
        st.error(
            "### ⚠️ Ollama no está corriendo\n\n"
            "Abre una terminal y ejecuta:\n"
            "```bash\n"
            "ollama serve\n"
            "```\n"
            "Luego recarga esta página."
        )
        st.stop()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("📂 Documentos")
        st.markdown(
            "Sube archivos y haz clic en **Indexar documentos** para procesarlos."
        )

        uploaded = st.file_uploader(
            "Selecciona archivos (PDF, TXT, PL)",
            type=["pdf", "txt", "pl"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        index_clicked = st.button(
            "⚡ Indexar documentos",
            disabled=not uploaded,
            use_container_width=True,
            type="primary",
        )

        if index_clicked and uploaded:
            bar = st.progress(0.0, text="Guardando archivos…")
            try:
                paths = save_uploaded_files(uploaded)
                bar.progress(0.10, text="Cargando documentos…")

                docs = load_documents(paths)
                if not docs:
                    bar.empty()
                    st.error("No se pudo extraer texto de los archivos seleccionados.")
                    st.stop()

                bar.progress(0.30, text="Dividiendo en fragmentos…")
                chunks = chunk_documents(docs)

                bar.progress(0.35, text=f"Indexando {len(chunks)} fragmentos…")

                def _on_progress(p: float) -> None:
                    bar.progress(
                        0.35 + p * 0.65,
                        text=f"Generando embeddings… {int(p * 100)}%",
                    )

                n = index_documents(chunks, _on_progress)
                bar.progress(1.0, text="¡Listo!")
                time.sleep(0.4)
                bar.empty()
                st.success(f"✅ **{n} fragmentos** indexados correctamente.")

            except Exception as exc:
                bar.empty()
                st.error(f"Error durante la indexación: {exc}")

        st.divider()
        if CHROMA_DIR.exists():
            st.caption("📚 Base de conocimiento: **activa**")
        else:
            st.caption("📭 Base de conocimiento: **vacía** — sube documentos arriba.")

    # ── Chat principal ────────────────────────────────────────────────────────
    st.title("🦙 RAG Local — Llama 3.1")
    st.caption("Fredy Reyes 090-22-9800")
    st.caption("100 % local · sin APIs externas · ChromaDB + nomic-embed-text + Ollama")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Escribe tu pregunta aquí…"):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            if not CHROMA_DIR.exists():
                answer = (
                    "No hay documentos indexados todavía. "
                    "Sube archivos en el panel izquierdo y haz clic en "
                    "**⚡ Indexar documentos**."
                )
                st.markdown(answer)
            else:
                with st.spinner("🔍 Buscando contexto relevante…"):
                    store = get_vectorstore()
                    if store is None:
                        st.error(
                            "No se pudo acceder a la base de datos vectorial. "
                            "Intenta reindexar los documentos."
                        )
                        st.stop()
                    relevant_docs, found = retrieve_context(user_input, store)

                if not found:
                    answer = (
                        "No encontré información sobre ese tema en los documentos subidos."
                    )
                    st.markdown(answer)
                else:
                    try:
                        answer = st.write_stream(
                            stream_response(user_input, relevant_docs)
                        )
                    except Exception as exc:
                        st.error(f"Error al generar la respuesta: {exc}")
                        st.stop()

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )


if __name__ == "__main__":
    main()
