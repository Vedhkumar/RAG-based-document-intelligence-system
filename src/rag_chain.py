"""
RAG chain — LangChain orchestration layer that connects the retrieval
backend (FAISS) with an OpenAI chat model to produce context-grounded,
hallucination-reduced answers.
"""

from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from src.config import settings
from src.logger import get_logger

logger = get_logger(__name__)

# ── System prompt designed to minimise hallucination ─────────────────────
_SYSTEM_TEMPLATE = """\
You are a precise document intelligence assistant.  Your ONLY job is to
answer the user's question using the **retrieved context** below.

Rules:
1. Base your answer *exclusively* on the provided context.
2. If the context does not contain enough information, say so explicitly —
   do NOT fabricate an answer.
3. Cite the relevant source document(s) when possible.
4. Be concise but thorough.

--- CONTEXT ---
{context}
"""

_HUMAN_TEMPLATE = "{question}"


def _format_docs(docs: list) -> str:
    """Join retrieved document page_content values into a single string."""
    formatted_parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        header = f"[{i}] source={source}"
        if page != "":
            header += f", page={page}"
        formatted_parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(formatted_parts)


def build_rag_chain(vector_store: FAISS):
    """Construct a LangChain LCEL chain: retriever → prompt → LLM → parse.

    The chain accepts ``{"question": "..."}`` and returns a plain-text
    answer grounded in the retrieved documents.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retrieval_top_k},
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _SYSTEM_TEMPLATE),
            ("human", _HUMAN_TEMPLATE),
        ]
    )

    llm = ChatOpenAI(
        model=settings.openai_chat_model,
        temperature=0.0,
        openai_api_key=settings.openai_api_key,
    )

    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    logger.info(
        "rag_chain_built",
        chat_model=settings.openai_chat_model,
        top_k=settings.retrieval_top_k,
    )
    return chain


def query_rag(chain, question: str) -> dict:
    """Invoke the RAG chain and return a structured response.

    Returns:
        dict with keys ``answer`` and ``question``.
    """
    logger.info("rag_query", question=question[:120])
    answer = chain.invoke(question)
    return {"question": question, "answer": answer}
