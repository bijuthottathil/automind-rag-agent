"""Expose the hybrid + rerank pipeline as a LangChain retriever, so it plugs into any
LangChain chain or LangGraph node (and can be compared with stock retrievers)."""
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from automind.retrieval.hybrid import Filters, cite_tag
from automind.retrieval.pipeline import retrieve


class AutoMindRetriever(BaseRetriever):
    doc_types: list[str] | None = None
    model_keys: list[str] | None = None

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        _, hits = retrieve(query, Filters(self.doc_types, self.model_keys))
        return [Document(page_content=h.text, metadata={
            "source": h.source, "title": h.title, "doc_type": h.doc_type,
            "section": h.section_path, "citation": cite_tag(h), "score": h.score,
            "chunk_id": h.chunk_id}) for h in hits]
