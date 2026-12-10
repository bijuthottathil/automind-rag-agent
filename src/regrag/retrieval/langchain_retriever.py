"""Expose the hybrid + rerank pipeline as a LangChain retriever, so it plugs into any
LangChain chain or LangGraph node (and can be compared with stock retrievers)."""
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from regrag.retrieval.pipeline import retrieve


class RegRagRetriever(BaseRetriever):
    sources: list[str] | None = None

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        _, hits = retrieve(query, self.sources)
        return [Document(page_content=h.text, metadata={
            "source": h.source, "section": h.section_path, "page_start": h.page_start,
            "page_end": h.page_end, "score": h.score, "chunk_id": h.chunk_id}) for h in hits]
