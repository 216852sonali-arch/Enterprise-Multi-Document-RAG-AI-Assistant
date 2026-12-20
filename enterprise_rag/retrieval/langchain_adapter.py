"""LangChain-compatible retriever so the hybrid search can be dropped into any
LangChain / LCEL chain:  ``chain = retriever | prompt | llm``."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from .hybrid import HybridRetriever


class HybridLangChainRetriever(BaseRetriever):
    """Retrieves within an :class:`AccessScope` - RBAC is applied exactly as in the main pipeline."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retriever: Any  # HybridRetriever
    scope: Any  # AccessScope
    filters: Any = None  # Filters | None
    k: int = 5

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hr: HybridRetriever = self.retriever
        result = hr.retrieve(self.scope, query, self.filters, self.k)
        return [
            Document(page_content=h.text, metadata={**h.metadata, "score": h.score})
            for h in result.hits
        ]
