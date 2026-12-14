"""Query path: rewrite -> hybrid search (filtered) -> rerank. Each step is a traced span."""
from automind.agentops import span
from automind.aliases import models_in, stocks_in
from automind.config import get_settings
from automind.retrieval.hybrid import Filters, Hit, expand_to_parents, hybrid_search
from automind.retrieval.rerank import rerank
from automind.retrieval.rewrite import rewrite_query

INTENT_DOC_TYPES = {
    "vehicle_research": ["spec", "manual", "inspection", "vehicle_history"],
    "warranty_policy": ["warranty", "pricing_policy"],
    "reviews": ["review_summary", "review"],
    # comparisons are model-level: specs, maintenance and review summaries, not single vehicles
    "comparison": ["spec", "manual", "review_summary"],
}


def filters_for(question: str, intent: str | None = None) -> Filters:
    """Metadata filters from the intent and any model or stock number in the question."""
    if not get_settings().use_metadata_filters:
        return Filters()
    stocks = stocks_in(question)
    models = models_in(question)
    doc_types = INTENT_DOC_TYPES.get(intent or "")
    if stocks and intent == "vehicle_research":
        doc_types = ["inspection", "vehicle_history"]
    return Filters(doc_types=doc_types,
                   model_keys=models if len(models) == 1 and not stocks else None,
                   stock_ids=stocks or None)


def _interleave(lists: list[list[Hit]], limit: int | None = None) -> list[Hit]:
    merged, seen = [], set()
    for rank in range(max(map(len, lists), default=0)):
        for lst in lists:
            if rank < len(lst) and lst[rank].chunk_id not in seen:
                seen.add(lst[rank].chunk_id)
                merged.append(lst[rank])
    return merged[:limit] if limit else merged


def retrieve(question: str, f: Filters | None = None) -> tuple[str, list[Hit]]:
    """Rewrite -> hybrid search -> rerank. Comparisons search and rerank once per model and
    interleave, so one model's documents cannot crowd the other out of the top k."""
    s, f = get_settings(), f or Filters()
    models = models_in(question) if s.use_per_model_retrieval and not f.model_keys else []
    with span("retrieve", kind="pipeline") as sp:
        query = rewrite_query(question) if s.use_rewrite else question
        with span("hybrid_search", kind="retrieval", per_model=len(models) > 1):
            if len(models) > 1:
                lists = [hybrid_search(query, Filters(f.doc_types, [m], f.stock_ids))
                         for m in models]
            else:
                lists = [hybrid_search(query, f)]
        quota = max(2, -(-s.rerank_top_n // len(lists)))  # ceil, at least 2 per model
        if s.use_reranker:
            with span("rerank", kind="retrieval", candidates=sum(map(len, lists))):
                lists = [rerank(question, lst, quota if len(lists) > 1 else s.rerank_top_n)
                         for lst in lists]
        hits = _interleave(lists, max(s.rerank_top_n, quota * len(lists)) if len(lists) > 1
                           else s.rerank_top_n)
        if s.use_parent_context:
            with span("expand_to_parents", kind="retrieval", chunks=len(hits)):
                hits = expand_to_parents(hits)
        sp.set(query=query, filters=f.params(), per_model=models, hits=len(hits),
               top_score=round(max((h.score for h in hits), default=0), 3) if hits else None)
    return query, hits
