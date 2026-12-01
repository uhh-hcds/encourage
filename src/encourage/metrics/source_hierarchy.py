"""Metrics for retrieval over sources of different types with a priority hierarchy."""

from collections import Counter
from typing import Any

import numpy as np

from encourage.llm.response_wrapper import ResponseWrapper
from encourage.metrics.metric import Metric, MetricOutput
from encourage.metrics.registry import register_metric


def _rank_bucket(rank: int) -> str:
    """Group a 1-based rank into the buckets 1, 2-3, 4-5 and 6+."""
    if rank == 1:
        return "1"
    if rank <= 3:
        return "2-3"
    if rank <= 5:
        return "4-5"
    return "6+"


def _reference_ids(reference: Any) -> list[str]:
    """Return the ids of the reference documents (a Document, a list of Documents or dicts)."""
    if reference is None:
        return []
    references = reference if isinstance(reference, list) else [reference]
    return [str(doc["id"] if isinstance(doc, dict) else doc.id) for doc in references]


@register_metric("HierarchyRespect")
class HierarchyRespect(Metric):
    """Mean weight of the source types among the top-k retrieved documents.

    Requires ``source_types`` in meta_data: the source type of each retrieved document in
    retrieval order. ``weights`` maps each source type to its priority, e.g.
    ``{"primary": 1.0, "secondary": 0.5}``. Unknown source types get the weight 0.
    """

    def __init__(self, weights: dict[str, float], k: int = 3) -> None:
        super().__init__(
            name=f"hierarchy_respect@{k}",
            description=f"Mean source type weight of the top-{k} retrieved documents",
            required_meta_data=["source_types"],
            required_documents=True,
        )
        self.k = k
        self.weights = weights

    def __call__(self, responses: ResponseWrapper) -> MetricOutput:
        """Calculate the mean source type weight of the top-k documents per response."""
        self.validate_nested_keys(responses)
        scores = []
        for response in responses:
            top_k = (response.meta_data["source_types"] or [])[: self.k]
            weights = [self.weights.get(source_type, 0.0) for source_type in top_k]
            scores.append(float(np.mean(weights)) if weights else 0.0)
        return MetricOutput(
            score=float(np.mean(scores)) if scores else 0.0,
            raw=scores,
            misc={"k": self.k, "weights": self.weights},
        )


@register_metric("SourceDistribution")
class SourceDistribution(Metric):
    """Distribution of source types among the top-k retrieved documents.

    Requires ``source_types`` in meta_data: the source type of each retrieved document in
    retrieval order. The score is the share of ``target_type`` among all top-k documents;
    the counts per source type and per rank bucket are reported in ``misc``.
    """

    def __init__(self, target_type: str, k: int = 5) -> None:
        super().__init__(
            name=f"source_distribution@{k}",
            description=f"Share of '{target_type}' among the top-{k} retrieved documents",
            required_meta_data=["source_types"],
            required_documents=True,
        )
        self.k = k
        self.target_type = target_type

    def __call__(self, responses: ResponseWrapper) -> MetricOutput:
        """Count the source types of the top-k documents over all responses."""
        self.validate_nested_keys(responses)
        all_sources: list[str] = []
        by_rank: Counter[str] = Counter()
        for response in responses:
            top_k = (response.meta_data["source_types"] or [])[: self.k]
            all_sources.extend(top_k)
            for rank, source_type in enumerate(top_k, start=1):
                by_rank[f"{source_type}_at_{_rank_bucket(rank)}"] += 1

        distribution = Counter(all_sources)
        return MetricOutput(
            score=distribution[self.target_type] / max(len(all_sources), 1),
            raw=all_sources,
            misc={"distribution": dict(distribution), "rank_specific": dict(by_rank)},
        )


@register_metric("WeightedRecall")
class WeightedRecall(Metric):
    """Recall@k in which each reference document counts with the weight of its source type.

    Requires ``reference_document`` (a Document or a list of Documents) and
    ``reference_source_types`` (the source type of each reference document, in the same
    order) in meta_data. ``weights`` maps each source type to its priority. Missing a
    high-priority reference document lowers the score more than missing a low-priority one.
    Unknown source types get the weight 0.
    """

    def __init__(self, weights: dict[str, float], k: int = 5) -> None:
        super().__init__(
            name=f"weighted_recall@{k}",
            description=f"Recall@{k} weighted by the source type of the reference documents",
            required_meta_data=["reference_document", "reference_source_types"],
            required_documents=True,
        )
        self.k = k
        self.weights = weights

    def __call__(self, responses: ResponseWrapper) -> MetricOutput:
        """Calculate the weighted recall of the top-k documents per response."""
        self.validate_nested_keys(responses)
        scores = []
        for response in responses:
            reference_ids = _reference_ids(response.meta_data["reference_document"])
            reference_types = response.meta_data["reference_source_types"] or []
            if len(reference_types) != len(reference_ids):
                raise ValueError(
                    f"{self.name}: reference_source_types must contain one source type "
                    "per reference document."
                )
            retrieved_ids = {str(doc.id) for doc in response.context.documents[: self.k]}
            weights = [self.weights.get(source_type, 0.0) for source_type in reference_types]
            total = sum(weights)
            found = sum(
                weight
                for doc_id, weight in zip(reference_ids, weights, strict=True)
                if doc_id in retrieved_ids
            )
            scores.append(found / total if total > 0 else 0.0)
        return MetricOutput(
            score=float(np.mean(scores)) if scores else 0.0,
            raw=scores,
            misc={"k": self.k, "weights": self.weights},
        )
