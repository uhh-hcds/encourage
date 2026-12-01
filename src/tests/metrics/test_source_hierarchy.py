import unittest

from encourage.llm import Response, ResponseWrapper
from encourage.metrics import (
    HierarchyRespect,
    SourceDistribution,
    WeightedRecall,
    get_metric_from_registry,
)
from encourage.prompts import Context, Document, MetaData

WEIGHTS = {"primary": 1.0, "secondary": 0.7, "tertiary": 0.3}


def make_response(
    retrieved: list[tuple[str, str]],
    references: list[tuple[str, str]] | None = None,
) -> Response:
    """Create a response from (doc id, source type) pairs of retrieved and reference docs."""
    references = references or []
    return Response(
        request_id="1",
        prompt_id="p1",
        sys_prompt="system",
        user_prompt="question",
        response="answer",
        context=Context.from_documents(
            [Document(id=doc_id, content="content") for doc_id, _ in retrieved]  # type: ignore[arg-type]
        ),
        meta_data=MetaData(
            tags={
                "source_types": [source_type for _, source_type in retrieved],
                "reference_document": [
                    Document(id=doc_id, content="")  # type: ignore[arg-type]
                    for doc_id, _ in references
                ],
                "reference_source_types": [source_type for _, source_type in references],
            }
        ),
    )


class TestHierarchyRespect(unittest.TestCase):
    def test_mean_weight_of_top_k(self) -> None:
        responses = ResponseWrapper(
            [
                make_response(
                    [("a", "primary"), ("b", "primary"), ("c", "primary"), ("d", "tertiary")]
                ),
                make_response([("a", "secondary"), ("b", "tertiary"), ("c", "unknown")]),
            ]
        )
        out = HierarchyRespect(WEIGHTS)(responses)
        self.assertEqual(out.raw[0], 1.0)
        self.assertAlmostEqual(out.raw[1], (0.7 + 0.3 + 0.0) / 3, places=6)
        self.assertAlmostEqual(out.score, (1.0 + 1.0 / 3) / 2, places=6)
        self.assertEqual(HierarchyRespect(WEIGHTS).name, "hierarchy_respect@3")

    def test_custom_weights_and_k(self) -> None:
        responses = ResponseWrapper([make_response([("a", "tertiary"), ("b", "primary")])])
        out = HierarchyRespect(weights={"tertiary": 1.0, "primary": 0.5}, k=1)(responses)
        self.assertEqual(out.score, 1.0)

    def test_missing_source_types(self) -> None:
        response = make_response([("a", "primary")])
        del response.meta_data["source_types"]
        with self.assertRaises(ValueError):
            HierarchyRespect(WEIGHTS)(ResponseWrapper([response]))


class TestSourceDistribution(unittest.TestCase):
    def test_distribution_and_target_share(self) -> None:
        responses = ResponseWrapper(
            [
                make_response(
                    [("a", "primary"), ("b", "primary"), ("c", "secondary"), ("d", "tertiary")]
                ),
                make_response([("a", "tertiary"), ("b", "primary"), ("c", "primary")]),
            ]
        )
        out = SourceDistribution("primary", k=3)(responses)
        self.assertEqual(out.misc["distribution"], {"primary": 4, "secondary": 1, "tertiary": 1})
        self.assertAlmostEqual(out.score, 4 / 6, places=6)
        self.assertEqual(out.misc["rank_specific"]["primary_at_1"], 1)
        self.assertEqual(out.misc["rank_specific"]["primary_at_2-3"], 3)
        self.assertEqual(out.misc["rank_specific"]["tertiary_at_1"], 1)

        out_tertiary = SourceDistribution("tertiary", k=3)(responses)
        self.assertAlmostEqual(out_tertiary.score, 1 / 6, places=6)

    def test_rank_buckets_beyond_five(self) -> None:
        retrieved = [(str(i), "secondary") for i in range(7)]
        out = SourceDistribution("primary", k=8)(ResponseWrapper([make_response(retrieved)]))
        self.assertEqual(
            out.misc["rank_specific"],
            {
                "secondary_at_1": 1,
                "secondary_at_2-3": 2,
                "secondary_at_4-5": 2,
                "secondary_at_6+": 2,
            },
        )
        self.assertEqual(out.score, 0.0)


class TestWeightedRecall(unittest.TestCase):
    def test_weighted_by_reference_source_type(self) -> None:
        retrieved = [("p-1", "primary"), ("x", "secondary"), ("t-1", "tertiary")]
        references = [("p-1", "primary"), ("s-1", "secondary"), ("t-1", "tertiary")]
        out = WeightedRecall(WEIGHTS, k=5)(ResponseWrapper([make_response(retrieved, references)]))
        self.assertAlmostEqual(out.score, (1.0 + 0.3) / (1.0 + 0.7 + 0.3), places=6)

        # Only the top-k documents count
        out_k1 = WeightedRecall(WEIGHTS, k=1)(
            ResponseWrapper([make_response(retrieved, references)])
        )
        self.assertAlmostEqual(out_k1.score, 1.0 / 2.0, places=6)

    def test_no_references_and_unknown_types(self) -> None:
        responses = ResponseWrapper(
            [
                make_response([("a", "primary")]),
                make_response([("a", "primary")], [("a", "unknown")]),
            ]
        )
        out = WeightedRecall(WEIGHTS)(responses)
        self.assertEqual(out.raw, [0.0, 0.0])

    def test_mismatched_reference_source_types(self) -> None:
        response = make_response([("a", "primary")], [("a", "primary")])
        response.meta_data["reference_source_types"] = ["primary", "secondary"]
        with self.assertRaises(ValueError):
            WeightedRecall(WEIGHTS)(ResponseWrapper([response]))

    def test_registry(self) -> None:
        metric = get_metric_from_registry("weightedrecall", weights=WEIGHTS, k=3)
        self.assertEqual(metric.name, "weighted_recall@3")


if __name__ == "__main__":
    unittest.main()
