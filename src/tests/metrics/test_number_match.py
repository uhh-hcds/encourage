import unittest

from encourage.llm import Response, ResponseWrapper
from encourage.metrics import NumberMatch
from encourage.prompts import MetaData


class TestNumberMatch(unittest.TestCase):
    def test_exact_numeric_match(self) -> None:
        metric = NumberMatch()
        score, details = metric.compute_score("42", "42")
        self.assertEqual(score, 1.0)
        self.assertEqual(details["type"], "exact_number")
        self.assertTrue(details["matched"])

        score_diff, _ = metric.compute_score("42", "43")
        self.assertEqual(score_diff, 0.0)

        # Decimal format with comma and dot
        score_comma, _ = metric.compute_score("19,5", "19.5")
        self.assertEqual(score_comma, 1.0)

    def test_boolean_match(self) -> None:
        metric = NumberMatch()
        score_yes, _ = metric.compute_score("yes", "yes")
        self.assertEqual(score_yes, 1.0)

        score_ja, _ = metric.compute_score("Ja, das ist zulässig.", "yes")
        self.assertEqual(score_ja, 1.0)

        score_no, _ = metric.compute_score("nein", "yes")
        self.assertEqual(score_no, 0.0)

    def test_free_text_number_recall(self) -> None:
        metric = NumberMatch()
        ref = "Gemäß DIN 18065 beträgt das Maß 14 bis 19 cm."
        pred_full = "Laut DIN 18065 ist ein Bereich von 14 bis 19 cm vorgeschrieben."
        score_full, details_full = metric.compute_score(pred_full, ref)
        self.assertEqual(score_full, 1.0)
        self.assertEqual(details_full["reference_numbers"], ["14", "18065", "19"])
        self.assertEqual(details_full["recall"], 1.0)

        pred_partial = "Die Steigung beträgt 14 cm."
        score_partial, details_partial = metric.compute_score(pred_partial, ref)
        # 1 out of 3 reference numbers matched -> 1/3
        self.assertAlmostEqual(score_partial, 1 / 3, places=4)
        self.assertAlmostEqual(details_partial["recall"], 1 / 3, places=4)

    def test_metric_call_with_response_wrapper(self) -> None:
        responses = ResponseWrapper(
            [
                Response(
                    request_id="1",
                    prompt_id="p1",
                    sys_prompt="system",
                    user_prompt="Wie hoch ist die Steigung?",
                    response="Die Steigung beträgt 19 cm.",
                    meta_data=MetaData(tags={"reference_answer": "19 cm"}),
                ),
                Response(
                    request_id="2",
                    prompt_id="p2",
                    sys_prompt="system",
                    user_prompt="Was ist die Antwort?",
                    response="Der Wert ist 42.",
                    meta_data=MetaData(tags={"reference_answer": "Der Wert ist 43."}),
                ),
            ]
        )

        metric = NumberMatch()
        out = metric(responses)
        self.assertAlmostEqual(out.score, 0.5, places=4)
        self.assertEqual(len(out.raw), 2)
        self.assertEqual(out.raw[0], 1.0)
        self.assertEqual(out.raw[1], 0.0)
        self.assertIn("details", out.misc)

        # Test percentage mode
        metric_pct = NumberMatch(as_percentage=True)
        out_pct = metric_pct(responses)
        self.assertAlmostEqual(out_pct.score, 50.0, places=2)

    def test_precision_and_f1(self) -> None:
        metric = NumberMatch()
        ref = "Der Abstand beträgt 40 cm."
        pred = "Der Abstand beträgt 40 cm, die Höhe 2 m und die Breite 3 m."
        score, details = metric.compute_score(pred, ref)
        # Recall ignores the additional numbers in the answer
        self.assertEqual(score, 1.0)
        self.assertAlmostEqual(details["precision"], 1 / 3, places=4)
        self.assertAlmostEqual(details["f1"], 0.5, places=4)

        score_f1, _ = metric.compute_score(pred, ref, mode="f1")
        self.assertAlmostEqual(score_f1, 0.5, places=4)

        score_empty, details_empty = metric.compute_score("Keine Angabe.", ref, mode="f1")
        self.assertEqual(score_empty, 0.0)
        self.assertEqual(details_empty["precision"], 0.0)

        self.assertEqual(NumberMatch(mode="f1").name, "number_match_f1")
        with self.assertRaises(ValueError):
            NumberMatch(mode="precision")  # type: ignore[arg-type]

    def test_unit_normalization(self) -> None:
        metric = NumberMatch()
        ref = "Der Abstand zur Wand beträgt maximal 40 cm."
        pred = "Der Abstand darf höchstens 400 mm betragen."
        self.assertEqual(metric.compute_score(pred, ref)[0], 0.0)

        score, details = metric.compute_score(pred, ref, normalize_units=True)
        self.assertEqual(score, 1.0)
        self.assertEqual(details["reference_numbers"], ["40 cm"])
        self.assertEqual(details["predicted_numbers"], ["400 mm"])

        # Same number, different dimension or magnitude does not match
        self.assertEqual(metric.compute_score("40 mm", ref, normalize_units=True)[0], 0.0)
        self.assertEqual(metric.compute_score("Es sind 40 kg.", ref, normalize_units=True)[0], 0.0)
        # Numbers without unit are compared as plain values
        self.assertEqual(metric.compute_score("Es sind 40.", ref, normalize_units=True)[0], 1.0)
        # Time units, written without space and case-insensitive
        self.assertEqual(
            metric.compute_score("Innerhalb von 3 Tagen.", "Frist: 72h", normalize_units=True)[0],
            1.0,
        )
        self.assertEqual(
            metric.compute_score("Nach 2 Wochen.", "Frist von 14 Tagen", normalize_units=True)[0],
            1.0,
        )

    def test_unit_normalization_ranges_and_thousands(self) -> None:
        metric = NumberMatch()
        _, details = metric.compute_score(
            "", "Die Steigung beträgt 14 bis 19 cm.", normalize_units=True
        )
        self.assertEqual(details["reference_numbers"], ["14 cm", "19 cm"])
        _, details_dash = metric.compute_score("", "Breite 80–100 cm", normalize_units=True)
        self.assertEqual(details_dash["reference_numbers"], ["100 cm", "80 cm"])

        score, details_thousands = metric.compute_score(
            "Der Schutzbereich beträgt 1 m.",
            "Der Schutzbereich von 1.000 mm ist einzuhalten.",
            normalize_units=True,
        )
        self.assertEqual(details_thousands["reference_numbers"], ["1000 mm"])
        self.assertEqual(score, 1.0)
        _, details_decimal = metric.compute_score(
            "", "Der Wert ist 1.000,5 kg.", normalize_units=True
        )
        self.assertEqual(details_decimal["reference_numbers"], ["1000.5 kg"])

    def test_exclude_question_numbers(self) -> None:
        metric = NumberMatch()
        question = "Was regelt § 51 HBauO zu Stellplätzen?"
        ref = "Nach § 51 HBauO sind 2 Stellplätze herzustellen."
        score, details = metric.compute_score("§ 51 HBauO fordert 3.", ref, question=question)
        self.assertEqual(details["question_numbers"], ["51"])
        self.assertEqual(details["reference_numbers"], ["2"])
        self.assertEqual(details["predicted_numbers"], ["3"])
        self.assertEqual(score, 0.0)

        # All reference numbers in the question -> skipped
        score_skip, details_skip = metric.compute_score(
            "Das regelt § 51 HBauO.", "Das regelt § 51 HBauO.", question=question
        )
        self.assertIsNone(score_skip)
        self.assertTrue(details_skip["skipped"])

    def test_metric_call_with_question_exclusion(self) -> None:
        def response(request_id: str, answer: str, reference: str, question: str) -> Response:
            return Response(
                request_id=request_id,
                prompt_id=request_id,
                sys_prompt="system",
                user_prompt=question,
                response=answer,
                meta_data=MetaData(tags={"reference_answer": reference, "question": question}),
            )

        responses = ResponseWrapper(
            [
                response(
                    "1",
                    "Nach DIN 18065 sind es 19 cm.",
                    "DIN 18065: 19 cm",
                    "Was regelt DIN 18065?",
                ),
                response("2", "Es gilt DIN 18065.", "DIN 18065", "Was regelt DIN 18065?"),
                response("3", "Der Wert ist 42.", "Der Wert ist 43.", "Welcher Wert?"),
            ]
        )
        out = NumberMatch(exclude_question_numbers=True)(responses)
        self.assertEqual(out.raw, [1.0, None, 0.0])
        self.assertEqual(out.misc["skipped"], 1)
        self.assertAlmostEqual(out.score, 0.5, places=4)

        with self.assertRaises(ValueError):
            NumberMatch(exclude_question_numbers=True)(
                ResponseWrapper(
                    [
                        Response(
                            request_id="4",
                            prompt_id="p4",
                            sys_prompt="system",
                            user_prompt="Frage",
                            response="1",
                            meta_data=MetaData(tags={"reference_answer": "1"}),
                        )
                    ]
                )
            )
