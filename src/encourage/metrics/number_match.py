"""Evaluation metric for numeric and boolean matches in exact answers and free text."""

import math
import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from encourage.llm.response_wrapper import ResponseWrapper
from encourage.metrics.metric import Metric, MetricOutput
from encourage.metrics.registry import register_metric

ScoreMode = Literal["recall", "f1"]

# Case-sensitive units (SI symbols) mapped to (dimension, factor to the base unit).
_UNITS: dict[str, tuple[str, float]] = {
    # length (m)
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "dm": ("length", 1e-1),
    "m": ("length", 1.0),
    "km": ("length", 1e3),
    # area (m²)
    "mm²": ("area", 1e-6),
    "mm2": ("area", 1e-6),
    "cm²": ("area", 1e-4),
    "cm2": ("area", 1e-4),
    "dm²": ("area", 1e-2),
    "dm2": ("area", 1e-2),
    "m²": ("area", 1.0),
    "m2": ("area", 1.0),
    "qm": ("area", 1.0),
    # volume (m³)
    "mm³": ("volume", 1e-9),
    "mm3": ("volume", 1e-9),
    "cm³": ("volume", 1e-6),
    "cm3": ("volume", 1e-6),
    "dm³": ("volume", 1e-3),
    "dm3": ("volume", 1e-3),
    "m³": ("volume", 1.0),
    "m3": ("volume", 1.0),
    "l": ("volume", 1e-3),
    "ml": ("volume", 1e-6),
    # mass (kg)
    "mg": ("mass", 1e-6),
    "g": ("mass", 1e-3),
    "kg": ("mass", 1.0),
    "t": ("mass", 1e3),
    # force (N)
    "N": ("force", 1.0),
    "kN": ("force", 1e3),
    "MN": ("force", 1e6),
    # pressure (Pa)
    "Pa": ("pressure", 1.0),
    "kPa": ("pressure", 1e3),
    "MPa": ("pressure", 1e6),
    "bar": ("pressure", 1e5),
    "N/mm²": ("pressure", 1e6),
    "N/mm2": ("pressure", 1e6),
    "kN/m²": ("pressure", 1e3),
    "kN/m2": ("pressure", 1e3),
}

# Case-insensitive time units mapped to (dimension, factor to seconds).
_TIME_UNITS: dict[str, tuple[str, float]] = {
    "s": ("time", 1.0),
    "min": ("time", 60.0),
    "h": ("time", 3600.0),
    "std": ("time", 3600.0),
    "stunde": ("time", 3600.0),
    "stunden": ("time", 3600.0),
    "hour": ("time", 3600.0),
    "hours": ("time", 3600.0),
    "tag": ("time", 86400.0),
    "tage": ("time", 86400.0),
    "tagen": ("time", 86400.0),
    "day": ("time", 86400.0),
    "days": ("time", 86400.0),
    "woche": ("time", 604800.0),
    "wochen": ("time", 604800.0),
    "week": ("time", 604800.0),
    "weeks": ("time", 604800.0),
}


def _alternation(units: dict[str, tuple[str, float]]) -> str:
    """Build a regex alternation that tries longer unit symbols first."""
    return "|".join(re.escape(unit) for unit in sorted(units, key=len, reverse=True))


# Thousands separators (1.000 or 1.000,5) are matched before plain decimals (1,5 or 1.5).
_NUMBER_WITH_UNIT_RE = re.compile(
    r"(?<!\w)(?P<num>\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?!\d)"
    rf"(?:\s?(?P<unit>{_alternation(_UNITS)}|(?i:{_alternation(_TIME_UNITS)}))(?!\w))?"
)
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?")
_RANGE_CONNECTOR_RE = re.compile(r"\s*(?:-|–|—|bis|to)\s*")


@dataclass(frozen=True)
class _NumberMention:
    """A number found in a text, optionally with its value in the base unit."""

    text: str
    value: float
    dimension: str | None = None
    base_value: float | None = None


@register_metric("NumberMatch")
class NumberMatch(Metric):
    """Computes exact and free-text number matching scores for generated answers.

    Supports exact numeric matching (with configurable epsilon tolerance), boolean
    answers, and automatic fallback to number extraction when answers are embedded
    in natural language sentences. For free text, recall, precision and F1 over the
    extracted numbers are reported. Optionally, units are normalized (e.g. 400 mm
    equals 40 cm) and numbers already contained in the question are ignored.
    """

    def __init__(
        self,
        epsilon: float = 1e-2,
        as_percentage: bool = False,
        mode: ScoreMode = "recall",
        normalize_units: bool = False,
        exclude_question_numbers: bool = False,
    ) -> None:
        """Initialize the NumberMatch metric.

        Args:
            epsilon: Tolerance for floating-point comparisons. With unit normalization,
                values in the base unit are compared with this relative tolerance.
            as_percentage: If True, scale final score to [0, 100], otherwise [0.0, 1.0].
            mode: Score used for free-text answers: "recall" (share of reference numbers
                found in the answer) or "f1" (also penalizes additional numbers).
            normalize_units: If True, numbers followed by a known unit are converted to
                the base unit before comparison. Dots followed by groups of three digits
                are then read as thousands separators (1.000 = 1000).
            exclude_question_numbers: If True, numbers contained in the question
                (meta_data "question") are removed from reference and answer. Responses
                whose reference numbers all appear in the question are skipped.

        """
        if mode not in ("recall", "f1"):
            raise ValueError(f"mode must be 'recall' or 'f1', got '{mode}'.")
        required_meta_data = ["reference_answer"]
        if exclude_question_numbers:
            required_meta_data.append("question")
        super().__init__(
            name="number_match" if mode == "recall" else "number_match_f1",
            description="Match numbers, numeric ranges, and booleans in generated answers",
            required_meta_data=required_meta_data,
        )
        self.epsilon = epsilon
        self.as_percentage = as_percentage
        self.mode = mode
        self.normalize_units = normalize_units
        self.exclude_question_numbers = exclude_question_numbers

    def __call__(self, responses: ResponseWrapper) -> MetricOutput:
        """Calculate the NumberMatch metric across all responses."""
        self.validate_nested_keys(responses)

        scores: list[float | None] = []
        details: list[dict[str, Any]] = []

        for r in responses:
            pred = str(r.response) if r.response is not None else ""
            ref_raw = r.meta_data["reference_answer"] if r.meta_data else ""
            gt = str(ref_raw) if ref_raw is not None else ""
            question = str(r.meta_data["question"]) if self.exclude_question_numbers else None
            score, detail = self.compute_score(
                pred,
                gt,
                self.epsilon,
                mode=self.mode,
                normalize_units=self.normalize_units,
                question=question,
            )
            scores.append(score)
            details.append(detail)

        scored = [score for score in scores if score is not None]
        mean_score = float(np.mean(scored)) if scored else 0.0
        if self.as_percentage:
            mean_score *= 100.0

        return MetricOutput(
            score=mean_score,
            raw=scores,
            misc={"details": details, "skipped": len(scores) - len(scored)},
        )

    @staticmethod
    def _is_number(val: str) -> bool:
        """Check if string can be converted to float."""
        try:
            float(str(val).strip().replace(",", "."))
            return True
        except (ValueError, TypeError, AttributeError):
            return False

    @staticmethod
    def _check_boolean(prediction: str, ground_truth: str) -> bool | None:
        """Check if inputs represent matching boolean values."""
        bool_map = {
            "yes": True,
            "ja": True,
            "true": True,
            "1": True,
            "no": False,
            "nein": False,
            "false": False,
            "0": False,
        }
        gt_norm = str(ground_truth).strip().lower()
        if gt_norm in bool_map:
            pred_norm = str(prediction).strip().lower()
            if pred_norm in bool_map:
                return bool_map[pred_norm] == bool_map[gt_norm]
            first_word = pred_norm.split()[0].rstrip(",.:;!?") if pred_norm else ""
            if first_word in bool_map:
                return bool_map[first_word] == bool_map[gt_norm]
        return None

    @staticmethod
    def extract_numbers(text: str) -> list[str]:
        """Extract all numerical strings, norm identifiers, and decimal values from text."""
        if not text:
            return []
        clean_text = re.sub(r"(?<=\d),(?=\d)", ".", str(text))
        found = re.findall(r"\b\d+(?:\.\d+)?\b", clean_text)
        return sorted(set(found))

    @staticmethod
    def _parse_number(raw: str) -> float:
        """Parse a number with decimal comma or dot and optional thousands separators."""
        if _THOUSANDS_RE.fullmatch(raw):
            raw = raw.replace(".", "")
        return float(raw.replace(",", "."))

    @classmethod
    def _extract_mentions(cls, text: str, normalize_units: bool) -> list[_NumberMention]:
        """Extract numbers from text, optionally with units converted to the base unit."""
        if not normalize_units:
            return [_NumberMention(text=num, value=float(num)) for num in cls.extract_numbers(text)]

        text = str(text or "")
        matches = list(_NUMBER_WITH_UNIT_RE.finditer(text))
        units = [match["unit"] for match in matches]
        # A unit after a range ("14 bis 19 cm", "14-19 cm") also applies to its lower bound.
        for i in range(len(matches) - 2, -1, -1):
            between = text[matches[i].end() : matches[i + 1].start()]
            if units[i] is None and units[i + 1] and _RANGE_CONNECTOR_RE.fullmatch(between):
                units[i] = units[i + 1]

        mentions: dict[str, _NumberMention] = {}
        for match, unit in zip(matches, units, strict=True):
            value = cls._parse_number(match["num"])
            number_text = f"{value:g}"
            unit_info = (_UNITS.get(unit) or _TIME_UNITS.get(unit.lower())) if unit else None
            if unit_info is None:
                mentions[number_text] = _NumberMention(text=number_text, value=value)
                continue
            dimension, factor = unit_info
            mention_text = f"{number_text} {unit}"
            mentions[mention_text] = _NumberMention(
                text=mention_text,
                value=value,
                dimension=dimension,
                base_value=value * factor,
            )
        return [mentions[key] for key in sorted(mentions)]

    @staticmethod
    def _mentions_match(a: _NumberMention, b: _NumberMention, epsilon: float) -> bool:
        """Compare two numbers in the base unit if both have a unit, otherwise as plain values."""
        if a.base_value is not None and b.base_value is not None:
            return a.dimension == b.dimension and math.isclose(
                a.base_value, b.base_value, rel_tol=epsilon
            )
        return abs(a.value - b.value) < epsilon

    @classmethod
    def _without(
        cls, mentions: list[_NumberMention], excluded: list[_NumberMention], epsilon: float
    ) -> list[_NumberMention]:
        """Remove all mentions that match one of the excluded mentions."""
        return [
            m for m in mentions if not any(cls._mentions_match(m, e, epsilon) for e in excluded)
        ]

    @classmethod
    def compute_score(
        cls,
        prediction: str,
        ground_truth: str,
        epsilon: float = 1e-2,
        *,
        mode: ScoreMode = "recall",
        normalize_units: bool = False,
        question: str | None = None,
    ) -> tuple[float | None, dict[str, Any]]:
        """Compute match score between prediction and ground truth.

        Checks direct boolean matches, exact numeric equality (using epsilon),
        and falls back to number extraction when answers contain natural text.
        Returns None as score if a question is given and all reference numbers
        already appear in it.
        """
        # 1. Boolean check
        bool_res = cls._check_boolean(prediction, ground_truth)
        if bool_res is not None:
            score = 1.0 if bool_res else 0.0
            return score, {"type": "boolean", "matched": bool_res}

        # 2. Pure numeric exact match
        if cls._is_number(prediction) and cls._is_number(ground_truth):
            matched = cls.compute_exact_score(prediction, ground_truth, epsilon)
            score = 1.0 if matched else 0.0
            return score, {
                "type": "exact_number",
                "matched": matched,
                "prediction": prediction,
                "ground_truth": ground_truth,
            }

        # 3. Text fallback: extract numbers and compute recall, precision and F1
        ref = cls._extract_mentions(ground_truth, normalize_units)
        pred = cls._extract_mentions(prediction, normalize_units)
        details: dict[str, Any] = {}
        if question is not None:
            question_numbers = cls._extract_mentions(question, normalize_units)
            details["question_numbers"] = [m.text for m in question_numbers]
            if ref and not cls._without(ref, question_numbers, epsilon):
                details["skipped"] = True
                return None, details
            ref = cls._without(ref, question_numbers, epsilon)
            pred = cls._without(pred, question_numbers, epsilon)

        details["reference_numbers"] = [m.text for m in ref]
        details["predicted_numbers"] = [m.text for m in pred]
        if not ref:
            details.update(recall=1.0, precision=1.0, f1=1.0)
            return 1.0, details

        matched_ref = sum(any(cls._mentions_match(r, p, epsilon) for p in pred) for r in ref)
        matched_pred = sum(any(cls._mentions_match(p, r, epsilon) for r in ref) for p in pred)
        recall = matched_ref / len(ref)
        precision = matched_pred / len(pred) if pred else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        details.update(recall=recall, precision=precision, f1=f1)
        return (recall if mode == "recall" else f1), details

    @staticmethod
    def compute_exact_score(prediction: str, ground_truth: str, epsilon: float = 1e-2) -> bool:
        """Given two strings pd and gt, find out whether pd is a correct answer to gt."""
        try:
            ground_truth_num = float(str(ground_truth).strip().replace(",", "."))
            prediction_num = float(str(prediction).strip().replace(",", "."))
        except (ValueError, TypeError):
            return False

        ground_truth_abs = abs(ground_truth_num)
        prediction_abs = abs(prediction_num)
        if ground_truth_abs < epsilon:
            return prediction_abs < epsilon
        if prediction_abs < epsilon:
            return False
        quotient = prediction_abs / ground_truth_abs
        quotient *= 0.1 ** math.floor(math.log10(quotient))
        if quotient > 5:
            quotient *= 0.1
        return abs(quotient - 1) < epsilon
