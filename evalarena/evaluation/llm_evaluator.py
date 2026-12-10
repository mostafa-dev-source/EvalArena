
import re

from collections import Counter


def tokenize(text):

    # Validate the input.
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")

    # Convert text to lowercase and remove punctuation.
    return re.findall(
        r"[^\W_]+",
        text.lower(),
        flags=re.UNICODE,
    )


def normalize_text(text):

    # Create a normalized version of the text.
    return " ".join(tokenize(text))


def exact_match(prediction, reference):

    # Normalize both answers.
    prediction = normalize_text(prediction)
    reference = normalize_text(reference)

    # Empty answers are not considered correct.
    if not prediction or not reference:
        return 0.0

    return float(prediction == reference)


def token_scores(prediction, reference):

    # Convert answers into tokens.
    predicted_tokens = tokenize(prediction)
    reference_tokens = tokenize(reference)

    # Handle empty answers.
    if not predicted_tokens or not reference_tokens:

        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    # Count matching tokens without double counting.
    predicted_counts = Counter(predicted_tokens)
    reference_counts = Counter(reference_tokens)

    common = predicted_counts & reference_counts

    matching_tokens = sum(common.values())

    # Calculate precision.
    precision = matching_tokens / len(predicted_tokens)

    # Calculate recall.
    recall = matching_tokens / len(reference_tokens)

    # Calculate F1 score.
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def longest_common_subsequence(first, second):

    # Use the shorter sequence for memory efficiency.
    if len(first) < len(second):
        first, second = second, first

    previous = [0] * (len(second) + 1)

    # Find matching tokens in the same relative order.
    for first_token in first:

        current = [0] * (len(second) + 1)

        for index, second_token in enumerate(
            second,
            start=1,
        ):

            if first_token == second_token:

                current[index] = previous[index - 1] + 1

            else:

                current[index] = max(
                    previous[index],
                    current[index - 1],
                )

        previous = current

    return previous[-1]


def rouge_l(prediction, reference):

    # Tokenize both answers.
    predicted_tokens = tokenize(prediction)
    reference_tokens = tokenize(reference)

    if not predicted_tokens or not reference_tokens:
        return 0.0

    # Find the longest matching subsequence.
    common_length = longest_common_subsequence(
        predicted_tokens,
        reference_tokens,
    )

    precision = common_length / len(predicted_tokens)
    recall = common_length / len(reference_tokens)

    # Return the ROUGE-L F1 score.
    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def keyword_coverage(prediction, keywords):

    # Validate the keywords.
    if not isinstance(keywords, (list, tuple)):
        raise ValueError("Keywords must be a list or tuple.")

    predicted_tokens = tokenize(prediction)

    required_keywords = []

    # Normalize and remove duplicate keywords.
    for keyword in keywords:

        normalized = normalize_text(keyword)

        if not normalized:
            raise ValueError("Keywords cannot be empty.")

        if normalized not in required_keywords:
            required_keywords.append(normalized)

    # No keyword requirements were provided.
    if not required_keywords:

        return {
            "score": None,
            "matched": [],
            "missing": [],
        }

    matched = []
    missing = []

    # Check complete words and phrases.
    for keyword in required_keywords:

        keyword_tokens = keyword.split()

        length = len(keyword_tokens)

        found = any(
            predicted_tokens[index:index + length]
            == keyword_tokens

            for index in range(
                len(predicted_tokens) - length + 1
            )
        )

        if found:
            matched.append(keyword)

        else:
            missing.append(keyword)

    return {
        "score": len(matched) / len(required_keywords),
        "matched": matched,
        "missing": missing,
    }


class LLMResponseEvaluator:

    def evaluate(
        self,
        prediction,
        reference,
        keywords=None,
    ):

        # Validate and normalize the answers.
        normalized_prediction = normalize_text(prediction)
        normalized_reference = normalize_text(reference)

        if not normalized_reference:
            raise ValueError("Reference cannot be empty.")

        # Calculate token-level scores.
        scores = token_scores(
            prediction,
            reference,
        )

        # Calculate exact match.
        exact = exact_match(
            prediction,
            reference,
        )

        # Calculate sequence similarity.
        rouge = rouge_l(
            prediction,
            reference,
        )

        # Calculate keyword coverage.
        coverage = keyword_coverage(
            prediction,
            [] if keywords is None else keywords,
        )

        # Combine lexical evaluation metrics.
        components = [
            (scores["f1"], 0.5),
            (rouge, 0.3),
        ]

        # Include keyword coverage when required.
        if coverage["score"] is not None:

            components.append(
                (coverage["score"], 0.2)
            )

        total_weight = sum(
            weight for _, weight in components
        )

        overall_score = sum(
            score * weight
            for score, weight in components
        ) / total_weight

        # Assign a lexical match rating.
        if overall_score >= 0.8:
            rating = "High Match"

        elif overall_score >= 0.5:
            rating = "Moderate Match"

        else:
            rating = "Low Match"

        return {
            "prediction": prediction,
            "reference": reference,
            "exact_match": exact,
            "precision": scores["precision"],
            "recall": scores["recall"],
            "f1": scores["f1"],
            "rouge_l": rouge,
            "keyword_coverage": coverage["score"],
            "matched_keywords": coverage["matched"],
            "missing_keywords": coverage["missing"],
            "prediction_tokens": len(
                normalized_prediction.split()
            ),
            "reference_tokens": len(
                normalized_reference.split()
            ),
            "overall_score": overall_score,
            "rating": rating,
        }

    def evaluate_batch(self, examples):

        # Validate the evaluation dataset.
        if not isinstance(examples, (list, tuple)):
            raise ValueError("Examples must be a list or tuple.")

        if not examples:
            raise ValueError("Examples cannot be empty.")

        results = []

        # Evaluate each generated answer.
        for example in examples:

            if not isinstance(example, dict):
                raise ValueError("Each example must be a dictionary.")

            if "prediction" not in example:
                raise ValueError("Prediction is missing.")

            if "reference" not in example:
                raise ValueError("Reference is missing.")

            result = self.evaluate(
                prediction=example["prediction"],
                reference=example["reference"],
                keywords=example.get("keywords"),
            )

            results.append(result)

        # Calculate average evaluation scores.
        metrics = [
            "exact_match",
            "precision",
            "recall",
            "f1",
            "rouge_l",
            "keyword_coverage",
            "overall_score",
        ]

        averages = {}

        for metric in metrics:

            values = [
                result[metric]
                for result in results
                if result[metric] is not None
            ]

            averages[metric] = (
                sum(values) / len(values)
                if values
                else None
            )

        # Count the different match ratings.
        ratings = Counter(
            result["rating"]
            for result in results
        )

        return {
            "total_examples": len(results),
            "averages": averages,
            "ratings": dict(ratings),
            "results": results,
        }
