
import pytest
import torch

from unittest.mock import MagicMock, patch

from evalarena.evaluation.hallucination_detector import (
    HallucinationDetector,
)


@pytest.fixture
def detector():

    # Create a fake tokenizer.
    tokenizer = MagicMock()

    tokenizer.return_value = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1]]),
    }

    # Create a fake classification model.
    model = MagicMock()

    model.to.return_value = model

    model.config.id2label = {
        0: "contradiction",
        1: "entailment",
        2: "neutral",
    }

    model.config.max_position_embeddings = 512

    model.return_value.logits = torch.tensor(
        [[0.0, 8.0, 0.0]]
    )

    # Prevent model downloads.
    with patch(
        "evalarena.evaluation.hallucination_detector."
        "AutoTokenizer.from_pretrained",
        return_value=tokenizer,
    ), patch(
        "evalarena.evaluation.hallucination_detector."
        "AutoModelForSequenceClassification.from_pretrained",
        return_value=model,
    ):

        instance = HallucinationDetector()

        instance.load()

    return instance


# Test detector creation.
def test_creation():

    detector = HallucinationDetector()

    assert not detector.is_loaded()


# Test invalid model names.
@pytest.mark.parametrize(
    "name",
    ["", " ", None, 123],
)
def test_invalid_model_name(name):

    with pytest.raises(ValueError):

        HallucinationDetector(
            model_name=name
        )


# Test invalid confidence thresholds.
@pytest.mark.parametrize(
    "threshold",
    [0.1, -1, 1.1, float("nan"), float("inf")],
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        HallucinationDetector(
            confidence_threshold=threshold
        )


# Test model loading.
def test_loading(detector):

    assert detector.is_loaded()

    detector.model.eval.assert_called()


# Test unloaded models.
def test_unloaded_model():

    detector = HallucinationDetector()

    with pytest.raises(RuntimeError):

        detector.verify_claim(
            "Python is a language.",
            "Python is a programming language.",
        )


# Test model label mapping.
def test_label_mapping(detector):

    assert detector.label_mapping == {
        0: "contradiction",
        1: "entailment",
        2: "neutral",
    }


# Test entailment classification.
def test_entailment(detector):

    result = detector.predict_relationship(
        evidence="Python is a programming language.",
        claim="Python is a language.",
    )

    assert result["relationship"] == "entailment"
    assert result["confidence"] > 0.9


# Test contradiction classification.
def test_contradiction(detector):

    detector.model.return_value.logits = torch.tensor(
        [[8.0, 0.0, 0.0]]
    )

    result = detector.predict_relationship(
        evidence="Python is a programming language.",
        claim="Python is not a programming language.",
    )

    assert result["relationship"] == "contradiction"


# Test neutral classification.
def test_neutral(detector):

    detector.model.return_value.logits = torch.tensor(
        [[0.0, 0.0, 8.0]]
    )

    result = detector.predict_relationship(
        evidence="Python is a programming language.",
        claim="Python is the most popular language.",
    )

    assert result["relationship"] == "neutral"


# Test probability normalization.
def test_probability_sum(detector):

    result = detector.predict_relationship(
        "Evidence",
        "Claim",
    )

    assert sum(
        result["probabilities"].values()
    ) == pytest.approx(1.0)


# Test probability boundaries.
def test_probability_range(detector):

    result = detector.predict_relationship(
        "Evidence",
        "Claim",
    )

    for probability in result["probabilities"].values():

        assert 0 <= probability <= 1


# Test premise and hypothesis order.
def test_tokenizer_order(detector):

    detector.predict_relationship(
        evidence="Evidence",
        claim="Claim",
    )

    detector.tokenizer.assert_called_once_with(
        "Evidence",
        "Claim",
        return_tensors="pt",
        truncation=False,
    )


# Test supported claims.
def test_supported_claim(detector):

    result = detector.verify_claim(
        claim="Python is a language.",
        evidence="Python is a programming language.",
    )

    assert result["status"] == "Supported"


# Test contradicted claims.
def test_contradicted_claim(detector):

    detector.model.return_value.logits = torch.tensor(
        [[8.0, 0.0, 0.0]]
    )

    result = detector.verify_claim(
        claim="Python is not a language.",
        evidence="Python is a programming language.",
    )

    assert result["status"] == "Contradicted"


# Test unverified claims.
def test_unverified_claim(detector):

    detector.model.return_value.logits = torch.tensor(
        [[0.0, 0.0, 8.0]]
    )

    result = detector.verify_claim(
        claim="Python is the most popular language.",
        evidence="Python is a programming language.",
    )

    assert result["status"] == "Unverified"


# Test low-confidence predictions.
def test_low_confidence(detector):

    detector.model.return_value.logits = torch.tensor(
        [[0.0, 0.1, 0.0]]
    )

    result = detector.verify_claim(
        "Claim",
        "Evidence",
    )

    assert result["status"] == "Unverified"

    assert (
        result["reason"]
        == "Insufficient model confidence."
    )


# Test missing evidence.
def test_missing_evidence(detector):

    result = detector.verify_claim(
        "Claim",
        "",
    )

    assert result["status"] == "Unverified"
    assert result["confidence"] is None

    detector.model.assert_not_called()


# Test invalid claims.
@pytest.mark.parametrize(
    "claim",
    ["", " ", None, 123],
)
def test_invalid_claim(detector, claim):

    with pytest.raises(ValueError):

        detector.verify_claim(
            claim,
            "Evidence",
        )


# Test invalid evidence.
@pytest.mark.parametrize(
    "evidence",
    [None, 123, []],
)
def test_invalid_evidence(detector, evidence):

    with pytest.raises(ValueError):

        detector.verify_claim(
            "Claim",
            evidence,
        )


# Test context length protection.
def test_context_length(detector):

    detector.model.config.max_position_embeddings = 2

    with pytest.raises(ValueError):

        detector.predict_relationship(
            "Evidence",
            "Claim",
        )


# Test invalid model output.
def test_invalid_output(detector):

    detector.model.return_value.logits = torch.tensor(
        [[float("nan"), 0.0, 0.0]]
    )

    with pytest.raises(RuntimeError):

        detector.predict_relationship(
            "Evidence",
            "Claim",
        )


# Test fully supported responses.
def test_supported_response(detector):

    result = detector.evaluate_response(
        claims=["Claim one", "Claim two"],
        evidence="Evidence",
    )

    assert result["total_claims"] == 2
    assert result["supported_claims"] == 2
    assert result["supported_rate"] == 1.0
    assert result["risk_score"] == 0.0
    assert result["status"] == "Fully Supported"


# Test mixed verification results.
def test_mixed_response(detector):

    detector.model.side_effect = [
        MagicMock(
            logits=torch.tensor([[0.0, 8.0, 0.0]])
        ),
        MagicMock(
            logits=torch.tensor([[8.0, 0.0, 0.0]])
        ),
        MagicMock(
            logits=torch.tensor([[0.0, 0.0, 8.0]])
        ),
    ]

    result = detector.evaluate_response(
        claims=[
            "Supported claim",
            "Contradicted claim",
            "Unverified claim",
        ],
        evidence="Evidence",
    )

    assert result["supported_claims"] == 1
    assert result["contradicted_claims"] == 1
    assert result["unverified_claims"] == 1

    assert result["risk_score"] == pytest.approx(
        2 / 3
    )

    assert (
        result["status"]
        == "Contains Contradictions"
    )


# Test unverified responses.
def test_unverified_response(detector):

    result = detector.evaluate_response(
        claims=["Claim one", "Claim two"],
        evidence="",
    )

    assert result["unverified_rate"] == 1.0
    assert result["contradiction_rate"] == 0.0
    assert result["risk_score"] == 1.0

    assert result["status"] == "Partially Unverified"


# Test empty claims.
def test_empty_claims(detector):

    with pytest.raises(ValueError):

        detector.evaluate_response(
            [],
            "Evidence",
        )


# Test invalid claim collections.
def test_invalid_claim_collection(detector):

    with pytest.raises(ValueError):

        detector.evaluate_response(
            "Claim",
            "Evidence",
        )


# Test batch evaluation.
def test_batch_evaluation(detector):

    report = detector.evaluate_batch(
        [
            {
                "claims": ["Claim one", "Claim two"],
                "evidence": "Evidence",
            },
            {
                "claims": ["Claim three"],
                "evidence": "",
            },
        ]
    )

    assert report["total_responses"] == 2
    assert report["total_claims"] == 3

    assert report["supported_claims"] == 2
    assert report["unverified_claims"] == 1

    assert report["supported_rate"] == pytest.approx(
        2 / 3
    )

    assert report["risk_score"] == pytest.approx(
        1 / 3
    )


# Test empty batches.
def test_empty_batch(detector):

    with pytest.raises(ValueError):
        detector.evaluate_batch([])


# Test invalid batch examples.
@pytest.mark.parametrize(
    "examples",
    [
        [123],
        [{"claims": ["Claim"]}],
        [{"evidence": "Evidence"}],
    ],
)
def test_invalid_batch(detector, examples):

    with pytest.raises(ValueError):

        detector.evaluate_batch(examples)
