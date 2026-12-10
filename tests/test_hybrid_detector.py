
import json

import pytest

from evalarena.evaluation.claim_extractor import (
    ClaimExtractor,
)

from evalarena.evaluation.llm_claim_verifier import (
    LLMClaimVerifier,
)

from evalarena.evaluation.hybrid_detector import (
    HybridHallucinationDetector,
)


# Claim extraction tests

def test_extract_claims():

    extractor = ClaimExtractor(
        lambda prompt: json.dumps({
            "claims": [
                "Python is a language.",
                "Python was released in 1991.",
            ]
        })
    )

    assert len(extractor.extract("Python facts")) == 2


def test_duplicate_claims():

    extractor = ClaimExtractor(
        lambda prompt: json.dumps({
            "claims": [
                "Python is a language.",
                "PYTHON IS A LANGUAGE.",
            ]
        })
    )

    assert len(extractor.extract("Python facts")) == 1


def test_empty_claims():

    extractor = ClaimExtractor(
        lambda prompt: '{"claims": []}'
    )

    assert extractor.extract("Hello") == []


def test_empty_answer():

    extractor = ClaimExtractor(
        lambda prompt: pytest.fail(
            "Judge should not be called."
        )
    )

    assert extractor.extract("") == []


def test_invalid_claims():

    extractor = ClaimExtractor(
        lambda prompt: '{"claims": "invalid"}'
    )

    with pytest.raises(ValueError):
        extractor.extract("Answer")


def test_invalid_claim_type():

    extractor = ClaimExtractor(
        lambda prompt: '{"claims": [123]}'
    )

    with pytest.raises(ValueError):
        extractor.extract("Answer")


def test_invalid_json():

    extractor = ClaimExtractor(
        lambda prompt: "Invalid JSON"
    )

    with pytest.raises(ValueError):
        extractor.extract("Answer")


# LLM verification tests

def test_llm_supported():

    verifier = LLMClaimVerifier(
        lambda prompt: json.dumps({
            "status": "Supported",
            "evidence": "Paris is the capital.",
            "reason": "Evidence supports the claim.",
        })
    )

    result = verifier.verify_claim(
        "Paris is the capital.",
        "Paris is the capital.",
    )

    assert result["status"] == "Supported"
    assert result["evidence_verified"] is True


def test_llm_contradicted():

    verifier = LLMClaimVerifier(
        lambda prompt: json.dumps({
            "status": "Contradicted",
            "evidence": "Paris is the capital.",
            "reason": "The capital is Paris.",
        })
    )

    result = verifier.verify_claim(
        "London is the capital.",
        "Paris is the capital.",
    )

    assert result["status"] == "Contradicted"


def test_fake_evidence():

    verifier = LLMClaimVerifier(
        lambda prompt: json.dumps({
            "status": "Supported",
            "evidence": "Fake evidence.",
            "reason": "Supported.",
        })
    )

    result = verifier.verify_claim(
        "Claim",
        "Real evidence.",
    )

    assert result["status"] == "Unverified"
    assert result["evidence_verified"] is False


def test_missing_evidence():

    verifier = LLMClaimVerifier(
        lambda prompt: pytest.fail(
            "Judge should not be called."
        )
    )

    result = verifier.verify_claim(
        "Claim",
        "",
    )

    assert result["status"] == "Unverified"


def test_invalid_status():

    verifier = LLMClaimVerifier(
        lambda prompt: json.dumps({
            "status": "Unknown",
            "evidence": "",
            "reason": "Unknown.",
        })
    )

    with pytest.raises(ValueError):
        verifier.verify_claim("Claim", "Evidence")


# Decision engine tests

@pytest.mark.parametrize(
    "nli, llm, expected",
    [
        ("Supported", "Supported", "Supported"),
        ("Contradicted", "Contradicted", "Contradicted"),
        ("Unverified", "Unverified", "Unverified"),
        ("Supported", "Contradicted", "Disagreement"),
        ("Contradicted", "Supported", "Disagreement"),
        ("Supported", "Unverified", "Unverified"),
        ("Unverified", "Supported", "Unverified"),
        ("Contradicted", "Unverified", "Unverified"),
        ("Unverified", "Contradicted", "Unverified"),
    ],
)
def test_combine_predictions(nli, llm, expected):

    assert (
        HybridHallucinationDetector.combine_predictions(
            nli, llm
        )
        == expected
    )


def test_invalid_prediction():

    with pytest.raises(ValueError):
        HybridHallucinationDetector.combine_predictions(
            "Invalid",
            "Supported",
        )


# Mock components

class FakeExtractor:

    def extract(self, answer):
        return [
            "Claim one",
            "Claim two",
            "Claim three",
        ]


class FakeNLI:

    def verify_claim(self, claim, evidence):

        statuses = {
            "Claim one": "Supported",
            "Claim two": "Contradicted",
            "Claim three": "Supported",
        }

        return {
            "status": statuses[claim],
            "confidence": 0.95,
        }


class FakeLLM:

    def verify_claim(self, claim, evidence):

        statuses = {
            "Claim one": "Supported",
            "Claim two": "Contradicted",
            "Claim three": "Contradicted",
        }

        return {
            "status": statuses[claim],
        }


def create_detector():

    return HybridHallucinationDetector(
        claim_extractor=FakeExtractor(),
        nli_detector=FakeNLI(),
        llm_verifier=FakeLLM(),
    )


# Hybrid evaluation tests

def test_hybrid_supported():

    detector = create_detector()

    result = detector.verify_claim(
        "Claim one",
        "Evidence",
    )

    assert result["final_status"] == "Supported"
    assert result["agreement"] is True


def test_hybrid_disagreement():

    detector = create_detector()

    result = detector.verify_claim(
        "Claim three",
        "Evidence",
    )

    assert result["final_status"] == "Disagreement"
    assert result["agreement"] is False


def test_hybrid_evaluation():

    detector = create_detector()

    report = detector.evaluate(
        "Generated answer",
        "Evidence",
    )

    assert report["total_claims"] == 3
    assert report["supported_claims"] == 1
    assert report["contradicted_claims"] == 1
    assert report["disagreements"] == 1
    assert report["unverified_claims"] == 0

    assert report["faithfulness"] == pytest.approx(1 / 3)
    assert report["risk_score"] == pytest.approx(2 / 3)
    assert report["agreement_rate"] == pytest.approx(2 / 3)
    assert report["disagreement_rate"] == pytest.approx(1 / 3)


def test_hybrid_latency():

    detector = create_detector()

    report = detector.evaluate(
        "Answer",
        "Evidence",
    )

    assert report["total_latency_ms"] >= 0
    assert report["extraction_latency_ms"] >= 0
    assert report["total_nli_latency_ms"] >= 0
    assert report["total_llm_latency_ms"] >= 0


def test_empty_metrics():

    detector = create_detector()

    report = detector.calculate_metrics([])

    assert report["total_claims"] == 0
    assert report["faithfulness"] is None
    assert report["risk_score"] is None
    assert report["agreement_rate"] is None


def test_empty_extraction():

    class EmptyExtractor:

        def extract(self, answer):
            return []

    detector = HybridHallucinationDetector(
        claim_extractor=EmptyExtractor(),
        nli_detector=FakeNLI(),
        llm_verifier=FakeLLM(),
    )

    report = detector.evaluate("Hello", "Evidence")

    assert report["total_claims"] == 0
    assert report["results"] == []
    assert report["faithfulness"] is None
