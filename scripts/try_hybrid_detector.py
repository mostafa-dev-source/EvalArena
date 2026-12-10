
import ollama

from evalarena.evaluation.hallucination_detector import (
    HallucinationDetector,
)

from evalarena.evaluation.claim_extractor import (
    ClaimExtractor,
)

from evalarena.evaluation.llm_claim_verifier import (
    LLMClaimVerifier,
)

from evalarena.evaluation.hybrid_detector import (
    HybridHallucinationDetector,
)


def ollama_judge(prompt):

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict factual evaluation "
                    "system. Return valid JSON only."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        format="json",
        options={
            "temperature": 0,
        },
    )

    return response["message"]["content"]


def main():

    print("Loading NLI model...")

    nli_detector = HallucinationDetector(
        device="cpu",
        confidence_threshold=0.8,
    ).load()

    print("NLI model loaded.")

    claim_extractor = ClaimExtractor(
        judge=ollama_judge,
    )

    llm_verifier = LLMClaimVerifier(
        judge=ollama_judge,
    )

    hybrid_detector = HybridHallucinationDetector(
        claim_extractor=claim_extractor,
        nli_detector=nli_detector,
        llm_verifier=llm_verifier,
    )

    evidence = (
        "Python was created by Guido van Rossum. "
        "Python was first released in 1991. "
        "Python is a programming language."
    )

    answer = (
        "Python was created by Guido van Rossum. "
        "Python was released in 1991. "
        "Python was first released in 2010."
    )

    print("\nRunning hybrid evaluation...")

    report = hybrid_detector.evaluate(
        answer=answer,
        evidence=evidence,
    )

    print("\n=== EvalArena Hybrid Evaluation ===\n")

    print(f"Total Claims: {report['total_claims']}")
    print(f"Supported: {report['supported_claims']}")
    print(f"Contradicted: {report['contradicted_claims']}")
    print(f"Unverified: {report['unverified_claims']}")
    print(f"Disagreements: {report['disagreements']}")

    if report["total_claims"]:

        print(f"Faithfulness: {report['faithfulness']:.2%}")
        print(f"Risk Score: {report['risk_score']:.2%}")
        print(f"Agreement Rate: {report['agreement_rate']:.2%}")

    else:
        print("No factual claims to evaluate.")

    print("\n=== Claim Analysis ===\n")

    for result in report["results"]:

        print(f"Claim: {result['claim']}")
        print(f"NLI: {result['nli_status']}")
        print(f"LLM: {result['llm_status']}")
        print(f"Final: {result['final_status']}")
        print(f"NLI Confidence: {result['nli_confidence']}")
        print(f"Agreement: {result['agreement']}")
        print("-" * 60)

    print("\n=== Performance Benchmark ===\n")

    print(
        f"Extraction: "
        f"{report['extraction_latency_ms']:.2f} ms"
    )

    print(
        f"NLI Verification: "
        f"{report['total_nli_latency_ms']:.2f} ms"
    )

    print(
        f"LLM Verification: "
        f"{report['total_llm_latency_ms']:.2f} ms"
    )

    print(
        f"Total Latency: "
        f"{report['total_latency_ms']:.2f} ms"
    )


if __name__ == "__main__":
    main()
