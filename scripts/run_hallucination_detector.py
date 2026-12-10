
from evalarena.evaluation.hallucination_detector import (
    HallucinationDetector,
)


def main():

    print("=== EvalArena Hallucination Detection ===")

    # Load the pretrained NLI model.
    detector = HallucinationDetector(
        device="cpu",
        confidence_threshold=0.8,
    )

    print("\nLoading NLI model...")

    detector.load()

    # Create supporting evidence.
    evidence = (
        "Python is a programming language. "
        "Python was created by Guido van Rossum. "
        "Python was first released in 1991. "
        "Python supports object-oriented programming."
    )

    # Create individual claims to verify.
    claims = [
        "Python is a programming language.",
        "Python was created by Guido van Rossum.",
        "Python is not a programming language.",
        "Python was first released in 2020.",
        "Python is the most popular language in the world.",
        "Python supports object-oriented programming.",
    ]

    print("\n=== Supporting Evidence ===")

    print(evidence)

    # Evaluate all claims.
    report = detector.evaluate_response(
        claims=claims,
        evidence=evidence,
    )

    # Display individual verification results.
    for index, result in enumerate(
        report["results"],
        start=1,
    ):

        print(f"\n=== Claim {index} ===")

        print("Claim:", result["claim"])
        print("Status:", result["status"])
        print("Reason:", result["reason"])

        if result["confidence"] is not None:

            print(
                f'Confidence: '
                f'{result["confidence"]:.2%}'
            )

        if result["probabilities"] is not None:

            for label, score in result["probabilities"].items():

                print(f"{label}: {score:.2%}")

    # Display the final report.
    print("\n=== Verification Report ===")

    print("Total Claims:", report["total_claims"])

    print(
        "Supported Claims:",
        report["supported_claims"],
    )

    print(
        "Contradicted Claims:",
        report["contradicted_claims"],
    )

    print(
        "Unverified Claims:",
        report["unverified_claims"],
    )

    print(
        f'Supported Rate: '
        f'{report["supported_rate"]:.2%}'
    )

    print(
        f'Contradiction Rate: '
        f'{report["contradiction_rate"]:.2%}'
    )

    print(
        f'Unverified Rate: '
        f'{report["unverified_rate"]:.2%}'
    )

    print(
        f'Risk Score: '
        f'{report["risk_score"]:.2%}'
    )

    print("Overall Status:", report["status"])


if __name__ == "__main__":
    main()
