
import pytest

from evalarena.evaluation.llm_evaluator import (
    tokenize,
    normalize_text,
    exact_match,
    token_scores,
    longest_common_subsequence,
    rouge_l,
    keyword_coverage,
    LLMResponseEvaluator,
)


@pytest.fixture
def evaluator():

    return LLMResponseEvaluator()


# Test tokenization.
def test_tokenization():

    assert tokenize("Hello, AI!") == [
        "hello",
        "ai",
    ]


# Test normalization.
def test_normalization():

    assert normalize_text(
        "  Hello, WORLD! "
    ) == "hello world"


# Test empty text.
def test_empty_text():

    assert tokenize("") == []


# Test invalid text.
@pytest.mark.parametrize("value", [None, 123, [], {}])
def test_invalid_text(value):

    with pytest.raises(ValueError):
        tokenize(value)


# Test identical answers.
def test_exact_match():

    assert exact_match(
        "Paris",
        "Paris",
    ) == 1.0


# Test normalized exact matching.
def test_normalized_match():

    assert exact_match(
        "PARIS!",
        "paris",
    ) == 1.0


# Test different answers.
def test_different_answers():

    assert exact_match(
        "London",
        "Paris",
    ) == 0.0


# Test empty exact matching.
def test_empty_exact_match():

    assert exact_match("", "") == 0.0


# Test perfect token scores.
def test_perfect_token_scores():

    result = token_scores(
        "machine learning",
        "machine learning",
    )

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


# Test precision.
def test_precision():

    result = token_scores(
        "Paris London",
        "Paris",
    )

    assert result["precision"] == 0.5


# Test recall.
def test_recall():

    result = token_scores(
        "machine",
        "machine learning",
    )

    assert result["recall"] == 0.5


# Test F1 calculation.
def test_f1():

    result = token_scores(
        "machine",
        "machine learning",
    )

    assert result["f1"] == pytest.approx(
        2 / 3
    )


# Test answers with no overlap.
def test_no_overlap():

    result = token_scores(
        "London",
        "Paris",
    )

    assert result["f1"] == 0.0


# Test duplicate token handling.
def test_duplicate_tokens():

    result = token_scores(
        "Paris Paris Paris",
        "Paris",
    )

    assert result["precision"] == pytest.approx(
        1 / 3
    )

    assert result["recall"] == 1.0


# Test empty predictions.
def test_empty_prediction():

    result = token_scores(
        "",
        "Paris",
    )

    assert result["f1"] == 0.0


# Test longest common subsequence.
def test_longest_common_subsequence():

    assert longest_common_subsequence(
        ["a", "b", "c"],
        ["a", "c"],
    ) == 2


# Test empty subsequences.
def test_empty_subsequence():

    assert longest_common_subsequence(
        [],
        ["a"],
    ) == 0


# Test perfect ROUGE-L.
def test_rouge_perfect():

    assert rouge_l(
        "machine learning",
        "machine learning",
    ) == 1.0


# Test ROUGE-L word order.
def test_rouge_word_order():

    assert rouge_l(
        "learning machine",
        "machine learning",
    ) == 0.5


# Test ROUGE-L without matching words.
def test_rouge_no_match():

    assert rouge_l(
        "London",
        "Paris",
    ) == 0.0


# Test empty ROUGE-L.
def test_rouge_empty():

    assert rouge_l("", "Paris") == 0.0


# Test full keyword coverage.
def test_keyword_coverage():

    result = keyword_coverage(
        "Python supports machine learning",
        ["Python", "machine learning"],
    )

    assert result["score"] == 1.0
    assert result["missing"] == []


# Test partial keyword coverage.
def test_partial_keywords():

    result = keyword_coverage(
        "Python",
        ["Python", "PyTorch"],
    )

    assert result["score"] == 0.5
    assert result["matched"] == ["python"]
    assert result["missing"] == ["pytorch"]


# Test complete word matching.
def test_keyword_word_boundary():

    result = keyword_coverage(
        "training",
        ["rain"],
    )

    assert result["score"] == 0.0


# Test keyword phrase order.
def test_keyword_phrase():

    result = keyword_coverage(
        "learning machine",
        ["machine learning"],
    )

    assert result["score"] == 0.0


# Test duplicate keywords.
def test_duplicate_keywords():

    result = keyword_coverage(
        "Python",
        ["Python", "python", "PyTorch"],
    )

    assert result["score"] == 0.5


# Test missing keyword requirements.
def test_no_keywords():

    result = keyword_coverage(
        "Python",
        [],
    )

    assert result["score"] is None


# Test invalid keywords.
@pytest.mark.parametrize(
    "keywords",
    [[""], [None], "Python", 123],
)
def test_invalid_keywords(keywords):

    with pytest.raises(ValueError):

        keyword_coverage(
            "Python",
            keywords,
        )


# Test evaluator creation.
def test_evaluator_creation(evaluator):

    assert isinstance(
        evaluator,
        LLMResponseEvaluator,
    )


# Test perfect evaluation.
def test_perfect_evaluation(evaluator):

    result = evaluator.evaluate(
        prediction="Paris",
        reference="Paris",
        keywords=["Paris"],
    )

    assert result["overall_score"] == pytest.approx(1.0)
    assert result["rating"] == "High Match"


# Test incorrect evaluation.
def test_incorrect_evaluation(evaluator):

    result = evaluator.evaluate(
        prediction="London",
        reference="Paris",
        keywords=["Paris"],
    )

    assert result["overall_score"] == 0.0
    assert result["rating"] == "Low Match"


# Test moderate lexical matching.
def test_moderate_evaluation(evaluator):

    result = evaluator.evaluate(
        prediction="machine",
        reference="machine learning",
    )

    assert result["rating"] == "Moderate Match"


# Test overall score calculation.
def test_overall_score(evaluator):

    result = evaluator.evaluate(
        prediction="machine",
        reference="machine learning",
        keywords=["machine", "learning"],
    )

    expected = (
        result["f1"] * 0.5
        + result["rouge_l"] * 0.3
        + result["keyword_coverage"] * 0.2
    )

    assert result["overall_score"] == pytest.approx(
        expected
    )


# Test evaluation without keywords.
def test_evaluation_without_keywords(evaluator):

    result = evaluator.evaluate(
        "Paris",
        "Paris",
    )

    assert result["keyword_coverage"] is None
    assert result["overall_score"] == pytest.approx(1.0)


# Test an empty generated answer.
def test_evaluator_empty_prediction(evaluator):

    result = evaluator.evaluate(
        "",
        "Paris",
    )

    assert result["overall_score"] == 0.0


# Test an empty reference answer.
def test_empty_reference(evaluator):

    with pytest.raises(ValueError):

        evaluator.evaluate(
            "Paris",
            "",
        )


# Test token counts.
def test_token_counts(evaluator):

    result = evaluator.evaluate(
        "machine learning",
        "machine learning models",
    )

    assert result["prediction_tokens"] == 2
    assert result["reference_tokens"] == 3


# Test batch evaluation.
def test_batch_evaluation(evaluator):

    result = evaluator.evaluate_batch(
        [
            {
                "prediction": "Paris",
                "reference": "Paris",
            },
            {
                "prediction": "London",
                "reference": "Paris",
            },
        ]
    )

    assert result["total_examples"] == 2

    assert result["averages"]["exact_match"] == 0.5

    assert result["averages"]["overall_score"] == (
        pytest.approx(0.5)
    )


# Test batch rating counts.
def test_batch_ratings(evaluator):

    result = evaluator.evaluate_batch(
        [
            {
                "prediction": "Paris",
                "reference": "Paris",
            },
            {
                "prediction": "London",
                "reference": "Paris",
            },
        ]
    )

    assert result["ratings"]["High Match"] == 1
    assert result["ratings"]["Low Match"] == 1


# Test optional keyword averaging.
def test_batch_keyword_average(evaluator):

    result = evaluator.evaluate_batch(
        [
            {
                "prediction": "Paris",
                "reference": "Paris",
                "keywords": ["Paris"],
            },
            {
                "prediction": "London",
                "reference": "Paris",
            },
        ]
    )

    assert result["averages"]["keyword_coverage"] == 1.0


# Test empty batches.
def test_empty_batch(evaluator):

    with pytest.raises(ValueError):
        evaluator.evaluate_batch([])


# Test invalid batch examples.
@pytest.mark.parametrize(
    "examples",
    [
        [123],
        [{"prediction": "Paris"}],
        [{"reference": "Paris"}],
    ],
)
def test_invalid_batch(evaluator, examples):

    with pytest.raises(ValueError):
        evaluator.evaluate_batch(examples)
