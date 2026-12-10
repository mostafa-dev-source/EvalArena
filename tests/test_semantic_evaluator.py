
import pytest
import torch

from unittest.mock import MagicMock, patch

from evalarena.evaluation.semantic_evaluator import (
    SemanticEvaluator,
)


@pytest.fixture
def evaluator():

    # Create a fake embedding model.
    model = MagicMock()

    vectors = {
        "Paris": [1.0, 0.0, 0.0],
        "London": [0.0, 1.0, 0.0],
        "The car is fast.": [1.0, 0.0, 0.0],
        "The automobile is quick.": [0.99, 0.1, 0.0],
        "Python is a language.": [0.0, 0.0, 1.0],
    }

    def fake_encode(texts, **kwargs):

        # Return predictable test embeddings.
        embeddings = torch.tensor(
            [
                vectors.get(
                    text,
                    [0.0, 0.0, 1.0],
                )
                for text in texts
            ],
            dtype=torch.float32,
        )

        return torch.nn.functional.normalize(
            embeddings,
            dim=1,
        )

    model.encode.side_effect = fake_encode

    model.get_sentence_embedding_dimension.return_value = 3

    model.parameters.return_value = [
        torch.nn.Parameter(
            torch.zeros(3, 3)
        )
    ]

    # Prevent real model downloads.
    with patch(
        "evalarena.evaluation.semantic_evaluator.SentenceTransformer",
        return_value=model,
    ):

        instance = SemanticEvaluator()
        instance.load()

    return instance


# Test evaluator creation.
def test_creation():

    evaluator = SemanticEvaluator()

    assert not evaluator.is_loaded()


# Test invalid model names.
@pytest.mark.parametrize(
    "name",
    ["", " ", None, 123],
)
def test_invalid_model_name(name):

    with pytest.raises(ValueError):
        SemanticEvaluator(model_name=name)


# Test model loading.
def test_loading(evaluator):

    assert evaluator.is_loaded()

    evaluator.model.eval.assert_called_once()


# Test unloaded model handling.
def test_unloaded_model():

    evaluator = SemanticEvaluator()

    with pytest.raises(RuntimeError):
        evaluator.encode("Paris")


# Test single sentence encoding.
def test_single_encoding(evaluator):

    embeddings = evaluator.encode("Paris")

    assert embeddings.shape == (1, 3)


# Test multiple sentence encoding.
def test_batch_encoding(evaluator):

    embeddings = evaluator.encode(
        ["Paris", "London"]
    )

    assert embeddings.shape == (2, 3)


# Test normalized embeddings.
def test_normalized_embeddings(evaluator):

    embeddings = evaluator.encode(
        ["Paris", "London"]
    )

    norms = embeddings.norm(dim=1)

    assert torch.allclose(
        norms,
        torch.ones(2),
    )


# Test empty input collections.
def test_empty_collection(evaluator):

    with pytest.raises(ValueError):
        evaluator.encode([])


# Test invalid input texts.
@pytest.mark.parametrize(
    "texts",
    ["", " ", None, 123, [None], [""]],
)
def test_invalid_text(evaluator, texts):

    with pytest.raises(ValueError):
        evaluator.encode(texts)


# Test identical vector similarity.
def test_identical_vectors(evaluator):

    vector = torch.tensor([1.0, 0.0])

    result = evaluator.cosine_similarity(
        vector,
        vector,
    )

    assert result == pytest.approx(1.0)


# Test orthogonal vectors.
def test_orthogonal_vectors(evaluator):

    result = evaluator.cosine_similarity(
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
    )

    assert result == pytest.approx(0.0)


# Test opposite vectors.
def test_opposite_vectors(evaluator):

    result = evaluator.cosine_similarity(
        torch.tensor([1.0, 0.0]),
        torch.tensor([-1.0, 0.0]),
    )

    assert result == pytest.approx(-1.0)


# Test vectors with different magnitudes.
def test_vector_magnitude(evaluator):

    result = evaluator.cosine_similarity(
        torch.tensor([1.0, 0.0]),
        torch.tensor([10.0, 0.0]),
    )

    assert result == pytest.approx(1.0)


# Test invalid vector shapes.
def test_invalid_shapes(evaluator):

    with pytest.raises(ValueError):

        evaluator.cosine_similarity(
            torch.tensor([1.0, 0.0]),
            torch.tensor([1.0, 0.0, 0.0]),
        )


# Test invalid vector dimensions.
def test_invalid_dimensions(evaluator):

    with pytest.raises(ValueError):

        evaluator.cosine_similarity(
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[1.0, 0.0]]),
        )


# Test zero vectors.
def test_zero_vector(evaluator):

    with pytest.raises(ValueError):

        evaluator.cosine_similarity(
            torch.tensor([0.0, 0.0]),
            torch.tensor([1.0, 0.0]),
        )


# Test non-finite vector values.
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf")],
)
def test_invalid_vector_values(evaluator, value):

    with pytest.raises(ValueError):

        evaluator.cosine_similarity(
            torch.tensor([value, 0.0]),
            torch.tensor([1.0, 0.0]),
        )


# Test identical sentence similarity.
def test_identical_sentences(evaluator):

    result = evaluator.similarity(
        "Paris",
        "Paris",
    )

    assert result == pytest.approx(1.0)


# Test simulated paraphrase similarity.
def test_similar_sentences(evaluator):

    result = evaluator.similarity(
        "The car is fast.",
        "The automobile is quick.",
    )

    assert result > 0.9


# Test unrelated embeddings.
def test_unrelated_sentences(evaluator):

    result = evaluator.similarity(
        "Paris",
        "Python is a language.",
    )

    assert result == pytest.approx(0.0)


# Test empty predictions.
def test_empty_prediction(evaluator):

    assert evaluator.similarity(
        "",
        "Paris",
    ) == 0.0


# Test empty references.
def test_empty_reference(evaluator):

    with pytest.raises(ValueError):
        evaluator.similarity("Paris", "")


# Test invalid predictions.
def test_invalid_prediction(evaluator):

    with pytest.raises(ValueError):
        evaluator.similarity(None, "Paris")


# Test combined evaluation.
def test_combined_evaluation(evaluator):

    result = evaluator.evaluate(
        "The automobile is quick.",
        "The car is fast.",
    )

    expected = (
        result["semantic_score"] * 0.7
        + result["lexical_score"] * 0.3
    )

    assert result["combined_score"] == pytest.approx(
        expected
    )


# Test perfect evaluation.
def test_perfect_evaluation(evaluator):

    result = evaluator.evaluate(
        "Paris",
        "Paris",
    )

    assert result["combined_score"] == pytest.approx(1.0)

    assert result["rating"] == "High Similarity"


# Test low similarity rating.
def test_low_similarity(evaluator):

    result = evaluator.evaluate(
        "London",
        "Paris",
    )

    assert result["rating"] == "Low Similarity"


# Test semantic-only evaluation.
def test_semantic_only(evaluator):

    result = evaluator.evaluate(
        "The automobile is quick.",
        "The car is fast.",
        semantic_weight=1.0,
    )

    assert result["combined_score"] == pytest.approx(
        result["semantic_score"]
    )


# Test lexical-only evaluation.
def test_lexical_only(evaluator):

    result = evaluator.evaluate(
        "The automobile is quick.",
        "The car is fast.",
        semantic_weight=0.0,
    )

    assert result["combined_score"] == pytest.approx(
        result["lexical_score"]
    )


# Test invalid scoring weights.
@pytest.mark.parametrize(
    "weight",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_weights(evaluator, weight):

    with pytest.raises(ValueError):

        evaluator.evaluate(
            "Paris",
            "Paris",
            semantic_weight=weight,
        )


# Test keyword integration.
def test_keywords(evaluator):

    result = evaluator.evaluate(
        "Paris",
        "Paris",
        keywords=["Paris"],
    )

    assert (
        result["lexical_details"]["keyword_coverage"]
        == 1.0
    )


# Test empty answer evaluation.
def test_empty_evaluation(evaluator):

    result = evaluator.evaluate(
        "",
        "Paris",
    )

    assert result["combined_score"] == 0.0


# Test batch evaluation.
def test_batch_evaluation(evaluator):

    report = evaluator.evaluate_batch(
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

    assert report["total_examples"] == 2

    assert report["averages"]["combined_score"] == (
        pytest.approx(0.5)
    )


# Test batch rating counts.
def test_batch_ratings(evaluator):

    report = evaluator.evaluate_batch(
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

    assert report["ratings"]["High Similarity"] == 1
    assert report["ratings"]["Low Similarity"] == 1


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


# Test model information.
def test_model_info(evaluator):

    info = evaluator.get_model_info()

    assert info["embedding_dimension"] == 3
    assert info["parameters"] == 9
    assert info["device"] == "cpu"
