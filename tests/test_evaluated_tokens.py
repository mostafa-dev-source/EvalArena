from test_fine_tuner import dataset, pretrained, tuner


def test_evaluated_tokens(tuner, dataset):

    expected_labels = [
        2, 3, 4, 1, -100, -100, -100, -100
    ]

    for example in dataset:

        assert example["labels"].tolist() == expected_labels

    expected_tokens = sum(
        (example["labels"][1:] != -100).sum().item()
        for example in dataset
    )

    result = tuner.evaluate(dataset)

    assert expected_tokens == 6
    assert result["evaluated_tokens"] == expected_tokens
