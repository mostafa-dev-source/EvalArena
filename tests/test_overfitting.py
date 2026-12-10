
from evalarena.evaluation.overfitting import detect_overfitting

def test_overfitting_detected():
    # TODO: Check that 99% training and 65% testing
    # returns "Possible Overfitting"
    check_result = detect_overfitting(0.99, 0.65)
    assert check_result == "Possible Overfitting"

def test_no_overfitting():
    # TODO: Check that 95% training and 93% testing
    # returns "No Significant Gap"
    check_result = detect_overfitting(0.95, 0.93)
    assert check_result == "No Significant Gap"

def test_equal_accuracy():
    # TODO: Check that 90% training and 90% testing
    # returns "No Significant Gap"
    check_result = detect_overfitting(0.90, 0.90)
    assert check_result == "No Significant Gap"
