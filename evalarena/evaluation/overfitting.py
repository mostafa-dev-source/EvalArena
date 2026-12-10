
def detect_overfitting(train_accuracy, test_accuracy):
    # TODO 1: Calculate the difference between
    # training accuracy and testing accuracy
    diff = train_accuracy - test_accuracy
    # TODO 2: If the difference is greater than 0.10,
    # return "Possible Overfitting"
    if diff > 0.10:
        return "Possible Overfitting"
    # TODO 3: Otherwise return "No Significant Gap"
    else:
        return "No Significant Gap"
