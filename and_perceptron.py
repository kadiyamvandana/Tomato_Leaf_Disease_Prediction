"""Train a single-layer perceptron on the binary AND truth table."""

from itertools import product
from pprint import pprint

PERCEPTRON_EPOCH_LIMIT = 100
PERCEPTRON_LEARNING_RATE = 0.1
TRUTH_OUTPUTS = (0, 0, 0, 1)


def train_and_perceptron():
    inputs = list(product((0, 1), repeat=2))
    rows = [
        {"x1": x1, "x2": x2, "expected": expected}
        for (x1, x2), expected in zip(inputs, TRUTH_OUTPUTS)
    ]
    weights = [0.0, 0.0]
    bias = 0.0
    converged = False

    for epoch in range(1, PERCEPTRON_EPOCH_LIMIT + 1):
        errors = 0
        for row in rows:
            net_input = weights[0] * row["x1"] + weights[1] * row["x2"] + bias
            prediction = int(net_input >= 0)
            error = row["expected"] - prediction
            if error:
                weights[0] += PERCEPTRON_LEARNING_RATE * error * row["x1"]
                weights[1] += PERCEPTRON_LEARNING_RATE * error * row["x2"]
                bias += PERCEPTRON_LEARNING_RATE * error
                errors += 1
        if errors == 0:
            converged = True
            break

    predictions = [
        int(weights[0] * row["x1"] + weights[1] * row["x2"] + bias >= 0)
        for row in rows
    ]
    correct = sum(
        row["expected"] == prediction for row, prediction in zip(rows, predictions)
    )
    return {
        "gate": "and",
        "architecture": "2 inputs -> 1 output (step activation)",
        "truth_table": rows,
        "predictions": predictions,
        "accuracy": correct / len(rows) * 100,
        "learned": converged and predictions == [row["expected"] for row in rows],
        "epochs": epoch,
        "weights": [round(weight, 6) for weight in weights],
        "bias": round(bias, 6),
    }


if __name__ == "__main__":
    pprint(train_and_perceptron())
