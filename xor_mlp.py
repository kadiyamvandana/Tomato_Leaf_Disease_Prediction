"""Train a small multi-layer perceptron on the binary XOR truth table."""

from pprint import pprint

import torch
from torch import nn

MLP_EPOCHS = 3000
MLP_LEARNING_RATE = 0.03


def train_xor_mlp():
    torch.manual_seed(7)
    inputs = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=torch.float32,
    )
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(2, 4),
        nn.ReLU(),
        nn.Linear(4, 1),
        nn.Sigmoid(),
    )
    loss_function = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LEARNING_RATE)
    losses = []

    for _ in range(MLP_EPOCHS):
        optimizer.zero_grad()
        probabilities = model(inputs)
        loss = loss_function(probabilities, targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    with torch.no_grad():
        probabilities = model(inputs).squeeze(1).tolist()
    predictions = [int(probability >= 0.5) for probability in probabilities]
    rows = [
        {"x1": x1, "x2": x2, "expected": expected}
        for (x1, x2), expected in zip(
            ((0, 0), (0, 1), (1, 0), (1, 1)), (0, 1, 1, 0)
        )
    ]
    correct = sum(
        row["expected"] == prediction for row, prediction in zip(rows, predictions)
    )
    first_layer = model[0]
    output_layer = model[2]
    return {
        "gate": "xor",
        "architecture": "2 inputs -> 4 hidden neurons (ReLU) -> 1 sigmoid output",
        "truth_table": rows,
        "predictions": predictions,
        "probabilities": [round(probability, 6) for probability in probabilities],
        "accuracy": correct / len(rows) * 100,
        "epochs": MLP_EPOCHS,
        "losses": losses,
        "weights": {
            "input_to_hidden": first_layer.weight.detach().tolist(),
            "hidden_bias": first_layer.bias.detach().tolist(),
            "hidden_to_output": output_layer.weight.detach().tolist(),
            "output_bias": output_layer.bias.detach().tolist(),
        },
    }


if __name__ == "__main__":
    pprint(train_xor_mlp())
