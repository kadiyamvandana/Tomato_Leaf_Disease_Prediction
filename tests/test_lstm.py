import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from app import app
from dataset_service import dataset_snapshot
from lstm_model import PatchLSTMClassifier
from lstm_train import (
    evaluate_lstm_model,
    load_lstm_model,
    predict_lstm_image,
    read_lstm_checkpoint_metadata,
    train_lstm_model,
    validate_lstm_config,
)


class LSTMModelTests(unittest.TestCase):
    def test_patch_sequence_and_classifier_output_shapes(self):
        model = PatchLSTMClassifier(
            10,
            hidden_size=16,
            num_layers=1,
        ).eval()
        with torch.inference_mode():
            sequence = model.patch_sequence(torch.zeros(2, 3, 224, 224))
            output = model(torch.zeros(2, 3, 224, 224))

        self.assertEqual(tuple(sequence.shape), (2, 196, 128))
        self.assertEqual(tuple(output.shape), (2, 10))
        self.assertIsInstance(model.lstm, torch.nn.LSTM)

    def test_training_configuration_validation(self):
        self.assertEqual(validate_lstm_config({})["batch_size"], 8)
        with self.assertRaisesRegex(ValueError, "Epochs"):
            validate_lstm_config({"epochs": 0})
        with self.assertRaisesRegex(ValueError, "Hidden size"):
            validate_lstm_config({"hidden_size": 8})
        with self.assertRaisesRegex(ValueError, "Training mode"):
            validate_lstm_config({"training_mode": "partial"})

    def test_real_quick_epoch_saves_loads_and_predicts_without_touching_other_checkpoints(self):
        snapshot = dataset_snapshot()
        if not snapshot["available"] or len(snapshot["classes"]) != 10:
            self.skipTest("A local 10-class tomato dataset is required.")

        class_names = [row["name"] for row in snapshot["classes"]]
        train_paths = []
        val_paths = []
        for class_name in class_names:
            train_candidates = snapshot["paths"]["train"][class_name]
            val_candidates = snapshot["paths"]["val"][class_name]
            if not train_candidates or not val_candidates:
                self.skipTest("Every class must have train and validation images.")
            train_paths.append(train_candidates[0])
            val_paths.append(val_candidates[0])
        verified_paths = (
            class_names,
            train_paths,
            list(range(10)),
            val_paths,
            list(range(10)),
            0,
        )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "lstm_model.pth"
            progress = []
            with (
                patch("lstm_train.LSTM_CHECKPOINT_PATH", checkpoint_path),
                patch(
                    "lstm_train.verified_image_paths",
                    return_value=verified_paths,
                ),
            ):
                result = train_lstm_model(
                    {
                        "epochs": 1,
                        "batch_size": 2,
                        "hidden_size": 16,
                        "num_layers": 1,
                        "training_mode": "quick",
                        "quick_samples": 10,
                    },
                    progress.append,
                )
                model, checkpoint = load_lstm_model()
                evaluation = evaluate_lstm_model()
                metadata = read_lstm_checkpoint_metadata()
                with Image.open(train_paths[0]) as source:
                    image = source.convert("RGB")
                prediction = predict_lstm_image(image)
                self.assertTrue(checkpoint_path.is_file())
                self.assertEqual(checkpoint["class_to_idx"], {
                    name: index for index, name in enumerate(class_names)
                })
                self.assertEqual(len(result["history"]["train_loss"]), 1)
                self.assertEqual(result["evaluation"]["support"], 10)
                self.assertEqual(evaluation["support"], 10)
                self.assertEqual(metadata["model_key"], "lstm")
                self.assertEqual(len(result["evaluation"]["confusion_matrix"]), 10)
                self.assertIsInstance(model, PatchLSTMClassifier)
                self.assertEqual(len(prediction["probabilities"]), 10)
                self.assertAlmostEqual(
                    sum(item["probability"] for item in prediction["probabilities"]),
                    1.0,
                    places=5,
                )
                self.assertIn(prediction["predicted_class"], class_names)
                self.assertTrue(any(item.get("stage") == "validating" for item in progress))

                image_buffer = io.BytesIO()
                image.save(image_buffer, format="JPEG")
                image_buffer.seek(0)
                with (
                    patch("app.LSTM_CHECKPOINT_PATH", checkpoint_path),
                    patch("lstm_train.LSTM_CHECKPOINT_PATH", checkpoint_path),
                ):
                    client = app.test_client()
                    status = client.get("/api/lstm/status")
                    evaluation_response = client.get("/api/lstm/evaluation")
                    download_response = client.get("/api/lstm/checkpoint")
                    response = client.post(
                        "/api/lstm/predict",
                        data={"image": (image_buffer, "leaf.jpg")},
                        content_type="multipart/form-data",
                    )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(len(response.get_json()["probabilities"]), 10)
                self.assertEqual(status.get_json()["status"], "completed")
                self.assertEqual(evaluation_response.get_json()["support"], 10)
                self.assertEqual(download_response.status_code, 200)
                response.close()
                download_response.close()
                evaluation_response.close()
                status.close()

    def test_lstm_dashboard_and_invalid_training_request(self):
        client = app.test_client()
        page = client.get("/cnn/lstm")
        workspace = client.get("/workspace/cnn/lstm")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Sequential Models", page.data)
        self.assertIn(b"Patch-Embedding LSTM", page.data)
        self.assertEqual(workspace.status_code, 200)
        self.assertIn(b"Patches are fed row-by-row", workspace.data)
        response = client.post("/api/lstm/train", json={"epochs": 0})
        self.assertEqual(response.status_code, 400)

    def test_training_route_uses_its_own_background_state(self):
        history = {
            "train_loss": [1.0],
            "val_loss": [1.1],
            "train_accuracy": [0.6],
            "val_accuracy": [0.5],
        }
        result = {
            "history": history,
            "best_val_accuracy": 0.5,
            "elapsed_seconds": 0.3,
            "invalid_images": 0,
            "config": validate_lstm_config({"epochs": 1}),
            "evaluation": {"accuracy": 0.5},
            "model_path": "temporary-lstm.pth",
        }

        with patch("app.train_lstm_model", return_value=result) as training:
            response = app.test_client().post("/api/lstm/train", json={"epochs": 1})
            self.assertEqual(response.status_code, 202)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                status = app.test_client().get("/api/lstm/status").get_json()
                if status["status"] != "running":
                    break
                time.sleep(0.01)

        training.assert_called_once()
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["history"]["val_accuracy"], [0.5])


if __name__ == "__main__":
    unittest.main()
