"""Train the character-level TextCNN and compare it with a TF-IDF baseline."""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from faqbot.data import (
    ROOT,
    build_vocabulary,
    encode_question,
    load_faqs,
    make_examples,
    split_examples,
)
from faqbot.model import TextCNN


SEED = 42
MAX_LENGTH = 64
EMBEDDING_DIM = 64
NUM_FILTERS = 64
KERNEL_SIZES = (2, 3, 4)
DROPOUT = 0.3
BATCH_SIZE = 16
EPOCHS = 60
LEARNING_RATE = 0.003
PATIENCE = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_batch(
    examples: list[tuple[str, str]],
    vocabulary: dict[str, int],
    label_to_id: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    features = [
        encode_question(question, vocabulary, max_length=MAX_LENGTH)
        for question, _ in examples
    ]
    targets = [label_to_id[label] for _, label in examples]
    return torch.tensor(features, dtype=torch.long), torch.tensor(
        targets, dtype=torch.long
    )


def evaluate_predictions(
    y_true: list[int], y_pred: list[int]
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train() -> None:
    set_seed()
    faqs = load_faqs()
    examples = make_examples(faqs)
    train_data, validation_data, test_data = split_examples(examples)
    labels = [faq["intent"] for faq in faqs]
    label_to_id = {label: index for index, label in enumerate(labels)}
    vocabulary = build_vocabulary(train_data)

    x_train, y_train = encode_batch(train_data, vocabulary, label_to_id)
    x_validation, y_validation = encode_batch(
        validation_data, vocabulary, label_to_id
    )
    x_test, y_test = encode_batch(test_data, vocabulary, label_to_id)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    model = TextCNN(
        len(vocabulary),
        len(labels),
        embedding_dim=EMBEDDING_DIM,
        num_filters=NUM_FILTERS,
        kernel_sizes=KERNEL_SIZES,
        dropout=DROPOUT,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_logits = model(x_validation.to(DEVICE))
            val_accuracy = float(
                (val_logits.argmax(dim=1).cpu() == y_validation).float().mean()
            )
        print(f"epoch {epoch:02d}/{EPOCHS} - val_accuracy: {val_accuracy:.4f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                print("Early stopping: validation accuracy did not improve.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    model.to(DEVICE)
    model.eval()

    with torch.inference_mode():
        test_logits = model(x_test.to(DEVICE))
        cnn_predictions = test_logits.argmax(dim=1).cpu().numpy()
        cnn_probabilities = torch.softmax(test_logits, dim=1).cpu().numpy()

    train_questions = [question for question, _ in train_data]
    test_questions = [question for question, _ in test_data]
    train_targets = [label_to_id[label] for _, label in train_data]
    test_targets = [label_to_id[label] for _, label in test_data]

    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 3), max_features=20000, sublinear_tf=True
    )
    train_vectors = vectorizer.fit_transform(train_questions)
    baseline = LogisticRegression(C=4.0, max_iter=1000, random_state=SEED)
    baseline.fit(train_vectors, train_targets)
    baseline_predictions = baseline.predict(vectorizer.transform(test_questions))

    cnn_metrics = evaluate_predictions(test_targets, cnn_predictions.tolist())
    baseline_metrics = evaluate_predictions(
        test_targets, baseline_predictions.tolist()
    )

    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    checkpoint_path = artifact_dir / "textcnn.pt"
    torch.save(
        {
            "state_dict": best_state,
            "vocabulary": vocabulary,
            "labels": labels,
            "max_length": MAX_LENGTH,
            "embedding_dim": EMBEDDING_DIM,
            "num_filters": NUM_FILTERS,
            "kernel_sizes": list(KERNEL_SIZES),
            "dropout": DROPOUT,
            "unknown_threshold": 0.45,
            "seed": SEED,
            "best_validation_accuracy": best_accuracy,
        },
        checkpoint_path,
    )

    metrics = {
        "dataset": {
            "faq_intents": len(faqs),
            "question_examples": len(examples),
            "train_examples": len(train_data),
            "validation_examples": len(validation_data),
            "test_examples": len(test_data),
            "split": "stratified 70/10/20 per intent, random seed 42",
        },
        "textcnn": cnn_metrics,
        "tfidf_logistic_regression": baseline_metrics,
        "textcnn_best_validation_accuracy": best_accuracy,
        "textcnn_classification_report": classification_report(
            test_targets,
            cnn_predictions,
            labels=list(range(len(labels))),
            target_names=labels,
            zero_division=0,
            output_dict=True,
        ),
    }
    (artifact_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (artifact_dir / "classification_report.txt").write_text(
        classification_report(
            test_targets,
            cnn_predictions,
            labels=list(range(len(labels))),
            target_names=labels,
            zero_division=0,
        ),
        encoding="utf-8",
    )

    matrix = confusion_matrix(
        test_targets, cnn_predictions, labels=list(range(len(labels)))
    )
    figure, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted intent",
        ylabel="True intent",
        title="TextCNN confusion matrix (test set)",
    )
    plt.setp(axis.get_xticklabels(), rotation=55, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    figure.savefig(artifact_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 3.4))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 3.4)
    axis.axis("off")
    boxes = [
        (0.25, 1.2, 1.7, 1.0, "Chinese question\ncharacter IDs"),
        (2.35, 1.2, 1.7, 1.0, "Embedding\n64 dimensions"),
        (4.45, 1.2, 2.0, 1.0, "Conv1D + ReLU\nkernels 2 / 3 / 4"),
        (6.85, 1.2, 1.7, 1.0, "Global max\npooling"),
        (8.95, 1.2, 1.4, 1.0, "Dropout\np = 0.3"),
        (10.7, 1.2, 1.1, 1.0, "15-way\nsoftmax"),
    ]
    for x, y, width, height, label in boxes:
        axis.add_patch(
            plt.Rectangle(
                (x, y), width, height, facecolor="#e8efff",
                edgecolor="#5068c8", linewidth=1.5, joinstyle="round"
            )
        )
        axis.text(
            x + width / 2, y + height / 2, label,
            ha="center", va="center", fontsize=9
        )
    for left, right in zip(boxes, boxes[1:]):
        axis.annotate(
            "", xy=(right[0] - 0.08, 1.7), xytext=(left[0] + left[2] + 0.08, 1.7),
            arrowprops={"arrowstyle": "->", "color": "#56627a", "lw": 1.5}
        )
    axis.text(
        5.45, 0.65, "64 filters per kernel; concatenated pooled feature size = 192",
        ha="center", va="center", fontsize=9, color="#56627a"
    )
    figure.tight_layout()
    figure.savefig(artifact_dir / "model_architecture.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    print("\nTest results")
    print(json.dumps({
        "TextCNN": cnn_metrics,
        "TF-IDF + LogisticRegression": baseline_metrics,
    }, ensure_ascii=False, indent=2))
    print(f"Saved model: {checkpoint_path}")
    print(f"Saved metrics and confusion matrix to: {artifact_dir}")


if __name__ == "__main__":
    train()
