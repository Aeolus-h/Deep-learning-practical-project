"""Inference service that maps a customer question to an FAQ answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from faqbot.data import encode_question
from faqbot.model import TextCNN


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT / "artifacts" / "textcnn.pt"
UNKNOWN_THRESHOLD = 0.45


class FAQAssistant:
    def __init__(
        self,
        artifact_path: Path = ARTIFACT_PATH,
        faq_path: Path | None = None,
    ) -> None:
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found at {artifact_path}. Run `python train.py` first."
            )
        self.device = torch.device("cpu")
        checkpoint = torch.load(
            artifact_path, map_location=self.device, weights_only=True
        )
        self.vocabulary: dict[str, int] = checkpoint["vocabulary"]
        self.labels: list[str] = checkpoint["labels"]
        self.max_length: int = checkpoint["max_length"]
        self.threshold: float = checkpoint.get("unknown_threshold", UNKNOWN_THRESHOLD)
        self.model = TextCNN(
            vocab_size=len(self.vocabulary),
            num_classes=len(self.labels),
            embedding_dim=checkpoint["embedding_dim"],
            num_filters=checkpoint["num_filters"],
            kernel_sizes=tuple(checkpoint["kernel_sizes"]),
            dropout=checkpoint["dropout"],
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        dataset_path = faq_path or ROOT / "data" / "faq.json"
        with dataset_path.open(encoding="utf-8") as file:
            faqs = json.load(file)
        self.faqs: dict[str, dict[str, Any]] = {
            faq["intent"]: faq for faq in faqs
        }

    def answer(self, question: str) -> dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("Question must not be empty.")
        token_ids = encode_question(
            question, self.vocabulary, max_length=self.max_length
        )
        with torch.inference_mode():
            probabilities = torch.softmax(
                self.model(torch.tensor([token_ids], dtype=torch.long)), dim=1
            )[0]
        top_values, top_indices = torch.topk(
            probabilities, k=min(3, len(self.labels))
        )
        intent = self.labels[top_indices[0].item()]
        confidence = float(top_values[0].item())
        suggestions = [
            {
                "intent": self.faqs[self.labels[index.item()]]["question"],
                "confidence": float(score.item()),
            }
            for score, index in zip(top_values, top_indices)
        ]
        if confidence < self.threshold:
            return {
                "answer": "抱歉，我暂时没能准确理解。你可以换一种说法，或联系人工客服。",
                "intent": None,
                "confidence": confidence,
                "matched": False,
                "suggestions": suggestions,
            }
        return {
            "answer": self.faqs[intent]["answer"],
            "intent": intent,
            "confidence": confidence,
            "matched": True,
            "suggestions": suggestions,
        }
