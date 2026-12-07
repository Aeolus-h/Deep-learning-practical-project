from __future__ import annotations

import unittest

import torch

from app import create_app
from faqbot.data import load_faqs, make_examples, split_examples
from faqbot.model import TextCNN


class DatasetTests(unittest.TestCase):
    def test_dataset_has_non_overlapping_stratified_splits(self) -> None:
        examples = make_examples(load_faqs())
        train, validation, test = split_examples(examples)
        self.assertEqual(len(train) + len(validation) + len(test), len(examples))
        self.assertFalse(set(train) & set(validation))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(validation) & set(test))
        self.assertEqual(
            {label for _, label in train},
            {label for _, label in validation},
        )
        self.assertEqual(
            {label for _, label in train},
            {label for _, label in test},
        )


class ModelTests(unittest.TestCase):
    def test_textcnn_returns_one_logit_per_intent(self) -> None:
        model = TextCNN(vocab_size=50, num_classes=4)
        result = model(torch.randint(0, 50, (3, 64)))
        self.assertEqual(tuple(result.shape), (3, 4))


class WebAppTests(unittest.TestCase):
    def test_ask_endpoint_validates_payload_and_returns_answer(self) -> None:
        class FakeAssistant:
            def answer(self, question: str) -> dict[str, object]:
                return {
                    "answer": f"已收到：{question}",
                    "intent": "test",
                    "confidence": 0.9,
                    "matched": True,
                    "suggestions": [],
                }

        client = create_app(FakeAssistant()).test_client()
        invalid = client.post("/api/ask", json={"question": "  "})
        valid = client.post("/api/ask", json={"question": "怎么退货"})

        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(valid.status_code, 200)
        self.assertEqual(valid.get_json()["answer"], "已收到：怎么退货")


if __name__ == "__main__":
    unittest.main()
