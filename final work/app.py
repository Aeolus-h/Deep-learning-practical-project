"""Run the local FAQ web demo with `python app.py`."""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify, render_template, request

from faqbot.service import FAQAssistant


def create_app(assistant: Any | None = None) -> Flask:
    app = Flask(__name__)
    bot = assistant

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.post("/api/ask")
    def ask() -> Any:
        nonlocal bot
        payload = request.get_json()
        if not isinstance(payload, dict) or not isinstance(payload.get("question"), str):
            return jsonify({"error": "请求中需要包含字符串 question。"}), 400
        question = payload["question"].strip()
        if not question:
            return jsonify({"error": "请输入你的问题。"}), 400
        if bot is None:
            bot = FAQAssistant()
        return jsonify(bot.answer(question))

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
