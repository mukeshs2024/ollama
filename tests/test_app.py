from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def fake_embed(*, model, input):
    inputs = [input] if isinstance(input, str) else input
    return {"embeddings": [[1.0, 0.0] if "rajasthan royals" in text.lower()
                           or "first ipl" in text.lower() else [0.0, 1.0]
                           for text in inputs]}


def test_dataset_exists():
    facts = (ROOT / "cricket-facts.txt").read_text(encoding="utf-8").splitlines()
    assert len([line for line in facts if line.strip()]) >= 100
    assert any("rajasthan royals" in line.lower() for line in facts)


def test_homepage_and_mocked_chat():
    with patch("ollama.embed", side_effect=fake_embed) as embed, patch(
        "ollama.chat", return_value=iter([
            {"message": {"content": "Rajasthan Royals "}},
            {"message": {"content": "won the first IPL in 2008."}},
        ])
    ) as chat:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        assert not app.exception
        assert len(app.chat_input) == 1
        assert len(app.session_state["messages"]) == 0
        app.chat_input[0].set_value("Who won the first IPL?").run()
        assert not app.exception
        assert not app.error
        assert embed.called and chat.called
        messages = app.session_state["messages"]
        assert len(messages) == 2
        assert "Rajasthan Royals" in messages[-1]["content"]
        assert messages[-1]["facts"]
        system = chat.call_args.kwargs["messages"][0]["content"]
        assert "pretrained cricket knowledge" in system
        assert "Rajasthan Royals" in system
        next(button for button in app.button if button.label == "+ New chat").click().run()
        assert not app.exception
        assert not app.session_state["messages"]
