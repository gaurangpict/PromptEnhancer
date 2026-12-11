import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.llm import LLMConfigError, LLMRateLimitError, LLMUnavailableError
from app.main import app, get_llm
from tests.fakes import FakeLLM, analysis, gap


@pytest.fixture
def settings() -> Settings:
    return Settings(nvidia_api_key="nvapi-test", max_prompt_chars=50, _env_file=None)


@pytest.fixture
def client(settings):
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_llm(llm) -> None:
    app.dependency_overrides[get_llm] = lambda: llm


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is True


def test_questions_returns_questions_and_assumptions(client):
    use_llm(
        FakeLLM(
            analysis(
                gap("leave_type", impact=5, confidence=2),
                gap("length", impact=3, confidence=5),
                known=["recipient: boss"],
            )
        )
    )
    resp = client.post("/api/questions", json={"prompt": "email my boss about leave"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["task_type"] == "writing"
    assert [q["id"] for q in body["questions"]] == ["leave_type"]
    assert [a["id"] for a in body["assumptions"]] == ["length"]
    assert body["questions"][0]["options"][0]["effect"]


@pytest.mark.parametrize("prompt", ["", "   "])
def test_blank_prompt_is_rejected(client, prompt):
    use_llm(FakeLLM())
    assert client.post("/api/questions", json={"prompt": prompt}).status_code == 422


def test_too_long_prompt_is_rejected_before_calling_the_model(client):
    llm = FakeLLM()
    use_llm(llm)
    resp = client.post("/api/questions", json={"prompt": "x" * 51})
    assert resp.status_code == 422
    assert "too long" in resp.json()["detail"]
    assert llm.calls == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (LLMRateLimitError("slow down"), 429),
        (LLMUnavailableError("down"), 503),
        (LLMConfigError("no key"), 500),
    ],
)
def test_llm_errors_become_friendly_http_errors(client, error, status):
    use_llm(FakeLLM(error))
    resp = client.post("/api/questions", json={"prompt": "hello"})
    assert resp.status_code == status
    assert resp.json() == {"detail": str(error)}


def test_missing_api_key_gives_a_clear_error(client, monkeypatch, tmp_path):
    from app.main import _nim_client

    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    get_settings.cache_clear()
    _nim_client.cache_clear()

    resp = client.post("/api/questions", json={"prompt": "hello"})
    assert resp.status_code == 500
    assert "NVIDIA_API_KEY" in resp.json()["detail"]
    get_settings.cache_clear()


def test_unusable_model_output_is_a_502(client):
    use_llm(FakeLLM("garbage", "more garbage"))
    resp = client.post("/api/questions", json={"prompt": "hello"})
    assert resp.status_code == 502


# --- web page --------------------------------------------------------------------


def test_index_serves_the_web_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "/static/app.js" in resp.text


@pytest.mark.parametrize("path", ["/static/app.js", "/static/app.css"])
def test_static_files_are_served(client, path):
    assert client.get(path).status_code == 200


def test_health_reports_limits_and_models(client, settings):
    body = client.get("/api/health").json()
    assert body["max_prompt_chars"] == settings.max_prompt_chars
    assert body["enhance_model"] == settings.question_model


# --- /api/enhance ------------------------------------------------------------------


def _decisions():
    return [gap("tone", 4, 2), gap("length", 3, 5)]


def test_enhance_quick_mode(client):
    llm = FakeLLM()
    use_llm(llm)
    resp = client.post(
        "/api/enhance",
        json={
            "prompt": "email my boss",
            "decisions": _decisions(),
            "answers": {"tone": 1, "length": None},
            "mode": "quick",
            "layout": "sections",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enhanced"] == "## Task\nemail my boss\n\n## Requirements\n- Do not include tone."
    assert body["left_open"] == ["Include length?"]
    assert [a["source"] for a in body["applied"]] == ["answer"]
    assert llm.calls == []


def test_enhance_quick_mode_works_without_an_api_key(client, settings):
    settings.nvidia_api_key = None
    resp = client.post("/api/enhance", json={"prompt": "email my boss", "mode": "quick"})
    assert resp.status_code == 200
    assert resp.json()["enhanced"] == "email my boss"


def test_enhance_rewrite_mode(client):
    use_llm(FakeLLM({"prompt": "Write an email to my boss. Include tone. Include length."}))
    resp = client.post("/api/enhance", json={"prompt": "email my boss", "decisions": _decisions()})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "rewrite"
    assert body["layout"] == "paragraph"
    assert body["restored"] == []
    assert body["enhanced_words"] == 10


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": "  "},
        {"prompt": "x", "answers": {"nope": 0}},
        {"prompt": "x", "decisions": [gap("tone", 4, 2)], "answers": {"tone": 7}},
        {"prompt": "x", "mode": "magic"},
        {"prompt": "x", "layout": "yaml"},
        {"prompt": "x" * 51, "mode": "quick"},
    ],
)
def test_enhance_rejects_bad_requests(client, payload):
    use_llm(FakeLLM())
    assert client.post("/api/enhance", json=payload).status_code == 422


def test_enhance_limits_the_number_of_decisions(client, settings):
    settings.max_decisions = 1
    resp = client.post(
        "/api/enhance", json={"prompt": "x", "decisions": _decisions(), "mode": "quick"}
    )
    assert resp.status_code == 422
    assert "Too many decisions" in resp.json()["detail"]


def test_enhance_llm_errors_are_friendly(client):
    use_llm(FakeLLM(LLMRateLimitError("slow down")))
    resp = client.post("/api/enhance", json={"prompt": "hello"})
    assert resp.status_code == 429
    assert resp.json() == {"detail": "slow down"}
