import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.llm import LLMConfigError, LLMRateLimitError, LLMUnavailableError
from app.main import app, get_llm
from tests.fakes import FakeLLM, analysis, gap
from tests.samples import make_pdf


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
    assert [a["id"] for a in body["assumptions"]] == ["length", "no_filler"]
    assert body["context"] is None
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


def test_questions_with_files_return_the_context(client):
    use_llm(FakeLLM(analysis(task_type="analysis")))
    resp = client.post(
        "/api/questions",
        json={"prompt": "analyze my sales", "files": [{"name": "s.csv", "text": "a,b\n1,2"}]},
    )
    assert resp.status_code == 200
    excerpt = resp.json()["context"]["excerpts"][0]
    assert excerpt == {"file": "s.csv", "start_line": 1, "end_line": 2, "text": "a,b\n1,2"}


def test_too_many_files_are_rejected(client, settings):
    settings.max_files = 1
    use_llm(FakeLLM())
    files = [{"name": "a.txt", "text": "a"}, {"name": "b.txt", "text": "b"}]
    resp = client.post("/api/questions", json={"prompt": "hi", "files": files})
    assert resp.status_code == 422
    assert "Too many files" in resp.json()["detail"]


# --- /api/enhance ------------------------------------------------------------------


def test_enhance_returns_the_prompt(client):
    llm = FakeLLM("<enhanced_prompt>Write a formal email to my boss.</enhanced_prompt>")
    use_llm(llm)
    resp = client.post(
        "/api/enhance",
        json={
            "prompt": "email my boss",
            "answers": [
                {"id": "tone", "question": "Casual?", "effect": "Use a formal tone."},
                {"id": "cc", "question": "CC the team?", "effect": None},
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "prompt": "Write a formal email to my boss.",
        "method": "rewrite",
        "attach": [],
    }
    assert "<left_open>\n- CC the team?" in llm.calls[0]["messages"][-1]["content"]


def test_enhance_with_context_from_questions(client):
    use_llm(FakeLLM("<enhanced_prompt>Find the best month in s.csv.</enhanced_prompt>"))
    context = {
        "facts": [],
        "excerpts": [{"file": "s.csv", "start_line": 1, "end_line": 1, "text": "a,b"}],
    }
    resp = client.post("/api/enhance", json={"prompt": "analyze", "context": context})
    assert resp.json()["prompt"].endswith("s.csv (lines 1-1):\n```\na,b\n```")


def test_enhance_rejects_an_oversized_context(client, settings):
    settings.max_excerpt_chars = 10
    use_llm(FakeLLM())
    context = {"excerpts": [{"file": "a", "start_line": 1, "end_line": 1, "text": "x" * 21}]}
    resp = client.post("/api/enhance", json={"prompt": "hi", "context": context})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "  "},
        {"prompt": "x" * 51},
        {"prompt": "hi", "answers": [{"id": "a", "question": "q", "effect": 1}]},
        {"prompt": "hi", "answers": [{"id": "a"}]},
    ],
)
def test_enhance_rejects_bad_input(client, body):
    use_llm(FakeLLM())
    assert client.post("/api/enhance", json=body).status_code == 422


def test_enhance_rejects_too_many_answers(client, settings):
    settings.max_answers = 1
    use_llm(FakeLLM())
    answers = [{"id": f"a{i}", "question": "q", "effect": "e"} for i in range(2)]
    resp = client.post("/api/enhance", json={"prompt": "hi", "answers": answers})
    assert resp.status_code == 422


def test_enhance_llm_errors_become_http_errors(client):
    use_llm(FakeLLM(LLMRateLimitError("slow down")))
    resp = client.post("/api/enhance", json={"prompt": "hi"})
    assert resp.status_code == 429


# --- /api/files ---------------------------------------------------------------------


def test_upload_text_and_pdf(client):
    resp = client.post(
        "/api/files",
        files=[
            ("files", ("notes.txt", b"line one\r\nline two", "text/plain")),
            ("files", ("../cv.pdf", make_pdf(["Jane Doe"]), "application/pdf")),
        ],
    )
    assert resp.status_code == 200
    notes, cv = resp.json()["files"]
    assert notes == {
        "name": "notes.txt",
        "text": "line one\nline two",
        "chars": 17,
        "lines": 2,
        "truncated": False,
    }
    assert cv["name"] == "cv.pdf"
    assert "Jane Doe" in cv["text"]


def test_upload_cuts_long_text(client, settings):
    settings.max_file_chars = 5
    resp = client.post("/api/files", files=[("files", ("a.txt", b"0123456789", "text/plain"))])
    (f,) = resp.json()["files"]
    assert (f["text"], f["truncated"]) == ("01234", True)


@pytest.mark.parametrize(
    ("upload", "status", "message"),
    [
        (("img.png", b"\x89PNG\x00\x00", "image/png"), 415, "not a text file"),
        (("empty.txt", b"   ", "text/plain"), 422, "No text"),
        (("big.txt", b"x" * 101, "text/plain"), 413, "too large"),
    ],
)
def test_upload_errors(client, settings, upload, status, message):
    settings.max_upload_bytes = 100
    resp = client.post("/api/files", files=[("files", upload)])
    assert resp.status_code == status
    assert message in resp.json()["detail"]


def test_huge_upload_is_refused_before_reading_it(client, settings):
    settings.max_files, settings.max_upload_bytes = 1, 10
    big = b"x" * 200_000
    resp = client.post("/api/files", files=[("files", ("a.txt", big, "text/plain"))])
    assert resp.status_code == 413
    assert resp.json() == {"detail": "The upload is too large."}


def test_upload_too_many_files(client, settings):
    settings.max_files = 1
    files = [("files", (f"{i}.txt", b"x", "text/plain")) for i in range(2)]
    assert client.post("/api/files", files=files).status_code == 422


# --- the web page -------------------------------------------------------------------


def test_web_page_is_served_with_a_strict_policy(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "default-src 'self'" in resp.headers["content-security-policy"]
    assert "<html" in resp.text.lower()


@pytest.mark.parametrize("asset", ["app.js", "style.css"])
def test_web_assets_are_served(client, asset):
    assert client.get(f"/static/{asset}").status_code == 200
