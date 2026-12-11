"""FastAPI app. Run with: uvicorn app.main:app --reload"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.analyzer import analyze
from app.config import Settings, get_settings
from app.enhancer import enhance
from app.llm import (
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
    NIMClient,
)
from app.schemas import EnhanceRequest, EnhanceResponse, QuestionsRequest, QuestionsResponse

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="PromptEnhancer",
    version="0.2.0",
    description="Asks a few one-tap questions, then turns a rough prompt into a precise one.",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@lru_cache
def _nim_client() -> NIMClient:
    return NIMClient(get_settings())


class _UnconfiguredLLM:
    """Stands in when the server has no API key, so endpoints that may not need
    the model (quick enhance) still work, and the others fail with a clear message."""

    def __init__(self, error: LLMConfigError) -> None:
        self._error = error

    async def chat(self, *args: object, **kwargs: object) -> LLMResponse:
        raise self._error


def get_llm() -> LLMClient:
    try:
        return _nim_client()
    except LLMConfigError as e:
        return _UnconfiguredLLM(e)


SettingsDep = Annotated[Settings, Depends(get_settings)]
LLMDep = Annotated[LLMClient, Depends(get_llm)]

_STATUS_FOR_ERROR: dict[type[LLMError], int] = {
    LLMConfigError: 500,
    LLMRateLimitError: 429,
    LLMUnavailableError: 503,
    LLMOutputError: 502,
}


@app.exception_handler(LLMError)
async def _llm_error(_: Request, exc: LLMError) -> JSONResponse:
    status = next((s for cls, s in _STATUS_FOR_ERROR.items() if isinstance(exc, cls)), 500)
    return JSONResponse(status_code=status, content={"detail": str(exc)})


def _check_length(prompt: str, settings: Settings) -> None:
    if len(prompt) > settings.max_prompt_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Prompt is too long ({len(prompt)} characters, "
            f"max {settings.max_prompt_chars}).",
        )


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health(settings: SettingsDep) -> dict[str, object]:
    return {
        "status": "ok",
        "llm_configured": settings.nvidia_api_key is not None,
        "question_model": settings.question_model,
        "enhance_model": settings.writer_model,
        "max_prompt_chars": settings.max_prompt_chars,
    }


@app.post("/api/questions", response_model=QuestionsResponse)
async def questions(req: QuestionsRequest, llm: LLMDep, settings: SettingsDep) -> QuestionsResponse:
    _check_length(req.prompt, settings)
    analysis = await analyze(req.prompt, llm, settings)
    return analysis.to_response()


@app.post("/api/enhance", response_model=EnhanceResponse)
async def enhance_prompt(
    req: EnhanceRequest, llm: LLMDep, settings: SettingsDep
) -> EnhanceResponse:
    _check_length(req.prompt, settings)
    if len(req.decisions) > settings.max_decisions:
        raise HTTPException(
            status_code=422,
            detail=f"Too many decisions ({len(req.decisions)}, max {settings.max_decisions}).",
        )
    result = await enhance(req, llm, settings)
    return result.response
