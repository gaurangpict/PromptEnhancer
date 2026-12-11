"""FastAPI app. Run with: uvicorn app.main:app --reload"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.analyzer import analyze
from app.config import Settings, get_settings
from app.enhancer import enhance
from app.files import FileError, UnsupportedFileError, extract_text, safe_name
from app.llm import (
    LLMClient,
    LLMConfigError,
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMUnavailableError,
    NIMClient,
)
from app.schemas import (
    EnhanceRequest,
    EnhanceResponse,
    FileContext,
    FilesResponse,
    QuestionsRequest,
    QuestionsResponse,
    RefFile,
    UploadedFile,
)

STATIC = Path(__file__).parent / "static"

app = FastAPI(
    title="PromptEnhancer",
    version="0.2.0",
    description="Asks a few one-tap questions, then turns a rough prompt into a precise one.",
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@lru_cache
def _nim_client() -> NIMClient:
    return NIMClient(get_settings())


def get_llm() -> LLMClient:
    return _nim_client()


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


@app.middleware("http")
async def _refuse_huge_uploads(request: Request, call_next):
    """Refuse an oversized upload before its body is read; endpoints only run
    after the whole multipart body has been received."""
    if request.url.path == "/api/files":
        settings = app.dependency_overrides.get(get_settings, get_settings)()
        limit = settings.max_files * settings.max_upload_bytes + 100_000  # + form overhead
        try:
            declared = int(request.headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > limit:
            return JSONResponse(status_code=413, content={"detail": "The upload is too large."})
    return await call_next(request)


# --- Input limits -----------------------------------------------------------------------


def _check_prompt(prompt: str, settings: Settings) -> None:
    if len(prompt) > settings.max_prompt_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Prompt is too long ({len(prompt)} characters, "
            f"max {settings.max_prompt_chars}).",
        )


def _check_files(files: list[RefFile], settings: Settings) -> None:
    if len(files) > settings.max_files:
        raise HTTPException(
            status_code=422, detail=f"Too many files ({len(files)}, max {settings.max_files})."
        )
    for f in files:
        if len(f.text) > settings.max_file_chars:
            raise HTTPException(
                status_code=422,
                detail=f"{f.name} is too long ({len(f.text):,} characters, "
                f"max {settings.max_file_chars:,}).",
            )


def _check_context(context: FileContext | None, settings: Settings) -> None:
    # A little room over the agent's own budget, for facts and edits by the client.
    if context and context.chars > 2 * settings.max_excerpt_chars:
        raise HTTPException(status_code=422, detail="The file context is too long.")


# --- Routes -------------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(
        STATIC / "index.html",
        headers={
            # The page only talks to this server and never runs inline code.
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/api/health")
async def health(settings: SettingsDep) -> dict[str, object]:
    return {
        "status": "ok",
        "llm_configured": settings.nvidia_api_key is not None,
        "question_model": settings.question_model,
        "enhance_model": settings.enhance_model,
        "agent_model": settings.agent_model,
        "limits": {
            "max_prompt_chars": settings.max_prompt_chars,
            "max_files": settings.max_files,
            "max_upload_bytes": settings.max_upload_bytes,
        },
    }


@app.post("/api/questions", response_model=QuestionsResponse)
async def questions(req: QuestionsRequest, llm: LLMDep, settings: SettingsDep) -> QuestionsResponse:
    _check_prompt(req.prompt, settings)
    _check_files(req.files, settings)
    analysis = await analyze(req.prompt, llm, settings, files=req.files)
    return analysis.to_response()


@app.post("/api/enhance", response_model=EnhanceResponse)
async def enhance_prompt(
    req: EnhanceRequest, llm: LLMDep, settings: SettingsDep
) -> EnhanceResponse:
    _check_prompt(req.prompt, settings)
    _check_files(req.files, settings)
    _check_context(req.context, settings)
    if len(req.answers) > settings.max_answers:
        raise HTTPException(
            status_code=422, detail=f"Too many answers (max {settings.max_answers})."
        )
    result = await enhance(
        req.prompt,
        req.answers,
        llm,
        settings,
        context=req.context,
        files=req.files,
        include_excerpts=req.include_excerpts,
    )
    return result.to_response()


@app.post("/api/files", response_model=FilesResponse)
async def upload_files(
    files: Annotated[list[UploadFile], File(description="Reference files to read.")],
    settings: SettingsDep,
) -> FilesResponse:
    """Turn uploaded files into plain text. Nothing is stored: send the returned
    files with /api/questions (and /api/enhance)."""
    if len(files) > settings.max_files:
        raise HTTPException(
            status_code=422, detail=f"Too many files ({len(files)}, max {settings.max_files})."
        )
    out = []
    for upload in files:
        name = safe_name(upload.filename)
        data = await upload.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{name} is too large (max {settings.max_upload_bytes // 1_000_000} MB).",
            )
        try:
            text = await run_in_threadpool(extract_text, name, data)
        except UnsupportedFileError as e:
            raise HTTPException(status_code=415, detail=str(e)) from e
        except FileError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        truncated = len(text) > settings.max_file_chars
        text = text[: settings.max_file_chars]
        out.append(
            UploadedFile(
                name=name,
                text=text,
                chars=len(text),
                lines=text.count("\n") + 1,
                truncated=truncated,
            )
        )
    return FilesResponse(files=out)
