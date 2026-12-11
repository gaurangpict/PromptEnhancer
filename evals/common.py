"""Helpers shared by the eval runners."""

import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import Settings
from app.schemas import RefFile

HERE = Path(__file__).parent
FILES = HERE / "files"
RESULTS = HERE / "results"


def load_jsonl(path: Path, only: set[str] | None = None) -> list[dict[str, Any]]:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [c for c in cases if not only or c["id"] in only]


def load_files(names: list[str]) -> list[RefFile]:
    """Reference files for a case, from evals/files/."""
    return [RefFile(name=n, text=(FILES / n).read_text(encoding="utf-8")) for n in names]


def mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(statistics.mean(present), 2) if present else None


def fmt(v: Any) -> str:
    return "-" if v is None else str(v)


def save_results(
    tag: str,
    settings: Settings,
    fields: set[str],
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    prefix: str = "",
) -> Path:
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{prefix}{tag}.json"
    out.write_text(
        json.dumps(
            {
                "tag": tag,
                "time": datetime.now(UTC).isoformat(timespec="seconds"),
                "settings": settings.model_dump(include=fields),
                "summary": summary,
                "cases": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return out
