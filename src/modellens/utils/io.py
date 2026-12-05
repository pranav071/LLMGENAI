from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _default(o: Any) -> Any:
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    if isinstance(o, BaseModel):
        return o.model_dump(mode="json")
    if hasattr(o, "item"):  # numpy scalar
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: invalid JSON ({e})") from e
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict | BaseModel], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as fh:
        for r in rows:
            if isinstance(r, BaseModel):
                r = r.model_dump(mode="json")
            fh.write(json.dumps(r, default=_default, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_models(path: str | Path, model: type[T]) -> list[T]:
    return [model.model_validate(r) for r in read_jsonl(path)]


def write_models(path: str | Path, items: Iterable[BaseModel]) -> int:
    return write_jsonl(path, items)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_default, ensure_ascii=False)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def to_parquet(rows: list[dict | BaseModel], path: str | Path) -> None:
    """Parquet copy for analysis notebooks; nested fields are JSON-encoded."""
    recs = [r.model_dump(mode="json") if isinstance(r, BaseModel) else r for r in rows]
    df = pd.DataFrame(recs)
    for c in df.columns:
        if df[c].map(lambda x: isinstance(x, (list, dict))).any():
            df[c] = df[c].map(lambda x: json.dumps(x, default=_default) if isinstance(x, (list, dict)) else x)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
