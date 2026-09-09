"""Question-granular checkpoint store for expensive, resumable model stages."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

from .exceptions import ArtifactError
from .io import read_json, stable_hash, write_artifact, write_json


class QuestionArtifactStore:
    """Atomically checkpoint one question per file and finalize to canonical JSONL."""

    def __init__(self, root: str | Path, *, stage: str, config: Any) -> None:
        self.root = Path(root)
        self.stage = stage
        self.config = config
        self.config_hash = stable_hash(config)
        self.items_root = self.root / "items"

    def _path(self, question_id: str) -> Path:
        return self.items_root / f"{stable_hash(question_id)[:24]}.json"

    def contains(self, question_id: str) -> bool:
        path = self._path(question_id)
        if not path.exists():
            return False
        try:
            value = read_json(path)
        except Exception:
            return False
        return (
            value.get("question_id") == question_id
            and value.get("stage") == self.stage
            and value.get("config_hash") == self.config_hash
            and value.get("complete") is True
        )

    def put(self, question_id: str, payload: Any) -> None:
        if is_dataclass(payload):
            payload = asdict(payload)
        write_json(
            self._path(question_id),
            {
                "question_id": question_id,
                "stage": self.stage,
                "config_hash": self.config_hash,
                "complete": True,
                "payload": payload,
            },
        )

    def get(self, question_id: str) -> Any:
        path = self._path(question_id)
        if not self.contains(question_id):
            raise ArtifactError(
                f"Checkpoint missing or incompatible for {self.stage}/{question_id}: {path}"
            )
        return read_json(path)["payload"]

    def completed_ids(self, question_ids: Iterable[str]) -> list[str]:
        return [question_id for question_id in question_ids if self.contains(question_id)]

    def finalize(
        self,
        question_ids: list[str],
        *,
        output_name: str = "records.jsonl",
        input_hashes: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        missing = [question_id for question_id in question_ids if not self.contains(question_id)]
        if missing:
            raise ArtifactError(
                f"Cannot finalize {self.stage}: {len(missing)} questions incomplete; "
                f"first={missing[:5]}"
            )
        output_path = self.root / output_name
        records = [self.get(question_id) for question_id in question_ids]
        write_artifact(
            output_path,
            records,
            stage=self.stage,
            config=self.config,
            input_hashes=input_hashes,
            metadata={
                **(metadata or {}),
                "question_count": len(question_ids),
                "question_ids_hash": stable_hash(question_ids),
                "checkpointed": True,
            },
        )
        return output_path

