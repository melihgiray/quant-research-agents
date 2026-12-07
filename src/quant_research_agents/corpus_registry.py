"""Version local evidence by the fingerprint of its validated documents."""

import re
from pathlib import Path

from .artifacts import atomic_binary_output
from .retrieval import EvidenceIndex


class CorpusRegistry:
    def __init__(self, workspace: Path):
        self.root = Path(workspace) / "corpora"

    def register(self, source: Path) -> EvidenceIndex:
        with source.open("rb") as stream:
            data = stream.read(10_000_001)
        index = EvidenceIndex.from_bytes(data)
        path = self.root / f"{index.corpus_sha256}.json"
        if not path.exists():
            with atomic_binary_output(path) as stream:
                stream.write(data)
        return self.load(index.corpus_sha256)

    def load(self, corpus_id: str) -> EvidenceIndex:
        if not re.fullmatch(r"[a-f0-9]{64}", corpus_id):
            raise ValueError("corpus ID must be a 64-character lowercase SHA-256 digest")
        try:
            index = EvidenceIndex.from_file(self.root / f"{corpus_id}.json")
        except FileNotFoundError as exc:
            raise ValueError(f"unknown corpus ID {corpus_id}") from exc
        if index.corpus_sha256 != corpus_id:
            raise ValueError("registered corpus contents differ from their fingerprint")
        return index

    def compare(self, left_id: str, right_id: str) -> dict:
        left = {doc["id"]: doc for doc in self.load(left_id).documents}
        right = {doc["id"]: doc for doc in self.load(right_id).documents}
        changed = {}
        for identifier in sorted(left.keys() & right.keys()):
            fields = [
                key
                for key in ("title", "source_url", "text")
                if left[identifier][key] != right[identifier][key]
            ]
            if fields:
                changed[identifier] = fields
        return {
            "left": left_id,
            "right": right_id,
            "added": sorted(right.keys() - left.keys()),
            "removed": sorted(left.keys() - right.keys()),
            "changed_fields": changed,
            "unchanged_count": len(left.keys() & right.keys()) - len(changed),
        }

    def list(self) -> list[dict]:
        return [self.load(path.stem).describe() for path in sorted(self.root.glob("*.json"))]
