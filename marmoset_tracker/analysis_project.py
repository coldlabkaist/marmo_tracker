from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from uuid import uuid4


PROJECT_VERSION = 1


@dataclass
class ProjectPair:
    id: str
    name: str
    side_path: str
    top_path: str
    condition: str = ""
    subject: str = ""
    subject_green: str = ""
    csv_path: str = ""
    settings: dict | None = None
    result_settings: dict | None = None
    result_provenance: str = "generated"
    subject_yellow: str = ""


@dataclass
class AnalysisProject:
    path: Path
    name: str
    pairs: list[ProjectPair] = field(default_factory=list)
    bundled: bool = False
    _temp: tempfile.TemporaryDirectory | None = field(default=None, init=False, repr=False)

    @classmethod
    def create(cls, path: Path, name: str) -> AnalysisProject:
        path = Path(path).resolve()
        if path.exists():
            raise FileExistsError(f"Project already exists: {path}")
        if not name.strip():
            raise ValueError("Project name is required")
        project = cls(path=path, name=name.strip())
        if path.suffix.lower() != ".json":
            project.bundled = True
            # Exclusive creation prevents SQLite from opening an existing file.
            with path.open("xb"):
                pass
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE project (id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT NOT NULL)")
                db.execute("CREATE TABLE assets (pair_id TEXT NOT NULL, kind TEXT NOT NULL, chunk INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY(pair_id, kind, chunk))")
                db.execute("INSERT INTO project (id, data) VALUES (1, ?)", (json.dumps(project._payload(), ensure_ascii=False),))
            return project
        # Exclusive creation avoids replacing an existing project by mistake.
        with path.open("x", encoding="utf-8") as output:
            json.dump(project._payload(), output, ensure_ascii=False, indent=2)
        return project

    @classmethod
    def load(cls, path: Path) -> AnalysisProject:
        path = Path(path).resolve()
        with path.open("rb") as stream:
            bundled = stream.read(16) == b"SQLite format 3\x00"
        if bundled:
            try:
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                    row = db.execute("SELECT data FROM project WHERE id = 1").fetchone()
                if row is None:
                    raise ValueError("Project metadata is missing")
                data = json.loads(row[0])
            except sqlite3.Error as exc:
                raise ValueError(f"Invalid project file: {exc}") from exc
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != PROJECT_VERSION:
            raise ValueError("Unsupported or invalid project file")
        name = data.get("name")
        records = data.get("pairs")
        if not isinstance(name, str) or not name.strip() or not isinstance(records, list):
            raise ValueError("Invalid project name or pair list")
        pairs = []
        ids = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Invalid video pair")
            fields = ("id", "name", "side_path", "top_path", "condition", "subject", "csv_path")
            if any(not isinstance(record.get(key), str) for key in fields):
                raise ValueError("Invalid video pair fields")
            settings = record.get("settings")
            if settings is not None and not isinstance(settings, dict):
                raise ValueError("Invalid video pair settings")
            result_settings = record.get("result_settings")
            if result_settings is not None and not isinstance(result_settings, dict):
                raise ValueError("Invalid result settings")
            subject_green = record.get("subject_green", "")
            if not isinstance(subject_green, str):
                raise ValueError("Invalid green subject ID")
            subject_yellow = record.get("subject_yellow", "")
            if not isinstance(subject_yellow, str):
                raise ValueError("Invalid yellow subject ID")
            provenance = record.get("result_provenance", "generated")
            if provenance not in {"generated", "imported_unverified"}:
                raise ValueError("Invalid result provenance")
            pair = ProjectPair(**{key: record[key] for key in fields}, subject_green=subject_green, subject_yellow=subject_yellow, settings=settings, result_settings=result_settings, result_provenance=provenance)
            if not pair.id or pair.id in ids or not pair.name or not pair.side_path or not pair.top_path:
                raise ValueError("Missing or duplicate video pair information")
            if bundled and (not pair.id.isalnum() or len(pair.id) > 128):
                raise ValueError("Invalid embedded pair ID")
            if not bundled and (not Path(pair.side_path).is_absolute() or not Path(pair.top_path).is_absolute()):
                raise ValueError("Video paths must be absolute")
            ids.add(pair.id)
            pairs.append(pair)
        project = cls(path=path, name=name, pairs=pairs, bundled=bundled)
        for pair in pairs:
            project.csv_file(pair)
        return project

    def save(self) -> None:
        if self.bundled:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("UPDATE project SET data = ? WHERE id = 1", (json.dumps(self._payload(), ensure_ascii=False),))
            return
        self.path.write_text(json.dumps(self._payload(), ensure_ascii=False, indent=2), encoding="utf-8")

    def add_pair(
        self,
        side_path: Path,
        top_path: Path,
        condition: str = "",
        subject: str = "",
        name: str = "",
    ) -> ProjectPair:
        side, top = Path(side_path).resolve(), Path(top_path).resolve()
        if not side.is_file() or not top.is_file():
            raise ValueError("Both video files must exist")
        if side == top:
            raise ValueError("SIDE and TOP must be different files")
        pair_id = uuid4().hex
        pair = ProjectPair(
            id=pair_id,
            name=name.strip() or f"{side.stem} / {top.stem}",
            side_path=side.name if self.bundled else str(side),
            top_path=top.name if self.bundled else str(top),
            condition=condition.strip(),
            subject=subject.strip(),
            csv_path=f"tracks/{pair_id}.csv",
        )
        if self.bundled:
            # Both videos and metadata are committed together or not at all.
            with closing(sqlite3.connect(self.path)) as db, db:
                for kind, source in (("side", side), ("top", top)):
                    self._write_chunks(db, pair.id, kind, source)
                payload = self._payload()
                payload["pairs"].append(asdict(pair))
                db.execute("UPDATE project SET data = ? WHERE id = 1", (json.dumps(payload, ensure_ascii=False),))
        self.pairs.append(pair)
        return pair

    def remove_pair(self, pair: ProjectPair) -> None:
        """Remove a pair from the project, leaving external source files untouched."""
        if pair not in self.pairs:
            raise ValueError("Video pair is not in the project")
        if self.bundled:
            # Delete the embedded videos, CSV and metadata atomically. Refuse
            # to overwrite metadata changed by another project instance.
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT data FROM project WHERE id = 1").fetchone()
                if row is None:
                    raise ValueError("Project metadata is missing")
                payload = json.loads(row[0])
                self._verify_project_payload(payload)
                record = self._pair_record(payload, pair.id)
                payload["pairs"].remove(record)
                db.execute("DELETE FROM assets WHERE pair_id = ?", (pair.id,))
                db.execute("UPDATE project SET data = ? WHERE id = 1", (json.dumps(payload, ensure_ascii=False),))
        else:
            # Legacy JSON projects refer to external files: remove only the
            # project entry, never the linked videos or track CSV.
            before = self._file_identity(self.path.stat())
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            self._verify_project_payload(payload)
            payload["pairs"].remove(self._pair_record(payload, pair.id))
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                                 prefix=".marmo_delete_", suffix=".tmp", delete=False) as output:
                    temporary = Path(output.name)
                    json.dump(payload, output, ensure_ascii=False, indent=2)
                if self._file_identity(self.path.stat()) != before:
                    raise ValueError("Project metadata changed on disk; reopen the project before removing the pair")
                os.replace(temporary, self.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        self.pairs.remove(pair)

    def csv_file(self, pair: ProjectPair) -> Path:
        relative = Path(pair.csv_path)
        if not pair.csv_path or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Track CSV must be inside the project folder")
        root = self.analysis_dir
        output = (root / relative).resolve()
        if root not in output.parents:
            raise ValueError("Track CSV must be inside the project folder")
        if self.bundled and not output.exists() and self.has_csv(pair):
            self._extract(pair.id, "csv", output)
        return output

    @property
    def analysis_dir(self) -> Path:
        if not self.bundled:
            return self.path.parent
        if self._temp is None:
            self._temp = tempfile.TemporaryDirectory(prefix="marmo_project_")
        return Path(self._temp.name).resolve()

    def video_file(self, pair: ProjectPair, view: str) -> Path:
        if view not in {"side", "top"}:
            raise ValueError("Invalid video view")
        source = Path(pair.side_path if view == "side" else pair.top_path)
        if not self.bundled:
            return source
        # Preserve the extension so video decoders can identify the container.
        suffix = source.suffix if source.suffix and len(source.suffix) <= 12 else ".mp4"
        target = self.analysis_dir / "videos" / pair.id / f"{view}{suffix}"
        if not target.exists():
            self._extract(pair.id, view, target)
        return target

    def has_csv(self, pair: ProjectPair) -> bool:
        if not self.bundled:
            relative = Path(pair.csv_path)
            if not pair.csv_path or relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Track CSV must be inside the project folder")
            return (self.path.parent / relative).is_file()
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute("SELECT 1 FROM assets WHERE pair_id = ? AND kind = 'csv' LIMIT 1", (pair.id,)).fetchone() is not None

    def result_fingerprint(self, pair: ProjectPair) -> str:
        """Fingerprint all on-disk metadata and the selected CSV without extracting assets."""
        if not isinstance(pair.id, str) or not pair.id:
            raise ValueError("Invalid project pair")
        if self.bundled:
            with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                return self._fingerprint_sqlite(db, pair.id, expected_project=self, expected_pair=pair)

        project_before = self._file_identity(self.path.stat())
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self._verify_project_payload(payload)
        record = self._pair_record(payload, pair.id)
        self._verify_pair_record(record, pair)
        relative = Path(record.get("csv_path") or "")
        if not record.get("csv_path") or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Track CSV must be inside the project folder")
        root = self.path.parent.resolve()
        source = (root / relative).resolve()
        if root not in source.parents:
            raise ValueError("Track CSV must be inside the project folder")
        before = self._file_identity(source.stat())
        digest = self._payload_digest(payload)
        length = 0
        with source.open("rb") as stream:
            if self._file_identity(os.fstat(stream.fileno())) != before:
                raise ValueError("Track CSV changed while being read")
            while True:
                block = stream.read(4 * 1024 * 1024)
                if not block:
                    break
                digest.update(block)
                length += len(block)
            if self._file_identity(os.fstat(stream.fileno())) != before:
                raise ValueError("Track CSV changed while being read")
        if not length:
            raise ValueError("Track CSV is empty")
        if self._file_identity(source.stat()) != before or self._file_identity(self.path.stat()) != project_before:
            raise ValueError("Project or track CSV changed while being read")
        return digest.hexdigest()

    @staticmethod
    def _file_identity(stat) -> tuple:
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    @staticmethod
    def _pair_record(payload, pair_id: str) -> dict:
        if not isinstance(payload, dict) or payload.get("version") != PROJECT_VERSION or not isinstance(payload.get("pairs"), list):
            raise ValueError("Invalid project metadata")
        records = [record for record in payload["pairs"] if isinstance(record, dict) and record.get("id") == pair_id]
        if len(records) != 1:
            raise ValueError("Project pair is missing or duplicated")
        return records[0]

    @staticmethod
    def _payload_digest(payload: dict):
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest = hashlib.sha256()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        return digest

    @staticmethod
    def _verify_pair_record(record: dict, pair: ProjectPair) -> None:
        defaults = {"condition": "", "subject": "", "subject_green": "", "subject_yellow": "", "csv_path": "",
                    "settings": None, "result_settings": None, "result_provenance": "generated"}
        normalized = {**defaults, **record}
        if normalized != asdict(pair):
            raise ValueError("Project pair metadata changed on disk; reopen the project before resuming")

    def _verify_project_payload(self, payload) -> None:
        if (not isinstance(payload, dict) or set(payload) != {"version", "name", "pairs"}
                or payload.get("version") != PROJECT_VERSION or payload.get("name") != self.name
                or not isinstance(payload.get("pairs"), list) or len(payload["pairs"]) != len(self.pairs)):
            raise ValueError("Project metadata changed on disk; reopen the project before resuming")
        for record, pair in zip(payload["pairs"], self.pairs):
            if not isinstance(record, dict):
                raise ValueError("Invalid project pair metadata")
            self._verify_pair_record(record, pair)

    @classmethod
    def _fingerprint_sqlite(cls, db, pair_id: str, expected_project: AnalysisProject | None = None,
                            expected_pair: ProjectPair | None = None) -> str:
        row = db.execute("SELECT data FROM project WHERE id = 1").fetchone()
        if row is None:
            raise ValueError("Project metadata is missing")
        payload = json.loads(row[0])
        if expected_project is not None:
            expected_project._verify_project_payload(payload)
        record = cls._pair_record(payload, pair_id)
        if expected_pair is not None:
            cls._verify_pair_record(record, expected_pair)
        digest = cls._payload_digest(payload)
        count = 0
        for chunk, data in db.execute("SELECT chunk, data FROM assets WHERE pair_id = ? AND kind = 'csv' ORDER BY chunk", (pair_id,)):
            if chunk != count or not isinstance(data, bytes) or not data:
                raise ValueError("Track CSV chunks are invalid or missing")
            digest.update(data)
            count += 1
        if not count:
            raise ValueError("Track CSV is missing")
        return digest.hexdigest()

    def store_csv(self, pair: ProjectPair, path: Path, expected_fingerprint: str | None = None) -> None:
        if not self.bundled:
            if expected_fingerprint is not None:
                raise ValueError("Atomic compare-and-swap is not available for JSON projects")
            if Path(path).resolve() != self.csv_file(pair):
                raise ValueError("Use the project's CSV path")
            return
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if expected_fingerprint is not None:
                if self._fingerprint_sqlite(db, pair.id) != expected_fingerprint:
                    raise ValueError("Project result changed while tracking; the existing CSV was not replaced")
                payload_row = db.execute("SELECT data FROM project WHERE id = 1").fetchone()
                payload = json.loads(payload_row[0])
                record = self._pair_record(payload, pair.id)
                index = payload["pairs"].index(record)
                payload["pairs"][index] = asdict(pair)
            else:
                payload = self._payload()
            db.execute("DELETE FROM assets WHERE pair_id = ? AND kind = 'csv'", (pair.id,))
            self._write_chunks(db, pair.id, "csv", Path(path))
            db.execute("UPDATE project SET data = ? WHERE id = 1", (json.dumps(payload, ensure_ascii=False),))

    @staticmethod
    def _write_chunks(db: sqlite3.Connection, pair_id: str, kind: str, source: Path) -> None:
        with source.open("rb") as stream:
            index = 0
            while True:
                data = stream.read(4 * 1024 * 1024)
                if not data:
                    break
                db.execute("INSERT INTO assets (pair_id, kind, chunk, data) VALUES (?, ?, ?, ?)", (pair_id, kind, index, data))
                index += 1
            if not index:
                raise ValueError(f"Cannot embed empty file: {source}")

    def _extract(self, pair_id: str, kind: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        staging = destination.with_name(destination.name + "." + uuid4().hex + ".building")
        try:
            with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db, staging.open("xb") as output:
                cursor = db.execute("SELECT chunk, data FROM assets WHERE pair_id = ? AND kind = ? ORDER BY chunk", (pair_id, kind))
                for chunk, data in cursor:
                    if chunk != count:
                        raise ValueError(f"Missing embedded {kind} chunk for pair {pair_id}")
                    output.write(data)
                    count += 1
            if not count:
                raise ValueError(f"Missing embedded {kind} for pair {pair_id}")
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)

    def close(self) -> None:
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def _payload(self) -> dict:
        return {"version": PROJECT_VERSION, "name": self.name, "pairs": [asdict(pair) for pair in self.pairs]}
