"""
database.py — SQLite FTS5 Library Index & Lossless RIFF INFO / BWF Metadata Writer

Provides:
1. `SFXDatabase`: Portable SQLite + FTS5 database stored at `<library_root>/sfx_library.db`.
   Stores relative paths so the entire library can be moved or mounted on any NAS drive letter.
2. `write_wav_metadata`: Losslessly injects or updates RIFF `LIST/INFO` and BWF `bext`
   metadata chunks in a `.wav` file without touching the `fmt ` or `data` (PCM) chunks.
3. Audio file inspection helpers (`compute_sha256`, `get_wav_info`).
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import sqlite3
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import soundfile as sf


DB_FILENAME = "sfx_library.db"


@dataclass
class SoundRecord:
    """Represents a single indexed sound effect in `sfx_library.db`."""

    id: int
    relative_path: str
    filename: str
    category: str
    ai_description: str
    tags: str
    duration_sec: float
    sample_rate: int
    bit_depth: int
    channels: int
    file_hash: str
    created_at: Optional[str] = None

    def tag_list(self) -> List[str]:
        """Return cleaned list of comma-separated tags."""
        return [t.strip() for t in self.tags.split(",") if t.strip()]

    def resolve_path(self, library_root: Path) -> Path:
        """Resolve the portable POSIX relative path against the current library root."""
        parts = self.relative_path.split("/")
        return library_root.joinpath(*parts)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _parse_bit_depth_from_subtype(subtype: str) -> int:
    """Map soundfile subtype string (e.g. 'PCM_24', 'FLOAT') to integer bit depth."""
    mapping = {
        "PCM_S8": 8,
        "PCM_U8": 8,
        "PCM_16": 16,
        "PCM_24": 24,
        "PCM_32": 32,
        "FLOAT": 32,
        "DOUBLE": 64,
        "ALAW": 8,
        "ULAW": 8,
    }
    return mapping.get(subtype.upper(), 16)


def get_wav_info(file_path: Path) -> Tuple[float, int, int, int]:
    """Return `(duration_sec, sample_rate, bit_depth, channels)` using soundfile header inspection."""
    info = sf.info(str(file_path))
    duration_sec = float(info.duration)
    sample_rate = int(info.samplerate)
    bit_depth = _parse_bit_depth_from_subtype(info.subtype)
    channels = int(info.channels)
    return duration_sec, sample_rate, bit_depth, channels


def _pad_even(data: bytes) -> bytes:
    """Pad byte payload to an even length per RIFF specification."""
    return data + (b"\x00" if len(data) % 2 == 1 else b"")


def _build_info_chunk(
    title: str,
    description: str,
    tags: str,
    category: str,
    software: str = "AI SFX Manager",
) -> bytes:
    """Build a RIFF `LIST` chunk of type `INFO` containing standard metadata subchunks."""
    subchunks = []
    fields = [
        (b"INAM", title),
        (b"ICMT", f"{description} | Tags: {tags}".strip(" |")),
        (b"IKEY", tags),
        (b"IGNR", category),
        (b"ISFT", software),
        (b"ICRD", datetime.date.today().isoformat()),
    ]
    for fourcc, value in fields:
        if not value:
            continue
        encoded = value.encode("utf-8", errors="replace") + b"\x00"
        padded = _pad_even(encoded)
        subchunks.append(fourcc + struct.pack("<I", len(encoded)) + padded)

    list_payload = b"INFO" + b"".join(subchunks)
    return b"LIST" + struct.pack("<I", len(list_payload)) + _pad_even(list_payload)


def _build_bext_chunk(description: str, originator: str = "AI SFX Manager") -> bytes:
    """
    Build a Broadcast Wave Format (`bext`) v1 chunk (602 bytes payload).
    Specification: EBU Tech 3285.
    """
    now = datetime.datetime.now()
    desc_bytes = description.encode("ascii", errors="replace")[:256].ljust(256, b"\x00")
    orig_bytes = originator.encode("ascii", errors="replace")[:32].ljust(32, b"\x00")
    orig_ref = b"".ljust(32, b"\x00")
    orig_date = now.strftime("%Y-%m-%d").encode("ascii")[:10].ljust(10, b"\x00")
    orig_time = now.strftime("%H:%M:%S").encode("ascii")[:8].ljust(8, b"\x00")
    time_ref_low = 0
    time_ref_high = 0
    version = 1
    umid = b"\x00" * 64
    loudness_fields = struct.pack("<5H", 0, 0, 0, 0, 0)  # 10 bytes
    reserved = b"\x00" * 180

    payload = (
        desc_bytes
        + orig_bytes
        + orig_ref
        + orig_date
        + orig_time
        + struct.pack("<IIH", time_ref_low, time_ref_high, version)
        + umid
        + loudness_fields
        + reserved
    )
    return b"bext" + struct.pack("<I", len(payload)) + payload


def write_wav_metadata(
    wav_path: Path,
    title: str,
    description: str,
    tags: str,
    category: str,
) -> bool:
    """
    Losslessly write RIFF `LIST/INFO` and BWF `bext` metadata chunks into an existing `.wav` file
    without altering `fmt `, `data`, or any other audio chunks.

    Returns True if metadata was written, False if the file is not standard RIFF/WAVE or >4GB.
    """
    file_size = wav_path.stat().st_size
    if file_size < 12 or file_size > 0xFFFFFFFF - 4096:
        return False

    with open(wav_path, "rb") as f:
        header = f.read(12)
        if len(header) < 12:
            return False
        riff_id, _riff_size, wave_id = struct.unpack("<4sI4s", header)
        if riff_id != b"RIFF" or wave_id != b"WAVE":
            return False

        preserved_chunks: List[bytes] = []
        while True:
            chunk_hdr = f.read(8)
            if not chunk_hdr:
                break
            if len(chunk_hdr) < 8:
                return False
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
            chunk_data = f.read(chunk_size)
            if len(chunk_data) < chunk_size:
                return False
            # Consume RIFF word-alignment pad byte if present
            if chunk_size % 2 == 1:
                f.read(1)

            # Replace existing bext or LIST/INFO chunks; keep everything else byte-identical
            if chunk_id == b"bext":
                continue
            if chunk_id == b"LIST" and len(chunk_data) >= 4 and chunk_data[:4] == b"INFO":
                continue

            preserved_chunks.append(
                chunk_id + struct.pack("<I", chunk_size) + _pad_even(chunk_data)
            )

    bext_chunk = _build_bext_chunk(f"{category}: {description} [{tags}]")
    info_chunk = _build_info_chunk(
        title=title,
        description=description,
        tags=tags,
        category=category,
    )

    body = b"".join(preserved_chunks) + bext_chunk + info_chunk
    new_riff_size = 4 + len(body)  # "WAVE" (4) + chunks
    if new_riff_size > 0xFFFFFFFF:
        return False

    # Write atomically in the same directory so a crash never corrupts the WAV
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_meta_", suffix=".wav", dir=str(wav_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(b"RIFF")
            out.write(struct.pack("<I", new_riff_size))
            out.write(b"WAVE")
            out.write(body)
        # Preserve original timestamps before replacing
        st = wav_path.stat()
        os.utime(tmp_path, (st.st_atime, st.st_mtime))
        os.replace(tmp_path, wav_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return True


def _build_fts_query(raw_query: str) -> str:
    """
    Convert a user search string into a safe SQLite FTS5 prefix query.
    Example: 'heavy metal crash' -> '"heavy"* AND "metal"* AND "crash"*'
    """
    tokens = re.findall(r"[A-Za-z0-9_]+", raw_query.strip())
    if not tokens:
        return ""
    return " AND ".join(f'"{tok}"*' for tok in tokens)


class SFXDatabase:
    """
    SQLite + FTS5 database manager for the Sound Effects Library.
    Designed to live at `<library_root>/sfx_library.db` for full portability across drives/NAS.
    """

    def __init__(self, library_root: Path | str) -> None:
        self.library_root = Path(library_root).resolve()
        self.db_path = self.library_root / DB_FILENAME
        self.library_root.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        # DELETE journal mode is safest across SMB/NAS network shares; busy_timeout prevents lock errors.
        self.conn.execute("PRAGMA journal_mode=DELETE;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self.conn.execute("PRAGMA foreign_keys=ON;")

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    relative_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    category TEXT NOT NULL,
                    ai_description TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    bit_depth INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sounds_category ON sounds(category);"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sounds_hash ON sounds(file_hash);"
            )

            # External-content FTS5 table synced via triggers
            self.conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS sounds_fts USING fts5(
                    filename,
                    category,
                    ai_description,
                    tags,
                    content='sounds',
                    content_rowid='id',
                    tokenize='unicode61'
                );
                """
            )
            self.conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS sounds_ai AFTER INSERT ON sounds BEGIN
                    INSERT INTO sounds_fts(rowid, filename, category, ai_description, tags)
                    VALUES (new.id, new.filename, new.category, new.ai_description, new.tags);
                END;
                """
            )
            self.conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS sounds_ad AFTER DELETE ON sounds BEGIN
                    INSERT INTO sounds_fts(sounds_fts, rowid, filename, category, ai_description, tags)
                    VALUES ('delete', old.id, old.filename, old.category, old.ai_description, old.tags);
                END;
                """
            )
            self.conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS sounds_au AFTER UPDATE ON sounds BEGIN
                    INSERT INTO sounds_fts(sounds_fts, rowid, filename, category, ai_description, tags)
                    VALUES ('delete', old.id, old.filename, old.category, old.ai_description, old.tags);
                    INSERT INTO sounds_fts(rowid, filename, category, ai_description, tags)
                    VALUES (new.id, new.filename, new.category, new.ai_description, new.tags);
                END;
                """
            )

    def hash_exists(self, file_hash: str) -> bool:
        """Check whether a file with the given SHA-256 hash is already indexed."""
        cur = self.conn.execute(
            "SELECT 1 FROM sounds WHERE file_hash = ? LIMIT 1;", (file_hash,)
        )
        return cur.fetchone() is not None

    def insert_sound(
        self,
        relative_path: str,
        filename: str,
        category: str,
        ai_description: str,
        tags: str,
        duration_sec: float,
        sample_rate: int,
        bit_depth: int,
        channels: int,
        file_hash: str,
    ) -> int:
        """Insert a new sound record and return its row ID."""
        posix_rel = relative_path.replace("\\", "/")
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO sounds (
                    relative_path, filename, category, ai_description, tags,
                    duration_sec, sample_rate, bit_depth, channels, file_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    posix_rel,
                    filename,
                    category,
                    ai_description,
                    tags,
                    duration_sec,
                    sample_rate,
                    bit_depth,
                    channels,
                    file_hash,
                ),
            )
            return int(cur.lastrowid)

    def update_tags(self, sound_id: int, new_tags: str) -> None:
        """Update custom/AI tags for a sound (automatically updates FTS5 via trigger)."""
        cleaned = ", ".join(t.strip() for t in new_tags.split(",") if t.strip())
        with self.conn:
            self.conn.execute(
                "UPDATE sounds SET tags = ? WHERE id = ?;", (cleaned, sound_id)
            )

    def get_categories(self) -> List[Tuple[str, int]]:
        """Return all categories with their sound counts, sorted alphabetically."""
        cur = self.conn.execute(
            """
            SELECT category, COUNT(*) AS cnt
            FROM sounds
            GROUP BY category
            ORDER BY category ASC;
            """
        )
        return [(row["category"], int(row["cnt"])) for row in cur.fetchall()]

    def get_popular_tags(self, limit: int = 24) -> List[Tuple[str, int]]:
        """Return the most common tags across the library for quick filter chips."""
        cur = self.conn.execute("SELECT tags FROM sounds;")
        counts: Dict[str, int] = {}
        for row in cur.fetchall():
            for tag in row["tags"].split(","):
                t = tag.strip().lower()
                if t:
                    counts[t] = counts.get(t, 0) + 1
        sorted_tags = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        return sorted_tags[:limit]

    def search(
        self,
        query: str = "",
        category: Optional[str] = None,
        tag_filter: Optional[str] = None,
        limit: int = 1000,
    ) -> List[SoundRecord]:
        """
        Instant FTS5 search combined with optional category and tag chip filters.
        """
        fts_expr = _build_fts_query(query)
        params: List[object] = []
        where_clauses: List[str] = []

        if fts_expr:
            sql = """
                SELECT s.*
                FROM sounds s
                JOIN sounds_fts fts ON s.id = fts.rowid
                WHERE sounds_fts MATCH ?
            """
            params.append(fts_expr)
            if category and category != "All":
                where_clauses.append("s.category = ?")
                params.append(category)
            if tag_filter:
                where_clauses.append("LOWER(s.tags) LIKE ?")
                params.append(f"%{tag_filter.lower()}%")
            if where_clauses:
                sql += " AND " + " AND ".join(where_clauses)
            sql += " ORDER BY bm25(sounds_fts) ASC, s.filename ASC LIMIT ?;"
            params.append(limit)
        else:
            sql = "SELECT * FROM sounds"
            if category and category != "All":
                where_clauses.append("category = ?")
                params.append(category)
            if tag_filter:
                where_clauses.append("LOWER(tags) LIKE ?")
                params.append(f"%{tag_filter.lower()}%")
            if where_clauses:
                sql += " WHERE " + " AND ".join(where_clauses)
            sql += " ORDER BY category ASC, filename ASC LIMIT ?;"
            params.append(limit)

        cur = self.conn.execute(sql, params)
        return [
            SoundRecord(
                id=row["id"],
                relative_path=row["relative_path"],
                filename=row["filename"],
                category=row["category"],
                ai_description=row["ai_description"],
                tags=row["tags"],
                duration_sec=row["duration_sec"],
                sample_rate=row["sample_rate"],
                bit_depth=row["bit_depth"],
                channels=row["channels"],
                file_hash=row["file_hash"],
                created_at=row["created_at"],
            )
            for row in cur.fetchall()
        ]

    def total_count(self) -> int:
        """Return total number of indexed sounds."""
        cur = self.conn.execute("SELECT COUNT(*) FROM sounds;")
        return int(cur.fetchone()[0])

    def close(self) -> None:
        """Close the SQLite connection."""
        self.conn.close()
