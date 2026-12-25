#!/usr/bin/env python3
"""
Retro-Amp Online Chat Room & Direct Messenger Backend Module.
Mounted under /api/retro-amp/chat/* in apps-backend (Cloud Run).

Features:
- Public lounge rooms (#lounge, #synthwave, #rock, #chill, #vinyl)
- 6-character private room codes (#XXXXXX)
- 1-on-1 Direct Messages (dm:<min_client_id>:<max_client_id>)
- Live online user presence + "Now Playing" status
- Optional shared track title & stream URL attachments
- SQLite WAL storage + per-client sliding-window rate limiting
"""

from __future__ import annotations

import os
import re
import secrets
import sqlite3
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

DB_PATH = os.environ.get("RETRO_AMP_CHAT_DB", "/tmp/retro_amp_chat.db")
PRESENCE_TTL_SEC = 90.0
MAX_TEXT_LEN = 500
MAX_TRACK_TITLE_LEN = 140
MAX_TRACK_URL_LEN = 1024
MAX_MSGS_PER_ROOM = 1500
RATE_WINDOW_SEC = 15.0
RATE_MAX_MSGS = 15

PUBLIC_ROOMS: List[Dict[str, str]] = [
    {"code": "#lounge", "name": "Main Lounge", "topic": "General music chat & track sharing"},
    {"code": "#synthwave", "name": "Synthwave & Retro", "topic": "Outrun, 80s synth, chiptune"},
    {"code": "#rock", "name": "Rock & Metal", "topic": "Classic rock, punk, metal"},
    {"code": "#chill", "name": "Lo-Fi & Chill", "topic": "Late-night beats & ambient"},
    {"code": "#vinyl", "name": "Crate Diggers", "topic": "Deep cuts, albums & radio streams"},
]
PUBLIC_ROOM_CODES = {r["code"] for r in PUBLIC_ROOMS}

_CLIENT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,48}$")
_PRIVATE_ROOM_RE = re.compile(r"^#[A-Z0-9]{4,12}$")
_DM_ROOM_RE = re.compile(r"^dm:([a-zA-Z0-9_-]{8,48}):([a-zA-Z0-9_-]{8,48})$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

_LOCK = threading.Lock()
_DB_CONN: Optional[sqlite3.Connection] = None
_PRESENCE: Dict[str, Dict[str, Any]] = {}
_RATE_LOG: Dict[str, Deque[float]] = {}


def _get_db() -> sqlite3.Connection:
    global _DB_CONN
    if _DB_CONN is not None:
        return _DB_CONN
    os.makedirs(os.path.dirname(DB_PATH) or "/tmp", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            room TEXT NOT NULL,
            sender_id TEXT NOT NULL,
            sender_handle TEXT NOT NULL,
            text TEXT NOT NULL,
            track_title TEXT NOT NULL DEFAULT '',
            track_url TEXT NOT NULL DEFAULT '',
            created_at INTEGER NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_room_id ON chat_messages(room, id);")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_users (
            client_id TEXT PRIMARY KEY,
            handle TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        """
    )
    conn.commit()
    _DB_CONN = conn
    return conn


def _clean_text(val: Any, max_len: int) -> str:
    s = _CONTROL_CHARS_RE.sub(" ", str(val or "")).strip()
    return s[:max_len]


def _validate_client_id(val: Any) -> Optional[str]:
    cid = str(val or "").strip()
    return cid if _CLIENT_ID_RE.match(cid) else None


def _clean_handle(val: Any, fallback_id: str) -> str:
    h = _clean_text(val, 24)
    if len(h) < 2:
        return f"Listener-{fallback_id[:4].upper()}"
    return h


def _normalize_room(raw_room: Any, client_id: Optional[str] = None) -> Optional[str]:
    r = str(raw_room or "").strip()
    if not r:
        return "#lounge"
    low = r.lower()
    if low in PUBLIC_ROOM_CODES:
        return low
    if low.startswith("dm:"):
        m = _DM_ROOM_RE.match(r)
        if not m:
            return None
        a, b = m.group(1), m.group(2)
        if a == b:
            return None
        if client_id and client_id not in (a, b):
            return None
        lo, hi = (a, b) if a < b else (b, a)
        return f"dm:{lo}:{hi}"
    up = r.upper()
    if not up.startswith("#"):
        up = "#" + up
    if up.lower() in PUBLIC_ROOM_CODES:
        return up.lower()
    if _PRIVATE_ROOM_RE.match(up):
        return up
    return None


def _validate_track_url(val: Any) -> str:
    u = str(val or "").strip()
    if not u:
        return ""
    if len(u) > MAX_TRACK_URL_LEN:
        return ""
    low = u.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        return ""
    return u


def _prune_presence_locked(now: float) -> None:
    cutoff = now - PRESENCE_TTL_SEC
    stale = [cid for cid, info in _PRESENCE.items() if info.get("last_seen", 0.0) < cutoff]
    for cid in stale:
        _PRESENCE.pop(cid, None)


def _touch_presence_locked(
    client_id: str,
    handle: Optional[str] = None,
    room: Optional[str] = None,
    now_playing: Optional[str] = None,
) -> Dict[str, Any]:
    now = time.time()
    _prune_presence_locked(now)
    existing = _PRESENCE.get(client_id, {})
    resolved_handle = _clean_handle(handle, client_id) if handle else existing.get("handle") or _clean_handle("", client_id)
    resolved_room = room or existing.get("room") or "#lounge"
    resolved_np = _clean_text(now_playing, MAX_TRACK_TITLE_LEN) if now_playing is not None else existing.get("now_playing", "")
    entry = {
        "client_id": client_id,
        "handle": resolved_handle,
        "room": resolved_room,
        "now_playing": resolved_np,
        "last_seen": now,
    }
    _PRESENCE[client_id] = entry
    try:
        conn = _get_db()
        conn.execute(
            "INSERT INTO chat_users(client_id, handle, updated_at) VALUES(?, ?, ?) "
            "ON CONFLICT(client_id) DO UPDATE SET handle=excluded.handle, updated_at=excluded.updated_at",
            (client_id, resolved_handle, int(now * 1000)),
        )
        conn.commit()
    except Exception:
        pass
    return entry


def _list_online_locked(room_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    now = time.time()
    _prune_presence_locked(now)
    users = []
    for info in _PRESENCE.values():
        if room_filter and not room_filter.startswith("dm:") and info.get("room") != room_filter:
            continue
        users.append(
            {
                "client_id": info["client_id"],
                "handle": info["handle"],
                "room": info["room"],
                "now_playing": info.get("now_playing", ""),
                "last_seen_ms": int(info["last_seen"] * 1000),
            }
        )
    users.sort(key=lambda u: u["handle"].lower())
    return users


def _check_rate_limit_locked(client_id: str) -> bool:
    now = time.time()
    dq = _RATE_LOG.setdefault(client_id, deque())
    while dq and now - dq[0] > RATE_WINDOW_SEC:
        dq.popleft()
    if len(dq) >= RATE_MAX_MSGS:
        return False
    dq.append(now)
    return True


def _room_list_locked() -> List[Dict[str, Any]]:
    now = time.time()
    _prune_presence_locked(now)
    counts: Dict[str, int] = {}
    for info in _PRESENCE.values():
        rm = info.get("room", "#lounge")
        counts[rm] = counts.get(rm, 0) + 1
    out = []
    for r in PUBLIC_ROOMS:
        out.append(
            {
                "code": r["code"],
                "name": r["name"],
                "topic": r["topic"],
                "online_count": counts.get(r["code"], 0),
                "is_private": False,
            }
        )
    return out


def get_retro_amp_chat_capabilities() -> Dict[str, Any]:
    with _LOCK:
        now = time.time()
        _prune_presence_locked(now)
        online_count = len(_PRESENCE)
    return {
        "enabled": True,
        "version": "1.0",
        "public_rooms": len(PUBLIC_ROOMS),
        "online_users": online_count,
        "endpoints": [
            "GET /api/retro-amp/chat/health",
            "GET /api/retro-amp/chat/rooms",
            "POST /api/retro-amp/chat/rooms/create",
            "POST /api/retro-amp/chat/presence",
            "GET /api/retro-amp/chat/messages",
            "POST /api/retro-amp/chat/messages",
            "GET /api/retro-amp/chat/dms",
        ],
    }


def _row_to_msg(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "room": row["room"],
        "sender_id": row["sender_id"],
        "sender_handle": row["sender_handle"],
        "text": row["text"],
        "track_title": row["track_title"] or "",
        "track_url": row["track_url"] or "",
        "created_at": int(row["created_at"]),
    }


def handle_retro_amp_chat_get(handler: Any, path: str, query_string: str) -> None:
    qs = parse_qs(query_string or "")

    if path == "/api/retro-amp/chat/health":
        caps = get_retro_amp_chat_capabilities()
        return handler._send_json({"ok": True, "service": "retro-amp-chat", **caps})

    if path == "/api/retro-amp/chat/rooms":
        with _LOCK:
            rooms = _room_list_locked()
            online_all = _list_online_locked(None)
        return handler._send_json({"ok": True, "rooms": rooms, "online_users": online_all})

    if path == "/api/retro-amp/chat/messages":
        client_id = _validate_client_id(qs.get("client_id", [""])[0])
        room = _normalize_room(qs.get("room", ["#lounge"])[0], client_id=client_id)
        if not room:
            return handler._send_json({"ok": False, "error": "Invalid room or unauthorized DM access"}, status=400)
        try:
            since_id = max(0, int(qs.get("since_id", ["0"])[0]))
        except ValueError:
            since_id = 0
        try:
            limit = max(1, min(100, int(qs.get("limit", ["60"])[0])))
        except ValueError:
            limit = 60

        with _LOCK:
            if client_id:
                handle_q = qs.get("handle", [""])[0] or None
                np_q = qs.get("now_playing", [None])[0]
                _touch_presence_locked(client_id, handle=handle_q, room=room if not room.startswith("dm:") else None, now_playing=np_q)
            conn = _get_db()
            if since_id > 0:
                rows = conn.execute(
                    "SELECT id, room, sender_id, sender_handle, text, track_title, track_url, created_at "
                    "FROM chat_messages WHERE room = ? AND id > ? ORDER BY id ASC LIMIT ?",
                    (room, since_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, room, sender_id, sender_handle, text, track_title, track_url, created_at "
                    "FROM chat_messages WHERE room = ? ORDER BY id DESC LIMIT ?",
                    (room, limit),
                ).fetchall()
                rows = list(reversed(rows))

            msgs = [_row_to_msg(r) for r in rows]
            latest_id = msgs[-1]["id"] if msgs else since_id
            online_room = _list_online_locked(room if not room.startswith("dm:") else None)
            online_all = _list_online_locked(None)

        return handler._send_json(
            {
                "ok": True,
                "room": room,
                "messages": msgs,
                "latest_id": latest_id,
                "online_in_room": online_room,
                "online_users": online_all,
            }
        )

    if path == "/api/retro-amp/chat/dms":
        client_id = _validate_client_id(qs.get("client_id", [""])[0])
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        with _LOCK:
            conn = _get_db()
            pattern_a = f"dm:{client_id}:%"
            pattern_b = f"dm:%:{client_id}"
            rows = conn.execute(
                """
                SELECT m.room, m.id, m.sender_id, m.sender_handle, m.text, m.created_at
                FROM chat_messages m
                INNER JOIN (
                    SELECT room, MAX(id) AS max_id
                    FROM chat_messages
                    WHERE room LIKE ? OR room LIKE ?
                    GROUP BY room
                ) latest ON m.room = latest.room AND m.id = latest.max_id
                ORDER BY m.created_at DESC
                LIMIT 50
                """,
                (pattern_a, pattern_b),
            ).fetchall()

            user_rows = conn.execute("SELECT client_id, handle FROM chat_users").fetchall()
            known_handles = {r["client_id"]: r["handle"] for r in user_rows}
            _prune_presence_locked(time.time())
            threads = []
            for r in rows:
                parts = r["room"].split(":")
                if len(parts) != 3:
                    continue
                peer_id = parts[2] if parts[1] == client_id else parts[1]
                peer_online = peer_id in _PRESENCE
                peer_handle = (
                    _PRESENCE[peer_id]["handle"]
                    if peer_online
                    else known_handles.get(peer_id, f"Listener-{peer_id[:4].upper()}")
                )
                threads.append(
                    {
                        "room": r["room"],
                        "peer_id": peer_id,
                        "peer_handle": peer_handle,
                        "peer_online": peer_online,
                        "last_text": r["text"],
                        "last_sender_handle": r["sender_handle"],
                        "last_id": int(r["id"]),
                        "updated_at": int(r["created_at"]),
                    }
                )
        return handler._send_json({"ok": True, "threads": threads})

    return handler._send_json({"ok": False, "error": f"Unknown chat endpoint: {path}"}, status=404)


def handle_retro_amp_chat_post(handler: Any, path: str, body: Dict[str, Any]) -> None:
    if path == "/api/retro-amp/chat/presence":
        client_id = _validate_client_id(body.get("client_id"))
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        room = _normalize_room(body.get("room", "#lounge"), client_id=client_id) or "#lounge"
        handle = body.get("handle")
        now_playing = body.get("now_playing")
        with _LOCK:
            entry = _touch_presence_locked(
                client_id,
                handle=handle,
                room=room if not room.startswith("dm:") else "#lounge",
                now_playing=now_playing,
            )
            rooms = _room_list_locked()
            online_all = _list_online_locked(None)
        return handler._send_json(
            {
                "ok": True,
                "client_id": entry["client_id"],
                "handle": entry["handle"],
                "room": entry["room"],
                "rooms": rooms,
                "online_users": online_all,
            }
        )

    if path == "/api/retro-amp/chat/rooms/create":
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        code = "#" + "".join(secrets.choice(alphabet) for _ in range(6))
        client_id = _validate_client_id(body.get("client_id"))
        handle = body.get("handle")
        with _LOCK:
            if client_id:
                _touch_presence_locked(client_id, handle=handle, room=code)
        return handler._send_json({"ok": True, "room": code, "is_private": True})

    if path == "/api/retro-amp/chat/messages":
        client_id = _validate_client_id(body.get("client_id"))
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        room = _normalize_room(body.get("room", "#lounge"), client_id=client_id)
        if not room:
            return handler._send_json({"ok": False, "error": "Invalid room or unauthorized DM target"}, status=400)

        text = _clean_text(body.get("text"), MAX_TEXT_LEN)
        track_title = _clean_text(body.get("track_title"), MAX_TRACK_TITLE_LEN)
        track_url = _validate_track_url(body.get("track_url"))
        if not text and not track_title:
            return handler._send_json({"ok": False, "error": "Message text or shared track required"}, status=400)

        with _LOCK:
            if not _check_rate_limit_locked(client_id):
                return handler._send_json({"ok": False, "error": "Rate limit exceeded — slow down a moment"}, status=429)
            entry = _touch_presence_locked(
                client_id,
                handle=body.get("handle"),
                room=room if not room.startswith("dm:") else None,
                now_playing=body.get("now_playing"),
            )
            now_ms = int(time.time() * 1000)
            conn = _get_db()
            cur = conn.execute(
                "INSERT INTO chat_messages(room, sender_id, sender_handle, text, track_title, track_url, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                (room, client_id, entry["handle"], text, track_title, track_url, now_ms),
            )
            msg_id = int(cur.lastrowid)
            # Keep room table bounded
            conn.execute(
                "DELETE FROM chat_messages WHERE room = ? AND id NOT IN ("
                "SELECT id FROM chat_messages WHERE room = ? ORDER BY id DESC LIMIT ?)",
                (room, room, MAX_MSGS_PER_ROOM),
            )
            conn.commit()
            msg = {
                "id": msg_id,
                "room": room,
                "sender_id": client_id,
                "sender_handle": entry["handle"],
                "text": text,
                "track_title": track_title,
                "track_url": track_url,
                "created_at": now_ms,
            }
        return handler._send_json({"ok": True, "message": msg}, status=201)

    return handler._send_json({"ok": False, "error": f"Unknown chat endpoint: {path}"}, status=404)
