#!/usr/bin/env python3
"""Ultra-Amp Online Chat Room & Direct Messenger Backend Module (v2.0 — Hardened).

Mounted under `/api/ultra-amp/chat/*` (with `/api/retro-amp/chat/*` legacy
alias) in `apps-backend` on Cloud Run.

Security features:
- Per-device 256-bit random session tokens, SHA-256 hashed at rest and
  verified in constant time via the `X-Chat-Token` header to prevent handle
  spoofing and DM snooping.
- Public key directory storing client-supplied EC P-256 X.509 public keys per
  `client_id` for client-side ECDH end-to-end encrypted DMs.
- Transparent relay for AES-256-GCM E2EE ciphertext payloads (`e2ee:dm1:*` and
  `e2ee:rm1:*`).
- Per-client sliding-window rate limiting and bounded SQLite WAL storage.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

DB_PATH = os.environ.get("ULTRA_AMP_CHAT_DB", os.environ.get("RETRO_AMP_CHAT_DB", "/tmp/ultra_amp_chat.db"))
PRESENCE_TTL_SEC = 90.0
MAX_TEXT_LEN = 1200  # Accommodates AES-256-GCM Base64 ciphertext for 500-char plaintext
MAX_PUBKEY_LEN = 512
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
_B64_RE = re.compile(r"^[A-Za-z0-9+/=_-]{0,512}$")

_LOCK = threading.Lock()
_DB_CONN: Optional[sqlite3.Connection] = None
_PRESENCE: Dict[str, Dict[str, Any]] = {}
_RATE_LOG: Dict[str, Deque[float]] = {}


def _hash_token(token: str) -> str:
    """Return the hex-encoded SHA-256 digest of a raw session token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _get_db() -> sqlite3.Connection:
    """Lazily open, initialize, and migrate the shared SQLite WAL connection.

    Caller must hold `_LOCK` because a single `check_same_thread=False`
    connection is shared across `ThreadingHTTPServer` worker threads.

    Returns:
        Initialized `sqlite3.Connection` with `sqlite3.Row` factory enabled.
    """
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
            token_hash TEXT NOT NULL DEFAULT '',
            public_key TEXT NOT NULL DEFAULT '',
            updated_at INTEGER NOT NULL
        );
        """
    )
    # Safe schema migration for warm containers upgrading from v1.0
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(chat_users)").fetchall()}
    if "token_hash" not in cols:
        conn.execute("ALTER TABLE chat_users ADD COLUMN token_hash TEXT NOT NULL DEFAULT ''")
    if "public_key" not in cols:
        conn.execute("ALTER TABLE chat_users ADD COLUMN public_key TEXT NOT NULL DEFAULT ''")
    conn.commit()
    _DB_CONN = conn
    return conn


def _clean_text(val: Any, max_len: int) -> str:
    """Replace ASCII control characters with spaces, trim, and clamp to `max_len`."""
    s = _CONTROL_CHARS_RE.sub(" ", str(val or "")).strip()
    return s[:max_len]


def _validate_client_id(val: Any) -> Optional[str]:
    """Return a valid client ID matching `_CLIENT_ID_RE`, or `None` if invalid."""
    cid = str(val or "").strip()
    return cid if _CLIENT_ID_RE.match(cid) else None


def _clean_handle(val: Any, fallback_id: str) -> str:
    """Sanitize a display handle (2..24 chars) or generate a fallback `Listener-XXXX`."""
    h = _clean_text(val, 24)
    if len(h) < 2:
        return f"Listener-{fallback_id[:4].upper()}"
    return h


def _clean_pubkey(val: Any) -> str:
    """Validate and return a Base64-encoded EC P-256 public key, or `""` if invalid."""
    s = str(val or "").strip()
    if not s or len(s) > MAX_PUBKEY_LEN:
        return ""
    return s if _B64_RE.match(s) else ""


def _extract_token(handler: Any) -> str:
    """Extract the `X-Chat-Token` header value from `handler` (case-insensitive)."""
    headers = getattr(handler, "headers", None)
    if headers is None:
        return ""
    tok = headers.get("X-Chat-Token") or headers.get("x-chat-token") or ""
    return str(tok).strip()


def _verify_session_locked(client_id: str, token: str) -> Tuple[bool, int, str]:
    """Verify `client_id` against its stored SHA-256 session token hash (caller holds `_LOCK`).

    Returns:
        Tuple `(ok, http_status, error_message)` where:
        - `401 "session_expired"` indicates an unknown `client_id` (e.g., after a
          Cloud Run cold start) so the frontend can seamlessly re-register.
        - `403 "Invalid session token"` signals a mismatched token / spoofing attempt.
    """
    conn = _get_db()
    row = conn.execute(
        "SELECT token_hash FROM chat_users WHERE client_id = ?", (client_id,)
    ).fetchone()
    if row is None or not row["token_hash"]:
        return (False, 401, "session_expired")
    if not token:
        return (False, 401, "Missing X-Chat-Token header")
    if not hmac.compare_digest(row["token_hash"], _hash_token(token)):
        return (False, 403, "Invalid session token")
    return (True, 200, "")


def _normalize_room(raw_room: Any, client_id: Optional[str] = None) -> Optional[str]:
    """Normalize and authorize a public room, private `#CODE`, or `dm:<a:b>` identifier.

    For DM rooms, participants are sorted lexicographically (`dm:<lo>:<hi>`) so
    both peers map to the same room key, and `client_id` must be one of the two
    participants to prevent unauthorized DM reads/writes.

    Args:
        raw_room: User-supplied room string (defaults to `"#lounge"` when blank).
        client_id: Requesting client's validated ID for DM membership checks.

    Returns:
        Normalized room key, or `None` if malformed or unauthorized.
    """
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
    """Allow only `http://` or `https://` track URLs within `MAX_TRACK_URL_LEN`."""
    u = str(val or "").strip()
    if not u or len(u) > MAX_TRACK_URL_LEN:
        return ""
    low = u.lower()
    if not (low.startswith("http://") or low.startswith("https://")):
        return ""
    return u


def _prune_presence_locked(now: float) -> None:
    """Evict in-memory presence entries older than `PRESENCE_TTL_SEC` (caller holds `_LOCK`)."""
    cutoff = now - PRESENCE_TTL_SEC
    stale = [cid for cid, info in _PRESENCE.items() if info.get("last_seen", 0.0) < cutoff]
    for cid in stale:
        _PRESENCE.pop(cid, None)


def _touch_presence_locked(
    client_id: str,
    handle: Optional[str] = None,
    room: Optional[str] = None,
    now_playing: Optional[str] = None,
    public_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Refresh in-memory presence and persist handle/public-key updates (caller holds `_LOCK`)."""
    now = time.time()
    _prune_presence_locked(now)
    existing = _PRESENCE.get(client_id, {})
    conn = _get_db()
    row = conn.execute(
        "SELECT handle, public_key FROM chat_users WHERE client_id = ?", (client_id,)
    ).fetchone()
    db_handle = row["handle"] if row else ""
    db_pub = row["public_key"] if row else ""

    resolved_handle = (
        _clean_handle(handle, client_id)
        if handle
        else (existing.get("handle") or db_handle or _clean_handle("", client_id))
    )
    resolved_pub = _clean_pubkey(public_key) if public_key else (existing.get("public_key") or db_pub)
    resolved_room = room or existing.get("room") or "#lounge"
    resolved_np = _clean_text(now_playing, MAX_TRACK_TITLE_LEN) if now_playing is not None else existing.get("now_playing", "")

    entry = {
        "client_id": client_id,
        "handle": resolved_handle,
        "room": resolved_room,
        "now_playing": resolved_np,
        "public_key": resolved_pub,
        "last_seen": now,
    }
    _PRESENCE[client_id] = entry
    try:
        conn.execute(
            "UPDATE chat_users SET handle = ?, public_key = COALESCE(NULLIF(?, ''), public_key), updated_at = ? WHERE client_id = ?",
            (resolved_handle, resolved_pub, int(now * 1000), client_id),
        )
        conn.commit()
    except Exception:
        pass
    return entry


def _list_online_locked(room_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return sorted list of active users, optionally filtered to a non-DM room (caller holds `_LOCK`)."""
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
                "public_key": info.get("public_key", ""),
                "last_seen_ms": int(info["last_seen"] * 1000),
            }
        )
    users.sort(key=lambda u: u["handle"].lower())
    return users


def _check_rate_limit_locked(client_id: str) -> bool:
    """Enforce a per-client sliding-window message limit (`RATE_MAX_MSGS` per `RATE_WINDOW_SEC`)."""
    now = time.time()
    dq = _RATE_LOG.setdefault(client_id, deque())
    while dq and now - dq[0] > RATE_WINDOW_SEC:
        dq.popleft()
    if len(dq) >= RATE_MAX_MSGS:
        return False
    dq.append(now)
    return True


def _room_list_locked() -> List[Dict[str, Any]]:
    """Build the public room directory annotated with live online counts (caller holds `_LOCK`)."""
    now = time.time()
    _prune_presence_locked(now)
    counts: Dict[str, int] = {}
    for info in _PRESENCE.values():
        rm = info.get("room", "#lounge")
        counts[rm] = counts.get(rm, 0) + 1
    return [
        {
            "code": r["code"],
            "name": r["name"],
            "topic": r["topic"],
            "online_count": counts.get(r["code"], 0),
            "is_private": False,
        }
        for r in PUBLIC_ROOMS
    ]


def get_ultra_amp_chat_capabilities() -> Dict[str, Any]:
    """Return chat subsystem metadata and current online user count for `/api/health`."""
    with _LOCK:
        _prune_presence_locked(time.time())
        online_count = len(_PRESENCE)
    return {
        "enabled": True,
        "version": "2.0",
        "auth": "session_token",
        "e2ee_ready": True,
        "public_rooms": len(PUBLIC_ROOMS),
        "online_users": online_count,
        "endpoints": [
            "GET /api/ultra-amp/chat/health",
            "POST /api/ultra-amp/chat/register",
            "GET /api/ultra-amp/chat/rooms",
            "POST /api/ultra-amp/chat/rooms/create",
            "POST /api/ultra-amp/chat/presence",
            "GET /api/ultra-amp/chat/messages",
            "POST /api/ultra-amp/chat/messages",
            "GET /api/ultra-amp/chat/dms",
        ],
    }


def _row_to_msg(row: sqlite3.Row) -> Dict[str, Any]:
    """Convert a `chat_messages` SQLite row into the wire JSON message dict."""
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


def _normalize_chat_path(path: str) -> str:
    """Rewrite legacy `/api/retro-amp/chat/*` paths to `/api/ultra-amp/chat/*`."""
    if path.startswith("/api/retro-amp/chat/"):
        return "/api/ultra-amp/chat/" + path[len("/api/retro-amp/chat/"):]
    return path


def handle_ultra_amp_chat_get(handler: Any, path: str, query_string: str) -> None:
    """Handle `GET /api/ultra-amp/chat/*` routes (`health`, `rooms`, `messages`, `dms`).

    `health` and `rooms` are public; `messages` and `dms` require a valid
    `client_id` + `X-Chat-Token` session pair.

    Args:
        handler: Active `StudioHandler` instance.
        path: Request URL path (including legacy `/api/retro-amp/chat/*` alias).
        query_string: Raw URL query string.
    """
    path = _normalize_chat_path(path)
    qs = parse_qs(query_string or "")

    if path == "/api/ultra-amp/chat/health":
        caps = get_ultra_amp_chat_capabilities()
        return handler._send_json({"ok": True, "service": "ultra-amp-chat", **caps})

    if path == "/api/ultra-amp/chat/rooms":
        with _LOCK:
            rooms = _room_list_locked()
            online_all = _list_online_locked(None)
        return handler._send_json({"ok": True, "rooms": rooms, "online_users": online_all})

    if path == "/api/ultra-amp/chat/messages":
        client_id = _validate_client_id(qs.get("client_id", [""])[0])
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        token = _extract_token(handler)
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
            ok, status_code, err_msg = _verify_session_locked(client_id, token)
            if not ok:
                return handler._send_json({"ok": False, "error": err_msg}, status=status_code)

            handle_q = qs.get("handle", [""])[0] or None
            np_q = qs.get("now_playing", [None])[0]
            _touch_presence_locked(
                client_id,
                handle=handle_q,
                room=room if not room.startswith("dm:") else None,
                now_playing=np_q,
            )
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

            peer_public_key = ""
            if room.startswith("dm:"):
                parts = room.split(":")
                if len(parts) == 3:
                    peer_id = parts[2] if parts[1] == client_id else parts[1]
                    prow = conn.execute(
                        "SELECT public_key FROM chat_users WHERE client_id = ?", (peer_id,)
                    ).fetchone()
                    if prow:
                        peer_public_key = prow["public_key"] or ""

        return handler._send_json(
            {
                "ok": True,
                "room": room,
                "messages": msgs,
                "latest_id": latest_id,
                "online_in_room": online_room,
                "online_users": online_all,
                "peer_public_key": peer_public_key,
            }
        )

    if path == "/api/ultra-amp/chat/dms":
        client_id = _validate_client_id(qs.get("client_id", [""])[0])
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        token = _extract_token(handler)
        with _LOCK:
            ok, status_code, err_msg = _verify_session_locked(client_id, token)
            if not ok:
                return handler._send_json({"ok": False, "error": err_msg}, status=status_code)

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

            user_rows = conn.execute("SELECT client_id, handle, public_key FROM chat_users").fetchall()
            known_handles = {r["client_id"]: r["handle"] for r in user_rows}
            known_pubkeys = {r["client_id"]: (r["public_key"] or "") for r in user_rows}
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
                        "peer_public_key": known_pubkeys.get(peer_id, ""),
                        "peer_online": peer_online,
                        "last_text": r["text"],
                        "last_sender_handle": r["sender_handle"],
                        "last_id": int(r["id"]),
                        "updated_at": int(r["created_at"]),
                    }
                )
        return handler._send_json({"ok": True, "threads": threads})

    return handler._send_json({"ok": False, "error": f"Unknown chat endpoint: {path}"}, status=404)


def handle_ultra_amp_chat_post(handler: Any, path: str, body: Dict[str, Any]) -> None:
    """Handle `POST /api/ultra-amp/chat/*` routes (`register`, `presence`, `rooms/create`, `messages`).

    Args:
        handler: Active `StudioHandler` instance.
        path: Request URL path (including legacy `/api/retro-amp/chat/*` alias).
        body: Parsed JSON request body.
    """
    path = _normalize_chat_path(path)
    if path == "/api/ultra-amp/chat/register":
        client_id = _validate_client_id(body.get("client_id"))
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        handle = _clean_handle(body.get("handle"), client_id)
        pub_key = _clean_pubkey(body.get("public_key"))
        existing_token = _extract_token(handler)
        now_ms = int(time.time() * 1000)

        with _LOCK:
            conn = _get_db()
            row = conn.execute(
                "SELECT token_hash FROM chat_users WHERE client_id = ?", (client_id,)
            ).fetchone()
            if row is not None and row["token_hash"]:
                # Already registered: require matching token so nobody can hijack an existing client_id
                if not existing_token or not hmac.compare_digest(row["token_hash"], _hash_token(existing_token)):
                    return handler._send_json(
                        {"ok": False, "error": "client_id already registered"}, status=403
                    )
                conn.execute(
                    "UPDATE chat_users SET handle = ?, public_key = COALESCE(NULLIF(?, ''), public_key), updated_at = ? WHERE client_id = ?",
                    (handle, pub_key, now_ms, client_id),
                )
                conn.commit()
                _touch_presence_locked(client_id, handle=handle, public_key=pub_key)
                return handler._send_json(
                    {
                        "ok": True,
                        "client_id": client_id,
                        "handle": handle,
                        "session_token": existing_token,
                        "registered": False,
                    }
                )

            new_token = secrets.token_urlsafe(32)
            token_hash = _hash_token(new_token)
            conn.execute(
                "INSERT INTO chat_users(client_id, handle, token_hash, public_key, updated_at) VALUES(?, ?, ?, ?, ?) "
                "ON CONFLICT(client_id) DO UPDATE SET handle=excluded.handle, token_hash=excluded.token_hash, "
                "public_key=excluded.public_key, updated_at=excluded.updated_at",
                (client_id, handle, token_hash, pub_key, now_ms),
            )
            conn.commit()
            _touch_presence_locked(client_id, handle=handle, public_key=pub_key)
        return handler._send_json(
            {
                "ok": True,
                "client_id": client_id,
                "handle": handle,
                "session_token": new_token,
                "registered": True,
            },
            status=201,
        )

    if path == "/api/ultra-amp/chat/presence":
        client_id = _validate_client_id(body.get("client_id"))
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        token = _extract_token(handler)
        room = _normalize_room(body.get("room", "#lounge"), client_id=client_id) or "#lounge"
        with _LOCK:
            ok, status_code, err_msg = _verify_session_locked(client_id, token)
            if not ok:
                return handler._send_json({"ok": False, "error": err_msg}, status=status_code)
            entry = _touch_presence_locked(
                client_id,
                handle=body.get("handle"),
                room=room if not room.startswith("dm:") else "#lounge",
                now_playing=body.get("now_playing"),
                public_key=body.get("public_key"),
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

    if path == "/api/ultra-amp/chat/rooms/create":
        client_id = _validate_client_id(body.get("client_id"))
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        token = _extract_token(handler)
        with _LOCK:
            ok, status_code, err_msg = _verify_session_locked(client_id, token)
            if not ok:
                return handler._send_json({"ok": False, "error": err_msg}, status=status_code)
            # Omit visually ambiguous characters (0/O, 1/I) from shareable room codes.
            alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
            code = "#" + "".join(secrets.choice(alphabet) for _ in range(6))
            _touch_presence_locked(client_id, handle=body.get("handle"), room=code)
        return handler._send_json({"ok": True, "room": code, "is_private": True})

    if path == "/api/ultra-amp/chat/messages":
        client_id = _validate_client_id(body.get("client_id"))
        if not client_id:
            return handler._send_json({"ok": False, "error": "Valid client_id required"}, status=400)
        token = _extract_token(handler)
        room = _normalize_room(body.get("room", "#lounge"), client_id=client_id)
        if not room:
            return handler._send_json({"ok": False, "error": "Invalid room or unauthorized DM target"}, status=400)

        text = _clean_text(body.get("text"), MAX_TEXT_LEN)
        track_title = _clean_text(body.get("track_title"), MAX_TRACK_TITLE_LEN)
        track_url = _validate_track_url(body.get("track_url"))
        if not text and not track_title:
            return handler._send_json({"ok": False, "error": "Message text or shared track required"}, status=400)

        with _LOCK:
            ok, status_code, err_msg = _verify_session_locked(client_id, token)
            if not ok:
                return handler._send_json({"ok": False, "error": err_msg}, status=status_code)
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
            # Prune oldest messages in this room to keep ephemeral SQLite storage bounded.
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
