"""Distant-Vision Global (DVG) OSINT proxy and Gemini intelligence routes.

Provides:
- Thread-safe, rate-limit-aware cached GET proxies under `/api/dvg/proxy/*`
  (Celestrak TLEs, OpenSky flights, RainViewer radar, GDELT GeoJSON, and
  OpenAQ v3 / Open-Meteo air quality) with static fallbacks so upstream
  throttling never breaks the frontend map.
- Authenticated Gemini POST endpoints under `/api/dvg/gemini/*` for regional
  threat assessments, public webcam discovery, and SSE multi-agent global scans.
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

GDELT_FALLBACK = {
    "type": "FeatureCollection",
    "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [-74.006, 40.7128]}, "properties": {"title": "Global Intelligence Feed Active", "url": "https://www.gdeltproject.org/"}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.1278, 51.5074]}, "properties": {"title": "Distant-Vision Global Monitoring Online", "url": "https://www.gdeltproject.org/"}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [139.6503, 35.6762]}, "properties": {"title": "Data Stream Synchronized", "url": "https://www.gdeltproject.org/"}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [31.2357, 30.0444]}, "properties": {"title": "Regional Node Connected", "url": "https://www.gdeltproject.org/"}},
    ],
}

CELESTRAK_FALLBACK = (
    "ISS (ZARYA)             \n"
    "1 25544U 98067A   24084.52654321  .00016717  00000-0  30123-3 0  9999\n"
    "2 25544  51.6416  12.3456 0001234  45.6789  89.0123 15.49876543123456"
)

OPENSKY_FALLBACK = {
    "time": int(time.time()),
    "states": [
        ["a808c5", "UAL123  ", "United States", 1711318342, 1711318342, -122.375, 37.619, 10000, False, 250, 180, 0, None, 10000, "1234", False, 0]
    ],
}


class ProxyCache:
    """In-memory single-flight cache with rate-limit backoff and stale fallback.

    Uses a non-blocking lock so concurrent callers receive stale-or-fallback
    data immediately instead of queueing behind a slow upstream request.
    """

    def __init__(self, name: str, ttl: float, min_interval: float, fallback=None):
        """Configure cache timing and fallback payload.

        Args:
            name: Human-readable upstream provider name.
            ttl: Seconds a cached response remains fresh.
            min_interval: Minimum seconds between upstream fetch attempts.
            fallback: Static payload returned when no cached value exists and fetch fails.
        """
        self.name = name
        self.ttl = ttl
        self.min_interval = min_interval
        self.fallback = fallback
        self.cache = None
        self.last_fetch = 0.0
        self.penalty_until = 0.0
        self.lock = threading.Lock()

    def get(self, fetch_fn):
        """Return fresh cached data or invoke `fetch_fn` with HTTP 429 penalty backoff.

        Args:
            fetch_fn: Zero-argument callable returning parsed upstream data.

        Returns:
            Freshly fetched data, stale cached data, or `self.fallback`.
        """
        now = time.time()
        if self.cache is not None and (now - self.last_fetch < self.ttl):
            return self.cache
        if now < self.penalty_until or (now - self.last_fetch < self.min_interval):
            return self.cache if self.cache is not None else self.fallback
        if not self.lock.acquire(blocking=False):
            return self.cache if self.cache is not None else self.fallback
        try:
            data = fetch_fn()
            self.cache = data
            self.last_fetch = time.time()
            self.penalty_until = 0.0
            return data
        except urllib.error.HTTPError as e:
            # Back off 1 hour on HTTP 429 rate-limits, 2 minutes on other upstream HTTP errors.
            self.penalty_until = time.time() + (3600 if e.code == 429 else 120)
            return self.cache if self.cache is not None else self.fallback
        except Exception:
            self.penalty_until = time.time() + 90
            return self.cache if self.cache is not None else self.fallback
        finally:
            self.lock.release()


_celestrak_cache = ProxyCache("Celestrak", 86400, 3600, CELESTRAK_FALLBACK)
_opensky_cache = ProxyCache("OpenSky", 600, 60, OPENSKY_FALLBACK)
_rainviewer_cache = ProxyCache("RainViewer", 600, 60, None)
_AQI_CITIES = [
    ("New York", 40.7128, -74.0060), ("London", 51.5074, -0.1278),
    ("Tokyo", 35.6762, 139.6503), ("Delhi", 28.6139, 77.2090),
    ("Beijing", 39.9042, 116.4074), ("Los Angeles", 34.0522, -118.2437),
    ("Paris", 48.8566, 2.3522), ("Cairo", 30.0444, 31.2357),
    ("Sydney", -33.8688, 151.2093), ("Sao Paulo", -23.5505, -46.6333),
    ("Singapore", 1.3521, 103.8198), ("Seoul", 37.5665, 126.9780),
    ("Vancouver", 49.2827, -123.1207), ("Mexico City", 19.4326, -99.1332),
    ("Lagos", 6.5244, 3.3792), ("Mumbai", 19.0760, 72.8777),
]

OPENAQ_FALLBACK = {
    "results": [
        {
            "location": name,
            "coordinates": {"latitude": lat, "longitude": lng},
            "measurements": [{"parameter": "pm25", "value": 18.0, "unit": "µg/m³"}],
        }
        for name, lat, lng in _AQI_CITIES[:6]
    ]
}


def _fetch_openaq():
    """Fetch global PM2.5 air quality via OpenAQ v3, falling back to Open-Meteo.

    Uses OpenAQ v3 when `OPENAQ_API_KEY` is configured; otherwise queries
    Open-Meteo's keyless air-quality API for `_AQI_CITIES` and normalizes the
    output into the OpenAQ `results` schema expected by the frontend.

    Returns:
        Dictionary with a `results` list of station PM2.5 measurements.
    """
    api_key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if api_key:
        req = urllib.request.Request(
            "https://api.openaq.org/v3/parameters/2/latest?limit=100",
            headers={"User-Agent": UA, "Accept": "application/json", "X-API-Key": api_key},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = json.loads(r.read().decode("utf-8", errors="replace"))
        results = []
        for item in raw.get("results") or []:
            coords = item.get("coordinates") or {}
            lat, lng = coords.get("latitude"), coords.get("longitude")
            val = item.get("value")
            if lat is not None and lng is not None and val is not None:
                results.append({
                    "location": str(item.get("locationsId") or item.get("sensorsId") or "OpenAQ Station"),
                    "coordinates": {"latitude": lat, "longitude": lng},
                    "measurements": [{"parameter": "pm25", "value": val, "unit": "µg/m³"}],
                })
        if results:
            return {"results": results}

    lats = ",".join(str(c[1]) for c in _AQI_CITIES)
    lngs = ",".join(str(c[2]) for c in _AQI_CITIES)
    url = f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lats}&longitude={lngs}&current=pm2_5"
    raw = json.loads(_http_get(url, timeout=20))
    items = raw if isinstance(raw, list) else [raw]
    results = []
    for (name, lat, lng), entry in zip(_AQI_CITIES, items):
        val = ((entry.get("current") or {}).get("pm2_5"))
        if val is not None:
            results.append({
                "location": name,
                "coordinates": {"latitude": lat, "longitude": lng},
                "measurements": [{"parameter": "pm25", "value": round(float(val), 1), "unit": "µg/m³"}],
            })
    return {"results": results} if results else OPENAQ_FALLBACK


_gdelt_cache = ProxyCache("GDELT", 43200, 3600, GDELT_FALLBACK)
_openaq_cache = ProxyCache("OpenAQ", 1800, 300, OPENAQ_FALLBACK)


def _http_get(url: str, timeout: int = 20) -> str:
    """Perform a GET request with a browser User-Agent and decode UTF-8 text."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json, text/plain, */*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _fetch_gdelt():
    """Query GDELT GeoJSON with progressively broader queries on non-429 failures.

    Raises:
        urllib.error.HTTPError: Immediately re-raised on HTTP 429 so `ProxyCache`
            applies the full rate-limit penalty instead of hammering GDELT.
        RuntimeError: If all fallback queries fail.
    """
    last_err = None
    for q in ("(tone>5 OR tone<-5)", "tone<-5", "worldnews"):
        url = f"https://api.gdeltproject.org/api/v2/doc/doc?query={urllib.parse.quote(q)}&mode=geoloc&format=geojson&maxrecords=75"
        try:
            txt = _http_get(url, timeout=25).strip()
            if not (txt.startswith("{") or txt.startswith("[")):
                raise ValueError("Invalid JSON from GDELT")
            return json.loads(txt)
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429:
                raise
        except Exception as e:
            last_err = e
    raise last_err or RuntimeError("GDELT fetch failed")


def _send_text(handler, text: str, status: int = 200):
    """Write a plain-text UTF-8 HTTP response via `handler`."""
    raw = text.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/plain; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def handle_dvg_get(handler, path: str, query_str: str):
    """Handle public `GET /api/dvg/proxy/*` geospatial and telemetry feed requests.

    Args:
        handler: Active `StudioHandler` instance.
        path: Request URL path.
        query_str: Raw query string (used by Celestrak `GROUP`/`FORMAT`).
    """
    qs = urllib.parse.parse_qs(query_str or "")
    if path == "/api/dvg/proxy/celestrak":
        # Strip unexpected characters before interpolating into the upstream Celestrak URL.
        group = re.sub(r"[^a-zA-Z0-9_-]", "", (qs.get("GROUP") or ["visual"])[0]) or "visual"
        fmt = re.sub(r"[^a-zA-Z0-9_-]", "", (qs.get("FORMAT") or ["tle"])[0]) or "tle"
        url = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT={fmt}"
        data = _celestrak_cache.get(lambda: _http_get(url, timeout=25))
        return _send_text(handler, data, 200) if data else _send_text(handler, "Service Unavailable", 503)

    if path == "/api/dvg/proxy/opensky":
        data = _opensky_cache.get(lambda: json.loads(_http_get("https://opensky-network.org/api/states/all", timeout=25)))
        return handler._send_json(data, 200) if data else handler._send_json({"error": "Service Unavailable"}, 503)

    if path == "/api/dvg/proxy/rainviewer":
        data = _rainviewer_cache.get(lambda: json.loads(_http_get("https://api.rainviewer.com/public/weather-maps.json", timeout=20)))
        return handler._send_json(data, 200) if data else handler._send_json({"error": "Service Unavailable"}, 503)

    if path == "/api/dvg/proxy/gdelt":
        data = _gdelt_cache.get(_fetch_gdelt)
        return handler._send_json(data, 200) if data else handler._send_json({"error": "Service Unavailable"}, 503)

    if path == "/api/dvg/proxy/openaq":
        data = _openaq_cache.get(_fetch_openaq)
        return handler._send_json(data, 200) if data else handler._send_json({"error": "Service Unavailable"}, 503)

    return handler._send_json({"error": f"Unknown DVG proxy route: {path}"}, 404)


def _call_gemini_json(model: str, prompt: str, system_instruction: str = "", use_search: bool = False):
    """Invoke Gemini `generateContent` expecting JSON output, stripping any code fences.

    Args:
        model: Gemini model slug (e.g., `gemini-2.5-flash`).
        prompt: User prompt text.
        system_instruction: Optional system-level schema/role instruction.
        use_search: When `True`, enables Google Search grounding tool.

    Returns:
        Parsed JSON object or array from the model response.

    Raises:
        RuntimeError: If `GEMINI_API_KEY` is not set.
        urllib.error.HTTPError: On non-2xx responses from the Gemini API.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not configured on Cloud Run")
    req_body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    if system_instruction:
        req_body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if use_search:
        req_body["tools"] = [{"google_search": {}}]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(req_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        g_res = json.loads(r.read().decode("utf-8"))
    parts = ((g_res.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    txt = "".join(p.get("text", "") for p in parts).strip()
    # Defensive strip in case the model wraps JSON in markdown fences despite responseMimeType.
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
    txt = re.sub(r"\s*```$", "", txt).strip()
    return json.loads(txt or "{}")


def handle_dvg_post(handler, path: str, body: dict):
    """Handle authenticated `POST /api/dvg/gemini/*` intelligence routes.

    Supports regional early-warning analysis (`analyze-region`), live camera
    discovery (`discover-cameras`), and SSE-streamed global event scans
    (`global-scan`).

    Args:
        handler: Active `StudioHandler` instance.
        path: Request URL path.
        body: Parsed JSON request body.
    """
    if path == "/api/dvg/gemini/analyze-region":
        country = str(body.get("countryName") or "").strip()
        if not country or len(country) > 200:
            return handler._send_json({"error": "A valid countryName is required."}, 400)
        try:
            res = _call_gemini_json(
                "gemini-2.5-flash",
                f"You are an OSINT and strategic analysis AI. Provide a real-time early warning assessment for {country} using recent news and geopolitical events.",
                system_instruction='Return ONLY valid JSON: {"threatLevel":"Low"|"Elevated"|"High"|"Critical","summary":string,"recentActivity":string[],"predictiveAnalysis":string,"dataSources":string[]}.',
                use_search=True,
            )
            return handler._send_json(res, 200)
        except urllib.error.HTTPError as he:
            return handler._send_json({"error": f"Gemini HTTP {he.code}"}, 429 if he.code == 429 else 502)
        except Exception as exc:
            return handler._send_json({"error": str(exc)}, 500)

    if path == "/api/dvg/gemini/discover-cameras":
        country = str(body.get("country") or "").strip()
        if not country or len(country) > 200:
            return handler._send_json({"error": "A valid country is required."}, 400)
        coords = body.get("coords")
        coord_txt = f" near coordinates {coords['lat']}, {coords['lng']}" if isinstance(coords, dict) and "lat" in coords and "lng" in coords else ""
        try:
            cams = _call_gemini_json(
                "gemini-2.5-flash",
                f"Find 3-5 active public live webcam or traffic camera URLs for {country}{coord_txt}. Prioritize official DOT traffic cams, weather stations, or major landmark streams.",
                system_instruction='Return ONLY a JSON array of objects: [{"title":string,"url":string,"type":"traffic"|"weather"|"landmark","lat":number,"lng":number,"provider":string}].',
                use_search=True,
            )
            if not isinstance(cams, list):
                cams = cams.get("cameras", []) if isinstance(cams, dict) else []
            for c in cams:
                if isinstance(c, dict):
                    c["id"] = uuid.uuid4().hex[:9]
            return handler._send_json({"cameras": cams}, 200)
        except urllib.error.HTTPError as he:
            return handler._send_json({"error": f"Gemini HTTP {he.code}"}, 429 if he.code == 429 else 502)
        except Exception as exc:
            return handler._send_json({"error": str(exc)}, 500)

    if path == "/api/dvg/gemini/global-scan":
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()

        def send_ev(payload: dict):
            handler.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            handler.wfile.flush()

        try:
            send_ev({"type": "log", "message": "[System] Deploying Chronos Agent for global news search..."})
            search_data = _call_gemini_json(
                "gemini-2.5-flash",
                "Search for the top 8 most significant global news events happening in the last 24 hours across different continents with locations.",
                system_instruction='Return ONLY JSON: {"events":[{"title":string,"location":string,"description":string}]}.',
                use_search=True,
            )
            discovered = search_data.get("events", []) if isinstance(search_data, dict) else []
            send_ev({"type": "log", "message": f"[Chronos] Found {len(discovered)} significant global events."})
            send_ev({"type": "log", "message": "[System] Handing off data to Babel and Pathos for deep indexing..."})

            analyzed = _call_gemini_json(
                "gemini-2.5-flash",
                f"Act as a Multi-Agent Intelligence System (Chronos, Babel, Pathos). Analyze these events with precise lat/lng coordinates: {json.dumps(discovered)}",
                system_instruction='Return ONLY a JSON array: [{"title":string,"summary":string,"lat":number,"lng":number,"agents":{"chronos":{"eventType":string,"timestamp":string},"babel":{"language":string,"entities":string[],"context":string},"pathos":{"toneScore":number,"intensity":string,"impact":string}}}].',
            )
            if not isinstance(analyzed, list):
                analyzed = analyzed.get("events", []) if isinstance(analyzed, dict) else []
            for ev in analyzed:
                if isinstance(ev, dict):
                    ev["id"] = uuid.uuid4().hex[:9]
                    tone = (((ev.get("agents") or {}).get("pathos") or {}).get("toneScore")) or 0
                    ev["color"] = "#ef4444" if tone < 0 else "#22c55e"

            send_ev({"type": "log", "message": "[Babel] Linguistic patterns mapped."})
            send_ev({"type": "log", "message": "[Pathos] Emotional resonance and impact scores finalized."})
            send_ev({"type": "log", "message": f"[System] AI Intelligence Scan Complete. Mapping {len(analyzed)} high-fidelity nodes."})
            send_ev({"type": "result", "events": analyzed})
        except Exception as exc:
            send_ev({"type": "error", "status": 500, "message": str(exc)})
        return

    return handler._send_json({"error": f"Unknown DVG Gemini route: {path}"}, 404)
