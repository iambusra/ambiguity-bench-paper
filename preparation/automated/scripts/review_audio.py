#!/usr/bin/env python3
"""Local-only listening queue. No HF/Railway writes, uploads, or exclusions."""
import argparse
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import tempfile
from urllib.parse import parse_qs, urlsplit
import webbrowser

ASSETS = Path(__file__).resolve().parents[1] / "review-ui"
REASONS = {"", "no_audible_speech", "incomplete_sentence", "wrong_words", "noise_or_distortion",
           "unintelligible", "usable", "needs_second_listen", "label_uncertain", "other"}


def noise_flag(value):
    if value is not None and type(value) is not bool:
        raise ValueError("Noise assessment must be true, false, or null")
    return value


def export_decisions(data):
    # Absence in older records means not assessed, never an inferred No.
    return {**data, "decisions": {key: {**row,
        "noisy_but_understandable": noise_flag(row.get("noisy_but_understandable"))}
        for key, row in data["decisions"].items()}}


def priority(row):
    if "very_short" in row["quality_flags"]:
        return 0
    if row.get("longest_full_scale_run_samples", 0) >= 3:
        return 1
    if "very_quiet" in row["quality_flags"]:
        return 2
    return 3


def load_queue(report_path, batch, hf_root):
    report = json.loads(report_path.read_text())
    queue, files = [], {}
    for row in sorted(report["rows"], key=lambda r: (priority(r), r["hf_path"])):
        root = batch / "originals/audio" if row["source"] == "railway_snapshot" else hf_root
        relative = Path(row["hf_path"]).name if row["source"] == "railway_snapshot" else row["hf_path"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError("Missing audio or path outside configured archive")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
            raise ValueError("Audio differs from the audited original")
        item_id = hashlib.sha256(row["hf_path"].encode()).hexdigest()[:24]
        if item_id in files:
            raise ValueError("Duplicate queue identifier")
        files[item_id] = path
        queue.append({"id": item_id, "hf_path": row["hf_path"], "sha256": row["file_sha256"],
            "speaker_id": row["speaker_id"], "pair_id": row["pair_id"], "reading": row["reading"],
            "text": row.get("text") or "Target text unavailable",
            "interpretation": row.get("intended_interpretation") or row.get("candidate_intended_interpretation") or "Interpretation unavailable",
            "label_status": row.get("label_status", "unknown"), "source": row["source"],
            "duration_sec": row.get("duration_sec"), "rms_dbfs": row.get("rms_dbfs"),
            "silence_fraction": row.get("silence_fraction"), "flags": row["quality_flags"],
            "priority": priority(row), "rail_run": row.get("longest_full_scale_run_samples", 0)})
    return report, queue, files


class Decisions:
    def __init__(self, path, revision, queue):
        self.path, self.revision = path, revision
        self.items = {r["id"]: r for r in queue}
        if path.exists():
            self.data = json.loads(path.read_text())
            if self.data.get("hf_revision") != revision or self.data.get("schema_version") != 1:
                raise ValueError("Existing review belongs to another HF revision")
            for item_id, decision in self.data["decisions"].items():
                noise_flag(decision.get("noisy_but_understandable"))
                if item_id not in self.items or decision["sha256"] != self.items[item_id]["sha256"]:
                    raise ValueError("Existing decision does not match this queue")
        else:
            self.data = {"schema_version": 1, "hf_revision": revision, "applied_to_hf": False,
                         "decisions": {}, "history": []}

    def save(self, value):
        required = {"id", "decision", "reason", "notes", "expected_version"}
        if not isinstance(value, dict) or not required <= set(value) or set(value) - required - {"noisy_but_understandable"}:
            raise ValueError("Unexpected decision fields")
        item = self.items.get(value["id"])
        if item is None or value["decision"] not in {"keep", "exclude", "unsure"}:
            raise ValueError("Choose Keep, Exclude, or Unsure for a current recording")
        if value["reason"] not in REASONS or not isinstance(value["notes"], str) or len(value["notes"]) > 2000:
            raise ValueError("Invalid reason or notes")
        if value["decision"] == "exclude" and value["reason"] not in REASONS - {"", "usable", "needs_second_listen", "label_uncertain"}:
            raise ValueError("Choose an audio exclusion reason")
        if value["decision"] == "exclude" and value["reason"] == "other" and not value["notes"].strip():
            raise ValueError("Explain the other exclusion reason in Notes")
        old = self.data["decisions"].get(value["id"])
        # An older open browser may omit the new field. Preserve its saved value.
        noisy = noise_flag(value.get("noisy_but_understandable", (old or {}).get("noisy_but_understandable")))
        version = old["version"] if old else 0
        if value["expected_version"] != version:
            raise RuntimeError("This recording was changed in another tab. Reload before saving.")
        record = {k: item[k] for k in ("id", "hf_path", "sha256")}
        record.update(decision=value["decision"], reason=value["reason"], notes=value["notes"].strip(),
                      noisy_but_understandable=noisy,
                      version=version + 1, reviewed_at=datetime.now(timezone.utc).isoformat())
        # Build a new state first so failed disk writes never appear saved.
        updated = {**self.data, "decisions": {**self.data["decisions"], item["id"]: record},
                   "history": self.data["history"] + [record]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, prefix=".decision-", delete=False) as f:
                tmp = Path(f.name)
                json.dump(updated, f, indent=2, ensure_ascii=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        finally:
            if tmp and tmp.exists():
                tmp.unlink()
        self.data = updated
        return record


def byte_range(header, size):
    if header is None:
        return 0, size - 1, False
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()):
        raise ValueError("Invalid range")
    first, last = match.groups()
    if first:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
    else:
        start, end = max(0, size - int(last)), size - 1
    if start > end or start >= size:
        raise ValueError("Unsatisfiable range")
    return start, end, True


def handler_class(queue, files, decisions, token, port):
    origin = f"http://127.0.0.1:{port}"
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Audio URLs contain the local access token.

        def send_body(self, status, data, content_type="application/json", extra=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            for k,v in (extra or {}).items():
                self.send_header(k,v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def error(self, status, message):
            self.send_body(status, json.dumps({"error": message}).encode())

        def authenticated(self):
            if self.headers.get("Host") != f"127.0.0.1:{port}":
                return False
            provided = self.headers.get("X-Review-Token") or parse_qs(urlsplit(self.path).query).get("token", [""])[0]
            return secrets.compare_digest(provided, token)

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = urlsplit(self.path).path
            if self.headers.get("Host") != f"127.0.0.1:{port}":
                return self.error(403, "Local access only")
            assets = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                      "/style.css": ("style.css", "text/css; charset=utf-8")}
            if path in assets:
                name, mime = assets[path]
                return self.send_body(200, (ASSETS / name).read_bytes(), mime)
            if not self.authenticated():
                return self.error(403, "Open the link printed by the review launcher")
            if path == "/api/queue":
                return self.send_body(200, json.dumps({"revision": decisions.revision, "noise_flag_supported": True, "items": queue,
                    "decisions": export_decisions(decisions.data)["decisions"]}).encode())
            if path == "/api/export":
                return self.send_body(200, json.dumps(export_decisions(decisions.data), indent=2).encode())
            if path.startswith("/audio/"):
                audio = files.get(path.removeprefix("/audio/"))
                if audio is None:
                    return self.error(404, "Recording not in review queue")
                size = audio.stat().st_size
                try:
                    start,end,partial = byte_range(self.headers.get("Range"), size)
                except ValueError:
                    return self.send_body(416, b"", extra={"Content-Range": f"bytes */{size}"})
                with audio.open("rb") as f:
                    f.seek(start)
                    data = f.read(end-start+1)
                headers = {"Accept-Ranges": "bytes"}
                if partial:
                    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                return self.send_body(206 if partial else 200, data, mimetypes.guess_type(audio)[0] or "audio/wav", headers)
            self.error(404, "Not found")

        def do_POST(self):
            if not self.authenticated() or self.headers.get("Origin") != origin:
                return self.error(403, "Local page access required")
            if urlsplit(self.path).path != "/api/decision":
                return self.error(404, "Not found")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Invalid request size")
                value = json.loads(self.rfile.read(length))
                result = decisions.save(value)
            except (ValueError, TypeError, KeyError):
                return self.error(400, "Choose a decision and a valid reason. Notes are limited to 2,000 characters.")
            except RuntimeError as error:
                return self.error(409, str(error))
            except OSError:
                return self.error(500, "Could not save to disk. Your decision has not been saved.")
            self.send_body(200, json.dumps(result).encode())
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    report, queue, files = load_queue(args.report, args.batch, args.hf_root)
    store = Decisions(args.output / "decisions.json", report["hf_revision"], queue)
    token = secrets.token_urlsafe(32)
    server = HTTPServer(("127.0.0.1", args.port), handler_class(queue, files, store, token, args.port))
    url = f"http://127.0.0.1:{args.port}/#token={token}"
    print(f"Audio review: {url}", flush=True)
    print(f"{len(queue)} flagged recordings, {sum(r['priority'] < 3 for r in queue)} priority recordings. No cloud writes.", flush=True)
    print(f"Decisions: {store.path}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
