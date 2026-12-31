"""A local web page for the agent: pick a scene, type a request, see the routes in 3D.

    python -m web

The page is only reachable from this computer. It runs the same agent as run.py and saves no result
files; events go to the usual log.
"""
import argparse
import json
import os
import re
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from agent.llm_agent import EventLog, run_agent
from agent.providers import make_provider
from agent.scripted import ScriptedProvider
from agent.session import Session, load_scene
from navigation.validator import validate_scene
from run import ROOT, load_dotenv
from viewer.build import describe_steps, fill

DATASETS = ROOT / "datasets"
SCENES = [  # name, file, title, description
    ("A", DATASETS / "case_a.json", "One box", "Go around a single box."),
    ("B", DATASETS / "case_b.json", "Two boxes", "Two boxes and a 4 m height limit."),
    ("C", DATASETS / "case_c.json", "Blocked", "A wall fills the whole space."),
    ("city", ROOT / "web" / "scenes" / "city.json", "City", "Six towers of different heights."),
    ("open", ROOT / "web" / "scenes" / "open.json", "Open space", "Nothing in the way."),
]
MAX_BODY = 100_000
MAX_REQUEST = 1000
MAX_OBSTACLES = 60
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
       "connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'")


class Refused(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Stopped(BaseException):
    """Raised inside a run to end it. Not an Exception, so the agent does not treat it as a failure to retry."""


def live_model():
    """Name of the configured real model, or None when only the offline stand-in can be used."""
    try:
        provider = make_provider()
    except Exception:
        return None
    if not provider.live:
        return None
    if provider.name == "openai" and not provider.key and "api.openai.com" in provider.base:
        return None
    return provider.model


class Job(EventLog):
    """One run in a background thread. It is also the run's event log, which gives the live progress."""

    def __init__(self, request, session, mode):
        name = "offline_scripted_run.jsonl" if mode == "offline" else "live_llm_run.jsonl"
        super().__init__(os.environ.get("LOG_FILE") or ROOT / "logs" / name)
        self.id, self.request, self.session, self.mode = secrets.token_hex(8), request, session, mode
        self.state, self.events, self.result, self.error, self.stopping = "running", [], None, None, False

    def __call__(self, event, **data):
        if self.stopping:
            raise Stopped
        super().__call__(event, **data)
        self.events.append({"event": event, **data})

    def work(self):
        try:
            provider = ScriptedProvider() if self.mode == "offline" else make_provider()
            self.result = run_agent(self.request, self.session, provider, self)
            self.state = "done"
        except Stopped:
            self.state = "stopped"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.state = "failed"

    def view(self) -> dict:
        state, events = self.state, list(self.events)  # state first: "done" then implies every event is there
        out = {"state": state, "steps": describe_steps(events), "error": self.error}
        if state == "done":
            scene = self.session.scene
            out["run"] = {"name": self.id, "result": self.result, "bounds": scene["bounds"],
                          "obstacles": scene["obstacles"], "steps": out["steps"]}
            out["next"] = {"scene": scene, "preference": self.session.preference}
            out["understood"] = {k: v for e in events if e["event"] == "constraints_updated"
                                 for k, v in e["changed"].items()}
            out["not_done"] = self.result.get("agent", {}).get("not_done", "")
        return out


class Jobs:
    """At most one run at a time; the last one stays available."""

    def __init__(self):
        self.lock, self.job = threading.Lock(), None

    def start(self, body):
        job = Job(*self._checked(body))
        with self.lock:
            if self.job and self.job.state == "running":
                raise Refused(409, "Another request is still running. Stop it or wait for it to finish.")
            self.job = job
        threading.Thread(target=job.work, daemon=True).start()
        return job

    def get(self, job_id):
        job = self.job
        if not job or job.id != job_id:
            raise Refused(404, "That run is no longer available.")
        return job

    @staticmethod
    def _checked(body):
        if not isinstance(body, dict):
            raise Refused(400, "The request must be a JSON object.")
        request, mode, previous = body.get("request"), body.get("mode"), body.get("previous")
        if not isinstance(request, str) or not request.strip():
            raise Refused(400, "Type a request first.")
        if len(request) > MAX_REQUEST:
            raise Refused(400, f"Keep the request under {MAX_REQUEST} characters.")
        path = next((s[1] for s in SCENES if s[0] == body.get("scene")), None)
        if path is None:
            raise Refused(400, "Pick one of the scenes.")
        if mode not in ("offline", "live") or (mode == "live" and not live_model()):
            raise Refused(400, "That mode is not available. The README explains how to set up a real AI model.")
        try:
            scene, preference = load_scene(path), None
            if previous is not None:
                scene, preference = validate_scene(previous["scene"]), previous["preference"]
                if preference not in ("shortest", "clearance") or len(scene["obstacles"]) > MAX_OBSTACLES:
                    raise ValueError("unsupported settings")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Refused(400, f"The scene could not be used: {exc}") from None
        # "case B" in a request always means the supplied case files
        return " ".join(request.split()), Session(scene, DATASETS, preference), mode


def page() -> str:
    scenes = [{"name": n, "title": t, "text": d, "scene": load_scene(p)} for n, p, t, d in SCENES]
    return fill(Path(__file__).with_name("page.html"), {"scenes": scenes, "live": live_model()})


class Handler(BaseHTTPRequestHandler):
    timeout = 10  # seconds without data before a stalled client is dropped
    body_read = False

    def log_message(self, *args):
        pass

    def _reply(self, status, text, kind="application/json"):
        data = text.encode()
        self.send_response(status)
        for k, v in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", len(data)),
                     ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Content-Security-Policy", CSP)):
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise Refused(400, "Bad Content-Length.") from None
        if not 0 <= size <= MAX_BODY:
            raise Refused(413, "The request is too large.")
        self.body_read = True
        return self.rfile.read(size)

    def _drain(self):
        """Read what the client is still sending. Closing earlier can reset the connection and lose the reply."""
        self.close_connection = True
        size = self.headers.get("Content-Length") or ""
        if not self.body_read and size.isdecimal():
            self.rfile.read(min(int(size), 10 * MAX_BODY))

    def _handle(self, action):
        try:
            # Other websites open in the same browser must not be able to read this page or start runs.
            host = self.headers.get("Host", "")
            if urlsplit(f"//{host}").hostname not in ("127.0.0.1", "localhost"):
                raise Refused(403, "This page is only available on this computer.")
            if self.headers.get("Origin", f"http://{host}") != f"http://{host}":
                raise Refused(403, "Requests from other websites are refused.")
            self._reply(*action())
        except Refused as exc:
            self._drain()
            self._reply(exc.status, json.dumps({"error": str(exc)}))
        except ConnectionError:
            pass  # the browser went away

    def do_GET(self):
        self._handle(self._get)

    def do_POST(self):
        self._handle(self._post)

    def _get(self):
        if self.path.split("?")[0] == "/":
            return 200, page(), "text/html"
        m = re.fullmatch(r"/api/runs/(\w+)", self.path)
        if m:
            return 200, json.dumps(self.server.jobs.get(m[1]).view(), allow_nan=False)
        raise Refused(404, "Not found.")

    def _post(self):
        body = self._body()
        if self.headers.get_content_type() != "application/json":
            raise Refused(415, "Send JSON.")
        m = re.fullmatch(r"/api/runs/(\w+)/stop", self.path)
        if m:
            self.server.jobs.get(m[1]).stopping = True
            return 200, "{}"
        if self.path != "/api/runs":
            raise Refused(404, "Not found.")
        try:
            data = json.loads(body)
        except ValueError:
            raise Refused(400, "The request was not valid JSON.") from None
        return 202, json.dumps({"id": self.server.jobs.start(data).id})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows this would let two servers share one port


def create_server(port) -> Server:
    load_dotenv()
    server = Server(("127.0.0.1", port), Handler)
    server.jobs = Jobs()
    return server


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m web", description="Local web page for the navigation agent")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    a = p.parse_args(argv)
    try:
        server = create_server(a.port)
    except OSError as exc:
        print(f"could not start on port {a.port}: {exc}. Try another one with --port.", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Open {url} (press Ctrl+C to stop). Real AI model: {live_model() or 'not set up, using the offline stand-in'}",
          flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
