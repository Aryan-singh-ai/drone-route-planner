"""CLI: python run.py --scene datasets/case_a.json --request "..." --out result.json [--session session.json]"""
import argparse
import json
import os
import sys
from pathlib import Path

from agent.llm_agent import EventLog, checked, run_agent
from agent.providers import make_provider
from agent.session import Session
from agent.tools import MAX_ATTEMPTS

ROOT = Path(__file__).resolve().parent


def read_dotenv(path=ROOT / ".env") -> dict:
    """Minimal .env reader (KEY=VALUE lines)."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_dotenv(path=ROOT / ".env"):
    """Real environment variables take precedence over .env."""
    for k, v in read_dotenv(path).items():
        os.environ.setdefault(k, v)


def default_log_file() -> str:
    """Separate files so real-LLM runs are never mixed with offline scripted runs."""
    scripted = os.environ.get("LLM_PROVIDER", "openai").strip().lower() == "scripted"
    return str(ROOT / "logs" / ("offline_scripted_run.jsonl" if scripted else "live_llm_run.jsonl"))


def error_result(request, code, message, scene_id="unknown"):
    return {"schema_version": "1.0", "scene_id": scene_id, "request": request, "status": "error",
            "preference": None, "constraints_applied": None, "routes": [], "recommended_route_id": None,
            "attempts": 0, "max_attempts": MAX_ATTEMPTS, "error": {"code": code, "message": message},
            "explanation": f"Request could not be processed ({code}): {message}"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Autonomous 3D navigation agent")
    p.add_argument("--scene", required=True)
    p.add_argument("--request", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--session")
    a = p.parse_args(argv)
    load_dotenv()
    log = EventLog(os.environ.get("LOG_FILE") or default_log_file())
    try:
        session = Session.start(a.scene, a.session)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        log("malformed_input", error=str(exc))
        result = error_result(a.request, "MALFORMED_INPUT", f"{type(exc).__name__}: {exc}")
        session = None
    else:
        try:
            provider = make_provider()
        except Exception as exc:
            log("provider_error", error=str(exc))
            result = checked(error_result(a.request, "LLM_FAILURE", str(exc), session.scene["id"]), session, a.request)
        else:
            result = run_agent(a.request, session, provider, log)
        session.history.append({"request": a.request, "status": result["status"], "scene_id": result["scene_id"]})
        if a.session:
            session.save(a.session)
    try:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"could not write result: {exc}", file=sys.stderr)
        return 1
    print(f"{result['status']}: {result['explanation']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
