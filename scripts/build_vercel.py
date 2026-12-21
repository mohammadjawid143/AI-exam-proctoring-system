"""Prepare a minimal Vercel artifact: no credentials, private data, or native camera code."""
import json
import sys
from pathlib import Path
from shutil import copyfile

repo = Path(__file__).resolve().parents[1]
src = repo / "backend" / "static"
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
assets = out / "assets"
assets.mkdir(exist_ok=True)
html = (src / "index.html").read_text(encoding="utf-8")
html = html.replace("Exam Monitor · Review Desk", "Exam Monitor · Hosted FastAPI")
html = html.replace("PROCTORING WORKSTATION", "HOSTED FASTAPI")
html = html.replace("◆ Local only", "Synthetic only")
html = html.replace("LIVE OBSERVATION / HUMAN REVIEW", "HOSTED PYTHON API / HUMAN REVIEW")
html = html.replace("Monitor a local exam, inspect events, and decide what needs a closer look.",
                    "This dashboard is served by FastAPI. Start a synthetic session, review sample events, and export reports.")
html = html.replace('<option value="camera">Local camera · real detectors</option>', "")
for item in ("exam", "candidate"):
    html = html.replace(f'<input id="{item}"', f'<input readonly id="{item}"')
html = html.replace("CANDIDATE-01", "SAMPLE").replace("LOCAL HISTORY", "BROWSER HISTORY")
html = html.replace("Records stay on this computer. Preview frames are not archived.",
                    "Up to five anonymous demo sessions stay in this browser for up to one hour. No recording devices are used.")
html = html.replace("Local research workstation", "Hosted FastAPI · Synthetic sessions only")
html = html.replace('Synthetic only', 'Synthetic API · <a href="/live">Live webcam</a>', 1)
(assets / "index.html").write_text(html, encoding="utf-8")
for name in ("live.html", "live.css", "live.mjs", "vision.mjs", "gaze.mjs", "modules.mjs", "engines.mjs", "identity-worker.js", "object-worker.js", "audio-level.js"):
    copyfile(repo / "hosting" / "vercel" / "live" / name, assets / name)
js = (src / "app.js").read_text(encoding="utf-8").replace("Local API online", "Hosted FastAPI online")
js = js.replace("Local API unavailable", "Hosted FastAPI unavailable")
(assets / "app.js").write_text(js, encoding="utf-8")
copyfile(src / "style.css", assets / "style.css")
copyfile(repo / "hosting" / "vercel" / "app.py", out / "app.py")
copyfile(repo / "requirements-web.txt", out / "requirements.txt")
copyfile(repo / "hosting" / "vercel" / "build_models.py", out / "build_models.py")
deps = [line.strip() for line in (repo / "requirements-web.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")]
(out / "pyproject.toml").write_text(
    '[project]\nname = "exam-monitor-hosted"\nversion = "1.0.0"\n'
    'requires-python = ">=3.12,<3.13"\n'
    f'dependencies = {json.dumps(deps)}\n'
    '\n[tool.vercel.scripts]\nbuild = "python build_models.py"\n'
)
(out / ".gitignore").write_text("/public/model-assets/\n")
(out / ".python-version").write_text("3.12\n")
(out / "vercel.json").write_text(json.dumps({
    "$schema": "https://openapi.vercel.sh/vercel.json",
    "framework": "fastapi",
    "functions": {"app.py": {"includeFiles": "assets/**", "excludeFiles": "public/**"}},
    "headers": [{
        "source": "/model-assets/v1/:path*",
        "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}],
    }],
}, indent=2) + "\n")
