"""Build the synthetic, static deployment from the same dashboard UI."""
import re
import sys
from pathlib import Path
from shutil import copyfile

root = Path(__file__).resolve().parents[1]
source = root / "backend" / "static"
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
repo = "https://github.com/mohammadjawid143/AI-exam-proctoring-system"
html = (source / "index.html").read_text(encoding="utf-8").replace('"/static/', '"./')
html = html.replace('<script src="./app.js" defer>', '<script src="./engine.js" defer></script>\n<script src="./app.js" defer>')
html = html.replace("Exam Monitor · Review Desk", "Exam Monitor · Online Demo")
html = html.replace("PROCTORING WORKSTATION", "INTERACTIVE ONLINE DEMO")
html = html.replace('<span class="local">◆ Local only</span><a href="/docs">API ↗</a>',
                    f'<span class="local">Synthetic only</span><a href="{repo}">GitHub</a>')
html = html.replace("LIVE OBSERVATION / HUMAN REVIEW", "SIMULATED EXAM / HUMAN REVIEW")
html = html.replace("Monitor a local exam, inspect events, and decide what needs a closer look.",
                    "Try a simulated exam, filter example events, and download sample reports. No camera, microphone, or real participant data.")
html = html.replace('<option value="camera">Local camera · real detectors</option>', "")
for field in ("exam","candidate"):
    html = html.replace(f'<input id="{field}"', f'<input readonly id="{field}"')
html = html.replace("CANDIDATE-01", "SAMPLE")
html = html.replace("LOCAL HISTORY", "DEMO HISTORY")
html = html.replace("Records stay on this computer. Preview frames are not archived.",
                    "Only sessions in this tab are listed. Refreshing clears the demo history.")
html = html.replace('Local research workstation · Review before drawing conclusions',
                    f'Online demo · <a href="{repo}/blob/main/docs/QUICKSTART.fa.md">راهنمای نسخهٔ محلی</a>')
html = html.replace('<meta name="color-scheme" content="dark">','''<meta name="color-scheme" content="dark">
<meta name="description" content="Interactive exam-monitor demo with synthetic data, event filters and CSV/JSON export.">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; connect-src 'none'; img-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'">''')
(out / "index.html").write_text(html,encoding="utf-8")
js = (source / "app.js").read_text(encoding="utf-8")
js, count = re.subn(r"async function api\(path, body\) \{.*?\n\}", "const api = simulation.api;",js, count=1,flags=re.S)
assert count == 1
js, count = re.subn(r"function runPreview\(sid\) \{.*?\n\}", "",js,count=1,flags=re.S)
assert count == 1
js = js.replace("  if (camera) runPreview(state.id);\n", "")
js = re.sub(r"    if \(row.image\) \{.*?\n    \}\n", "",js,count=1,flags=re.S)
js = js.replace('el("csv").href = `/api/sessions/${state.id}/export?format=csv`;',
                'el("csv").href = "#"; el("csv").onclick = event => {event.preventDefault(); downloadDemo(state.id,"csv");};')
js = js.replace('el("json").href = `/api/sessions/${state.id}/export?format=json`;',
                'el("json").href = "#"; el("json").onclick = event => {event.preventDefault(); downloadDemo(state.id,"json");};')
js = js.replace("Local API online", "Online demo ready").replace("Local API unavailable", "Demo unavailable")
js = js.replace("Disconnected from the local monitor", "The demo could not continue")
assert "/api/" not in js and "await fetch(" not in js and 'downloadDemo(state.id,"json")' in js
(out / "app.js").write_text(js,encoding="utf-8")
copyfile(root / "demo" / "engine.js", out / "engine.js")
copyfile(source / "style.css", out / "style.css")
