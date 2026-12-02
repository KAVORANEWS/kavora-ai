"""Update web/models/index.json after an export and register the model in Supabase."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
name, label = sys.argv[1], sys.argv[2]
root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "models")
info = json.load(open(os.path.join(root, name, "kavora.json")))
idx_p = os.path.join(root, "index.json")
idx = json.load(open(idx_p)) if os.path.exists(idx_p) else {"models": []}
entry = {"name": name, "label": label, "params": info.get("params"), "size_mb": info.get("size_mb"), "step": info.get("step"),
         "tokens": info.get("tokens"), "note": f"{info.get('size','')} · run {info.get('run','')}"}
idx["models"] = [entry] + [m for m in idx["models"] if m["name"] != name]
json.dump(idx, open(idx_p, "w"), indent=1, ensure_ascii=False)
from kavora_ai import report
print(report.send("model", sync=True, name=name, run=info.get("run"), step=info.get("step"), tokens=info.get("tokens"),
                  params=info.get("params"), size_mb=info.get("size_mb"), path=f"models/{name}", is_default=not entry.get("smoke")))
