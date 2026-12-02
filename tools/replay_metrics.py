"""Send a metrics.jsonl (from an offline Kaggle session) to Supabase."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("KAI_LOCAL_LOG", None)
from kavora_ai import report
n = 0
for line in open(sys.argv[1], encoding="utf-8"):
    p = json.loads(line); kind = p.pop("kind"); report.send(kind, sync=True, **p); n += 1
print("replayed", n)
