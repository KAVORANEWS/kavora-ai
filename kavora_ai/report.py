"""Send training progress to Supabase (edge function `kai-ingest`). Never crashes training if offline."""
import json, os, threading, urllib.request

URL = os.environ.get("KAI_INGEST_URL", "https://oqreqwvmawkvahcvsejx.supabase.co/functions/v1/kai-ingest")


def _post(payload):
    tok = os.environ.get("KAI_INGEST_TOKEN")
    if not tok or os.environ.get("KAI_OFFLINE") == "1":
        return None
    try:
        r = urllib.request.Request(URL, data=json.dumps(payload).encode(), method="POST",
                                   headers={"Content-Type": "application/json", "x-kai-token": tok})
        return json.loads(urllib.request.urlopen(r, timeout=20).read() or b"null")
    except Exception as e:
        print("report failed:", str(e)[:200], flush=True)
        return None


_threads = []


def send(kind, sync=False, **data):
    payload = {"kind": kind, **data}
    log = os.environ.get("KAI_LOCAL_LOG")          # always keep a local copy (replayed later if training ran offline)
    if log:
        try:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False, default=float) + "\n")
        except Exception:
            pass
    if sync:
        flush()
        return _post(payload)
    t = threading.Thread(target=_post, args=(payload,), daemon=True); t.start(); _threads.append(t)


def flush(timeout=30):
    """Wait for in-flight reports (keeps event order for the final status)."""
    while _threads:
        _threads.pop(0).join(timeout)
