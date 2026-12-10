"""Boot an engine with the given boot arguments, print its measured graph times (ms), stop it.

    python tests/bootprobe.py --model PATH --gpu 2,3,4,5 --tag x -- --tp 4 --decode-buckets 1,4,16 ...
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from smoke import boot, stop
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--gpu", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
extra = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
logdir = os.path.join(os.path.dirname(os.path.dirname(HERE)), "logs", os.environ.get("GCPU_LOGDIR", "qwen32b"))
shm = f"gcpu_probe_{a.tag}"
p, ready = boot(a.model, a.gpu, shm, extra, os.path.join(logdir, f"probe_{a.tag}_boot.log"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
stop(p, shm)
print(json.dumps(dict(tag=a.tag, graph_ms=ready["graph_ms"], attn=ready.get("attn_backend"), load_s=ready["load_s"])), flush=True)
