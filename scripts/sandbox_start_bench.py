"""Start N HF sandboxes at once from a list of images; report time-to-ready per sandbox.

    python start_bench.py LABEL IMAGES_FILE N OUT_JSON
"""
import json, statistics, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import Sandbox

label, images_file, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
images = [l.strip() for l in open(images_file) if l.strip()][:n]
results, lock = [], threading.Lock()
barrier = threading.Barrier(len(images))


def one(image):
    barrier.wait()  # all creates hit the API at the same moment
    t0 = time.time()
    rec = {"image": image}
    try:
        sbx = Sandbox.create(image=image, flavor="cpu-basic", namespace="huggingface", idle_timeout="10m",
                             labels={"harbor-test": "start-bench", "bench": label, "name": f"bench-{label}-{images.index(image)}"}, start_timeout=900)
        rec["ready_s"] = round(time.time() - t0, 1)
        rec["id"] = sbx.id
        try:
            sbx.kill()
        except Exception as e:
            rec["kill_error"] = str(e)[:200]
    except Exception as e:
        rec["error_s"] = round(time.time() - t0, 1)
        rec["error"] = str(e)[:400]
    with lock:
        results.append(rec)


t0 = time.time()
with ThreadPoolExecutor(len(images)) as ex:
    list(ex.map(one, images))
wall = round(time.time() - t0, 1)
ok = sorted(r["ready_s"] for r in results if "ready_s" in r)
summary = {"label": label, "n": len(images), "ok": len(ok), "failed": len(images) - len(ok), "wall_s": wall}
if ok:
    summary.update(median_s=statistics.median(ok), p90_s=ok[int(0.9 * (len(ok) - 1))], max_s=ok[-1], min_s=ok[0])
json.dump({"summary": summary, "results": results}, open(out, "w"), indent=1)
print(json.dumps(summary))
for r in results:
    if "error" in r:
        print("ERR", r["image"], r["error"][:200])
