# For every TB 4.1 run whose results/<run>.json was rewritten by a relaunch, find each earlier job's last
# snapshot in the dataset history (commit titles "<run>: N trial(s) finished"; N drops when a new job starts).
import json, re, sys, collections
from huggingface_hub import HfApi, hf_hub_download
R = "OpenEvals/terminal-bench-harbor-traces"
api = HfApi()
cs = api.list_repo_commits(R, repo_type="dataset")[::-1]  # oldest first
pat = re.compile(r"^((?:tb41-pv2?|new2-tb41-pi|nemo-tb41-pi|nemo-tb41-max2?|tb41-srv|tb41-res|tb41-pv)-[\w.-]+?): (\d+) trial\(s\) finished")
hist = collections.defaultdict(list)
for c in cs:
    m = pat.match(c.title)
    if m:
        hist[m.group(1)].append((int(m.group(2)), c.commit_id, c.created_at.isoformat()[:16]))
out = {}
for run, h in sorted(hist.items()):
    segs, cur = [], [h[0]]
    for x in h[1:]:
        if x[0] < cur[-1][0]:
            segs.append(cur); cur = [x]
        else:
            cur.append(x)
    segs.append(cur)
    if len(segs) > 1:
        out[run] = [{"n": s[-1][0], "commit": s[-1][1], "at": s[-1][2], "first_at": s[0][2]} for s in segs]
        print(run, " | ".join(f"{s[0][2]}..{s[-1][2]} n={s[-1][0]}" for s in segs))
json.dump(out, open(sys.argv[1], "w"), indent=1)
