"""Append signed jobs or set priorities for a running controller. See docs/QUEUE_HANDOFF.md."""
import argparse
import base64
import json
from pathlib import Path

if __package__:
    from scripts import gpu_queue as q
    import sys
    sys.path.insert(0, str(q.ROOT / "scripts"))
else:
    import gpu_queue as q
import consolidate_queue as c
from scripts import live_queue as live


def controller(api, job_id):
    job = api.inspect_job(namespace=q.NS, job_id=job_id)
    env = job.environment
    if (job.labels.get("gpu-queue-controller") != "1" or env.get("QUEUE_CONTROL_VERSION") != "1"
            or env.get("STOP_LIST_REPO", q.STOP_REPO) != q.STOP_REPO):
        raise ValueError("Expected a live-control controller on the selected dataset")
    queues = c.unpack(env["QUEUE_B64"])
    specs = [s for rows in queues.values() for s in rows]
    if env.get("SOURCES"):
        originals, archives = c.merge(c.read_sources(api, env["SOURCES"].split()))
        if originals != queues or c.digest(queues, archives) != env["DIGEST"]:
            raise ValueError("Invalid source manifests")
        for spec in specs:
            spec["env"].update(archives[spec["labels"]["queue"]])
    else:
        for spec in specs:
            spec["env"].update({k: v for k, v in env.items() if k.startswith("CODE_B64_")})
    return specs, env.get("QUEUE_CHANNEL") or job_id, env.get("QUEUE_PUBLIC_KEY", "")


def effective(api, job_id):
    base, channel, public = controller(api, job_id)
    sha, stops = q.stop_fetch_hub(api, None)
    q.stop_normalize(stops)
    return live.apply(base, live.read(api, q.STOP_REPO, sha, channel), channel, public, q)


def append(config, channel, specs, signing_key):
    for spec in specs:
        key = spec["labels"]["queue"]
        if "HF_TOKEN" in spec["env"]:
            raise ValueError("Worker token cannot be published")
        data = dict(spec, env={k: v for k, v in spec["env"].items() if not k.startswith("CODE_B64_")})
        signature = signing_key.sign(live.payload(channel, data))
        entry = {"spec": data, "signature": base64.b64encode(signature).decode()}
        if config.setdefault("add", {}).setdefault(key, entry) != entry:
            raise ValueError(f"Conflicting job {key}")


def edit(api, job_id, change):
    from huggingface_hub.errors import HfHubHTTPError
    base, channel, public = controller(api, job_id)
    for attempt in range(3):
        sha, stops = q.stop_fetch_hub(api, None)
        q.stop_normalize(stops)
        config = live.read(api, q.STOP_REPO, sha, channel)
        change(config, channel)
        live.apply(base, config, channel, public, q)
        if q.controllers(api) != {job_id}:
            raise ValueError("Expected a single active controller")
        try:
            result = api.upload_file(path_or_fileobj=json.dumps(config, sort_keys=True).encode(),
                                     path_in_repo=f"queues/{channel}.json", repo_id=q.STOP_REPO,
                                     repo_type="dataset", parent_commit=sha,
                                     commit_message=f"Update queue {channel}")
            print("Submitted", result.oid)
            return
        except HfHubHTTPError as exc:
            if getattr(exc.response, "status_code", None) not in (409, 412) or attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("append")
    add.add_argument("controller")
    add.add_argument("file", type=Path, help="Local queue JSON built at a worker revision in this controller")
    add.add_argument("--key", required=True, action="append", help="Exact queue label, repeat for more")
    add.add_argument("--signing-key", required=True, type=Path)
    priority = sub.add_parser("priority")
    priority.add_argument("controller")
    priority.add_argument("key")
    priority.add_argument("level", choices=("high", "normal", "reset"))
    args = parser.parse_args()
    if args.action == "append":
        from cryptography.hazmat.primitives.serialization import load_pem_private_key
        key = load_pem_private_key(args.signing_key.read_bytes(), password=None)
        specs = [s for s in json.loads(args.file.read_text()) if s["labels"]["queue"] in args.key]
        if {s["labels"]["queue"] for s in specs} != set(args.key):
            parser.error("Unknown key in request")

        def change(config, channel):
            append(config, channel, specs, key)
    else:
        def change(config, channel):
            priorities = config.setdefault("priority", {})
            if args.level == "reset":
                priorities.pop(args.key, None)
            else:
                priorities[args.key] = args.level == "high"

    edit(q._api(), args.controller, change)


if __name__ == "__main__":
    main()
