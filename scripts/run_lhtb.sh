#!/usr/bin/env bash
# Run a model (via HF Inference Providers) on Long-Horizon Terminal-Bench 2.0 (LHTB 2.0, 77 tasks)
# with Harbor 0.20.0 + LHTB's continue-until-timeout harness, sandboxed on HF Jobs.
# Meant to run inside an HF Job: MODE=lhtb scripts/launch_job.sh.
#
# Harness = the LHTB 2.0 protocol (SUBMIT-2.0.md in IntelligenceLab/LHTB-leaderboard;
# configs/examples/full_benchmark_2.0.yaml in https://github.com/zli12321/LHTB): terminus-2
# (json parser, temperature 1, summarization at 8000 free tokens), override_timeout_sec 10800
# (3 h), timeout_multiplier 1, one trial per task, continue_until_timeout with binary feedback
# and a verifier checkpoint every 30 min. Defaults for reasoning effort (high), max_tokens
# (32768) and continuation (same-conversation) follow the Hunyuan hy4 2.0 baseline
# (candidate-77/terminus-2__hunyuan-hy4-3h/metadata.yaml); the public example config uses
# max_tokens 16384 and provider-default reasoning. The checkpoint loop is LHTB's drop-in for
# Harbor 0.20.0 (harbor/trial/single_step.py, pinned below), plus:
#   - harbor_hf.lhtb_agent:LHTBTerminus2: terminus-2 with the resume() the drop-in calls
#     (LHTB_CONTINUATION = same-conversation | restart-per-phase)
#   - the drop-in scrubs /logs/verifier only for providers it knows copy logs out (daytona,
#     e2b); hf-jobs does too (no bind mounts), so it is added to that list.
#
# Env vars:
#   TASKS          comma-separated task names, or "all"      (default: all)
#   MODEL_ID       model repo id                              (default: tencent/Hy4-flash)
#   PROVIDER       Inference Provider                         (default: deepinfra)
#   N_ATTEMPTS / N_CONCURRENT                                 (default: 1 / 4)
#   AGENT_TIMEOUT  agent budget per task in seconds           (default: 10800, LHTB 2.0)
#   LHTB_CHECKPOINT_INTERVAL_SEC  interim verifier interval   (default: 1800, drop-in default)
#   LHTB_DATASET   Harbor Hub dataset                         (default: silrlab/long-horizon-terminal-bench-2.0)
#   HF_BILL_TO     org billed for inference and jobs
#   TRACES_REPO    private dataset for traces + run archive   (default: huggingface/lhtb-harbor-traces)
#   JOBS_DIR       Harbor output dir                          (default: ./jobs)
#   PRICE_IN / PRICE_OUT  $/token for Harbor's cost estimate  (default: Hy4-flash deepinfra)
#   REASONING_EFFORT (default: high; "default" = not sent)   MAX_TOKENS (default: 32768)
#   LHTB_CONTINUATION  same-conversation (default) | restart-per-phase
#   MAX_INPUT_TOKENS   context terminus-2 manages to (default: 262144; summarizes before it)
#   LHTB_TASK_IMAGES   hf (default): start sandboxes from the public HF container mirror of the task
#                      images (cr.hf.co/huggingface/lhtb-task-images-public, same digests; ~2x faster
#                      starts, no Docker Hub rate limits, 32 parallel starts); dockerhub: the original
#                      Docker Hub images (6 parallel starts). hf also starts the 3 separate verifiers
#                      from prebuilt dependency images ({task}-prefix-{hash}, see harbor_hf/dockerfile.py)
#   LHTB_URL_FILTER    1 (default): block the benchmark's own sources on allow_internet tasks
#                      (HF_JOBS_URL_DENYLIST); 0: unfiltered internet, as in the official runs
set -euo pipefail

TASKS="${TASKS:-all}"
MODEL_ID="${MODEL_ID:-tencent/Hy4-flash}"
PROVIDER="${PROVIDER:-deepinfra}"
MODEL="${MODEL_ID}:${PROVIDER}"
N_ATTEMPTS="${N_ATTEMPTS:-1}"
N_CONCURRENT="${N_CONCURRENT:-4}"
AGENT_TIMEOUT="${AGENT_TIMEOUT:-10800}"
LHTB_DATASET="${LHTB_DATASET:-silrlab/long-horizon-terminal-bench-2.0}"
TRACES_REPO="${TRACES_REPO:-huggingface/lhtb-harbor-traces}"
JOBS_DIR="${JOBS_DIR:-jobs}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${HF_TOKEN:?Set HF_TOKEN}"
export HF_TOKEN
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_JOBS_NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
export LHTB_CHECKPOINT_INTERVAL_SEC="${LHTB_CHECKPOINT_INTERVAL_SEC:-1800}"
export HB_VERIFIER_FEEDBACK_MODE=binary
export LHTB_CONTINUATION="${LHTB_CONTINUATION:-same-conversation}"
# Keep agents away from the benchmark's own answers on allow_internet tasks: the public LHTB repo
# holds every solution/ and tests/, the leaderboard dataset publishes trajectories, and agents
# were seen downloading both (docs/LHTB_contamination_report.md). Set HF_JOBS_URL_DENYLIST=""
# (e.g. LHTB_URL_FILTER=0) to run with unfiltered internet like the official harness.
# Hosts refused outright: the benchmark's sites, code-search engines and mirrors of GitHub, and
# generic fetch proxies (an agent got the hidden tests through sourcegraph.com's raw endpoint;
# another fetched pages through r.jina.ai). ".x" = x and its subdomains.
LHTB_DENY="zli12321.github.io,.harborframework.com,.sourcegraph.com,grep.app,.searchcode.com"
LHTB_DENY+=",.githack.com,.statically.io,.ghproxy.com,.ghproxy.net,kkgithub.com,.fastgit.org,.fastgit.xyz"
LHTB_DENY+=",gitclone.com,github.dev,vscode.dev,.gitpod.io,.githubpreview.dev,zhongzhi660.github.io"
LHTB_DENY+=",r.jina.ai,s.jina.ai,.allorigins.win,corsproxy.io,.translate.goog,webcache.googleusercontent.com"
LHTB_DENY+=",archive.ph,archive.today,archive.is,12ft.io"
# GitHub proxies/mirrors seen in Hy4 trajectories (ghfast.top served the hidden tests) and kin
LHTB_DENY+=",ghfast.top,.gh-proxy.com,.ghproxy.cn,.ghproxy.click,.ghps.cc,.gitmirror.com,.kgithub.com"
LHTB_DENY+=",.ghgo.xyz,.ghp.ci,.moeyy.xyz,.ddlc.top,.llkk.cc,.99988866.xyz,.mirror.ghproxy.com,.fgit.cf"
LHTB_DENY+=",.gitclone.com,.hub.fastgit.xyz,.github.do,.bgithub.xyz,.ghproxy.homeboyc.cn,.gh.con.sh"
# Intercepted hosts: requests whose URL contains a benchmark marker are refused, the rest pass.
MARKERS="zli12321 zhongzhi660 lhtb long-horizon-terminal intelligencelab silrlab harborframework"
for h in github.com api.github.com raw.githubusercontent.com codeload.github.com \
         objects.githubusercontent.com gist.github.com gist.githubusercontent.com \
         huggingface.co hf.co .hf.co hub.docker.com registry-1.docker.io auth.docker.io \
         .jsdelivr.net gitee.com codeberg.org gitlab.com bitbucket.org .archive.org; do
  for m in $MARKERS; do LHTB_DENY+=",$h/$m"; done
done
# On every intercepted host: LHTB's numeric GitHub repo and owner ids (Hy4 fetched the hidden tests
# via api.github.com/repositories/<id>/git/blobs/..., whose URLs name neither) and GraphQL (the
# query is in the body). Task names are added below once the tasks are downloaded.
LHTB_DENY+=",*/1292864285,*/60415163,api.github.com/graphql"
if [[ "${LHTB_TASK_IMAGES:-hf}" == "hf" ]]; then
  default_tpl='cr.hf.co/huggingface/lhtb-task-images-public:{task_lower}'  # (a `}` inside ${:-} ends it)
  export HF_JOBS_TASK_IMAGE_TEMPLATE="${HF_JOBS_TASK_IMAGE_TEMPLATE:-$default_tpl}"
  # Separate verifiers (3 tasks) build tests/Dockerfile per checkpoint: start from the prebuilt
  # pre-COPY prefix (public: no test files; harbor_hf/dockerfile.py) and replay only COPY onwards.
  default_prefix='cr.hf.co/huggingface/lhtb-task-images-public:{task_lower}-prefix-{hash}'
  export HF_JOBS_PREFIX_IMAGE_TEMPLATE="${HF_JOBS_PREFIX_IMAGE_TEMPLATE:-$default_prefix}"
  export HF_JOBS_MAX_PARALLEL_STARTS="${HF_JOBS_MAX_PARALLEL_STARTS:-32}"
fi
if [[ "${LHTB_URL_FILTER:-1}" == "1" ]]; then
  export HF_JOBS_URL_DENYLIST="${HF_JOBS_URL_DENYLIST-$LHTB_DENY}"
fi

# --- LHTB harness drop-in, pinned by commit + checksum ---------------------------------------
LHTB_COMMIT=679cd5ba069395410416fe569191462ef5125a35
DROPIN_SHA256=59a19a0a8aaaae209b8f6bafed79d43661525f1e1ba15cd3b3a7735c62bf266d
PKG=$(python3 -c "import harbor, os; print(os.path.dirname(harbor.__file__))")
python3 -c "import importlib.metadata as m; v=m.version('harbor'); assert v=='0.20.0', v"
curl -fsSL -o /tmp/single_step.py \
  "https://raw.githubusercontent.com/zli12321/LHTB/${LHTB_COMMIT}/harbor/patches/single_step.py.harbor-0.20.0"
echo "${DROPIN_SHA256}  /tmp/single_step.py" | sha256sum -c -
python3 - /tmp/single_step.py <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
for old, new in [
    ('_EPHEMERAL_LOG_PROVIDERS = frozenset({"daytona", "e2b"})',
     '_EPHEMERAL_LOG_PROVIDERS = frozenset({"daytona", "e2b", "hf-jobs"})'),
    ('raw_provider = getattr(self.config.environment, "type", "")',
     'raw_provider = getattr(self.config.environment, "type", "") or self.agent_environment.type()'),
]:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(p, "w").write(s)
EOF
cp "$PKG/trial/single_step.py" "$PKG/trial/single_step.py.orig"
cp /tmp/single_step.py "$PKG/trial/single_step.py"
rm -f "$PKG"/trial/__pycache__/single_step.*.pyc
python3 -c "
import harbor.trial.single_step as m
assert hasattr(m, '_AGENT_TREE_SIGNAL_CMD') and 'hf-jobs' in m._EPHEMERAL_LOG_PROVIDERS
print('LHTB drop-in active: feedback', m._resolve_verifier_feedback_mode(), '| checkpoint every', m.CHECKPOINT_INTERVAL_SEC, 's')
from harbor_hf.lhtb_agent import LHTBTerminus2; print('agent', LHTBTerminus2.name())"

# --- tasks (incl. hidden tests; stay inside this job and the private run archive) ------------
DATA_DIR="$JOBS_DIR/lhtb-data"
harbor download "$LHTB_DATASET" -o "$DATA_DIR" >/dev/null
TASK_ROOT=$(dirname "$(find "$DATA_DIR" -name task.toml | head -1)" | xargs dirname)
echo "Tasks: $(ls "$TASK_ROOT" | wc -l) in $TASK_ROOT"
# Paths of a copy of the benchmark (forks, mirrors, trajectories) contain the task names.
if [[ "${LHTB_URL_FILTER:-1}" == "1" && "${HF_JOBS_URL_DENYLIST:-}" == "$LHTB_DENY" ]]; then
  # (only distinctive ones: "2048" or "sokoban" would match ordinary URLs)
  for t in $(ls "$TASK_ROOT"); do (( ${#t} >= 12 )) && HF_JOBS_URL_DENYLIST+=",*/$t"; done
  export HF_JOBS_URL_DENYLIST
fi

# --- preflight: the inference route ----------------------------------------------------------
resp=$(curl -s https://router.huggingface.co/v1/chat/completions \
  -H "Authorization: Bearer $HF_TOKEN" -H "Content-Type: application/json" \
  ${HF_BILL_TO:+-H "X-HF-Bill-To: $HF_BILL_TO"} \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":5}")
echo "$resp" | grep -q '"choices"' || { echo "Router call failed: $resp"; exit 1; }
export OPENAI_API_KEY="$HF_TOKEN"  # terminus-2 calls the router from this process (LiteLLM)

JOB_NAME="${JOB_NAME:-lhtb2-$(echo "$MODEL_ID" | tr '/:' '--')-$(date -u +%Y%m%d-%H%M%S)}"
mkdir -p "$JOBS_DIR"
CONFIG="$JOBS_DIR/$JOB_NAME.yaml"
python3 - "$CONFIG" <<EOF
import json, os, sys
tasks = os.environ.get("TASKS", "all")
cfg = {
  "job_name": "$JOB_NAME", "jobs_dir": "$JOBS_DIR",
  "n_attempts": $N_ATTEMPTS, "n_concurrent_trials": $N_CONCURRENT, "timeout_multiplier": 1.0,
  "quiet": True,
  "environment": {"import_path": "harbor_hf.hf_jobs:HFJobsEnvironment",
                  "force_build": False, "delete": True},
  "agents": [{
    "import_path": "harbor_hf.lhtb_agent:LHTBTerminus2",
    "model_name": "openai/$MODEL",
    "override_timeout_sec": $AGENT_TIMEOUT,
    "kwargs": {
      "api_base": "https://router.huggingface.co/v1",
      "parser_name": "json", "temperature": 1,
      "enable_summarize": True, "proactive_summarization_threshold": 8000,
      "record_terminal_session": True,
      "llm_kwargs": ({"extra_headers": {"X-HF-Bill-To": os.environ["HF_BILL_TO"]}}
                     if os.environ.get("HF_BILL_TO") else {}),
      "llm_call_kwargs": {"temperature": 1, "max_tokens": int(os.environ.get("MAX_TOKENS", 32768)),
                          "timeout": 1800, "num_retries": 8,
                          **({} if os.environ.get("REASONING_EFFORT", "high") == "default"
                             else {"reasoning_effort": os.environ.get("REASONING_EFFORT", "high")})},
      "model_info": {"max_input_tokens": int(os.environ.get("MAX_INPUT_TOKENS", 262144)),
                     "max_output_tokens": int(os.environ.get("MAX_TOKENS", 32768)),
                     "input_cost_per_token": float(os.environ.get("PRICE_IN", 7e-08)),
                     "output_cost_per_token": float(os.environ.get("PRICE_OUT", 2.81e-07))},
    },
  }],
  "datasets": [{"path": "$TASK_ROOT",
                **({} if tasks == "all" else {"task_names": tasks.split(",")})}],
}
json.dump(cfg, open(sys.argv[1], "w"), indent=2)
EOF
echo "JOB_NAME=$JOB_NAME"; cat "$CONFIG" | grep -v -i "bearer"

LIVE_PID=""
if [[ -n "$TRACES_REPO" ]]; then
  python3 -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" --watch &
  LIVE_PID=$!
fi

set +e
harbor run -c "$CONFIG" --yes
status=$?
set -e

if [[ -n "$TRACES_REPO" ]]; then
  kill "$LIVE_PID" 2>/dev/null || true
  wait "$LIVE_PID" 2>/dev/null || true
  python3 -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" || status=1
  python3 -m harbor_hf.upload --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" \
    --replace-traces || status=1
fi
exit $status
