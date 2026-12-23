"""Tests for scripts/mlx_memory.py and scripts/probe_mlx_nudge.py.

These run anywhere (the Step 5 authoring box is x86_64 Linux): the memory
math is checked against fabricated safetensors packs with hand-computed
bills, and the EMPTY_NUDGE contract against a stub mlx-serve HTTP server and
synthetic pi session logs — no MLX runtime, no Mac, no network.
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mlx_memory as mem
import probe_mlx_nudge as probe

np = pytest.importorskip("numpy")
st = pytest.importorskip("safetensors.numpy")


# ---- mlx_memory: the exact bill -------------------------------------------------------------

def make_pack(tmp_path: Path, tensors: dict[str, np.ndarray], config: dict) -> Path:
    model_dir = tmp_path / "model"
    (model_dir / "model").mkdir(parents=True)
    st.save_file(tensors, str(model_dir / "model" / "model.safetensors"))
    (model_dir / "config.json").write_text(json.dumps(config))
    return model_dir


def test_weights_sum_reads_stored_dtype(tmp_path):
    """A 4-bit-looking pack stays 4-bit: bytes are the stored width."""
    tensors = {"w": np.zeros((1024, 1024), np.float16)}  # 2 MiB at F16
    model_dir = make_pack(tmp_path, tensors, {"num_hidden_layers": 1})
    weights, files = mem.weights_from_dir(model_dir)
    assert weights == pytest.approx(2 * 1024 * 1024 / 1e9)
    assert files == ["model.safetensors"]


def test_kv_full_attention_scales_with_context():
    cfg = {"layers": 4, "kv_heads": 2, "head_dim": 128}
    # per token: 2 kv heads * 128 dim * 2 (K+V) * 2 bytes = 1024 bytes
    assert mem.kv_gb(cfg, 1000, dtype_bytes=2) == pytest.approx(4 * 1000 * 1024 / 1e9)


def test_kv_hybrid_caps_sliding_layers():
    """13 full + 39 sliding (window 2048), the SelfForge-30B-Dense shape: the
    sliding layers stop growing at the window, the full layers never do."""
    cfg = {"layers": 52, "kv_heads": 2, "head_dim": 128,
           "sliding_window": 2048, "hybrid": list(range(13))}
    per_tok = 2 * 128 * 2 * 2
    at_1m = mem.kv_gb(cfg, 1_000_000)
    assert at_1m == pytest.approx((13 * 1_000_000 + 39 * 2048) * per_tok / 1e9)
    # below the window, sliding and full cost the same per layer
    small = mem.kv_gb(cfg, 1024)
    assert small == pytest.approx(52 * 1024 * per_tok / 1e9)


def test_kv_pattern_string_counts_from_cycle():
    cfg = {"layers": 8, "kv_heads": 1, "head_dim": 64,
           "sliding_window": 512, "sliding_pattern": "LLSSS"}
    per_tok = 1 * 64 * 2 * 2
    # 8 layers over the 5-cycle "LLSSS": L L S S S | L L S -> 4 full, 4 sliding
    assert mem.kv_gb(cfg, 4096) == pytest.approx((4 * 4096 + 4 * 512) * per_tok / 1e9)


def test_kv_gemma_convention_layer0_full_only_window():
    cfg = {"layers": 3, "kv_heads": 1, "head_dim": 64, "sliding_window": 256}
    per_tok = 1 * 64 * 2 * 2
    assert mem.kv_gb(cfg, 10_000) == pytest.approx((10_000 + 2 * 256) * per_tok / 1e9)


def test_measure_report_and_gate(tmp_path, capsys):
    tensors = {"w": np.zeros((512, 512), np.float16)}  # 0.5 MiB
    model_dir = make_pack(tmp_path, tensors, {"num_hidden_layers": 2, "num_key_value_heads": 2,
                                              "head_dim": 128, "hidden_size": 1024,
                                              "num_attention_heads": 8, "sliding_window": 2048,
                                              "full_attention_layers": [0]})
    sys.argv = ["mlx_memory.py", "measure", str(model_dir), "--ctx", "100000",
                "--overhead", "1.0", "--check", "--host-gb", "1"]
    with pytest.raises(SystemExit):  # the gate refuses above the wired limit
        mem.main()
    out = capsys.readouterr().out
    assert "MLX_MIN_UNIFIED_GB=" in out and "MLX_MEMORY_REFUSE" in out
    # a big host passes the same bill
    sys.argv = ["mlx_memory.py", "measure", str(model_dir), "--ctx", "100000",
                "--overhead", "1.0", "--check", "--host-gb", "4096"]
    mem.main()
    assert "MLX_MEMORY_OK" in capsys.readouterr().out
    sys.argv = []


def test_weights_from_dir_refuses_empty(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no"):
        mem.weights_from_dir(empty)


# ---- probe: the EMPTY_NUDGE contract --------------------------------------------------------

def turn(text="", tool_calls=None, stop="end_turn"):
    return {"type": "message_end", "message": {"role": "assistant", "stopReason": stop,
                                               "content": text, "toolCalls": tool_calls}}


def test_verify_recovers_a_single_empty_turn():
    entries = [turn("working"), turn(), turn("finished")]
    report = probe.verify_log(entries)
    assert report["empty_runs"] == 1 and report["recovered"] == 1
    assert not report["still_empty"] and not report["exhausted"]


def test_verify_flags_exhausted_budget():
    entries = [turn("start")] + [turn()] * 4  # 4 empties > the 3-nudge budget
    report = probe.verify_log(entries)
    assert report["still_empty"] and report["exhausted"]
    assert report["recovered"] == 0


def test_verify_flags_unspent_budget_as_harness_bug():
    entries = [turn(), turn()]  # two empties, no recovery, no exhaustion
    report = probe.verify_log(entries)
    assert report["still_empty"] and not report["exhausted"]


def test_verify_ignores_error_turns_like_pi_agent():
    entries = [turn(stop="error"), turn(stop="aborted")]
    report = probe.verify_log(entries)
    assert report["assistant_turns"] == 2 and report["empty_runs"] == 0


def test_verify_text_array_and_tool_call_not_empty():
    entries = [turn(text=[{"type": "text", "text": "  "}]),  # whitespace-only text: empty
               turn(tool_calls=[{"id": "1"}])]              # a tool call: not empty
    report = probe.verify_log(entries)
    assert report["empty_runs"] == 1 and not report["still_empty"]


class StubServe(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence the test log
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        mode = type(self).mode
        if self.path == "/health":
            self._send(200 if mode == "ok" else 503, {"status": mode})
        elif self.path == "/v1/models":
            rows = [{"id": "tiny/pack"}] if mode == "ok" else []
            self._send(200, {"data": rows})
        else:
            self._send(404, {})

    def do_POST(self):
        mode = type(self).mode
        if self.path == "/v1/chat/completions" and mode == "ok":
            self._send(200, {"choices": [{"message": {"content": "ok", "role": "assistant"}}]})
        else:
            self._send(500, {})


def serve_stub(mode):
    StubServe.mode = mode
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubServe)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_live_passes_against_stub():
    server, url = serve_stub("ok")
    try:
        rc = probe.cmd_live(arg_namespace(url=url, model="tiny/pack", min_ctx=0))
        assert rc == 0
    finally:
        server.shutdown()


def test_live_fails_on_model_absent_and_on_health():
    server, url = serve_stub("ok")
    try:
        assert probe.cmd_live(arg_namespace(url=url, model="other/pack", min_ctx=0)) == 1
    finally:
        server.shutdown()
    server, url = serve_stub("loading")
    try:
        assert probe.cmd_live(arg_namespace(url=url, model="tiny/pack", min_ctx=0)) == 1
    finally:
        server.shutdown()


def arg_namespace(**kw):
    return type("Args", (), kw)()
