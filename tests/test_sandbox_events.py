"""Exercise the installed HF SDK's command parser without starting a job."""
import json
import unittest
from contextlib import nullcontext
from unittest.mock import Mock

import httpx2
from huggingface_hub.errors import SandboxError

from harbor_hf.hf_jobs import _ExecSandbox


class Chunks(httpx2.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


class SandboxEventTest(unittest.TestCase):
    def sandbox(self, chunks):
        self.server = Mock()
        self.response = httpx2.Response(200, stream=Chunks(chunks))
        self.server.stream.return_value = nullcontext(self.response)
        return _ExecSandbox(id="offline", server=self.server, local_id=None, owns_sandbox=False, owns_server=False)

    def test_unicode_and_chunk_boundaries(self):
        for separator in ("\u0085", "\u2028", "\u2029"):
            with self.subTest(separator=repr(separator)):
                text = "♬" + separator + "end\n"
                line = json.dumps({"data": text, "event": "stdout"}, separators=(",", ":"), ensure_ascii=False).encode()
                body = (line + b'\r\n\n{"event":"ping"}\n' +
                        line.replace(b"stdout", b"stderr") + b'\n{"event":"exit","exit_code":0}')
                for chunks in ([body], [body[i:i+1] for i in range(len(body))]):
                    stdout = []
                    result = self.sandbox(chunks).run("offline", on_stdout=stdout.append)
                    self.server.stream.assert_called_once()
                    self.assertEqual(stdout, [text])
                    self.assertEqual((result.stdout, result.stderr, result.exit_code), (text, text, 0))

    def test_damaged_stream_is_not_replayed(self):
        for body, error in [(b'{"data":"cut', json.JSONDecodeError),
                            (b'{"data":"ok","event":"stdout"}\n', SandboxError),
                            (b'{"data":"oops\n"}\n', json.JSONDecodeError)]:
            with self.assertRaises(error):
                self.sandbox([body]).run("offline")
            self.server.stream.assert_called_once()

    def test_file_stream_unchanged(self):
        with self.sandbox([b"raw"])._stream("GET", "/files/read") as response:
            self.assertIs(response, self.response)
