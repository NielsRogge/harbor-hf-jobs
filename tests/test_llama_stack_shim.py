"""scripts/serve_llama.sh: the preloaded shim gives llama-server's threads large stacks (std::regex recursion in its tokenizer)."""
import ctypes
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "serve_llama.sh"
SHOW = ("import ctypes; c = ctypes.CDLL(None); a = ctypes.create_string_buffer(64); n = ctypes.c_size_t(); "
        "c.pthread_getattr_default_np(a); c.pthread_attr_getstacksize(a, ctypes.byref(n)); print(n.value)")


class StackShimTest(unittest.TestCase):
    def setUp(self):
        self.text = SCRIPT.read_text()
        self.block = re.search(r"# --- thread stack shim ---\n.*?# --- end thread stack shim ---\n", self.text, re.S).group(0)

    def test_server_is_started_with_it(self):
        self.assertRegex(self.text, r'LD_PRELOAD="\$STACK_SHIM[^\n]*" "\$LLAMA_SERVER" -m')
        self.assertLess(self.text.index(self.block), self.text.index("supervise_server &"))

    @unittest.skipUnless(shutil.which("gcc") and hasattr(ctypes.CDLL(None), "pthread_getattr_default_np"), "needs gcc and glibc")
    def test_default_thread_stack(self):
        out = subprocess.run(["bash", "-euo", "pipefail", "-c", self.block + 'LD_PRELOAD="$STACK_SHIM" "$0" -c "$1"',
                              sys.executable, SHOW], capture_output=True, text=True, check=True).stdout
        self.assertEqual(int(out.split()[-1]), 512 << 20)

    def test_without_gcc_it_warns_and_goes_on(self):
        out = subprocess.run([shutil.which("bash"), "-euo", "pipefail", "-c", self.block + 'echo "shim=[$STACK_SHIM]"'],
                             capture_output=True, text=True, check=True, env={**os.environ, "PATH": "/nonexistent"}).stdout
        self.assertIn("WARNING: no thread stack shim", out)
        self.assertIn("shim=[]", out)


if __name__ == "__main__":
    unittest.main()
