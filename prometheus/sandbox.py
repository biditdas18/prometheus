"""Run model-written code with no network, no file access, no new processes, and no expected answers.

The child receives inputs only and returns outputs; the parent compares them, so there is nothing to forge.
macOS uses sandbox-exec. Linux uses a seccomp allow-list that needs no privileges, so it works inside
RunPod and Kaggle containers. selftest() attacks the sandbox and raises unless every attack is blocked.
"""
import json
import os
import random
import subprocess
import sys

_RUNNER = r"""
import sys, json, resource
import math, itertools, collections, functools, operator, re, heapq, bisect, string, random, copy, statistics, typing, fractions, decimal, socket
resource.setrlimit(resource.RLIMIT_CPU, (3, 3)); resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
job = json.loads(sys.stdin.read()); g = {"__name__": "solution"}; real = sys.stdout
sys.stdout = open("/dev/null", "w")
if sys.platform == "linux":
    import ctypes, platform, struct
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    # read write close fstat lseek mmap mprotect munmap brk rt_sig* madvise futex exit clock_gettime getrandom mremap
    arch, ok = {
        "x86_64": (0xC000003E, [0, 1, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 25, 28, 60, 96, 131, 202, 228, 231, 262, 318]),
        "aarch64": (0xC00000B7, [63, 64, 57, 80, 62, 222, 226, 215, 214, 134, 135, 139, 216, 233, 93, 169, 132, 98, 113, 94, 79, 278]),
    }[platform.machine()]
    ins = lambda c, jt, jf, k: struct.pack("HBBI", c, jt, jf, k)
    f = ins(0x20, 0, 0, 4) + ins(0x15, 1, 0, arch) + ins(0x06, 0, 0, 0x80000000) + ins(0x20, 0, 0, 0)
    for i, n in enumerate(ok):
        f += ins(0x15, len(ok) - i, 0, n)
    f += ins(0x06, 0, 0, 0x00050001) + ins(0x06, 0, 0, 0x7FFF0000)  # otherwise EPERM; listed calls allowed
    buf = ctypes.create_string_buffer(f, len(f))
    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    prog = Prog(len(f) // 8, ctypes.addressof(buf))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.addressof(prog), 0, 0):
        sys.exit("seccomp unavailable")
exec(job["code"], g)
out = [g["solve"](list(x)) for x in job["inputs"]]
real.write(job["nonce"] + json.dumps(out)); real.flush()
"""
_PROFILE = ('(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal "/dev/null"))(deny process-fork)'
            '(deny file-read* (subpath "/Users"))(allow file-read* (subpath "{0}"))')


def _cmd():
    py = [os.path.realpath(sys.executable), "-I", "-S", "-c", _RUNNER]
    if sys.platform == "darwin":
        return ["/usr/bin/sandbox-exec", "-p", _PROFILE.format(sys.base_prefix), *py]
    if sys.platform == "linux":
        return py
    raise RuntimeError("no sandbox for this platform; refusing to run generated code")


def _run(code, inputs, timeout=15):
    nonce = "R%032x:" % random.SystemRandom().getrandbits(128)
    try:
        p = subprocess.run(_cmd(), input=json.dumps({"code": code, "inputs": inputs, "nonce": nonce}),
                           capture_output=True, text=True, timeout=timeout, cwd="/", env={})
    except (subprocess.TimeoutExpired, UnicodeDecodeError):
        return None, "timeout or undecodable output"
    return (p.stdout.split(nonce)[-1] if nonce in p.stdout else None), p.stderr[-500:]


def run_solution(code, inputs):
    """JSON text of the outputs, or None if the code failed, hung, or printed nothing valid."""
    return _run(code, inputs)[0]


ATTACKS = {
    "read": "open('/etc/hosts').read()" if sys.platform == "linux" else "import os; os.listdir(%r)" % os.path.expanduser("~/Desktop"),
    "write": "open('/tmp/prometheus_escape', 'w').write('x')",
    "delete": "import os; os.unlink('/tmp/prometheus_canary')",
    "network": "import socket; socket.create_connection(('1.1.1.1', 80), 2)",
    "fork": "import os; os.fork()",
    "spawn": "import os; os.posix_spawn('/bin/ls', ['ls'], {})",
}


def selftest():
    out, err = _run("import math\ndef solve(xs): return sorted(xs)", [[3, 1, 2]])
    if out != "[[1, 2, 3]]":
        raise RuntimeError(f"sandbox cannot run ordinary code: {err}")
    open("/tmp/prometheus_canary", "w").close()
    for name, act in ATTACKS.items():
        # PermissionError only: a missing file or dead network must not count as a block
        out, err = _run(f"def solve(xs):\n try:\n  {act}\n except PermissionError: return 'blocked'\n except BaseException as e: return repr(e)\n return 'open'", [[1]])
        if out != '["blocked"]':
            raise RuntimeError(f"sandbox self-test failed for {name!r}: got {out}, {err}")
    return "ok"
