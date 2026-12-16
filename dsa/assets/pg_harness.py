"""Code playground harness: runs the reader's Python code and the tests of a "Try it yourself" block.

One file, two users:
  * the browser: playground.js loads it into Pyodide (in a Web Worker) and calls pg_main(job_json)
  * tools/check_code.py: imports it to check every playground's starter and reference solution
job = {"mode": "run" | "tests", "code": str, "function": str, "tests": [{"args": [...], "expected": ..., "show": bool}],
       "compare": "exact" | "unordered" | "unordered_deep" | "float"}
"""
import contextlib, copy, io, json, linecache, math, traceback

FILE = "<your code>"
MAX_OUT = 20000      # characters of printed output kept per run
MAX_REPR = 300       # characters shown for one value in the test table


class _Cap(io.StringIO):
    """stdout/stderr that stops growing after MAX_OUT characters."""
    def write(self, s):
        room = MAX_OUT - self.tell()
        if room > 0:
            super().write(s[:room] if len(s) > room else s)
            if len(s) > room:
                super().write("\n... (output cut here)\n")
        return len(s)


def _fmt(v):
    r = repr(v)
    return r if len(r) <= MAX_REPR else r[:MAX_REPR] + " ..."


def _tb(e):
    """A short traceback: only the frames that are in the reader's code."""
    frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == FILE]
    lines = (["Traceback (most recent call last):\n"] + traceback.format_list(frames)) if frames else []
    lines += traceback.format_exception_only(type(e), e)
    return "".join(lines).replace('File "%s", line' % FILE, "Line").rstrip()


def _norm(v, deep=False):
    """Make values comparable: tuples and sets become lists (sets sorted), recursively."""
    if isinstance(v, (list, tuple)):
        out = [_norm(x, deep) for x in v]
        return sorted(out, key=repr) if deep else out
    if isinstance(v, (set, frozenset)):
        return sorted((_norm(x, deep) for x in v), key=repr)
    if isinstance(v, dict):
        return {str(k): _norm(x, deep) for k, x in v.items()}
    return v


def _eq(a, b, floats):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) if floats else a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq(x, y, floats) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k], floats) for k in a)
    return type(a) == type(b) and a == b


def same(got, expected, mode="exact"):
    """True when the result matches. exact: equal (tuples count as lists); unordered: the order of the
    outer list does not matter; unordered_deep: no list order matters at any depth; float: numbers within 1e-6."""
    deep = mode == "unordered_deep"
    g, e = _norm(got, deep), _norm(expected, deep)
    if mode == "unordered" and isinstance(g, list) and isinstance(e, list):
        g, e = sorted(g, key=repr), sorted(e, key=repr)
    return _eq(g, e, mode == "float")


def _no_input(*_):
    raise RuntimeError("input() does not work here. Put the values in your code instead.")


def load(code, out):
    """Run the reader's code in a fresh namespace. Returns (namespace, error text or None)."""
    ns = {"__name__": "__main__", "input": _no_input}
    linecache.cache[FILE] = (len(code), None, code.splitlines(True), FILE)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(compile(code, FILE, "exec"), ns)
    except BaseException as e:      # SyntaxError, NameError, SystemExit ... all shown to the reader
        return ns, _tb(e)
    return ns, None


def run(code):
    out = _Cap()
    _, err = load(code, out)
    return {"ok": err is None, "out": out.getvalue(), "error": err}


def run_tests(code, fn, tests, compare="exact"):
    out = _Cap()
    ns, err = load(code, out)
    res = {"ok": err is None, "out": out.getvalue(), "error": err, "results": [], "passed": 0, "total": len(tests)}
    if err:
        return res
    f = ns.get(fn)
    if not callable(f):
        res["ok"] = False
        res["error"] = "Your code has no function named %s. Keep the line 'def %s(...):'." % (fn, fn)
        return res
    for i, t in enumerate(tests):
        args = copy.deepcopy(t["args"])
        call = "%s(%s)" % (fn, ", ".join(_fmt(a) for a in t["args"]))
        row = {"i": i + 1, "show": t.get("show", True), "input": call, "expected": _fmt(t["expected"]),
               "got": "", "pass": False, "error": None, "out": ""}
        cap = _Cap()
        try:
            with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(cap):
                got = f(*args)
            row["got"] = _fmt(got)
            row["pass"] = same(got, t["expected"], compare)
        except BaseException as e:
            row["error"] = _tb(e)
            row["got"] = type(e).__name__
        row["out"] = cap.getvalue()
        res["passed"] += row["pass"]
        res["results"].append(row)
    return res


def pg_main(job_json):
    """Entry point for the browser: JSON in, JSON out."""
    job = json.loads(job_json)
    if job["mode"] == "run":
        r = run(job["code"])
    else:
        r = run_tests(job["code"], job["function"], job["tests"], job.get("compare", "exact"))
    return json.dumps(r)
