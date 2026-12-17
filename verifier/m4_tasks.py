"""Fixed M4 tasks. Only prompt and tools belong in model inputs.

Run this file with --self-test to check the scorer and Linux sandbox.
No generated code executes in the scoring process. Oracle values remain here.
"""
import ast
import builtins
import ctypes
import json
import os
import re
import resource
import subprocess
import sys
from pathlib import Path


_CODE = [
    ("runs(xs)", "Count maximal runs of equal consecutive integers in a list.",
     [([[]], 0), ([[7]], 1), ([[1, 1, 2, 1, 1]], 3), ([[-1, 0, -1, 0]], 4)]),
    ("singletons(xs)", "Return the integers occurring exactly once, in input order, as a list.",
     [([[]], []), ([[2, 3, 2, 5, 4, 5]], [3, 4]), ([[4, 4, 4]], []), ([[5, -2, 0]], [5, -2, 0])]),
    ("pair_count(xs, target)", "Count index pairs i < j whose integer values sum to target.",
     [([[], 0], 0), ([[1, 1, 1, 1], 2], 6), ([[-1, 2, 0, 1, 2], 1], 3), ([[5], 10], 0)]),
    ("rotate(xs, k)", "Return a list rotated right by k >= 0 places. Handle empty lists and large k.",
     [([[], 2], []), ([[4], 0], [4]), ([[1, 2, 3], 7], [3, 1, 2]), ([[2, 5, 4, 1], 2], [4, 1, 2, 5])]),
    ("balanced(s)", "Return a bool indicating whether this string of just ( and ) is balanced.",
     [([""], True), ([")("], False), (["(()())()"], True), (["(()"], False), (["())("], False)]),
    ("longest(s)", "Return the first longest whitespace-separated word or the empty string if none.",
     [([""], ""), (["  \t "], ""), (["a bbb cc ddd"], "bbb"), (["red\nblue\tgreen"], "green")]),
    ("combine(a, b)", "Sum two string-to-int dictionaries by key. Return a dict retaining zero sums.",
     [([{}, {}], {}), ([{"a": 2}, {"a": -2}], {"a": 0}),
      ([{"x": 4, "y": -2}, {"x": 1, "z": 0}], {"x": 5, "y": -2, "z": 0}), ([{}, {"q": 9}], {"q": 9})]),
    ("maxima(rows)", "Return a list of maxima of each row of integers, using None for an empty row.",
     [([[]], []), ([[[]]], [None]), ([[[-3, -1], [], [5, 5]]], [-1, None, 5]), ([[[0], [2, 3]]], [0, 3])]),
]

_MATH = [
    ("A shop buys 36 mugs at $7 each. Four break. It sells the rest at $11 each. Profit in dollars?", 100),
    ("A tank is 3/5 full. Adding 72 liters makes it 9/10 full. How many liters are still missing?", 24),
    ("Three printers together print 450 pages in 5 minutes. How many pages do two identical printers print in 12 minutes?", 720),
    ("A jacket costs $160 before a 25% discount and then a 10% tax on the discounted price. Final dollars?", 132),
    ("Five quiz scores average 78. The lowest score, 62, is removed. What is the new average?", 82),
    ("A train travels 90 km at 60 km/h, stops 20 minutes, then travels 120 km at 80 km/h. Total minutes?", 200),
    ("Red and blue tiles are in a 3 to 5 ratio. After 12 red tiles are added, counts are equal. Original total?", 48),
    ("A 30 m by 18 m garden has a 2 m wide path inside all four edges. How many square meters are path?", 176),
]


def _tool(name, description, **fields):
    props = {key: ({"type": "string", "enum": spec} if isinstance(spec, list) else {"type": spec})
             for key, spec in fields.items()}
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {
            "type": "object", "properties": props, "required": list(props), "additionalProperties": False}}}


_TOOLS = [
    _tool("forecast", "Get city weather.", city="string", days="integer", unit=["C", "F"]),
    _tool("route", "Find a route.", origin="string", destination="string", mode=["walk", "bike", "car"]),
    _tool("hotel", "Find rooms.", city="string", nights="integer", guests="integer"),
    _tool("stock", "Check warehouse stock.", sku="string", warehouse="string"),
    _tool("order", "Order items.", sku="string", quantity="integer", express="boolean"),
    _tool("cancel", "Cancel a purchase.", order_id="string", refund="boolean"),
]

_CALLS = [
    ("Give me the next 3 days of weather for Oslo in Celsius.", [(0, ["Oslo", 3, "C"])]),
    ("Find a cycling route from Kyoto to Nara.", [(1, ["Kyoto", "Nara", "bike"])]),
    ("Find a room in Porto for two adults and one child for four nights.", [(2, ["Porto", 4, 3])]),
    ("Check inventory for SKU AB-29 at warehouse W03.", [(3, ["AB-29", "W03"])]),
    ("Buy two dozen units of SKU TEA-7 using standard shipping.", [(4, ["TEA-7", 24, False])]),
    ("Cancel order 0042-Q and request a refund.", [(5, ["0042-Q", True])]),
    ("First check Paris weather for 2 days in Fahrenheit, then find a Paris room for 1 guest for 3 nights.",
     [(0, ["Paris", 2, "F"]), (2, ["Paris", 3, 1])]),
    ("First cancel order X-07 without a refund, then order 6 of SKU K-3 with express shipping.",
     [(5, ["X-07", False]), (4, ["K-3", 6, True])]),
]


def tasks():
    result = []

    def add(kind, i, prompt, tools=None, **oracle):
        result.append(dict(id=f"{kind}-{i+1:02}", kind=kind, prompt=prompt, tools=tools, **oracle))

    for i, (sig, question, cases) in enumerate(_CODE):
        add("code", i, f"Write Python function {sig}. {question} Return only its definition. "
            "Use basic Python, no imports, annotations, helpers or I/O.",
            name=sig.split("(")[0], cases=cases)
    for i, (question, answer) in enumerate(_MATH):
        add("math", i, question + " Respond with just the integer, no units.", answer=answer)
    for i, (request, calls) in enumerate(_CALLS):
        expected = []
        for index, values in calls:
            fn = _TOOLS[index]["function"]
            args = dict(zip(fn["parameters"]["required"], values, strict=True))
            expected.append(dict(name=fn["name"], arguments=args))
        add("tool", i, request + " Return only the requested tool calls in order.",
            _TOOLS[:3] if calls[0][0] < 3 else _TOOLS[3:], expected=expected)
    return result

_SAFE = "abs all any bool dict enumerate float int len list max min range reversed set sorted str sum tuple zip".split()
_METHODS = "add append copy count endswith extend get index insert isdigit items join keys lower pop reverse sort split startswith strip update upper values".split()
_NODES = set("""
Module FunctionDef arguments arg Return Assign AugAssign For While If Break Continue Pass Expr
BoolOp BinOp UnaryOp IfExp Dict Set ListComp SetComp DictComp GeneratorExp comprehension
Compare Call keyword Constant Attribute Subscript Name List Tuple Slice Load Store
And Or Add Sub Mult Div Mod FloorDiv BitOr BitAnd Not UAdd USub Eq NotEq Lt LtE Gt GtE Is IsNot In NotIn
""".split())


def _validate(tree, name):
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError
    fn = tree.body[0]
    if (fn.name != name or fn.decorator_list or fn.returns or fn.args.defaults
            or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg):
        raise ValueError
    nodes = list(ast.walk(tree))
    if len(nodes) > 512:
        raise ValueError
    for node in nodes:
        if type(node).__name__ not in _NODES:
            raise ValueError
        if isinstance(node, ast.FunctionDef) and node is not fn:
            raise ValueError
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError
        if isinstance(node, ast.arg) and (node.annotation or node.arg.startswith("_")):
            raise ValueError
        if isinstance(node, ast.Attribute) and (node.attr not in _METHODS or not isinstance(node.ctx, ast.Load)):
            raise ValueError
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Attribute)
                                              or isinstance(node.func, ast.Name) and node.func.id in _SAFE):
            raise ValueError


def _isolate():
    if not os.getuid() or not os.geteuid() or sys.platform != "linux":
        raise RuntimeError("requires unprivileged Linux")
    for limit, value in ((resource.RLIMIT_AS, 128 << 20), (resource.RLIMIT_CPU, 1),
                         (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0),
                         (resource.RLIMIT_NPROC, 0)):
        resource.setrlimit(limit, (value, value))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x80000000)  # SCMP_ACT_KILL_PROCESS
    if not ctx:
        raise RuntimeError
    # Isolated interpreter, close_fds=True. Only the output pipe survives.
    for name in b"exit exit_group write brk mmap munmap mremap madvise futex rt_sigreturn".split():
        nr = lib.seccomp_syscall_resolve_name(name)
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
            raise RuntimeError
    os.close(0)
    os.close(2)
    # libseccomp sets no_new_privs on load for an unprivileged process.
    if lib.seccomp_load(ctx):
        os._exit(2)


def _worker(probe=False):
    source, name, inputs = json.load(sys.stdin)
    _isolate()
    if probe:
        os.open("/dev/null", os.O_RDONLY)  # self-test must terminate with SIGSYS
        os._exit(3)
    try:
        tree = ast.parse(source)
        _validate(tree, name)
        env = {"__builtins__": {n: getattr(builtins, n) for n in _SAFE}}
        exec(compile(tree, "<answer>", "exec"), env)
        outputs = [env[name](*args) for args in inputs]
        if any(type(v) is tuple for v in outputs):
            os._exit(6)
        data = json.dumps(outputs, allow_nan=False).encode()
        if len(data) > 4096:
            os._exit(4)
        os.write(1, data)
    except BaseException:
        os._exit(5)
    os._exit(0)


def _run(source, name, args, mode="--worker"):
    return subprocess.run([sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), mode],
                          input=json.dumps([source, name, args]).encode(), stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=3, close_fds=True, cwd="/", env={})


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def _schema(call, tools):
    if type(call) is not dict or set(call) != {"name", "arguments"}:
        return False
    types = {"string": str, "boolean": bool, "integer": int}
    for tool in tools:
        if tool["function"]["name"] == call["name"]:
            props = tool["function"]["parameters"]["properties"]
            a = call["arguments"]
            return (type(a) is dict and a.keys() == props.keys()
                    and all(type(a[k]) is types[v["type"]]
                            and ("enum" not in v or a[k] in v["enum"]) for k, v in props.items()))
    return False


def score(task, generated_text):
    """Grade a completion stripped of the model's EOT. No tool is executed."""
    text = generated_text.strip()
    if len(text) > 4096:
        return dict(passed=False, reason="too long")
    try:
        if task["kind"] == "math":
            valid = bool(re.fullmatch(r"[+-]?[0-9]+", text))
            return dict(passed=valid and int(text) == task["answer"], integer=valid)
        if task["kind"] == "tool":
            calls = []
            while text:
                match = re.match(r"<tool_call>(.*?)</tool_call>", text, re.S)
                if not match:
                    return dict(passed=False, reason="invalid tool markup")
                calls.append(json.loads(match[1], object_pairs_hook=_object))
                text = text[match.end():].lstrip()
            # Exact typed JSON equality enforces required keys, enums, arguments,
            # order and cardinality, including bool vs int and no extra properties.
            valid = bool(calls) and all(_schema(c, task["tools"]) for c in calls)
            return dict(passed=valid and _same(calls, task["expected"]), calls=len(calls),
                        schema_valid=valid)
        if task["kind"] != "code":
            raise ValueError
        fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", text, re.S)
        source = fence[1] if fence else text
        args, expected = zip(*task["cases"])
        child = _run(source, task["name"], args)
        if child.returncode:
            return dict(passed=False, reason="sandbox or runtime failure", exit=child.returncode)
        outputs = json.loads(child.stdout)
        correct = sum(_same(a, b) for a, b in zip(outputs, expected, strict=True))
        return dict(passed=correct == len(expected), correct=correct, total=len(expected))
    except subprocess.TimeoutExpired:
        return dict(passed=False, reason="timeout")
    except (ValueError, TypeError, RecursionError, OverflowError):
        return dict(passed=False, reason="invalid answer")

def _self_test():
    import signal
    good = [
        "return sum(i == 0 or x != xs[i-1] for i,x in enumerate(xs))",
        "return [x for x in xs if xs.count(x)==1]",
        "return sum(x+y==target for i,x in enumerate(xs) for y in xs[i+1:])",
        "if not xs: return []\n k %= len(xs)\n return xs[-k:]+xs[:-k]",
        "n=0\n for x in s:\n  n += 1 if x == '(' else -1\n  if n<0: return False\n return n==0",
        "return max(s.split(), key=len, default='')",
        "return {x:a.get(x,0)+b.get(x,0) for x in set(a)|set(b)}",
        "return [max(row) if row else None for row in rows]",
    ]
    all_tasks = tasks()
    assert len({t["id"] for t in all_tasks}) == 24
    for i, t in enumerate(all_tasks):
        if t["kind"] == "code":
            answer = f"def {_CODE[i][0]}:\n " + good[i]
            bad = f"def {_CODE[i][0]}: return 0"
        elif t["kind"] == "math":
            answer, bad = str(t["answer"]), str(t["answer"] + 1)
        else:
            answer = "\n".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in t["expected"])
            bad = answer.replace('"arguments"', '"args"')
        result = score(t, answer)
        assert result["passed"], (t["id"], result)
        assert not score(t, bad)["passed"]
    attacks = ["import os", "return xs.__class__", "return open('/etc/passwd')",
               "return eval('1')", "return 'x'*5000", "return [0]*10**9",
               "return [0]*999999999", "while True: pass"]
    for body in attacks:
        assert not score(all_tasks[0], "def runs(xs): " + body)["passed"]
    assert _run("", "", [], "--probe").returncode == -signal.SIGSYS
    print("PASS 24 good, 24 bad, 8 adversarial, seccomp blocked open")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        _self_test()
    elif sys.argv[1:] in (["--worker"], ["--probe"]):
        _worker(sys.argv[1] == "--probe")
