"""A bounded numeric-expression worker with no filesystem or network API."""

import ast
import json
import math
import resource
import statistics
import sys

STAT_FUNCTIONS = {
    name: getattr(statistics, name) for name in (
        "mean", "fmean", "median", "median_low", "median_high", "stdev", "pstdev",
        "variance", "pvariance", "geometric_mean", "harmonic_mean", "covariance",
        "correlation", "linear_regression", "quantiles", "mode", "multimode",
    )
}
FUNCTIONS = {"abs": abs, "sum": sum, "len": len, "min": min, "max": max, "round": round,
             "sorted": sorted, "zip": zip, "enumerate": enumerate, "list": list, "tuple": tuple,
             "float": float, "int": int, "all": all, "any": any}


def bounded_range(*args):
    result = range(*args)
    if len(result) > 10000:
        raise ValueError("range is limited to 10000 values")
    return result


def calculate(expression: str):
    if len(expression) > 20000:
        raise ValueError("Expression is too long")
    tree = ast.parse(expression, mode="eval")
    allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Store, ast.List, ast.Tuple,
               ast.Dict, ast.Set, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
               ast.Call, ast.Attribute, ast.Subscript, ast.Slice, ast.ListComp, ast.GeneratorExp,
               ast.comprehension, ast.keyword, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"Unsupported expression: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Private names are not allowed")
        if isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name) or node.attr.startswith("_"):
                raise ValueError("Only math and statistics attributes are available")
            module = node.value.id
            if not ((module == "math" and hasattr(math, node.attr))
                    or (module == "statistics" and node.attr in STAT_FUNCTIONS)):
                raise ValueError("Only math and statistics attributes are available")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Attribute)
            or isinstance(node.func, ast.Name) and node.func.id in {*FUNCTIONS, "range"}
        ):
            raise ValueError("Unsupported function call")
    return eval(compile(tree, "<calculation>", "eval"),
                {"__builtins__": {}, **FUNCTIONS, "range": bounded_range,
                 "math": math, "statistics": statistics})


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    try:
        value = calculate(json.loads(sys.stdin.read())["expression"])
        output = json.dumps({"result": value}, ensure_ascii=False, allow_nan=False)
        if len(output) > 20000:
            raise ValueError("Calculation output is too large")
        print(output)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        raise SystemExit(1)
