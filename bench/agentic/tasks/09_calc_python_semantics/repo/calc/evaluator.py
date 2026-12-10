"""Evaluate an AST (or expression text)."""
import math
import operator

from .errors import CalcError
from .nodes import BinOp, Call, Name, Num, UnaryOp
from .parser import parse

CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

FUNCTIONS = {
    "abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt,
    "floor": math.floor, "ceil": math.ceil, "hypot": math.hypot,
}


def _floordiv(a, b):
    return int(a / b)


def _mod(a, b):
    return math.fmod(a, b)


BINARY = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": _floordiv,
    "%": _mod,
    "**": operator.pow,
}

UNARY = {"-": operator.neg, "+": operator.pos}


def evaluate(expr, variables=None):
    """Evaluate expression text (or an AST from calc.parse) with optional variables."""
    tree = parse(expr) if isinstance(expr, str) else expr
    env = dict(CONSTANTS)
    env.update(variables or {})
    return _eval(tree, env)


def _eval(node, env):
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Name):
        if node.name not in env:
            raise CalcError("unknown name %r" % node.name)
        return env[node.name]
    if isinstance(node, UnaryOp):
        return UNARY[node.op](_eval(node.operand, env))
    if isinstance(node, BinOp):
        left = _eval(node.left, env)
        right = _eval(node.right, env)
        try:
            return BINARY[node.op](left, right)
        except ZeroDivisionError:
            raise CalcError("division by zero")
        except OverflowError:
            raise CalcError("numeric overflow")
    if isinstance(node, Call):
        func = FUNCTIONS.get(node.func)
        if func is None:
            raise CalcError("unknown function %r" % node.func)
        args = [_eval(arg, env) for arg in node.args]
        try:
            return func(*args)
        except (TypeError, ValueError) as e:
            raise CalcError("%s(): %s" % (node.func, e))
    raise CalcError("bad node %r" % (node,))
