"""AST node types."""
from collections import namedtuple

Num = namedtuple("Num", "value")
Name = namedtuple("Name", "name")
UnaryOp = namedtuple("UnaryOp", "op operand")
BinOp = namedtuple("BinOp", "op left right")
Call = namedtuple("Call", "func args")
