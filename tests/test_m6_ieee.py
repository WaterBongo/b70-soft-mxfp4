"""Guard the scope of the IEEE reference change against the frozen CPU code."""

import ast
import inspect
import textwrap

import torch

from verifier.m6_ieee import IEEEReference, rsqrt32, sqrt32
from verifier.m6_reference import Reference


class TensorRoots(ast.NodeTransformer):
    """Rewrite the original six tensor root sites, leaving math.sqrt alone."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "rsqrt":
                assert ast.unparse(node.func.value) == "torch" and len(node.args) == 1
                return ast.Call(ast.Name("rsqrt32", ast.Load()), node.args, [])
            if node.func.attr == "sqrt" and not node.args:
                return ast.Call(ast.Name("sqrt32", ast.Load()), [node.func.value], [])
        return node


def test_only_fp32_root_calls_changed():
    def parse(fn):
        return ast.parse(textwrap.dedent(inspect.getsource(fn)))

    changed = set()
    for name, method in vars(Reference).items():
        if not inspect.isfunction(method):
            continue
        if method is not getattr(IEEEReference, name):
            changed.add(name)
        assert ast.dump(TensorRoots().visit(parse(method))) == ast.dump(
            parse(getattr(IEEEReference, name))
        )
    assert changed == {"_rms", "_engram", "_hc", "_moe"}


def test_reciprocal_rounds_once():
    x = torch.tensor([2.0, 3.0, 4.0, 9.0, 10.0, 1.0e-20, 1.0e-6, 1.0])
    assert torch.equal(sqrt32(x), x.double().sqrt().float())
    assert torch.equal(rsqrt32(x), x.double().sqrt().reciprocal().float())
    assert not torch.equal(rsqrt32(x), sqrt32(x).reciprocal())
