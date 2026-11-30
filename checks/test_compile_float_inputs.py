"""#414: a Python float that changes between calls of a compiled block (a LoRA's strength: 0 for masked prior
preservation's forward, its own value for the training one) must not reach the graph as a 0-dim CPU tensor. torch
otherwise lifts it to one, inductor builds a CPU kernel for the arithmetic on it, and that needs a C++ compiler the pod
image doesn't have. init_compile specialises floats instead."""
import torch

from fizgig.modules.compile_util import init_compile


def _graph_inputs(fn, calls):
    seen = []

    def backend(gm, example_inputs):
        seen.append(list(example_inputs))
        return gm.forward

    import torch._dynamo
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    for args in calls:
        compiled(*args)
    torch._dynamo.reset()
    return [x for graph in seen for x in graph]


def test_changing_float_is_not_a_cpu_scalar_input():
    import torch._dynamo
    before = torch._dynamo.config.specialize_float
    try:
        init_compile()

        def block(x, s):
            if s:
                return x + x * s
            return x

        x = torch.ones(4)
        inputs = _graph_inputs(block, [(x, 0.0), (x, 0.125), (x, 0.0), (x, 0.125), (x, 0.25)])
        scalars = [t for t in inputs if torch.is_tensor(t) and t.dim() == 0]
        assert not scalars, f"a float reached the graph as a 0-dim tensor: {scalars}"
    finally:
        torch._dynamo.config.specialize_float = before
        torch._dynamo.reset()
