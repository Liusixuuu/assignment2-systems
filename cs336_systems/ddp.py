import torch
import torch.distributed as dist
import torch.nn as nn


class NaiveDDP(nn.Module):
    """Naive distributed data parallel wrapper.

    Every rank holds a full copy of the model and runs forward/backward on its own shard of the batch.
    After backward, each parameter's gradient is all-reduced (one collective per parameter) and averaged,
    so every rank takes the same optimizer step and the copies stay identical.
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        # TODO: keep a reference to the wrapped module
        self.module = module

        # TODO: make every rank start from the same weights as rank 0
        #   (which collective sends one rank's tensor to all others? which tensors need it?)
        dist.broadcast(self.module.parameters(), src=0)

    def forward(self, *inputs, **kwargs):
        # TODO: run the wrapped module
        pass

    def finish_gradient_synchronization(self):
        # Called after loss.backward() and before optimizer.step().

        # TODO: for each parameter that has a gradient:
        #   - all-reduce its gradient across ranks
        #   - turn the sum into an average
        #   (which parameters have no .grad? see ToyModel's no_grad_fixed_param)
        pass
