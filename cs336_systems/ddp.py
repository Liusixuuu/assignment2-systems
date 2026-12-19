import torch
import torch.distributed as dist
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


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
        for param in self.module.parameters():
            dist.broadcast(param, src=0)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        # Called after loss.backward() and before optimizer.step().

        # TODO: for each parameter that has a gradient:
        #   - all-reduce its gradient across ranks
        #   - turn the sum into an average
        #   (which parameters have no .grad? see ToyModel's no_grad_fixed_param)
        world_size = dist.get_world_size()
        for param in self.module.parameters():
            # Frozen parameters (requires_grad=False) never get a .grad, so there's nothing to sync.
            if param.grad is None:
                continue
            # Runs after backward (grads must exist), so a blocking call is fine: no compute left to overlap with.
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            # Sum of grads -> average (ReduceOp.AVG isn't supported by Gloo).
            param.grad.div_(world_size)


class NaiveDDPFlat(NaiveDDP):
    """NaiveDDP, but with one all-reduce for all gradients instead of one per parameter.

    Every collective call has a fixed launch/latency cost, so hundreds of small all-reduces (biases,
    norm weights) waste time. Copying all gradients into one flat buffer pays that cost once and
    sends one big message, which uses the link bandwidth better. The price is an extra copy in
    and out of the buffer (and the buffer's memory).
    """

    def finish_gradient_synchronization(self):
        grads = [p.grad for p in self.module.parameters() if p.grad is not None]
        if not grads:
            return
        # Concatenate every gradient into one contiguous 1-D tensor (this is a copy).
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(dist.get_world_size())
        # Split the flat buffer back into views shaped like each gradient, and copy them back.
        for grad, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
            grad.copy_(synced)


class DDPIndividualParameters(nn.Module):
    """DDP that overlaps gradient communication with the backward pass.

    Instead of waiting for backward to finish and then all-reducing every gradient, each parameter
    gets a hook that fires as soon as its gradient is ready. The hook launches an async all-reduce
    for that one parameter right away, so communication for later layers runs while autograd is
    still computing gradients for earlier layers.
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        # TODO: keep a reference to the wrapped module
        self.module = module

        # TODO: somewhere to store the handles returned by async collectives
        self.handles = []

        # TODO: make every rank start from the same weights as rank 0
        for param in self.module.parameters():
            dist.broadcast(param, src=0)
            # TODO: for each parameter that needs a gradient, register a hook that runs once its gradient is ready
            #   (which Tensor hook fires after the gradient is fully accumulated? think about tied weights)
            if param.requires_grad:
                #To automatically call a function on a parameter after its gradient has been accumulated in the backward pass
                param.register_post_accumulate_grad_hook(self._hook)

    def _hook(self, param: torch.Tensor):
        # Called during backward, as soon as param.grad is ready.

        # TODO: start an all-reduce of param.grad WITHOUT blocking, and keep its handle
        #   (how do you get the average? ReduceOp.AVG isn't supported by Gloo)
        handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
        self.handles.append(handle)

    def forward(self, *inputs, **kwargs):
        # TODO: run the wrapped module
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        # Called after loss.backward() and before optimizer.step().

        # TODO: wait for every in-flight all-reduce to finish, then reset for the next step
        for handle in self.handles:
            handle.wait()
        self.handles.clear()
        
        world_size = dist.get_world_size()
        for param in self.module.parameters():
            if param.grad is None:
                continue
            param.grad.div_(world_size)
