import torch
import torch.distributed as dist
import torch.nn as nn

from cs336_basics.model import Embedding, Linear


class FSDP(nn.Module):
    """Fully-sharded data parallel wrapper (a simplified ZeRO stage 3).

    Every Linear/Embedding weight is split across ranks: each rank permanently stores only its own
    slice (the fp32 "master" shard, which is what the optimizer sees and updates). Right before a
    layer runs, forward or backward, its full weight is rebuilt with an all-gather and freed again
    right after use. In backward, each full gradient is reduce-scattered, so every rank ends up
    with just the (averaged) gradient for its own slice.

    Small layers (e.g. RMSNorm) are not worth sharding: they stay replicated on every rank and
    their gradients are all-reduced, like in DDP.
    """

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        # TODO: keep a reference to the wrapped module, and remember compute_dtype
        self.module = module
        self.compute_dtype = compute_dtype

        # TODO: remember this rank and the world size
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        # TODO: make every rank start from the same weights as rank 0 (before sharding!)
        for param in self.module.parameters():
            dist.broadcast(param, src=0)

        # TODO: find the layers to shard: every Linear and Embedding in the model
        #   (keep them in a list in forward order; the prefetching below needs "the next layers")
        self.sharded_layers = [m for m in self.module.modules() if isinstance(m, (Linear, Embedding))]
        self.sharded_params = set()
        self.shards = dict()
        # TODO: shard each of those layers (see _shard_layer)
        for layer in self.sharded_layers:
            self._shard_layer(layer)
            # TODO: register the hooks on each sharded layer:
            #   - forward pre-hook   (make sure the full weight is there; start prefetching later layers)
            #   - forward hook       (free the full weight after use)
            #   - backward pre-hook  (the full weight is needed again to compute gradients)
            #   (which nn.Module methods register these three?)
            layer.register_forward_pre_hook(self._forward_pre_hook)
            layer.register_forward_hook(self._forward_hook)
            layer.register_full_backward_pre_hook(self._backward_pre_hook)
            self.sharded_params.add(layer.weight)

        # TODO: the remaining (replicated) parameters, e.g. RMSNorm weights: register a hook that
        #   averages their gradients across ranks, like your DDP
        #   (careful not to also hook the sharded weights)
        for params in self.module.parameters():
            if params in self.sharded_params or not params.requires_grad:
                continue
            params.register_post_accumulate_grad_hook(self._replicated_grad_hook)

        # TODO: somewhere to store the handles of in-flight async collectives
        self.handles = []
        self.layer_index = {layer: i for i, layer in enumerate(self.sharded_layers)}

    # ---- sharding ----

    def _shard_layer(self, layer: nn.Module):
        # TODO: remember the full weight's shape (needed to rebuild it)
        layer.weight_shape = layer.weight.shape

        # TODO: keep only this rank's slice of the weight, as the layer's new nn.Parameter
        #   (which dimension do you split along? what if it doesn't divide evenly by world_size?)
        #   After this, layer.weight is the shard, so module.parameters() — and therefore the
        #   optimizer — only ever sees the shards.
        shard = torch.chunk(layer.weight, self.world_size, dim=0)
        layer.weight = nn.Parameter(shard[self.rank].clone())
        layer.gather_handle = None
        layer.bwd_handle = None
        layer.full_weight = None
        self.shards[layer] = layer.weight

    # ---- communication ----

    def _all_gather_weight(self, layer: nn.Module):
        # TODO: start an async all-gather of the layer's shard into a full-size buffer, keep the handle
        #   (with compute_dtype: cast the shard BEFORE communicating, to send fewer bytes)
        #   (skip it if this layer's full weight is already gathered or in flight)
        if layer.gather_handle is None:
            to_send = self.shards[layer].detach()
            if self.compute_dtype is not None:
                to_send = to_send.to(self.compute_dtype)
            out_tensor = torch.empty(layer.weight_shape, dtype=to_send.dtype, device=layer.weight.device)
            handle = dist.all_gather_into_tensor(out_tensor, to_send, async_op=True)
            layer.full_weight = out_tensor
            layer.gather_handle = handle

    def _wait_full_weight(self, layer: nn.Module):
        # TODO: wait for this layer's all-gather to finish, then make the layer's forward use the
        #   full weight instead of the shard
        #   (layer.forward reads self.weight: how will autograd connect the full weight's gradient
        #    back to the shard parameter? see _reduce_scatter_grad)
        layer.gather_handle.wait()
        del layer.weight
        layer.full_weight.requires_grad_(True)
        layer.weight = layer.full_weight
        layer.full_weight.register_hook(lambda grad: self._reduce_scatter_grad(layer, grad))

    def _free_full_weight(self, layer: nn.Module):
        # TODO: drop this rank's reference to the full weight so its memory can be reused,
        #   and point the layer back at its shard parameter
        del layer.weight
        layer.weight = self.shards[layer]
        layer.full_weight.untyped_storage().resize_(0)
        layer.gather_handle = None
    
    def _bwd_all_gather(self, layer: nn.Module):
        full_weight = layer.full_weight
        layer.full_weight.untyped_storage().resize_(full_weight.numel() * full_weight.element_size())
        to_send = self.shards[layer].detach()
        if self.compute_dtype is not None:
            to_send = to_send.to(self.compute_dtype)
        hanlde = dist.all_gather_into_tensor(full_weight.data, to_send, async_op=True)
        layer.bwd_handle = hanlde    

    def _reduce_scatter_grad(self, layer: nn.Module, full_grad: torch.Tensor):
        # Called in backward once the gradient of the layer's full weight is ready.

        # TODO: reduce-scatter full_grad so each rank receives the summed gradient of its own slice
        #   (async; keep the handle)
        out_tensor = torch.empty(self.shards[layer].shape, dtype=full_grad.dtype, device=full_grad.device)
        handle = dist.reduce_scatter_tensor(out_tensor, full_grad, op=dist.ReduceOp.SUM, async_op=True)
        self.handles.append((handle, out_tensor, self.shards[layer]))
        layer.full_weight.untyped_storage().resize_(0)
        layer.full_weight = None

    # ---- hooks ----

    def _forward_pre_hook(self, layer: nn.Module, inputs):
        # Runs right before layer.forward
        
        # Since it's idempotent, the call does nothing when a prefetch already started the gather, 
        # and it launches the gather when one didn't. 
        layer.forward_pos = len(self.forward_order)
        self.forward_order.append(layer)
        self._all_gather_weight(layer)
        self._wait_full_weight(layer)

    def _forward_hook(self, layer: nn.Module, inputs, output):
        # Runs right after layer.forward.
        self._free_full_weight(layer)
        i = self.layer_index[layer]
        if i+2 < len(self.sharded_layers):
            self._all_gather_weight(self.sharded_layers[i+2])
        
    def _backward_pre_hook(self, layer: nn.Module, grad_output):
        # Runs right before this layer's backward computation.
        if isinstance(layer, Embedding): # never reads weight
            return
        if layer.bwd_handle == None:  
            self._bwd_all_gather(layer)
        layer.bwd_handle.wait()
        layer.bwd_handle = None
        if layer.forward_pos > 0:
            prev = self.forward_order[layer.forward_pos - 1]
        if not isinstance(prev, Embedding):
            self._bwd_all_gather(prev)        # runs while this layer's backward computes
        
    
    def _replicated_grad_hook(self, param: torch.Tensor):
        # Runs once a replicated (non-sharded) parameter's gradient is ready.

        # TODO: start an async all-reduce that averages the gradient across ranks, keep the handle
        handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
        self.handles.append((handle, param.grad, param))

    # ---- public interface ----

    def forward(self, *inputs, **kwargs):
        # TODO: run the wrapped module
        self.forward_order = []
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        # Called after loss.backward() and before optimizer.step().

        # TODO: wait for every in-flight collective (reduce-scatters and all-reduces) to finish,
        #   finalize the gradients (average, fp32, shard shape), then reset for the next step
        for handle, out_tensor, shard in self.handles:
            handle.wait()
            shard.grad = (out_tensor / self.world_size).to(shard.dtype)
        
        self.handles.clear()
        

    def gather_full_params(self) -> dict[str, torch.Tensor]:
        # Used by the tests to compare against a non-parallel model.

        # TODO: return {name: full tensor} for every parameter of the wrapped module
        #   (names as in module.named_parameters(), e.g. "linear1.weight";
        #    sharded weights: all-gather the shards back to the full shape;
        #    replicated weights: return as-is)
        full_params = dict()
        for name, param in self.module.named_parameters():
            if param in self.sharded_params:
                out_tensor = torch.empty((param.shape[0] * self.world_size, *param.shape[1:]), dtype=param.dtype, device=param.device)
                dist.all_gather_into_tensor(out_tensor, param.detach(), async_op=False)
                full_params[name] = out_tensor
            else:
                full_params[name] = param
        
        return full_params