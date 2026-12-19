from typing import Any, Type

import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    """Optimizer state sharding (a simplified ZeRO stage 1).

    Every rank still holds the full model, but each parameter is "owned" by exactly one rank.
    A rank's wrapped optimizer only sees the parameters it owns, so it only keeps optimizer
    state (e.g. AdamW's two moment buffers) for ~1/world_size of the model. After each step,
    every owner sends its freshly updated parameters to the other ranks so all copies stay in sync.
    """

    def __init__(self, params, optimizer_cls: Type[Optimizer], **kwargs: Any):
        # TODO: remember this rank and the world size
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
    
        self.optimizer_cls = optimizer_cls
        self.kwargs = kwargs
        
        self.param_owner = {}                       # parameter -> rank that owns (updates) it
        self.shard_numel = [0] * self.world_size    # elements owned per rank so far, for balancing
        self.optimizer = None                       # wrapped optimizer; created below, after super()
        self.params = params

        # The base constructor normalizes `params` into groups, fills each group's missing
        # hyperparameters from `defaults`, and passes every group to self.add_param_group.
        # `params` may be a generator (e.g. model.parameters()), so only iterate it once: here.
        super().__init__(params, kwargs)

        # Build the wrapped optimizer over ONLY the parameters this rank owns, group by group,
        # so each group keeps its own hyperparameters (e.g. a different lr).
        local_groups = []
        for group in self.param_groups:
            owned = [p for p in group["params"] if self.param_owner[p] == self.rank]
            if owned:
                local_groups.append({**group, "params": owned})
        # A rank can own nothing (e.g. more ranks than parameters). Optimizers refuse an empty
        # parameter list, so leave self.optimizer as None; step() and add_param_group must handle that.
        if local_groups:
            self.optimizer = self.optimizer_cls(local_groups, **self.kwargs)


    def step(self, closure=None, **kwargs):
        # TODO: run the wrapped optimizer's step (updates only this rank's shard)
        loss = None
        if self.optimizer:    
            loss = self.optimizer.step(closure, **kwargs)

        # TODO: synchronize: every rank needs every updated parameter
        #   (which collective sends one rank's tensor to all others? which rank is `src` for each parameter?)
        for group in self.param_groups:
            for p in group["params"]:
                dist.broadcast(p, src=self.param_owner[p])
        # TODO: return the loss from the closure, like torch.optim.Optimizer.step does
        return loss

    def add_param_group(self, param_group: dict[str, Any]):

        # TODO: register the group with the super class too
        #   (so self.param_groups covers ALL parameters, e.g. for zero_grad)
        super().add_param_group(param_group)

        # TODO: assign each parameter in the group to an owner rank
        #   (how do you keep the shards roughly the same size? count tensors, or elements?)
        # find the param with smallest size -> assign
        for p in param_group["params"]:
            owner = None
            current_size = self.shard_numel[0]
            for i, size in enumerate(self.shard_numel):
                if owner == None or current_size > size:
                    owner = i
                    current_size = size
            self.param_owner[p] = owner
            self.shard_numel[owner] += p.numel()

        # TODO: hand the parameters this rank owns to the wrapped optimizer
        #   (keeping the group's own hyperparameters, e.g. its lr; the wrapped optimizer
        #    may not exist yet during the first calls from super().__init__)
        if self.optimizer is not None:
            owned = [p for p in param_group["params"] if self.param_owner[p] == self.rank]
            if owned:
                self.optimizer.add_param_group({**param_group, "params": owned})
