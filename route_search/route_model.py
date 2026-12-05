"""Residual-free stagewise serial/parallel Transformer route executor.

The encoder, readout, parameter shapes and initial random draws reproduce the
frozen base model. A route stage contains nonempty transformed branches. Its
output is their arithmetic mean. Only the explicitly labelled positive control
uses local residual additions; no model has a loop-level or input-reinjection
shortcut. This is a finite stagewise grammar, not an arbitrary DAG executor.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class RouteBlock(nn.Module):
    """Attention and MLP overwrite their input unless residual=True (control)."""

    def __init__(self, c, residual: bool = False):
        super().__init__()
        if c.dim % c.heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = c.heads
        self.dh = c.dim // c.heads
        self.residual = bool(residual)
        self.local_scale = float(c.local_scale)
        # Module construction order matches base.experiment.Block exactly.
        self.ln1 = nn.LayerNorm(c.dim)
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.proj = nn.Linear(c.dim, c.dim, bias=False)
        self.ln2 = nn.LayerNorm(c.dim)
        self.fc1 = nn.Linear(c.dim, c.expansion * c.dim, bias=False)
        self.fc2 = nn.Linear(c.expansion * c.dim, c.dim, bias=False)
        self.last_attention = None
        self.capture = False

    def forward(self, x, mask):
        z = self.ln1(x)
        batch, tokens, dim = z.shape
        q, k, v = self.qkv(z).view(
            batch, tokens, 3, self.heads, self.dh
        ).permute(2, 0, 3, 1, 4).unbind(0)
        if self.capture:
            attn = ((q @ k.transpose(-2, -1)) / math.sqrt(self.dh))
            attn = attn.masked_fill(~mask, -torch.inf).softmax(-1)
            self.last_attention = attn.detach()
            z = attn @ v
        else:
            z = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0
            )
        z = self.proj(z.transpose(1, 2).reshape(batch, tokens, dim))
        if self.residual:
            # Positive control only; never executed by a search candidate.
            x = self.local_scale * x + z
            return self.local_scale * x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        # Both sublayers overwrite: no identity edge, even a zero-weight edge.
        return self.fc2(F.gelu(self.fc1(self.ln2(z))))


class RouteModel(nn.Module):
    """Execute serial stages of parallel nonempty transformed branches.

    stages example: [["AB", "BA"], ["AB"]]. Letters index physical modules,
    so every occurrence of A uses the same module and accumulates its gradient.
    ``forward_from_state`` returns the final hidden state (not logits).
    """

    def __init__(self, c, stages: Sequence[Sequence[str]], residual: bool = False):
        super().__init__()
        if c.injection != 0:
            raise ValueError("Input reinjection is forbidden in this executor")
        if not c.tied:
            raise ValueError("Assign distinct route letters for untied controls")
        if not 1 <= c.layers <= 26:
            raise ValueError("Route executor supports 1 to 26 physical blocks")
        self.config = c
        self.residual = bool(residual)
        self.stages = tuple(tuple(branch for branch in stage) for stage in stages)
        self._stage_indices = self._compile(self.stages, c.layers)
        # Module construction/reset order exactly matches the frozen base.
        self.src_emb = nn.Embedding(c.nodes, c.dim)
        self.dst_emb = nn.Embedding(c.nodes, c.dim)
        self.role = nn.Embedding(2, c.dim)
        self.hop = nn.Linear(3, c.dim, bias=False)
        self.blocks = nn.ModuleList([RouteBlock(c, residual) for _ in range(c.layers)])
        self.final_norm = nn.LayerNorm(c.dim)
        self.head = nn.Linear(c.dim, c.nodes, bias=False)
        self.reset(c.init)
        tokens = c.nodes + 1
        mask = torch.ones(tokens, tokens, dtype=torch.bool)
        mask[:-1, -1] = False
        if c.mask == "causal":
            mask = torch.ones(tokens, tokens, dtype=torch.bool).tril()
        elif c.mask == "diagonal":
            mask = torch.eye(tokens, dtype=torch.bool)
            mask[-1, :] = True
        elif c.mask != "prefix":
            raise ValueError("Unknown attention mask")
        self.register_buffer("mask", mask, persistent=False)

    @staticmethod
    def _compile(stages, physical_blocks):
        if not stages:
            raise ValueError("A route must contain at least one stage")
        compiled = []
        for stage in stages:
            if not stage:
                raise ValueError("A stage must contain at least one branch")
            branches = []
            for branch in stage:
                if not isinstance(branch, str) or not branch:
                    raise ValueError("Every branch must be a nonempty string")
                ids = tuple(ord(ch) - ord("A") for ch in branch)
                if any(i < 0 or i >= physical_blocks for i in ids):
                    raise ValueError("Route letter is outside the physical block set")
                branches.append(ids)
            compiled.append(tuple(branches))
        return tuple(compiled)

    def reset(self, kind):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if kind == "orthogonal":
                    nn.init.orthogonal_(m.weight)
                else:
                    nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.2)

    def encode(self, batch):
        edge = self.src_emb(batch["src"]) + self.dst_emb(batch["dst"]) + self.role.weight[0]
        query = self.src_emb(batch["start"]) + self.hop(batch["bits"]) + self.role.weight[1]
        return torch.cat((edge, query[:, None]), 1)

    def readout(self, x):
        return self.head(self.final_norm(x[:, -1]))

    def forward_from_state(self, x, stages_override=None, trace=False):
        stages = self._stage_indices if stages_override is None else self._compile(
            stages_override, len(self.blocks)
        )
        states = [x] if trace else None
        for stage in stages:
            outputs = []
            for branch in stage:
                branch_state = x
                for index in branch:
                    branch_state = self.blocks[index](branch_state, self.mask)
                outputs.append(branch_state)
            # Each output has passed through >=1 learned block. x is never a
            # member of outputs through an empty/identity branch.
            x = outputs[0] if len(outputs) == 1 else torch.stack(outputs, dim=0).mean(dim=0)
            if trace:
                states.append(x)
        return (x, states) if trace else x

    def forward(self, batch, trace=False):
        x = self.encode(batch)
        if trace:
            x, states = self.forward_from_state(x, trace=True)
            return self.readout(x), states
        return self.readout(self.forward_from_state(x))

    def route_metadata(self):
        counts = Counter(ch for stage in self.stages for branch in stage for ch in branch)
        return {
            "stages": [list(stage) for stage in self.stages],
            "physical_blocks": len(self.blocks),
            "block_calls": sum(counts.values()),
            "calls_per_block": dict(sorted(counts.items())),
            "min_serial_depth": sum(min(map(len, stage)) for stage in self.stages),
            "max_serial_depth": sum(max(map(len, stage)) for stage in self.stages),
            "fusion": "mean_of_transformed_branches",
            "local_residual_control": self.residual,
            "loop_residual": False,
            "input_reinjection": False,
        }
