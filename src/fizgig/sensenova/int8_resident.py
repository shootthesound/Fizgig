"""Keep SenseNova U1.6's int8 ConvRot weights in int8 on the load path.

The published file stores its Linears as codes in the ROTATED basis plus one fp32 scale per output
row. Decoding every one to bf16 costs 17.45 GiB on the understanding branch and 15.22 GiB on the
generation DiT; then the shared INT8 precision re-quantises that decode with a fresh per-row absmax,
which measured 0.90-8.62% away from the file's own weights. Neither step is needed. Leave the codes
where they are and move the rotation to the other side of the matmul: the regular Hadamard is
symmetric and orthogonal, so (x R)(W_rot)^T = x R R^T W^T = x W^T. That is
``minimax/convrot.py:ConvRotInt8Linear``, the same module H3 and Qwen Image 2.1 already train
against, so this file adds the placement and nothing new about the arithmetic.

An embedding is the exception: it gathers a row, so there is no matmul to fold R into and the
gathered row must be scaled and rotated on the way out. Keeping the 151936 x 4096 token table in
codes costs 0.58 GiB where decoding it costs 1.16 GiB.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from fizgig.minimax.convrot import ConvRotInt8Linear, rotate


class ConvRotInt8Embedding(nn.Module):
    """A frozen embedding whose rows stay int8: gather the codes, scale in fp32, undo the rotation.

    ``weight`` is a property rather than a parameter so nothing holds the decoded table alive and a
    dtype sweep cannot quietly turn the codes into bf16 — the same shape ``ConvRotInt8Linear`` uses
    for its Linears. The fp32 scale is applied per gathered row before the Hadamard, exactly as
    ``convrot.dequantize_int8_convrot`` does for a full matrix, so a row gather is bit-for-bit the
    row the dense load would have placed.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, *, padding_idx: Optional[int] = None,
                 rot: int = 256, compute_dtype=torch.bfloat16):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.rot = int(rot)
        self.compute_dtype = compute_dtype
        self.register_buffer("qdata", torch.empty(num_embeddings, embedding_dim, dtype=torch.int8),
                             persistent=False)
        self.register_buffer("wscale", torch.empty(num_embeddings, 1, dtype=torch.float32),
                             persistent=False)

    @property
    def weight(self):
        """The dense table in the true basis, materialized on demand for inspection, never in forward."""
        return rotate(self.qdata.float() * self.wscale.float(), self.rot).to(self.compute_dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        flat = input.reshape(-1).long()
        rows = self.qdata.index_select(0, flat)
        scale = self.wscale.index_select(0, flat)
        out = rotate(rows.to(torch.float32) * scale, self.rot)
        return out.to(self.compute_dtype).view(*input.shape, self.embedding_dim)


def keep_convrot(module: nn.Module, codes: torch.Tensor, scale: torch.Tensor, conf: dict[str, Any],
                 dtype: torch.dtype) -> Optional[nn.Module]:
    """The int8-resident twin of a meta `module`, filled from the file, or None if it must be decoded.

    None covers a dense weight, an unrotated marker and any module that is neither a Linear nor an
    Embedding: those go through the ordinary decode. A marker that claims int8_tensorwise ConvRot is
    the only case kept as stored — the same format both of this family's readers already refuse to
    guess at.
    """
    if (not isinstance(conf, dict) or conf.get("format") != "int8_tensorwise"
            or not conf.get("convrot")):
        return None
    rot = int(conf.get("convrot_groupsize", 256))
    # Built on meta: allocating an empty [out, in] codes buffer only to overwrite it two lines later
    # would have held a second copy of a 50 M-element tensor for the duration of the load.
    with torch.device("meta"):
        if isinstance(module, nn.Embedding):
            new = ConvRotInt8Embedding(module.num_embeddings, module.embedding_dim,
                                       padding_idx=module.padding_idx, rot=rot,
                                       compute_dtype=dtype)
        elif isinstance(module, nn.Linear):
            new = ConvRotInt8Linear(module.in_features, module.out_features,
                                    bias=module.bias is not None, rot=rot, compute_dtype=dtype)
        else:
            return None
    new.qdata = codes.contiguous()
    new.wscale = scale.float().reshape(-1, 1).contiguous()
    # A bias can sort before its weight in the file's names, so it may already have been placed on
    # the old module; carry it across rather than expect a second visit. If it sorts after, the
    # ordinary placement writes straight onto `new`, which has the matching bias parameter.
    if isinstance(new, ConvRotInt8Linear) and module.bias is not None and not module.bias.is_meta:
        new.bias = nn.Parameter(module.bias.detach().clone(), requires_grad=False)
    return new
