"""SpaCoRe residual encoder and full-batch model construction."""

import hashlib

import numpy as np
import scanpy as sc
import torch
from SpaMV.spamv import SpaMV


class BoundaryEncoder(torch.nn.Module):
    def __init__(self, backbone, residual, latent):
        super().__init__()
        self.backbone = backbone
        self.latent = latent
        self.register_buffer("qx", torch.as_tensor(residual, dtype=torch.float32))
        initial = backbone.convs[0].lin_l.weight[:latent].detach().T.contiguous()
        self.weight = torch.nn.Parameter(initial.clone())

    def forward(self, x, edge_index, *args, **kwargs):
        output = self.backbone(x, edge_index, *args, **kwargs)
        mean, logvar = output.split(self.latent, dim=1)
        return torch.cat([mean + self.qx @ self.weight, logvar], dim=1)


def build_model(
    data, features, seed, device, epochs, second_weight_factor, learning_rate
):
    modalities = []
    for key in ("rna", "second"):
        adata = sc.AnnData(data[key].copy())
        adata.obs_names = data["barcodes"]
        adata.obsm["spatial"] = data["spatial"].copy()
        modalities.append(adata)
    widths = [ad.n_vars for ad in modalities]
    weights = [max(widths) / w for w in widths]
    weights[1] *= second_weight_factor
    model = SpaMV(
        modalities,
        interpretable=False,
        random_seed=seed,
        device=torch.device(device),
        batch_size=len(data["barcodes"]),
        max_epochs_stage1=epochs,
        learning_rate=learning_rate,
        weights=weights,
    )
    for i, omics in enumerate(model.omics_names):
        for prefix, latent in (("zs", model.zs_dim), ("zp", model.zp_dims[i])):
            key = f"{prefix}_encoder_{omics}"
            setattr(
                model.model,
                key,
                BoundaryEncoder(getattr(model.model, key), features[i], latent),
            )
    return model


def initial_hash(model):
    digest = hashlib.sha256()
    for name, param in sorted(model.model.named_parameters()):
        digest.update(name.encode())
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def apply_ablation(model, arm, shuffled=None):
    for i, omics in enumerate(model.omics_names):
        for prefix in ("zs", "zp"):
            key = f"{prefix}_encoder_{omics}"
            encoder = getattr(model.model, key)
            if arm == "off":
                setattr(model.model, key, encoder.backbone)
            elif arm == "shuffle":
                encoder.qx.copy_(torch.from_numpy(shuffled[i]))
