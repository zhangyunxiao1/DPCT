import torch
import torch.nn.functional as F


class PrototypeMemory(torch.nn.Module):
    """
    Maintain num_parts part prototype vectors with EMA updates and provide a supervised contrastive loss:
    - update: update prototypes with current-batch features and labels, with optional DDP all_reduce.
    - contrastive_loss: compute point-to-prototype softmax similarities and CE loss using ground-truth labels.
    """

    def __init__(self, num_parts: int, feat_dim: int, momentum: float = 0.9, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.num_parts = num_parts
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.register_buffer("prototypes", F.normalize(torch.randn(num_parts, feat_dim, device=device), dim=1))
        self.register_buffer("counts", torch.zeros(num_parts, dtype=torch.long, device=device))

    @torch.no_grad()
    def update(self, feats_bcn: torch.Tensor, labels_bn: torch.Tensor, distributed: bool = False):
        """
        feats_bcn: [B, C, N] point-wise features, preferably before the classifier head; logits can be used if unavailable.
        labels_bn: [B, N] point-wise part labels in [0, num_parts - 1].
        """
        B, C, N = feats_bcn.shape
        feats = feats_bcn.permute(0, 2, 1).reshape(-1, C)  # [B*N, C]
        labels = labels_bn.reshape(-1)                      # [B*N]
        valid = (labels >= 0) & (labels < self.num_parts)
        if valid.sum() == 0:
            return

        feats = F.normalize(feats[valid].detach(), dim=1)  # [M, C]
        labels = labels[valid].detach().long()             # [M]

        sums = torch.zeros(self.num_parts, self.feat_dim, device=feats.device, dtype=feats.dtype)
        cnts = torch.zeros(self.num_parts, device=feats.device, dtype=torch.long)

        sums.index_add_(0, labels, feats)
        cnts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.long))

        if distributed and torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
            torch.distributed.all_reduce(cnts)

        nonzero = cnts > 0
        if nonzero.any():
            new_proto = sums[nonzero] / cnts[nonzero].unsqueeze(1).clamp_min(1)
            new_proto = torch.nn.functional.normalize(new_proto, dim=1)
            old = self.prototypes[nonzero]
            self.prototypes[nonzero] = torch.nn.functional.normalize(
                self.momentum * old + (1 - self.momentum) * new_proto, dim=1
            )
            self.counts[nonzero] += cnts[nonzero]

    def contrastive_loss(self, feats_bcn: torch.Tensor, labels_bn: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
        """
        feats_bcn: [B, C, N]
        labels_bn: [B, N]
        """
        B, C, N = feats_bcn.shape
        z = feats_bcn.permute(0, 2, 1).reshape(-1, C)      # [B*N, C]
        y = labels_bn.reshape(-1)                           # [B*N]
        valid = (y >= 0) & (y < self.num_parts)
        if valid.sum() == 0:
            return feats_bcn.new_tensor(0.0)

        z = torch.nn.functional.normalize(z[valid], dim=1)  # [M, C]
        y = y[valid].long()                                 # [M]

        with torch.no_grad():
            P = torch.nn.functional.normalize(self.prototypes, dim=1)  # [num_parts, C]
        logits = torch.matmul(z, P.t()) / max(temperature, 1e-3)       # [M, num_parts]
        loss = torch.nn.functional.cross_entropy(logits, y)
        return loss
