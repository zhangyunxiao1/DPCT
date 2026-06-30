from typing import Optional
import torch

# 注册到 DataTransforms
try:
    from .transforms_factory import DataTransforms
except Exception:
    from openpoints.transforms.transforms_factory import DataTransforms


@DataTransforms.register_module()
class RandomPointDropout:
    """
    随机点丢弃增强（保持点数不变）：
    - 对每个样本，随机采样丢弃比例 r ~ U(0, dropout_ratio)
    - 将被“丢弃”的点坐标替换为该样本第一个点的坐标（clone 后），保证 N 不变
    - 兼容 (N,3) 或 (B,N,3) 的 pos
    - 忽略 transforms 工厂广播的其他 kwargs
    参数:
      dropout_ratio: 最大丢弃比例上限（每个样本实际 r 随机于 [0, dropout_ratio]）
      inplace: 是否原地修改 data['pos']
    """
    def __init__(self, dropout_ratio: float = 0.1, inplace: bool = True, **kwargs):
        self.dropout_ratio = float(max(0.0, min(1.0, dropout_ratio)))
        self.inplace = bool(inplace)

    def _apply_single(self, pos: torch.Tensor):
        # pos: (N,3)
        N = pos.size(0)
        if N == 0 or self.dropout_ratio <= 0.0:
            return pos

        # 采样本次样本的丢弃比例 r ~ U(0, dropout_ratio)
        r = torch.rand((), device=pos.device) * self.dropout_ratio
        # 按 r 生成掩码（每个点独立）
        drop_mask = (torch.rand(N, device=pos.device) < r)
        # 保护第 0 个点，避免源/目的别名冲突
        drop_mask[0] = False

        if drop_mask.any():
            base = pos[0].clone()                                 # 防止与目标别名
            assign = base.unsqueeze(0).expand(drop_mask.sum().item(), -1)
            if self.inplace:
                pos[drop_mask] = assign
                return pos
            else:
                out = pos.clone()
                out[drop_mask] = assign
                return out
        return pos

    def __call__(self, data: dict):
        if data is None or 'pos' not in data:
            return data
        pos = data['pos']
        if not torch.is_tensor(pos):
            pos = torch.as_tensor(pos)

        if pos.dim() == 2 and pos.size(-1) == 3:
            data['pos'] = self._apply_single(pos if self.inplace else pos.clone())
        elif pos.dim() == 3 and pos.size(-1) == 3:
            # (B,N,3)：逐样本处理
            B, N, _ = pos.shape
            out = pos if self.inplace else pos.clone()
            for b in range(B):
                out[b] = self._apply_single(out[b])
            data['pos'] = out
        # 如需同步法线，可在此处对 data['normals'] 做相同处理
        return data