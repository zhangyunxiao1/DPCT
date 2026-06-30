from math import pi
import torch

# 注册到 DataTransforms
try:
    from .transforms_factory import DataTransforms
except Exception:
    # 兼容不同目录结构
    from openpoints.transforms.transforms_factory import DataTransforms


@DataTransforms.register_module()
class PointCloudRotate:
    """
    随机绕指定重力轴旋转点云。
    参数:
      gravity_dim: 旋转轴 (0=x, 1=y, 2=z)，默认 1 (y轴)
      angle: 长度为3的列表 [ax, ay, az]，采用“倍数 * pi”的约定。
             例：angle=[0, 2.0, 0] 表示绕 y 轴随机旋转 0~2π。
             若传标量，则仅对 gravity_dim 轴生效。
      **kwargs: 为了兼容 transforms 工厂会广播的多余参数（如 scale/jitter_sigma 等），这里显式接收并忽略。
    说明:
      - 仅旋转 data['pos'] (N,3) 或 (B,N,3)。如需同步旋转法线，可扩展为同时旋转 data['normals']。
    """
    def __init__(self, gravity_dim: int = 1, angle=(0.0, 2.0, 0.0), **kwargs):
        assert gravity_dim in (0, 1, 2)
        self.gravity_dim = int(gravity_dim)
        if isinstance(angle, (list, tuple)) and len(angle) == 3:
            ax, ay, az = angle
            self.angle = (float(ax), float(ay), float(az))
        else:
            a = float(angle)
            base = [0.0, 0.0, 0.0]
            base[self.gravity_dim] = a
            self.angle = tuple(base)
        # 忽略其他 kwargs（如 scale/jitter_sigma），以兼容工厂的统一传参

    def __call__(self, data):
        if data is None or 'pos' not in data:
            return data

        pos = data['pos']  # (N,3) or (B,N,3)
        if not torch.is_tensor(pos):
            pos = torch.as_tensor(pos)

        a = self.angle[self.gravity_dim]
        if a <= 0.0:
            return data

        theta = torch.rand((), device=pos.device) * (a * pi)  # 0 ~ a*pi
        c, s = torch.cos(theta), torch.sin(theta)
        gd = self.gravity_dim

        # 构造旋转矩阵（右手系）
        if gd == 0:   # 绕 x 轴
            R = torch.stack([
                torch.tensor([1, 0, 0], dtype=pos.dtype, device=pos.device),
                torch.stack([torch.tensor(0, dtype=pos.dtype, device=pos.device), c, -s]),
                torch.stack([torch.tensor(0, dtype=pos.dtype, device=pos.device), s,  c]),
            ], dim=0)
        elif gd == 1: # 绕 y 轴
            R = torch.stack([
                torch.stack([c, torch.tensor(0, dtype=pos.dtype, device=pos.device), s]),
                torch.tensor([0, 1, 0], dtype=pos.dtype, device=pos.device),
                torch.stack([-s, torch.tensor(0, dtype=pos.dtype, device=pos.device), c]),
            ], dim=0)
        else:         # 绕 z 轴
            R = torch.stack([
                torch.stack([c, -s, torch.tensor(0, dtype=pos.dtype, device=pos.device)]),
                torch.stack([s,  c, torch.tensor(0, dtype=pos.dtype, device=pos.device)]),
                torch.tensor([0, 0, 1], dtype=pos.dtype, device=pos.device),
            ], dim=0)

        # 应用旋转：支持 (N,3) 与 (B,N,3)
        if pos.dim() == 2 and pos.size(-1) == 3:
            data['pos'] = pos @ R.T
        elif pos.dim() == 3 and pos.size(-1) == 3:
            data['pos'] = torch.matmul(pos, R.T)  # (B,N,3) @ (3,3)
        # 其他形状不处理，原样返回
        return data