"""DPCT block components: Grouping, LAPA, Part-Center, and Self-Pos Global."""
import numpy as np
from typing import List
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers import create_convblock1d, create_convblock2d, create_act, CHANNEL_MAP, \
    create_grouper, furthest_point_sample, random_sample, three_interpolation
from einops import rearrange, repeat

part_logger = logging.getLogger('ShapeNetPartNormal')
part_logger.setLevel(logging.WARNING)


def get_reduction_fn(reduction):
    reduction = 'mean' if reduction.lower() == 'avg' else reduction
    assert reduction in ['sum', 'max', 'mean']
    if reduction == 'max':
        pool = lambda x: torch.max(x, dim=-1, keepdim=False)[0]
    elif reduction == 'mean':
        pool = lambda x: torch.mean(x, dim=-1, keepdim=False)
    elif reduction == 'sum':
        pool = lambda x: torch.sum(x, dim=-1, keepdim=False)
    return pool


def get_aggregation_features(p, dp, f, fj, feature_type='dp_fj'):
    if feature_type == 'dp_fj':
        fj = torch.cat([dp, fj], 1)
    elif feature_type == 'dp_fj_df':
        df = fj - f.unsqueeze(-1)
        fj = torch.cat([dp, fj, df], 1)
    elif feature_type == 'pi_dp_fj_df':
        df = fj - f.unsqueeze(-1)
        fj = torch.cat([p.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, df.shape[-1]), dp, fj, df], 1)
    elif feature_type == 'dp_df':
        df = fj - f.unsqueeze(-1)
        fj = torch.cat([dp, df], 1)
    return fj


def new_attention(x_i, y_j=None, attn=None, aux_attn=None, tau=1):
    if len(x_i.shape) == 3:
        attn = torch.bmm(y_j.transpose(1, 2).contiguous(), x_i).detach()
        attn = nn.functional.softmax(attn, -1)
        attn = attn * aux_attn
        out2 = torch.bmm(x_i, attn.transpose(1, 2).contiguous())
        return out2
    else:
        b, d, n_s, n_g = x_i.shape
        channel_attn = (nn.functional.softmax(attn / tau, -1))
        out1 = channel_attn * x_i
        if aux_attn is not None:
            out1 = out1 * aux_attn.unsqueeze(1)
        return out1.sum(-1)


class Grouping(nn.Module):
    """Grouping module in the DPCT Block."""

    def __init__(self, grouper=None, sample_fn=None):
        super().__init__()
        self.grouper = grouper
        self.sample_fn = sample_fn


class LAPA(nn.Module):
    """Local Attention Point Aggregation module in the DPCT Block."""

    def __init__(self, convs=None, attention=None, baseline_conv=None, baseline_pool=None):
        super().__init__()
        self.convs = convs
        self.attention = attention
        self.baseline_conv = baseline_conv
        self.baseline_pool = baseline_pool


class PartCenter(nn.Module):
    """Part-Center module in the DPCT Block."""

    def __init__(self, feedback_mlp=None, fuse_gate=None):
        super().__init__()
        self.feedback_mlp = feedback_mlp
        self.fuse_gate = fuse_gate


class SelfPosGlobal(nn.Module):
    """Self-Pos Global module in the DPCT Block."""

    def __init__(self, anchors=None, convs=None, attention=None, kv_proj=None):
        super().__init__()
        self.anchors = anchors
        self.convs = convs
        self.attention = attention
        self.kv_proj = kv_proj


class DPCTBlock(nn.Module):
    """
    DPCT Block with LAPA, Part-Center assignment, semantic feedback, and Self-Pos Global modeling.

    For classification, Self-Pos Global builds Key/Value features from fi and part-aware local features.
    For part segmentation, it uses the sampled feature fi as the Key/Value feature.
    """
    def __init__(self,
                 in_channels, out_channels,
                 layers=1, stride=1,
                 group_args={'NAME': 'ballquery', 'radius': 0.1, 'nsample': 16},
                 norm_args={'norm': 'bn1d'},
                 act_args={'act': 'relu'},
                 conv_args=None,
                 sampler='fps',
                 feature_type='dp_fj',
                 use_res=False,
                 is_head=False,
                 gamma=16,
                 num_gp=16,
                 tau_delta=1,
                 tau_local=1,
                 is_cls=False,
                 use_part_aware=False,
                 reduction='max',
                 use_local_aggr_base=True,
                 desp_args=None,
                 # Part-center assignment settings
                 enable_soft_assign=True,
                 use_feat_metric=True,
                 gamma_feat=4.0,
                 dens_in_assign=True,
                 enable_cov_rep=True,
                 lambda_cov=0.01,
                 lambda_rep=0.005,
                 ema_center=True,
                 ema_momentum=0.05,
                 auto_gamma=True,
                 H_low=1.4,
                 H_high=2.2,
                 gamma_min=2.0,
                 gamma_max=32.0,
                 assign_use_gumbel=False,
                 assign_tau=1.0,
                 class_conditional=False,
                 num_shape_classes=16,
                 # Part-center projection settings
                 project_centers=True,
                 project_mode='hybrid',
                 project_interval=1,
                 bbox_margin=0.02,
                 nearest_k=8,
                 dist_thresh_ratio=0.25,
                 hull_alpha=0.0,
                 **kwargs):
        super().__init__()

        # Basic block settings
        self.log_counter = 0
        self.log_interval = 6000
        self.stride = stride
        self.is_head = is_head
        self.all_aggr = not is_head and stride == 1
        self.use_res = use_res and not self.all_aggr and not self.is_head
        self.feature_type = feature_type
        self.gamma = float(gamma)
        self.tau_delta = tau_delta
        self.tau_local = tau_local
        self.is_cls = is_cls
        self.use_global = (not self.is_head) and (not self.all_aggr)
        self.use_part_aware = use_part_aware
        self.num_centers = int(num_gp)

        self.reduction = reduction
        self.pool = get_reduction_fn(self.reduction)

        # Density-aware self-positioning settings
        self.desp_args = desp_args or {}
        self.desp_enable = bool(self.desp_args.get('enable', True))
        self.desp_beta = float(self.desp_args.get('beta', 1.0))
        self.desp_strength = float(self.desp_args.get('strength', 1.0))
        self.sigma_base = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        # Part-center assignment settings
        self.enable_soft_assign = bool(enable_soft_assign)
        self.use_feat_metric = bool(use_feat_metric)
        self.gamma_feat = float(gamma_feat)
        self.dens_in_assign = bool(dens_in_assign)
        self.enable_cov_rep = bool(enable_cov_rep)
        self.lambda_cov = float(lambda_cov)
        self.lambda_rep = float(lambda_rep)
        self.ema_center = bool(ema_center)
        self.ema_momentum = float(ema_momentum)
        self.auto_gamma = bool(auto_gamma)
        self.H_low = float(H_low)
        self.H_high = float(H_high)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.assign_use_gumbel = bool(assign_use_gumbel)
        self.assign_tau = float(assign_tau)
        self.class_conditional = bool(class_conditional)
        self.num_shape_classes = int(num_shape_classes)

        # Part-center projection settings
        self.project_centers = bool(project_centers)
        self.project_mode = project_mode.lower()
        assert self.project_mode in ['bbox', 'nearest', 'hybrid', 'hull']
        self.project_interval = int(project_interval)
        self.bbox_margin = float(bbox_margin)
        self.nearest_k = int(nearest_k)
        self.dist_thresh_ratio = float(dist_thresh_ratio)
        self.hull_alpha = float(hull_alpha)
        self._forward_calls = 0

        # Center feature prototypes
        self.center_feature_prototypes = None

        # Part centers
        if self.use_part_aware and not is_head:
            if self.class_conditional:
                self.part_centers = nn.Parameter(0.01 * torch.randn(self.num_shape_classes,
                                                                    self.num_centers, 3))
            else:
                self.part_centers = nn.Parameter(0.01 * torch.randn(self.num_centers, 3))
            self.part_centers_initialized = False
        else:
            self.part_centers = None
            self.part_centers_initialized = False

        # Last self-positioned points for optional inspection
        self.selfpos_points = None  # [M,3]

        # Local/global fusion weight
        self.alpha = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

        # Channel settings
        mid_channel = out_channels // 2 if stride > 1 else out_channels
        channels = [in_channels] + [mid_channel] * (layers - 1) + [out_channels]
        channels[0] = in_channels if is_head else CHANNEL_MAP[feature_type](channels[0])

        # Residual branch
        if self.use_res:
            self.skipconv = create_convblock1d(
                in_channels, channels[-1], norm_args=None, act_args=None
            ) if in_channels != channels[-1] else nn.Identity()
            self.act = create_act(act_args)

        self.grouping = Grouping()
        self.lapa = LAPA()
        self.part_center = PartCenter()
        self.self_pos_global = SelfPosGlobal()

        # LAPA module
        create_conv = create_convblock1d if is_head else create_convblock2d
        convs = []
        for i in range(len(channels) - 1):
            convs.append(create_conv(
                channels[i], channels[i + 1],
                norm_args=norm_args if not is_head else None,
                act_args=None if i == len(channels) - 2 and (self.use_res or is_head) else act_args,
                **(conv_args or {})))
        self.lapa.convs = nn.Sequential(*convs)

        # Local baseline aggregation branch
        self.use_local_aggr_base = (use_local_aggr_base and not self.all_aggr
                                    and not self.is_cls and not self.is_head)
        if self.use_local_aggr_base:
            self.lapa.baseline_conv = create_convblock2d(
                channels[0], channels[-1],
                norm_args=norm_args, act_args=act_args, **(conv_args or {}))
            self.lapa.baseline_pool = self.pool

        if not self.all_aggr and not self.is_cls:
            self.lapa.attention = create_conv(channels[0], channels[-1],
                                          norm_args=norm_args,
                                          act_args=None,
                                          **(conv_args or {}))

        # Self-Pos Global module
        if self.use_global:
            gconvs = []
            for i in range(len(channels) - 1):
                gconvs.append(create_conv(
                    channels[i], channels[i + 1],
                    norm_args=norm_args,
                    act_args=None if i == len(channels) - 2 and self.use_res else act_args,
                    **(conv_args or {})))
            self.self_pos_global.convs = nn.Sequential(*gconvs)
            if not self.is_cls:
                self.self_pos_global.attention = create_conv(channels[0], channels[-1],
                                               norm_args=norm_args, act_args=None,
                                               **(conv_args or {}))
            self.self_pos_global.anchors = nn.Parameter(torch.randn(num_gp, in_channels))

            # Key/Value projection used only by the classification branch.
            self.self_pos_global.kv_proj: nn.Conv1d | None = None

        # Part-Center module
        if self.use_part_aware and (not is_head):
            self.center_feature_prototypes = nn.Parameter(
                torch.randn(self.num_centers, channels[-1], dtype=torch.float32) * 0.02
            )
            self.part_center.feedback_mlp = nn.Conv1d(
                in_channels=channels[-1],
                out_channels=channels[-1],
                kernel_size=1,
                bias=True
            )
            # The gate adaptively controls the strength of part-semantic injection.
            self.part_center.fuse_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.center_feature_prototypes = None
            self.part_center.feedback_mlp = None
            self.part_center.fuse_gate = None

        # Grouping module
        if not is_head:
            if self.all_aggr:
                group_args.nsample = None
                group_args.radius = None
            self.grouping.grouper = create_grouper(group_args)
            self.grouping.sample_fn = furthest_point_sample if sampler.lower() == 'fps' else random_sample

        self.extra_loss = torch.tensor(0.0)
        self.last_assignment_counts = None
        self.last_assignment_entropy = None

    @torch.no_grad()
    def _init_centers_by_fps(self, p, cls=None):
        if not self.use_part_aware or self.part_centers is None:
            return
        if self.class_conditional and cls is not None:
            class_idx = int(cls[0].item()) if cls.dim() > 1 else int(cls[0])
            idx = furthest_point_sample(p[0:1], self.num_centers).long()
            centers = p[0, idx[0]].detach().clone()
            self.part_centers.data[class_idx] = centers
        else:
            idx = furthest_point_sample(p[0:1], self.num_centers).long()
            centers = p[0, idx[0]].detach().clone()
            if self.class_conditional and cls is None:
                for c in range(self.num_shape_classes):
                    self.part_centers.data[c] = centers
            else:
                self.part_centers.data.copy_(centers)
        self.part_centers_initialized = True
        logging.info("Part centers were initialized once by FPS.")

    def _compute_local_scale(self, dp):
        dists = (dp.pow(2).sum(dim=1) + 1e-8).sqrt()
        scale_raw = dists.mean(dim=-1)
        mean_scale = scale_raw.mean(dim=1, keepdim=True)
        dens_w = (scale_raw / (mean_scale + 1e-6)).pow(self.desp_beta)
        dens_w = dens_w.clamp(min=1e-2, max=1e2)
        return scale_raw.detach(), dens_w.detach()

    def _maybe_init_center_feature_prototypes(self, feat_channels, device):
        if self.center_feature_prototypes is None:
            self.center_feature_prototypes = nn.Parameter(
                torch.randn(self.num_centers, feat_channels, device=device) * 0.02
            )

    def _compute_assignment(self, points_bn3, feats_bcn, centers_bk3, center_feats_kc, dens_w=None):
        if centers_bk3.dim() == 2:
            centers = centers_bk3.unsqueeze(0)
        else:
            centers = centers_bk3
        dists = torch.cdist(points_bn3, centers)   # [B,N,K]
        weights = torch.exp(-self.gamma * dists.pow(2))
        if self.use_feat_metric and feats_bcn is not None and center_feats_kc is not None:
            feats_bnc = feats_bcn.transpose(1, 2)  # [B,N,C]
            cf = center_feats_kc.unsqueeze(0).unsqueeze(0)  # [1,1,K,C]
            sim = F.cosine_similarity(feats_bnc.unsqueeze(2), cf, dim=-1)  # [B,N,K]
            weights = weights * torch.exp(self.gamma_feat * sim)
        if self.dens_in_assign and dens_w is not None:
            weights = weights * dens_w.unsqueeze(-1).pow(self.desp_strength)

        if self.enable_soft_assign:
            if self.assign_use_gumbel and self.training:
                g = -torch.log(-torch.log(torch.rand_like(weights) + 1e-8) + 1e-8)
                logits = (torch.log(weights + 1e-12) + g) / max(self.assign_tau, 1e-4)
                probs = F.softmax(logits, dim=-1)
            else:
                probs = weights / (weights.sum(-1, keepdim=True) + 1e-8)
        else:
            idx = torch.argmax(weights, dim=-1)
            probs = torch.zeros_like(weights)
            probs.scatter_(-1, idx.unsqueeze(-1), 1.0)
        return probs, dists

    @torch.no_grad()
    def _project_centers(self, new_p, probs=None):
        if (not self.training) or (not self.use_part_aware) or (self.part_centers is None) or (not self.project_centers):
            return
        if self.project_interval > 1 and (self._forward_calls % self.project_interval != 0):
            return

        pmin = new_p.min(dim=1)[0]    # [B,3]
        pmax = new_p.max(dim=1)[0]    # [B,3]
        bbox_min = pmin.mean(0)
        bbox_max = pmax.mean(0)
        center = (bbox_min + bbox_max) * 0.5
        half = (bbox_max - bbox_min) * 0.5
        half_exp = half * (1.0 + self.bbox_margin)
        bbox_min_e = center - half_exp
        bbox_max_e = center + half_exp
        bbox_diag = (bbox_max - bbox_min).norm() + 1e-8
        dist_thresh = self.dist_thresh_ratio * bbox_diag

        def _nearest_snap(pc, points):
            dmat = torch.cdist(pc.unsqueeze(0), points)  # [1,K,N]
            mind, idx = dmat.min(-1)
            mask = mind[0] > dist_thresh
            if mask.any():
                if self.nearest_k <= 1:
                    nearest_pts = points[0, idx[0, mask]]
                else:
                    k = min(self.nearest_k, points.shape[1])
                    topk_dist, topk_idx = dmat[0, mask].topk(k, largest=False)
                    gather = points[0].index_select(0, topk_idx.reshape(-1))
                    gather = gather.view(mask.sum(), k, 3).mean(1)
                    nearest_pts = gather
                pc[mask] = nearest_pts
            return pc

        def _hull_snap(pc, points):
            try:
                from scipy.spatial import ConvexHull
                hull = ConvexHull(points[0].cpu().numpy())
                hull_pts = torch.tensor(points[0][hull.vertices].cpu().numpy(),
                                        device=points.device, dtype=points.dtype).unsqueeze(0)
                dmat = torch.cdist(pc.unsqueeze(0), hull_pts)  # [1,K,Hv]
                mind, idx = dmat.min(-1)
                mask = mind[0] > dist_thresh
                if mask.any():
                    if self.nearest_k <= 1:
                        nearest_pts = hull_pts[0, idx[0, mask]]
                    else:
                        k = min(self.nearest_k, hull_pts.shape[1])
                        topk_dist, topk_idx = dmat[0, mask].topk(k, largest=False)
                        gather = hull_pts[0].index_select(0, topk_idx.reshape(-1))
                        gather = gather.view(mask.sum(), k, 3).mean(1)
                        nearest_pts = gather
                    pc[mask] = nearest_pts
                return pc
            except Exception:
                return _nearest_snap(pc, points)

        if self.class_conditional:
            for c in range(self.num_shape_classes):
                pc = self.part_centers.data[c]
                if self.project_mode in ['bbox', 'hybrid', 'nearest', 'hull']:
                    pc.clamp_(bbox_min_e, bbox_max_e)
                if self.project_mode in ['nearest', 'hybrid']:
                    pc = _nearest_snap(pc, new_p)
                elif self.project_mode == 'hull':
                    pc = _hull_snap(pc, new_p)
                self.part_centers.data[c] = pc
        else:
            pc = self.part_centers.data
            if self.project_mode in ['bbox', 'hybrid', 'nearest', 'hull']:
                pc.clamp_(bbox_min_e, bbox_max_e)
            if self.project_mode in ['nearest', 'hybrid']:
                pc = _nearest_snap(pc, new_p)
            elif self.project_mode == 'hull':
                pc = _hull_snap(pc, new_p)
            self.part_centers.data = pc

    def forward(self, pf):
        self._forward_calls += 1
        self.extra_loss = torch.tensor(
            0.0, device=pf[0].device if torch.is_tensor(pf[0]) else 'cpu'
        )

        p, f, data = pf
        if self.use_part_aware and (self.part_centers is not None) and (not self.part_centers_initialized):
            cls = data.get('cls', None) if isinstance(data, dict) else None
            self._init_centers_by_fps(p, cls)

        # Center feature prototypes are registered in __init__ so the optimizer can update them.

        if self.is_head:
            f = self.lapa.convs(f)
            return p, f

        # Downsampling
        if not self.all_aggr:
            idx = self.grouping.sample_fn(p, p.shape[1] // self.stride).long()
            new_p = torch.gather(p, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
        else:
            new_p = p

        fi = None
        if (self.use_res or 'df' in self.feature_type or True) and not self.all_aggr:
            fi = torch.gather(f, -1, idx.unsqueeze(1).expand(-1, f.shape[1], -1))
            if self.use_res:
                identity = self.skipconv(fi)

        dp, fj = self.grouping.grouper(new_p, p, f)
        if self.all_aggr:
            fj = get_aggregation_features(new_p, dp, fi, fj, feature_type='dp_fj')
            f = self.pool(self.lapa.convs(fj))
            return new_p, f

        fj = get_aggregation_features(new_p, dp, fi, fj, feature_type=self.feature_type)

        base_f = None
        if self.use_local_aggr_base:
            base_f = self.lapa.baseline_pool(self.lapa.baseline_conv(fj))
        attn = self.lapa.attention(fj) if not self.is_cls else self.lapa.convs(fj).detach()
        updated_local_f = new_attention(self.lapa.convs(fj), attn=attn, tau=self.tau_local)
        if base_f is not None:
            updated_local_f = updated_local_f + base_f

        # Compute local scale and density weights
        scale_raw, dens_w = self._compute_local_scale(dp)
        self.dens_w_last = dens_w

        # Part-center assignment, update, and regularization
        if self.use_part_aware and (self.part_centers is not None):
            if self.class_conditional:
                cls = data.get('cls', None)
                if cls is None:
                    centers_cur = self.part_centers.mean(dim=0, keepdim=True).expand(new_p.shape[0], -1, -1)
                else:
                    cls_idx = cls.view(-1).long()
                    centers_cur = self.part_centers[cls_idx]
                center_feat_cur = self.center_feature_prototypes
            else:
                centers_cur = self.part_centers
                center_feat_cur = self.center_feature_prototypes

            # Use the LAPA output to compute feature similarity for part-center assignment.
            probs, dists = self._compute_assignment(
                new_p, updated_local_f, centers_cur, center_feat_cur,
                dens_w if self.dens_in_assign else None
            )

            with torch.no_grad():
                counts = probs.sum(dim=0).sum(dim=0)
                mass = counts.sum().clamp_min(1e-8)
                p_use = counts / mass
                H = -(p_use * (p_use + 1e-8).log()).sum()
                self.last_assignment_counts = counts.detach()
                self.last_assignment_entropy = H.detach()
                if self.log_counter % self.log_interval == 0:
                    logging.debug(f"Soft part-center assignment counts: {counts.long().cpu().numpy()}")
                    logging.debug(f"Part-center usage entropy: {H.item():.4f}")
                self.log_counter += 1

            if self.enable_cov_rep and self.training:
                min_d, _ = dists.min(-1)
                L_cov = min_d.mean()
                if centers_cur.dim() == 3:
                    cdist = torch.cdist(centers_cur, centers_cur)
                    L_rep_mat = torch.exp(-cdist.pow(2) / (0.2 ** 2))
                    L_rep = (L_rep_mat.sum((1, 2)) - L_rep_mat.diagonal(1, 2).sum(1)) / \
                            (self.num_centers * (self.num_centers - 1) + 1e-8)
                    L_rep = L_rep.mean()
                else:
                    cdist = torch.cdist(centers_cur.unsqueeze(0), centers_cur.unsqueeze(0))[0]
                    L_rep_mat = torch.exp(-cdist.pow(2) / (0.2 ** 2))
                    L_rep = (L_rep_mat.sum() - L_rep_mat.diag().sum()) / \
                            (self.num_centers * (self.num_centers - 1) + 1e-8)
                self.extra_loss = self.extra_loss + (self.lambda_cov * L_cov + self.lambda_rep * L_rep)

            if self.ema_center and self.training:
                with torch.no_grad():
                    mass_bk = probs.sum(1)
                    new_c_bk3 = torch.einsum('bnk,bnd->bkd', probs, new_p) / (mass_bk.unsqueeze(-1) + 1e-6)
                    if centers_cur.dim() == 3:
                        cls_idx = data.get('cls', None)
                        if cls_idx is not None:
                            cls_idx = cls_idx.view(-1).long()
                            for c in torch.unique(cls_idx):
                                mask = (cls_idx == c)
                                if mask.sum() == 0:
                                    continue
                                new_c = new_c_bk3[mask].mean(0)
                                self.part_centers.data[c] = self.part_centers.data[c] * (1 - self.ema_momentum) + new_c * self.ema_momentum
                        else:
                            new_c = new_c_bk3.mean(0)
                            self.part_centers.data = self.part_centers.data * (1 - self.ema_momentum) + new_c.unsqueeze(0) * self.ema_momentum
                    else:
                        new_c = new_c_bk3.mean(0)
                        self.part_centers.data = self.part_centers.data * (1 - self.ema_momentum) + new_c * self.ema_momentum

            self._project_centers(new_p, probs)

            if self.auto_gamma and self.training:
                with torch.no_grad():
                    counts = probs.sum(0).sum(0)
                    p_use = counts / counts.sum().clamp_min(1e-6)
                    H = -(p_use * (p_use + 1e-8).log()).sum()
                    if H < self.H_low:
                        self.gamma = max(self.gamma * 0.9, self.gamma_min)
                    elif H > self.H_high:
                        self.gamma = min(self.gamma * 1.1, self.gamma_max)

        # Part-Center injects prototype features into the local branch before Self-Pos Global modeling.
        part_aware_local_f = updated_local_f
        if (
            self.use_part_aware
            and (self.center_feature_prototypes is not None)
            and "probs" in locals()
            and (self.part_center.fuse_gate is not None)
        ):
            B = updated_local_f.shape[0]
            center_feat_table = self.center_feature_prototypes  # [K, C_out]
            if center_feat_table.dim() == 2:
                center_feat_table = center_feat_table.unsqueeze(0).expand(B, -1, -1)  # [B,K,C_out]
            elif center_feat_table.size(0) == 1:
                center_feat_table = center_feat_table.expand(B, -1, -1)

            probs_bkn = probs.permute(0, 2, 1).contiguous()              # [B,K,N']
            center_feat_bck = center_feat_table.permute(0, 2, 1).contiguous()  # [B,C_out,K]
            part_point_feat = torch.bmm(center_feat_bck, probs_bkn)      # [B,C_out,N']
            part_point_feat = self.part_center.feedback_mlp(part_point_feat)      # [B,C_out,N']
            fuse_gate = self.part_center.fuse_gate.sigmoid()
            part_aware_local_f = updated_local_f + fuse_gate * part_point_feat

        # Self-Pos Global module
        if self.use_global:
            z_base = repeat(self.self_pos_global.anchors, 'm d -> b m d', b=new_p.shape[0]).contiguous()
            if self.use_part_aware and 'probs' in locals() and (self.part_centers is not None):
                part_prob = probs.sum(1)                   # [B,K]
                part_prob = part_prob / (part_prob.sum(1, keepdim=True) + 1e-8)
                if self.class_conditional:
                    centers_mix = self.part_centers.mean(0)  # [K,3]
                else:
                    centers_mix = self.part_centers          # [K,3]
                part_center_features = torch.matmul(part_prob, centers_mix).unsqueeze(1)  # [B,1,3]
                if not hasattr(self, 'center_to_feature'):
                    self.center_to_feature = nn.Linear(3, z_base.size(-1)).to(z_base.device)
                pc_feat = self.center_to_feature(part_center_features)  # [B,1,D]
                if not hasattr(self, 'part_center_mix'):
                    self.part_center_mix = nn.Parameter(torch.tensor(0.1))
                z = 0.9 * z_base + self.part_center_mix * pc_feat
            else:
                z = z_base

            if fi is None:
                fi = f

            # Self-Pos Global selects Key/Value features according to the task.
            if self.is_cls:
                # Classification: use fused fi and part-aware local features.
                c_fi = fi.shape[1]
                c_ul = part_aware_local_f.shape[1]
                c_total = c_fi + c_ul
                if self.self_pos_global.kv_proj is None:
                    self.self_pos_global.kv_proj = nn.Conv1d(
                        in_channels=c_total,
                        out_channels=c_fi,
                        kernel_size=1,
                        bias=True
                    ).to(fi.device)
                kv_feat = torch.cat([fi, part_aware_local_f], dim=1)  # [B,c_total,N']
                kv_feat = self.self_pos_global.kv_proj(kv_feat)                    # [B,c_fi,N']
                kv_for_attn = kv_feat
            else:
                # Part segmentation: use the sampled feature fi.
                kv_for_attn = fi
            # -------------------------------------------------------------------

            interp_map = torch.bmm(z, kv_for_attn)          # [B,M,N']
            attn_weights = interp_map.softmax(-1)
            if self.desp_enable:
                attn_weights = attn_weights * dens_w.unsqueeze(1).pow(self.desp_strength)
                attn_weights = attn_weights / (attn_weights.sum(-1, keepdim=True) + 1e-8)
            global_p = torch.bmm(attn_weights, new_p)   # [B,M,3]

            # Keep the first sample self-positioned points for optional inspection.
            with torch.no_grad():
                self.selfpos_points = global_p[0].detach().clone()  # [M,3]

            dist = torch.cdist(global_p, new_p)         # [B,M,N']
            if self.desp_enable:
                sigma_m = torch.bmm(attn_weights, scale_raw.unsqueeze(-1)).squeeze(-1) / (attn_weights.sum(-1) + 1e-8)
                sigma = (self.sigma_base * sigma_m).unsqueeze(-1)
                g_kern = torch.exp(-dist.pow(2) / (2 * (sigma.pow(2) + 1e-8)))
            else:
                g_kern = torch.exp(-self.gamma * dist.pow(2))
            global_f = new_attention(fi, z.transpose(1, 2), aux_attn=g_kern, tau=self.tau_delta)
            global_dp = rearrange(global_p[:, None, :, :] - new_p[:, :, None, :], 'b n m d -> b d n m').contiguous()
            global_fj = repeat(global_f, 'b d m -> b d n m', n=new_p.size(1))
            global_fj = get_aggregation_features(new_p, global_dp, fi, global_fj, self.feature_type)
            global_attn = self.self_pos_global.attention(global_fj) if not self.is_cls else self.self_pos_global.convs(global_fj).detach()
            updated_global_f = new_attention(self.self_pos_global.convs(global_fj), attn=global_attn, tau=self.tau_delta)
            alpha = self.alpha.sigmoid()
            f_out = part_aware_local_f * (1 - alpha) + updated_global_f * alpha
        else:
            f_out = part_aware_local_f

        if self.use_res:
            f_out = self.act(f_out + identity)
        return new_p, f_out


class FeaturePropagation(nn.Module):
    def __init__(self, mlp, upsample=True,
                 norm_args={'norm': 'bn1d'},
                 act_args={'act': 'relu'}):
        super().__init__()
        if not upsample:
            self.linear2 = nn.Sequential(nn.Linear(mlp[0], mlp[1]), nn.ReLU(inplace=True))
            mlp[1] *= 2
            linear1 = []
            for i in range(1, len(mlp) - 1):
                linear1.append(create_convblock1d(mlp[i], mlp[i + 1],
                                                  norm_args=norm_args, act_args=act_args))
            self.linear1 = nn.Sequential(*linear1)
        else:
            convs = []
            for i in range(len(mlp) - 1):
                convs.append(create_convblock1d(mlp[i], mlp[i + 1],
                                                norm_args=norm_args, act_args=act_args))
            self.convs = nn.Sequential(*convs)
        self.pool = lambda x: torch.mean(x, dim=-1, keepdim=False)

    def forward(self, pf1, pf2=None):
        if pf2 is None:
            _, f = pf1
            f_global = self.pool(f)
            f = torch.cat((f, self.linear2(f_global).unsqueeze(-1).expand(-1, -1, f.shape[-1])), dim=1)
            f = self.linear1(f)
        else:
            p1, f1 = pf1
            p2, f2 = pf2
            if f1 is not None:
                f = self.convs(torch.cat((f1, three_interpolation(p1, p2, f2)), dim=1))
            else:
                f = self.convs(three_interpolation(p1, p2, f2))
        return f


class DPCTRefineBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 norm_args=None,
                 act_args=None,
                 aggr_args={'feature_type': 'dp_fj', 'reduction': 'max'},
                 group_args={'NAME': 'ballquery'},
                 conv_args=None,
                 expansion=4,
                 use_res=True,
                 num_posconvs=2,
                 less_act=False,
                 gamma=16,
                 num_gp=16,
                 tau_delta=1,
                 **kwargs):
        super().__init__()
        self.gamma = gamma
        self.num_gp = num_gp
        self.tau_delta = tau_delta
        self.use_res = use_res
        self.feature_type = aggr_args['feature_type']
        self.grouping = Grouping()
        self.lapa = LAPA()
        channels = [in_channels, in_channels, in_channels]
        channels[0] = CHANNEL_MAP[self.feature_type](channels[0])
        self.lapa.attention = create_convblock2d(channels[0], channels[-1],
                                             norm_args=norm_args, act_args=None,
                                             **(conv_args or {}))
        convs = []
        for i in range(len(channels) - 1):
            convs.append(create_convblock2d(channels[i], channels[i + 1],
                                            norm_args=norm_args,
                                            act_args=None if i == len(channels) - 2 else act_args,
                                            **(conv_args or {})))
        self.lapa.convs = nn.Sequential(*convs)
        self.grouping.grouper = create_grouper(group_args)
        mid_channels = int(in_channels * expansion)
        if num_posconvs < 1:
            ff_channels = []
        elif num_posconvs == 1:
            ff_channels = [in_channels, in_channels]
        else:
            ff_channels = [in_channels, mid_channels, in_channels]
        ffn = []
        for i in range(len(ff_channels) - 1):
            ffn.append(create_convblock1d(ff_channels[i], ff_channels[i + 1],
                                          norm_args=norm_args,
                                          act_args=act_args if (i != len(ff_channels) - 2) and not less_act else None,
                                          **(conv_args or {})))
        self.ffn = nn.Sequential(*ffn)
        self.act = create_act(act_args)
        self.alpha = nn.Parameter(torch.zeros((1,), dtype=torch.float32))

    def forward(self, pf):
        p, f = pf
        identity = f
        dp, fj = self.grouping.grouper(p, p, f)
        fj = get_aggregation_features(p, dp, f, fj, self.feature_type)
        f = new_attention(self.lapa.convs(fj), attn=self.lapa.attention(fj))
        f = self.act(f + identity)
        identity = f
        f = self.ffn(f)
        if f.shape[-1] == identity.shape[-1]:
            f += identity
        f = self.act(f)
        return p, f
