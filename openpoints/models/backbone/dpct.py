"""DPCT encoder and decoder entry points."""

import logging
from typing import List

import torch
import torch.nn as nn

from ..build import MODELS
from ..layers import create_convblock1d
from .dpct_blocks import DPCTBlock, DPCTRefineBlock, FeaturePropagation, get_reduction_fn


@MODELS.register_module()
class DPCTEncoder(nn.Module):
    def __init__(self,
                 in_channels: int = 4,
                 width: int = 32,
                 blocks: List[int] = [1, 5, 5, 5, 5],
                 strides: List[int] = [4, 4, 4, 4],
                 block: str = 'DPCTRefineBlock',
                 nsample: int or List[int] = 32,
                 radius: float or List[float] = 0.1,
                 aggr_args: dict = {'feature_type': 'dp_fj', 'reduction': 'max'},
                 group_args: dict = {'NAME': 'ballquery'},
                 num_layers: int = 1,
                 use_part_aware: bool = False,
                 shape_classes: int = 16,
                 **kwargs):
        super().__init__()
        if isinstance(block, str):
            block = eval(block)
        self.blocks = blocks
        self.strides = strides
        self.in_channels = in_channels
        self.aggr_args = aggr_args
        self.norm_args = kwargs.get('norm_args', {'norm': 'bn'})
        self.act_args = kwargs.get('act_args', {'act': 'relu'})
        self.conv_args = kwargs.get('conv_args', None)
        self.sampler = kwargs.get('sampler', 'fps')
        self.expansion = kwargs.get('expansion', 4)
        self.num_layers = num_layers
        self.use_res = kwargs.get('use_res', True)

        self.use_part_aware = use_part_aware
        self.gamma = kwargs.get('gamma', 16)
        self.num_gp = kwargs.get('num_gp', 16)
        self.tau_delta = kwargs.get('tau_delta', 1)
        self.tau_local = kwargs.get('tau_local', 1)
        self.is_cls = kwargs.get('is_cls', False)
        self.reduction = kwargs.get('reduction', 'max')
        self.use_local_aggr_base = kwargs.get('use_local_aggr_base', True)
        self.desp_args = kwargs.get('desp_args', kwargs.get('selfpos_args', None))

        # Configuration passed to DPCTBlock
        pass_keys = [
            'enable_soft_assign', 'use_feat_metric', 'gamma_feat', 'dens_in_assign',
            'enable_cov_rep', 'lambda_cov', 'lambda_rep', 'ema_center', 'ema_momentum',
            'auto_gamma', 'H_low', 'H_high', 'gamma_min', 'gamma_max',
            'assign_use_gumbel', 'assign_tau', 'class_conditional',
            'project_centers', 'project_mode', 'project_interval',
            'bbox_margin', 'nearest_k', 'dist_thresh_ratio', 'hull_alpha'
        ]
        self.assign_cfg = {k: kwargs.get(k) for k in pass_keys if k in kwargs}
        self.assign_cfg['num_shape_classes'] = shape_classes

        radius_scaling = kwargs.get('radius_scaling', 2)
        nsample_scaling = kwargs.get('nsample_scaling', 1)
        self.radii = self._to_full_list(radius, radius_scaling)
        self.nsample = self._to_full_list(nsample, nsample_scaling)

        logging.info(f'radius: {self.radii},\n nsample: {self.nsample}')
        channels = []
        for stride in strides:
            if stride != 1:
                width *= 2
            channels.append(width)
        encoder = []
        part_modules = []
        for i in range(len(blocks)):
            group_args.radius = self.radii[i]
            group_args.nsample = self.nsample[i]
            enc_block = self._make_enc(
                block, channels[i], blocks[i], stride=strides[i],
                group_args=group_args, is_head=(i == 0 and strides[i] == 1),
                gamma=self.gamma, num_gp=self.num_gp, tau_delta=self.tau_delta,
                tau_local=self.tau_local, is_cls=self.is_cls,
                reduction=self.reduction, use_local_aggr_base=self.use_local_aggr_base
            )
            encoder.append(enc_block)
            for m in enc_block:
                if isinstance(m, DPCTBlock) and m.use_part_aware and not m.is_head:
                    part_modules.append(m)
        self.encoder = nn.Sequential(*encoder)
        self.out_channels = channels[-1]
        self.channel_list = channels

        # Global pooling selected by reduction
        self.global_pool = get_reduction_fn(self.reduction)

        # Initialize deeper centers from shallower centers with light noise
        try:
            for i in range(1, len(part_modules)):
                prev_m = part_modules[i - 1]
                cur_m = part_modules[i]
                with torch.no_grad():
                    if hasattr(prev_m, 'part_centers') and hasattr(cur_m, 'part_centers'):
                        if prev_m.part_centers.shape == cur_m.part_centers.shape:
                            cur_m.part_centers.data.copy_(
                                prev_m.part_centers.data + 0.01 * torch.randn_like(cur_m.part_centers)
                            )
        except Exception as e:
            logging.warning(f"Cross-layer center initialization failed: {str(e)}")

    def _to_full_list(self, param, param_scaling=1):
        param_list = []
        if isinstance(param, List):
            for i, value in enumerate(param):
                value = [value] if not isinstance(value, List) else value
                if len(value) != self.blocks[i]:
                    value += [value[-1]] * (self.blocks[i] - len(value))
                param_list.append(value)
        else:
            for i, stride in enumerate(self.strides):
                if stride == 1:
                    param_list.append([param] * self.blocks[i])
                else:
                    param_list.append([param] + [param * param_scaling] * (self.blocks[i] - 1))
                    param *= param_scaling
        return param_list

    def _make_enc(self, block, channels, blocks, stride, group_args, is_head=False, **kwargs):
        layers = []
        radii = group_args.radius
        nsample = group_args.nsample
        group_args.radius = radii[0]
        group_args.nsample = nsample[0]
        use_part_aware_here = self.use_part_aware and not is_head
        layers.append(DPCTBlock(
            self.in_channels, channels,
            self.num_layers if not is_head else 1,
            stride,
            group_args=group_args,
            norm_args=self.norm_args,
            act_args=self.act_args,
            conv_args=self.conv_args,
            sampler=self.sampler,
            use_res=self.use_res,
            is_head=is_head,
            gamma=kwargs.get('gamma', 16),
            num_gp=kwargs.get('num_gp', 16),
            tau_delta=kwargs.get('tau_delta', 1),
            tau_local=kwargs.get('tau_local', 1),
            is_cls=kwargs.get('is_cls', False),
            use_part_aware=use_part_aware_here,
            reduction=kwargs.get('reduction', 'max'),
            use_local_aggr_base=kwargs.get('use_local_aggr_base', True),
            desp_args=self.desp_args,
            **self.assign_cfg,
            **self.aggr_args
        ))
        self.in_channels = channels
        for i in range(1, blocks):
            group_args.radius = radii[i]
            group_args.nsample = nsample[i]
            layers.append(block(
                self.in_channels,
                aggr_args=self.aggr_args,
                norm_args=self.norm_args,
                act_args=self.act_args,
                group_args=group_args,
                conv_args=self.conv_args,
                expansion=self.expansion,
                use_res=self.use_res,
                gamma=kwargs.get('gamma', 16),
                num_gp=kwargs.get('num_gp', 16),
                tau_delta=kwargs.get('tau_delta', 1),
            ))
        return nn.Sequential(*layers)

    def forward_seg_feat(self, data):
        p0 = data['pos']
        f0 = data.get('x', None)
        if f0 is None:
            f0 = p0.clone().transpose(1, 2).contiguous()
        p, f, data_list = [p0], [f0], [data]
        for i in range(len(self.encoder)):
            _p, _f = self.encoder[i]([p[-1], f[-1], data_list[-1]])
            p.append(_p)
            f.append(_f)
            data_list.append(data_list[-1])
        return p, f

    def forward_cls_feat(self, data):
        p, f = self.forward_seg_feat(data)
        global_feat = self.global_pool(f[-1])  # [B, C]
        return global_feat

    def forward(self, data):
        return self.forward_seg_feat(data)


@MODELS.register_module()
class DPCTDecoder(nn.Module):
    def __init__(self,
                 encoder_channel_list: List[int],
                 decoder_layers: int = 2,
                 decoder_stages: int = 4,
                 **kwargs):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.in_channels = encoder_channel_list[-1]
        skip_channels = encoder_channel_list[:-1]
        if len(skip_channels) < decoder_stages:
            skip_channels.insert(0, kwargs.get('in_channels', 3))
        fp_channels = encoder_channel_list[:decoder_stages]
        n_decoder_stages = len(fp_channels)
        decoder = [[] for _ in range(n_decoder_stages)]
        for i in range(-1, -n_decoder_stages - 1, -1):
            decoder[i] = self._make_dec(skip_channels[i], fp_channels[i])
        self.decoder = nn.Sequential(*decoder)
        self.out_channels = fp_channels[-n_decoder_stages]

    def _make_dec(self, skip_channels, fp_channels):
        layers = []
        mlp = [skip_channels + self.in_channels] + [fp_channels] * self.decoder_layers
        layers.append(FeaturePropagation(mlp))
        self.in_channels = fp_channels
        return nn.Sequential(*layers)

    def forward(self, p, f):
        for i in range(-1, -len(self.decoder) - 1, -1):
            f[i - 1] = self.decoder[i][1:](
                [p[i], self.decoder[i][0]([p[i - 1], f[i - 1]], [p[i], f[i]])])[1]
        return f[-len(self.decoder) - 1]


@MODELS.register_module()
class DPCTPartDecoder(nn.Module):
    """
    Part segmentation decoder.

    Part segmentation decoder with optional Global Semantic Guidance.
    """
    def __init__(self,
                 encoder_channel_list: List[int],
                 decoder_layers: int = 2,
                 decoder_blocks: List[int] = [1, 1, 1, 1],
                 decoder_strides: List[int] = [4, 4, 4, 4],
                 act_args: str = 'relu',
                 num_classes: int = 16,
                 cls_map: str = 'curvenet',
                 cls2partembed=None,
                 use_global_guidance: bool = True,
                 **kwargs):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.in_channels = encoder_channel_list[-1]
        skip_channels = encoder_channel_list[:-1]
        fp_channels = encoder_channel_list[:-1]
        self.conv_args = kwargs.get('conv_args', None)
        radius_scaling = kwargs.get('radius_scaling', 2)
        nsample_scaling = kwargs.get('nsample_scaling', 1)
        block = kwargs.get('block', 'DPCTRefineBlock')
        if isinstance(block, str):
            block = eval(block)
        self.blocks = decoder_blocks
        self.strides = decoder_strides
        self.norm_args = kwargs.get('norm_args', {'norm': 'bn'})
        self.act_args = kwargs.get('act_args', {'act': 'relu'})
        self.expansion = kwargs.get('expansion', 4)
        radius = kwargs.get('radius', 0.1)
        nsample = kwargs.get('nsample', 16)
        self.radii = self._to_full_list(radius, radius_scaling)
        self.nsample = self._to_full_list(nsample, nsample_scaling)
        self.num_classes = num_classes
        self.use_res = kwargs.get('use_res', True)
        group_args = kwargs.get('group_args', {'NAME': 'ballquery'})
        self.aggr_args = kwargs.get('aggr_args', {'feature_type': 'dp_fj', 'reduction': 'max'})
        self.cls_map = cls_map
        self.cls2partembed = cls2partembed

        # Global Semantic Guidance switch.
        self.use_global_guidance = bool(use_global_guidance)

        # Build guidance projections and expand the final skip channels when guidance is enabled.
        if self.use_global_guidance:
            if self.cls_map == 'curvenet':
                self.global_conv2 = nn.Sequential(create_convblock1d(fp_channels[-1] * 2, 128,
                                                                     norm_args=None, act_args=act_args))
                self.global_conv1 = nn.Sequential(create_convblock1d(fp_channels[-2] * 2, 64,
                                                                     norm_args=None, act_args=act_args))
                skip_channels[0] += 64 + 128 + self.num_classes
            elif self.cls_map == 'pointnet2':
                self.convc = nn.Sequential(create_convblock1d(self.num_classes, 64,
                                                              norm_args=None, act_args=act_args))
                skip_channels[0] += 64
            elif self.cls_map in ['pointnext', 'pointnext1']:
                self.global_conv2 = nn.Sequential(create_convblock1d(fp_channels[-1] * 2, 128,
                                                                     norm_args=None, act_args=act_args))
                self.global_conv1 = nn.Sequential(create_convblock1d(fp_channels[-2] * 2, 64,
                                                                     norm_args=None, act_args=act_args))
                emb_dim = 50
                if self.cls2partembed is None:
                    self.cls2partembed = nn.Parameter(torch.randn(self.num_classes, emb_dim) * 0.02)
                if self.cls_map == 'pointnext':
                    skip_channels[0] += 64 + 128 + emb_dim
                else:
                    self.convc = nn.Sequential(create_convblock1d(emb_dim, 64,
                                                                  norm_args=None, act_args=act_args))
                    skip_channels[0] += 64
            else:
                raise ValueError(f"Unsupported cls_map: {self.cls_map}")
        else:
            # No guidance layers or extra skip channels are used when guidance is disabled.
            # Accept any cls_map value when guidance is disabled.
            pass

        n_decoder_stages = len(fp_channels)
        decoder = [[] for _ in range(n_decoder_stages)]
        for i in range(-1, -n_decoder_stages - 1, -1):
            group_args.radius = self.radii[i]
            group_args.nsample = self.nsample[i]
            decoder[i] = self._make_dec(skip_channels[i], fp_channels[i],
                                        group_args=group_args, block=block, blocks=self.blocks[i])
        self.decoder = nn.Sequential(*decoder)
        self.out_channels = fp_channels[-n_decoder_stages]
        self.last_point_features = None

    def _make_dec(self, skip_channels, fp_channels, group_args=None, block=None, blocks=1):
        layers = []
        radii = group_args.radius
        nsample = group_args.nsample
        mlp = [skip_channels + self.in_channels] + [fp_channels] * self.decoder_layers
        layers.append(FeaturePropagation(mlp, act_args=self.act_args))
        self.in_channels = fp_channels
        for i in range(1, blocks):
            group_args.radius = radii[i]
            group_args.nsample = nsample[i]
            layers.append(block(
                self.in_channels,
                aggr_args=self.aggr_args,
                norm_args=self.norm_args,
                act_args=self.act_args,
                group_args=group_args,
                conv_args=self.conv_args,
                expansion=self.expansion,
                use_res=self.use_res))
        return nn.Sequential(*layers)

    def _to_full_list(self, param, param_scaling=1):
        param_list = []
        if isinstance(param, List):
            for i, value in enumerate(param):
                value = [value] if not isinstance(value, List) else value
                if len(value) != self.blocks[i]:
                    value += [value[-1]] * (self.blocks[i] - len(value))
                param_list.append(value)
        else:
            for i in range(self.strides.__len__()):
                stride = self.strides[i]
                if stride == 1:
                    param_list.append([param] * self.blocks[i])
                else:
                    param_list.append([param] + [param * param_scaling] * (self.blocks[i] - 1))
                    param *= param_scaling
        return param_list

    def forward(self, p, f, cls_label):
        B, N = p[0].shape[:2]

        cls_one_hot = None
        if self.use_global_guidance:
            # Build global guidance features and expand them to all input points.
            if self.cls_map == 'curvenet':
                emb1 = self.global_conv1(f[-2]).max(-1, keepdim=True)[0]
                emb2 = self.global_conv2(f[-1]).max(-1, keepdim=True)[0]
                cls_one_hot = torch.zeros((B, self.num_classes), device=p[0].device)
                cls_one_hot = cls_one_hot.scatter_(1, cls_label, 1).unsqueeze(-1)
                cls_one_hot = torch.cat((emb1, emb2, cls_one_hot), dim=1).expand(-1, -1, N)

            elif self.cls_map == 'pointnet2':
                cls_one_hot = torch.zeros((B, self.num_classes), device=p[0].device)
                cls_one_hot = cls_one_hot.scatter_(1, cls_label, 1).unsqueeze(-1).repeat(1, 1, N)
                cls_one_hot = self.convc(cls_one_hot)

            elif self.cls_map == 'pointnext':
                emb1 = self.global_conv1(f[-2]).max(-1, keepdim=True)[0]  # [B, C1, 1]
                emb2 = self.global_conv2(f[-1]).max(-1, keepdim=True)[0]  # [B, C2, 1]
                table = self.cls2partembed.to(p[0].device)  # [num_classes, emb_dim]

                # Normalize cls_label so the batch dimension is leading.
                if cls_label.dim() > 1:
                    cls_idx = cls_label.view(-1).long()  # [B]
                else:
                    cls_idx = cls_label.long()

                cls_embed = table[cls_idx]  # [B, emb_dim]
                cls_embed = cls_embed.unsqueeze(-1)  # [B, emb_dim, 1]

                cls_one_hot = torch.cat((emb1, emb2, cls_embed), dim=1).expand(-1, -1, N)

            elif self.cls_map == 'pointnext1':
                table = self.cls2partembed.to(p[0].device)
                cls_embed = table[cls_label.squeeze()].unsqueeze(-1).expand(-1, -1, N)
                cls_one_hot = self.convc(cls_embed)
            else:
                raise ValueError(f"Unsupported cls_map: {self.cls_map}")

        # Standard U-Net-style hierarchical feature propagation.
        for i in range(-1, -len(self.decoder), -1):
            f[i - 1] = self.decoder[i][1:](
                [p[i - 1], self.decoder[i][0]([p[i - 1], f[i - 1]], [p[i], f[i]])])[1]

        # Final propagation stage with optional guidance injection.
        if self.use_global_guidance:
            fuse_in = torch.cat([cls_one_hot, f[1]], 1)
        else:
            # Guidance disabled: use only propagated point features.
            fuse_in = f[1]

        f_out = self.decoder[0][1:](
            [p[1], self.decoder[0][0]([p[1], fuse_in], [p[2], f[2]])])[1]
        self.last_point_features = f_out
        return f_out

