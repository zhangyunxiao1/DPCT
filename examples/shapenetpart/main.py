"""
Distributed training script for segmentation with ShapeNetPart dataset
"""

import argparse
import yaml
import os
import sys
import logging
import wandb
from tqdm import tqdm
import torch
import torch.nn as nn
from torch import distributed as dist, multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter
from torch_scatter import scatter
import torch.nn.functional as F
import warnings
import numpy as np
from sklearn.metrics import confusion_matrix
from collections import defaultdict, Counter
from contextlib import nullcontext

torch.backends.cudnn.benchmark = False
warnings.simplefilter(action='ignore', category=FutureWarning)
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '../../')))

from openpoints.models import build_model_from_cfg
from openpoints.models.layers import torch_grouping_operation, knn_point, furthest_point_sample
from openpoints.loss import build_criterion_from_cfg
from openpoints.scheduler import build_scheduler_from_cfg
from openpoints.optim import build_optimizer_from_cfg
from openpoints.dataset import build_dataloader_from_cfg, get_class_weights, get_features_by_keys
from openpoints.transforms import build_transforms_from_cfg
from openpoints.utils import AverageMeter, ConfusionMatrix
from openpoints.utils import set_random_seed, save_checkpoint, load_checkpoint, resume_checkpoint, setup_logger_dist, \
    cal_model_parm_nums, Wandb, generate_exp_directory, resume_exp_directory, EasyConfig, dist_utils, find_free_port

# Prototype memory for PPC, configured by contrastive.*
from prototype_memory import PrototypeMemory


def _as_bool(x, default=False):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.strip().lower() in ["1", "true", "t", "yes", "y", "on"]
    if x is None:
        return default
    return bool(x)



def batched_bincount(x, dim, max_value):
    target = torch.zeros(x.shape[0], max_value, dtype=x.dtype, device=x.device)
    values = torch.ones_like(x)
    target.scatter_add_(dim, x, values)
    return target


def part_seg_refinement(pred, pos, cls, cls2parts, n=10):
    pred_np = pred.cpu().data.numpy()
    for shape_idx in range(pred.size(0)):
        parts = cls2parts[cls[shape_idx]]
        counter_part = Counter(pred_np[shape_idx])
        if len(counter_part) > 1:
            for i in counter_part:
                if counter_part[i] < n or i not in parts:
                    less_idx = np.where(pred_np[shape_idx] == i)[0]
                    less_pos = pos[shape_idx][less_idx]
                    knn_idx = knn_point(n + 1, torch.unsqueeze(less_pos, axis=0),
                                        torch.unsqueeze(pos[shape_idx], axis=0))[1]
                    neighbor = torch_grouping_operation(pred[shape_idx:shape_idx + 1].unsqueeze(1), knn_idx)[0][0]
                    counts = batched_bincount(neighbor, 1, cls2parts[-1][-1] + 1)
                    counts[:, i] = 0
                    pred[shape_idx][less_idx] = counts.max(dim=1)[1]
    return pred


def get_ins_mious(pred, target, cls, cls2parts, multihead=False):
    ins_mious = []
    for shape_idx in range(pred.shape[0]):
        part_ious = []
        parts = cls2parts[cls[shape_idx]]
        if multihead:
            parts = np.arange(len(parts))
        for part in parts:
            pred_part = pred[shape_idx] == part
            target_part = target[shape_idx] == part
            I = torch.logical_and(pred_part, target_part).sum()
            U = torch.logical_or(pred_part, target_part).sum()
            if U == 0:
                iou = torch.tensor(100, device=pred.device, dtype=torch.float32)
            else:
                iou = I * 100 / float(U)
            part_ious.append(iou)
        ins_mious.append(torch.mean(torch.stack(part_ious)))
    return ins_mious



@torch.no_grad()
def init_part_centers_with_batches(model: nn.Module,
                                   loader,
                                   cfg,
                                   warmup_batches: int = 8,
                                   points_per_sample: int = 1024):
    """
    Warm-up center initialization from several batches using FPS.
    - Only rank 0 computes centers; then broadcast to all ranks.
    - Set part_centers_initialized=True to avoid first-sample FPS in the first forward pass.
    """
    ddp = bool(getattr(cfg, 'distributed', False))
    rank = int(getattr(cfg, 'rank', 0))

    mm = model.module if hasattr(model, 'module') else model
    # Collect part-aware DPCTBlock instances with part centers
    spalpa_modules = []
    for m in mm.modules():
        if hasattr(m, 'part_centers') and (m.part_centers is not None) and getattr(m, 'use_part_aware', False) and (
                not getattr(m, 'is_head', False)):
            spalpa_modules.append(m)
    if not spalpa_modules:
        if rank == 0:
            logging.info("[CenterInit] No DPCTBlock requires initialization. Skip.")
        return

    # Only rank 0 collects points and runs FPS
    if (not ddp) or (rank == 0):
        # Number of shape classes
        try:
            shape_classes = int(getattr(mm.encoder, 'assign_cfg', {}).get('num_shape_classes',
                                                                         getattr(cfg, 'shape_classes', 16)))
        except Exception:
            shape_classes = int(getattr(cfg, 'shape_classes', 16))
        per_class_points = [[] for _ in range(shape_classes)]

        # Collect several batches
        collected = 0
        for batch in loader:
            pos = batch['pos']  # [B,N,3], on CPU
            cls = batch.get('cls', None)  # [B,1] or [B]
            if cls is None:
                # Fallback: assign all samples to class 0 if labels are unavailable
                cls = torch.zeros(pos.shape[0], dtype=torch.long)
            else:
                cls = cls.view(-1).long()
            B, N, _ = pos.shape
            take = min(N, int(points_per_sample))
            # Use a fixed random subset to limit memory usage
            idx = torch.randperm(N)[:take]
            for b in range(B):
                c = int(cls[b].item())
                # Clone to CPU to detach from pinned DataLoader memory
                per_class_points[c].append(pos[b, idx].cpu().clone())
            collected += 1
            if collected >= int(warmup_batches):
                break

        # Concatenate points for each class; some classes may be empty
        for c in range(shape_classes):
            if len(per_class_points[c]) > 0:
                per_class_points[c] = torch.cat(per_class_points[c], dim=0)  # CPU [M,3]
            else:
                per_class_points[c] = None

        any_pts = any(p is not None for p in per_class_points)
        if not any_pts:
            logging.warning("[CenterInit] No points collected during warm-up. Skip initialization.")
        else:
            # Merge all points as fallback
            all_pts = torch.cat([p for p in per_class_points if p is not None], dim=0)

            # Initialize each DPCTBlock
            for m in spalpa_modules:
                K = int(m.num_centers)
                dev = m.part_centers.device
                dtype = m.part_centers.dtype

                def _limit_points(pts, cap):
                    if pts.shape[0] > cap:
                        sel = torch.randperm(pts.shape[0])[:cap]
                        pts = pts[sel]
                    return pts

                if getattr(m, 'class_conditional', False):
                    pc = m.part_centers.data
                    for c in range(shape_classes):
                        pts_c = per_class_points[c] if per_class_points[c] is not None else all_pts
                        # Limit point count to reduce FPS cost and memory use
                        pts_c = _limit_points(pts_c, max(4096, 4 * K))
                        pts_c = pts_c.to(device=dev, dtype=dtype, non_blocking=True)
                        # FPS on [1,M,3]
                        try:
                            idx = furthest_point_sample(pts_c.unsqueeze(0), K).long()[0]
                            centers = pts_c[idx]
                        except Exception as e:
                            # Fallback: random selection if FPS is unavailable
                            logging.warning(f"[CenterInit] FPS failed; using random selection: {str(e)}")
                            ridx = torch.randperm(pts_c.shape[0], device=dev)[:K]
                            centers = pts_c[ridx]
                        pc[c] = centers
                    m.part_centers.data.copy_(pc)
                else:
                    pts = _limit_points(all_pts, max(4096, 4 * K)).to(device=dev, dtype=dtype, non_blocking=True)
                    try:
                        idx = furthest_point_sample(pts.unsqueeze(0), K).long()[0]
                        centers = pts[idx]
                    except Exception as e:
                        logging.warning(f"[CenterInit] FPS failed; using random selection: {str(e)}")
                        ridx = torch.randperm(pts.shape[0], device=dev)[:K]
                        centers = pts[ridx]
                    m.part_centers.data.copy_(centers)
                m.part_centers_initialized = True

            logging.info(f"[CenterInit] Warm-up initialization finished: layers={len(spalpa_modules)}, K={spalpa_modules[0].num_centers}, "
                         f"batches={warmup_batches}, points_per_sample={points_per_sample}")

    # Broadcast centers to all ranks
    if ddp:
        for m in spalpa_modules:
            dist.broadcast(m.part_centers.data, src=0)
            m.part_centers_initialized = True
        dist.barrier()


def pointcutmix_batch(data, alpha=1.0, p=0.5, same_cls=True):
    """
    PointCutMix for point cloud segmentation.
    """
    if torch.rand(1).item() > float(p):
        return
    if ('pos' not in data) or ('y' not in data):
        return
    pos = data['pos']
    y = data['y']
    B, N, _ = pos.shape
    if B < 2:
        return
    device = pos.device
    cls = data['cls'].view(B) if 'cls' in data else None
    perm = torch.randperm(B, device=device)

    def swap_subset(tensor, i, j, idx_i, idx_j):
        if tensor is None:
            return
        if tensor.dim() == 3:
            tmp = tensor[i, idx_i].clone()
            tensor[i, idx_i] = tensor[j, idx_j]
            tensor[j, idx_j] = tmp
        elif tensor.dim() == 2:
            tmp = tensor[i, idx_i].clone()
            tensor[i, idx_i] = tensor[j, idx_j]
            tensor[j, idx_j] = tmp

    for t in range(0, B - 1, 2):
        i = int(perm[t].item())
        j = int(perm[t + 1].item())
        if i == j:
            continue
        if same_cls and (cls is not None) and (cls[i] != cls[j]):
            continue
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 0.5
        k = int((1.0 - lam) * N)
        if k <= 0 or k >= N:
            continue
        idx_i = torch.randperm(N, device=device)[:k]
        idx_j = torch.randperm(N, device=device)[:k]

        swap_subset(data.get('pos', None), i, j, idx_i, idx_j)
        swap_subset(data.get('y', None), i, j, idx_i, idx_j)
        if 'norm' in data and isinstance(data['norm'], torch.Tensor):
            swap_subset(data.get('norm', None), i, j, idx_i, idx_j)
        if 'heights' in data and isinstance(data['heights'], torch.Tensor):
            swap_subset(data.get('heights', None), i, j, idx_i, idx_j)


def main(gpu, cfg):
    if cfg.distributed:
        if cfg.mp:
            cfg.rank = gpu
        dist.init_process_group(backend=cfg.dist_backend,
                                init_method=cfg.dist_url,
                                world_size=cfg.world_size,
                                rank=cfg.rank)
        dist.barrier()
    setup_logger_dist(cfg.log_path, cfg.rank, name=cfg.dataset.common.NAME)
    if cfg.rank == 0:
        Wandb.launch(cfg, cfg.wandb.use_wandb)
        writer = SummaryWriter(log_dir=cfg.run_dir)
    else:
        writer = None
    set_random_seed(cfg.seed + cfg.rank, deterministic=cfg.deterministic)
    torch.backends.cudnn.enabled = True
    logging.info(cfg)

    val_loader = build_dataloader_from_cfg(cfg.batch_size,
                                           cfg.dataset,
                                           cfg.dataloader,
                                           datatransforms_cfg=cfg.datatransforms,
                                           split='val',
                                           distributed=cfg.distributed
                                           )
    logging.info(f"length of validation dataset: {len(val_loader.dataset)}")
    num_classes = val_loader.dataset.num_classes if hasattr(val_loader.dataset, 'num_classes') else None
    if num_classes is not None:
        assert cfg.num_classes == num_classes
    logging.info(f"number of classes of the dataset: {num_classes}")
    cfg.cls2parts = val_loader.dataset.cls2parts
    validate_fn = eval(cfg.get('val_fn', 'validate'))

    if cfg.model.get('decoder_args', False):
        cfg.model.decoder_args.cls2partembed = val_loader.dataset.cls2partembed
    if cfg.model.get('in_channels', None) is None:
        cfg.model.in_channels = cfg.model.encoder_args.in_channels
    encoder_args = cfg.model.encoder_args
    encoder_args['use_part_aware'] = encoder_args.get('use_part_aware', False)
    if 'shape_classes' not in encoder_args and hasattr(val_loader.dataset, 'shape_classes'):
        encoder_args['shape_classes'] = int(val_loader.dataset.shape_classes)
    model = build_model_from_cfg(cfg.model).cuda()
    model_size = cal_model_parm_nums(model)
    logging.info(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))

    if cfg.model.encoder_args.get('use_part_aware', False):
        logging.info("Part-aware self-positioned mechanism is enabled.")
    else:
        logging.info("Part-aware self-positioned mechanism is disabled.")

    try:
        red = encoder_args.get('reduction', 'max')
        use_base = encoder_args.get('use_local_aggr_base', True)
        cls_map = cfg.model.get('decoder_args', {}).get('cls_map', 'curvenet')
        logging.info(f"[DPCT x PointNeXt] reduction={red}, use_local_aggr_base={use_base}, decoder.cls_map={cls_map}")
    except Exception:
        pass

    if cfg.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logging.info('Using Synchronized BatchNorm ...')
    if cfg.distributed:
        torch.cuda.set_device(gpu)
        model = nn.parallel.DistributedDataParallel(
            model.cuda(), device_ids=[cfg.rank], output_device=cfg.rank, find_unused_parameters=True)
        logging.info('Using Distributed Data parallel ...')

    optimizer = build_optimizer_from_cfg(model, lr=cfg.lr, **cfg.optimizer)
    scheduler = build_scheduler_from_cfg(cfg, optimizer)

    if not hasattr(cfg, 'contrastive'):
        cfg.contrastive = EasyConfig({
            "enabled": False,
            "weight": 0.0,
            "temperature": 0.07,
            "momentum": 0.9
        })
    ct_enabled = _as_bool(getattr(cfg.contrastive, 'enabled', False), default=False)
    ct_weight = float(getattr(cfg.contrastive, 'weight', 0.0))
    ct_temp = float(getattr(cfg.contrastive, 'temperature', 0.07))
    ct_momentum = float(getattr(cfg.contrastive, 'momentum', 0.9))
    if cfg.rank == 0:
        logging.info(f"[Contrastive(PPC)] enabled={ct_enabled}, weight={ct_weight}, T={ct_temp}, momentum={ct_momentum}")

    if 'vote' in cfg.datatransforms:
        voting_transform = build_transforms_from_cfg('vote', cfg.datatransforms)
    else:
        voting_transform = None

    model_module = model.module if hasattr(model, 'module') else model
    if cfg.pretrained_path is not None:
        if cfg.mode == 'resume':
            resume_checkpoint(cfg, model, optimizer, scheduler,
                              pretrained_path=cfg.pretrained_path)
            metrics, cls_mious = validate_fn(model, val_loader, cfg)
            val_miou = metrics['ins_miou']
            logging.info(f'\nresume val miou is {val_miou}\n ')
        else:
            if cfg.mode in ['val', 'test']:
                load_checkpoint(model, pretrained_path=cfg.pretrained_path)
                test_ins_miou, test_cls_miou, test_cls_mious = validate_fn(
                    model, val_loader, cfg,
                    num_votes=cfg.num_votes,
                    data_transform=voting_transform
                )

                return test_ins_miou
            elif cfg.mode == 'finetune':
                logging.info(f'Finetuning from {cfg.pretrained_path}')
                load_checkpoint(model, pretrained_path=cfg.pretrained_path)
            elif cfg.mode == 'finetune_encoder':
                logging.info(f'Load encoder only, finetuning from {cfg.pretrained_path}')
                load_checkpoint(model_module.encoder, pretrained_path=cfg.pretrained_path)
    else:
        logging.info('Training from scratch')

    train_loader = build_dataloader_from_cfg(cfg.batch_size,
                                             cfg.dataset,
                                             cfg.dataloader,
                                             datatransforms_cfg=cfg.datatransforms,
                                             split='train',
                                             distributed=cfg.distributed,
                                             )
    logging.info(f"length of training dataset: {len(train_loader.dataset)}")

    # Warm-up center initialization
    init_cfg = getattr(cfg, 'init_centers', EasyConfig({'enabled': False}))
    if _as_bool(getattr(init_cfg, 'enabled', False), default=False):
        warmup_batches = int(getattr(init_cfg, 'batches', 8))
        points_per_sample = int(getattr(init_cfg, 'points_per_sample', 1024))
        if cfg.rank == 0:
            logging.info(f"[CenterInit] enabled; batches={warmup_batches}, points_per_sample={points_per_sample}")
        init_part_centers_with_batches(
            model, train_loader, cfg,
            warmup_batches=warmup_batches,
            points_per_sample=points_per_sample
        )
        if cfg.distributed:
            dist.barrier()

    accum_steps_runtime = int(getattr(cfg, 'step_per_update', 1))
    world = int(getattr(cfg, 'world_size', 1))
    per_gpu_effective_bs = cfg.batch_size * accum_steps_runtime
    if accum_steps_runtime > 1:
        logging.info(
            f"[Grad Accum] step_per_update={accum_steps_runtime} | per-GPU={per_gpu_effective_bs} | world={world}")

    if cfg.get('cls_weighed_loss', False):
        if hasattr(train_loader.dataset, 'num_per_class'):
            cfg.criterion_args.weight = None
            cfg.criterion_args.weight = get_class_weights(train_loader.dataset.num_per_class, normalize=True)
        else:
            logging.info('`num_per_class` attribute is not founded in dataset')
    criterion = build_criterion_from_cfg(cfg.criterion_args).cuda()

    prototype_memory = None
    best_ins_miou, cls_miou_when_best, cls_mious_when_best = 0., 0., []
    best_epoch = cfg.start_epoch
    val_ins_miou, val_cls_miou = 0.0, 0.0

    for epoch in range(cfg.start_epoch, cfg.epochs + 1):
        if cfg.distributed:
            train_loader.sampler.set_epoch(epoch)
        if hasattr(train_loader.dataset, 'epoch'):
            train_loader.dataset.epoch = epoch - 1
        cfg.epoch = epoch

        train_loss, prototype_memory = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, epoch, cfg,
            contrastive_cfg=cfg.contrastive,
            prototype_memory=prototype_memory
        )
        is_best = False
        if epoch % cfg.val_freq == 0:
            val_ins_miou, val_cls_miou, val_cls_mious = validate_fn(model, val_loader, cfg)
            if val_ins_miou > best_ins_miou:
                best_ins_miou = val_ins_miou
                cls_miou_when_best = val_cls_miou
                cls_mious_when_best = val_cls_mious
                best_epoch = epoch
                is_best = True
                with np.printoptions(precision=2, suppress=True):
                    logging.info(
                        f'Find a better ckpt @E{epoch}, val_ins_miou {best_ins_miou:.2f} val_cls_miou {cls_miou_when_best:.2f}, '
                        f'\ncls_mious: {cls_mious_when_best}')

        lr = optimizer.param_groups[0]['lr']
        if writer is not None:
            try:
                writer.add_scalar('val_ins_miou', float(val_ins_miou), epoch)
                writer.add_scalar('val_class_miou', float(val_cls_miou), epoch)
            except Exception:
                pass
        writer and writer.add_scalar('best_val_instance_miou', best_ins_miou, epoch)
        writer and writer.add_scalar('train_loss', train_loss, epoch)
        writer and writer.add_scalar('lr', lr, epoch)

        if cfg.sched_on_epoch:
            scheduler.step(epoch)

        if cfg.rank == 0:
            save_checkpoint(cfg, model, epoch, optimizer, scheduler,
                            additioanl_dict={'ins_miou': best_ins_miou,
                                             'cls_miou': cls_miou_when_best},
                            is_best=is_best
                            )
    with np.printoptions(precision=2, suppress=True):
        logging.info(f'Best Epoch {best_epoch},'
                     f'Instance mIoU {best_ins_miou:.2f}, '
                     f'Class mIoU {cls_miou_when_best:.2f}, '
                     f'\n Class mIoUs {cls_mious_when_best}')

    if cfg.get('num_votes', 0) > 0:
        load_checkpoint(model, pretrained_path=os.path.join(
            cfg.ckpt_dir, f'{cfg.run_name}_ckpt_best.pth'))
        set_random_seed(cfg.seed)
        test_ins_miou, test_cls_miou, test_cls_mious = validate_fn(
            model, val_loader, cfg, num_votes=cfg.get('num_votes', 0),
            data_transform=voting_transform)
        with np.printoptions(precision=2, suppress=True):
            logging.info(f'---Voting---\nBest Epoch {best_epoch},'
                         f'Voting Instance mIoU {test_ins_miou:.2f},'
                         f' Voting Class mIoU {test_cls_miou:.2f}, '
                         f'\n Voting Class mIoUs {test_cls_mious}')

        if writer is not None:
            writer.add_scalar('test_ins_miou_voting', test_ins_miou, epoch)
            writer.add_scalar('test_class_miou_voting', test_cls_miou, epoch)
    torch.cuda.synchronize()
    if writer is not None:
        writer.close()
    dist.destroy_process_group()
    wandb.finish(exit_code=True)


def train_one_epoch(model, train_loader, criterion, optimizer, scheduler, epoch, cfg,
                    contrastive_cfg=None,
                    prototype_memory: PrototypeMemory = None):
    loss_meter = AverageMeter()
    model.train()
    pbar = tqdm(enumerate(train_loader), total=train_loader.__len__())
    num_iter = 0
    accum_steps = int(getattr(cfg, 'step_per_update', 1))
    optimizer.zero_grad(set_to_none=True)

    if contrastive_cfg is None:
        contrastive_cfg = EasyConfig({
            "enabled": False, "weight": 0.0, "temperature": 0.07, "momentum": 0.9
        })
    ct_enabled = _as_bool(getattr(contrastive_cfg, 'enabled', False), default=False)
    ct_weight = float(getattr(contrastive_cfg, 'weight', 0.0))
    ct_temp = float(getattr(contrastive_cfg, 'temperature', 0.07))
    ct_momentum = float(getattr(contrastive_cfg, 'momentum', 0.9))
    if cfg.rank == 0 and epoch == cfg.start_epoch:
        logging.info(f"[Contrastive(PPC)] enabled={ct_enabled}, weight={ct_weight}, T={ct_temp}, momentum={ct_momentum}")

    pcm_cfg = getattr(cfg, 'pointcutmix', EasyConfig({'enabled': False}))
    pc_enabled = _as_bool(getattr(pcm_cfg, 'enabled', False), default=False)
    pc_alpha = float(getattr(pcm_cfg, 'alpha', 1.0))
    pc_prob = float(getattr(pcm_cfg, 'prob', 0.5))
    pc_same_cls = _as_bool(getattr(pcm_cfg, 'same_cls', True), default=True)
    if cfg.rank == 0 and epoch == cfg.start_epoch and pc_enabled:
        logging.info(f"[PointCutMix] enabled={pc_enabled}, alpha={pc_alpha}, prob={pc_prob}, same_cls={pc_same_cls}")

    for idx, data in pbar:
        num_iter += 1
        batch_size, num_point, _ = data['pos'].size()
        for key in data.keys():
            data[key] = data[key].cuda(non_blocking=True)

        if pc_enabled:
            pointcutmix_batch(data, alpha=pc_alpha, p=pc_prob, same_cls=pc_same_cls)

        target = data['y']
        data['x'] = get_features_by_keys(data, cfg.feature_keys)

        do_sync = not (cfg.distributed and accum_steps > 1 and (num_iter % accum_steps != 0))
        sync_ctx = nullcontext() if do_sync else model.no_sync()

        with sync_ctx:
            logits = model(data)

            if cfg.criterion_args.NAME != 'MultiShapeCrossEntropy':
                loss = criterion(logits, target)
            else:
                loss = criterion(logits, target, data['cls'])

            extra_reg_loss = torch.tensor(0.0, device=logits.device)
            model_to_scan = model.module if hasattr(model, 'module') else model
            for m in model_to_scan.modules():
                if hasattr(m, 'extra_loss') and torch.is_tensor(m.extra_loss):
                    extra_reg_loss = extra_reg_loss + m.extra_loss
            if extra_reg_loss.item() != 0.0:
                loss = loss + extra_reg_loss

            if ct_enabled and ct_weight > 0:
                feat_bcn = logits
                if prototype_memory is None:
                    prototype_memory = PrototypeMemory(
                        num_parts=int(getattr(cfg, 'num_classes', 50)),
                        feat_dim=feat_bcn.shape[1],
                        momentum=ct_momentum,
                        device=feat_bcn.device
                    ).to(feat_bcn.device)
                prototype_memory.update(feat_bcn, target, distributed=cfg.distributed)
                ppc_loss = prototype_memory.contrastive_loss(feat_bcn, target, temperature=ct_temp)
                loss = loss + ct_weight * ppc_loss

            if accum_steps > 1:
                loss = loss / accum_steps
            loss.backward()

        if num_iter % accum_steps == 0:
            if cfg.get('grad_norm_clip') is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_norm_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if not cfg.sched_on_epoch:
                scheduler.step(epoch)

        display_loss = loss.item() * (accum_steps if accum_steps > 1 else 1)
        loss_meter.update(display_loss, n=batch_size)
        if idx % cfg.print_freq == 0:
            pbar.set_description(f"Train Epoch [{epoch}/{cfg.epochs}] Loss {loss_meter.avg:.3f}")

    if (num_iter % accum_steps) != 0:
        if cfg.get('grad_norm_clip') is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_norm_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if not cfg.sched_on_epoch:
            scheduler.step(epoch)

    return loss_meter.avg, prototype_memory


@torch.no_grad()
def validate(model, val_loader, cfg, num_votes=0, data_transform=None):
    model.eval()
    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__())
    cls_mious = torch.zeros(cfg.shape_classes, dtype=torch.float32).cuda(non_blocking=True)
    cls_nums = torch.zeros(cfg.shape_classes, dtype=torch.int32).cuda(non_blocking=True)
    ins_miou_list = []
    for idx, data in pbar:
        for key in data.keys():
            data[key] = data[key].cuda(non_blocking=True)
        target = data['y']
        cls = data['cls']
        data['x'] = get_features_by_keys(data, cfg.feature_keys)
        batch_size, num_point, _ = data['pos'].size()
        logits = 0
        for v in range(num_votes + 1):
            set_random_seed(v)
            if v > 0 and data_transform is not None:
                data['pos'] = data_transform(data['pos'])
            cur = model(data)
            logits += cur
        logits /= (num_votes + 1)
        preds = logits.max(dim=1)[1]
        if cfg.get('refine', False):
            part_seg_refinement(preds, data['pos'], data['cls'], cfg.cls2parts, cfg.get('refine_n', 10))

        if cfg.criterion_args.NAME != 'MultiShapeCrossEntropy':
            batch_ins_mious = get_ins_mious(preds, target, data['cls'], cfg.cls2parts)
            ins_miou_list += batch_ins_mious
        else:
            iou_array = []
            for ib in range(batch_size):
                sl = data['cls'][ib][0]
                iou = get_ins_mious(preds[ib:ib + 1], target[ib:ib + 1], sl.unsqueeze(0), cfg.cls2parts,
                                    multihead=True)
                iou_array.append(iou)
            ins_miou_list += iou_array
            # MultiShapeCrossEntropy does not define batch_ins_mious in this branch.
            # This script targets non-MultiShapeCrossEntropy part segmentation.


        for shape_idx in range(batch_size):
            cur_gt_label = int(cls[shape_idx].cpu().numpy())
            cls_mious[cur_gt_label] += batch_ins_mious[shape_idx]
            cls_nums[cur_gt_label] += 1


    ins_mious_sum, count = torch.sum(torch.stack(ins_miou_list)), torch.tensor(len(ins_miou_list)).cuda()
    if cfg.distributed:
        dist.all_reduce(cls_mious), dist.all_reduce(cls_nums), dist.all_reduce(ins_mious_sum), dist.all_reduce(count)

    for cat_idx in range(cfg.shape_classes):
        if cls_nums[cat_idx] > 0:
            cls_mious[cat_idx] = cls_mious[cat_idx] / cls_nums[cat_idx]

    ins_miou = (ins_mious_sum / count)
    cls_miou = torch.mean(cls_mious)
    with np.printoptions(precision=2, suppress=True):
        logging.info(f'Test Epoch [{cfg.epoch}/{cfg.epochs}],'
                     f'Instance mIoU {ins_miou:.2f}, '
                     f'Class mIoU {cls_miou:.2f}, '
                     f'\n Class mIoUs {cls_mious}')



    return ins_miou, cls_miou, cls_mious


if __name__ == "__main__":
    parser = argparse.ArgumentParser('ShapeNetPart Part segmentation training')
    parser.add_argument('--cfg', type=str, required=True, help='config file')
    args, opts = parser.parse_known_args()
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.update(opts)

    if 'model' not in cfg:
        cfg.model = {}
    if 'encoder_args' not in cfg.model:
        cfg.model.encoder_args = {}
    if 'use_part_aware' not in cfg.model.encoder_args:
        cfg.model.encoder_args.use_part_aware = False

    if cfg.get('step_per_update', None) is None:
        cfg.step_per_update = 1

    if 'contrastive' not in cfg:
        cfg.contrastive = EasyConfig({
            "enabled": False,
            "weight": 0.0,
            "temperature": 0.07,
            "momentum": 0.9
        })

    if 'pointcutmix' not in cfg:
        cfg.pointcutmix = EasyConfig({
            "enabled": False,
            "alpha": 1.0,
            "prob": 0.5,
            "same_cls": True
        })

    if cfg.seed is None:
        cfg.seed = np.random.randint(1, 10000)
    cfg.rank, cfg.world_size, cfg.distributed, cfg.mp = dist_utils.get_dist_info(cfg)
    cfg.sync_bn = cfg.world_size > 1

    cfg_path = args.cfg
    if '.' in cfg_path:
        cfg_basename = os.path.splitext(os.path.basename(cfg_path))[0]
    else:
        cfg_basename = os.path.basename(cfg_path)
    cfg.task_name = os.path.basename(os.path.dirname(os.path.abspath(cfg_path)))
    cfg.cfg_basename = cfg_basename
    tags = [
        cfg.task_name,
        cfg.mode,
        cfg.cfg_basename,
        f'ngpus{cfg.world_size}',
        f'seed{cfg.seed}',
    ]
    for i, opt in enumerate(opts):
        if 'rank' not in opt and 'dir' not in opt and 'root' not in opt and 'path' not in opt and 'wandb' not in opt and '/' not in opt:
            tags.append(opt)
    cfg.root_dir = os.path.join(cfg.root_dir, cfg.task_name)
    cfg.is_training = cfg.mode not in ['test', 'testing', 'val', 'eval', 'evaluation']

    if cfg.mode in ['resume', 'test', 'val']:
        resume_exp_directory(cfg, pretrained_path=cfg.pretrained_path)
        cfg.wandb.tags = [cfg.mode]
    else:
        generate_exp_directory(cfg, tags, additional_id=os.environ.get('MASTER_PORT', None))
        cfg.wandb.tags = tags
    os.environ["JOB_LOG_DIR"] = cfg.log_dir
    cfg_path = os.path.join(cfg.run_dir, "cfg.yaml")
    with open(cfg_path, 'w') as f:
        yaml.dump(cfg, f, indent=2)
        os.system('cp %s %s' % (args.cfg, cfg.run_dir))
    cfg.cfg_path = cfg_path

    cfg.wandb.name = cfg.run_name

    if cfg.mp:
        port = find_free_port()
        cfg.dist_url = f"tcp://localhost:{port}"
        print('using mp spawn for distributed training')
        mp.spawn(main, nprocs=cfg.world_size, args=(cfg,))
    else:
        main(0, cfg)








