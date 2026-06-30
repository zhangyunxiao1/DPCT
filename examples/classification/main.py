import __init__
import os
import argparse
import yaml
import numpy as np
from torch import multiprocessing as mp
from examples.classification.train import main as train
from examples.classification.pretrain import main as pretrain
from openpoints.utils import EasyConfig, dist_utils, find_free_port, generate_exp_directory, resume_exp_directory, Wandb


def _ensure_defaults_for_classification(cfg: EasyConfig):
    # Default mode
    if not hasattr(cfg, 'mode') or cfg.mode is None:
        cfg.mode = 'train'

    # Default PPC contrastive-learning settings
    if 'contrastive' not in cfg:
        cfg.contrastive = EasyConfig({
            "enabled": False,
            "weight": 0.0,
            "temperature": 0.07,
            "momentum": 0.9
        })

    # Default gradient accumulation
    if cfg.get('step_per_update', None) is None:
        cfg.step_per_update = 1

    # Default encoder options for part-aware modules
    if 'model' in cfg and 'encoder_args' in cfg.model:
        enc = cfg.model.encoder_args
        if 'use_part_aware' not in enc:
            enc.use_part_aware = False
        # Infer shape_classes from num_classes when class-conditioned centers are enabled
        if enc.get('class_conditional', False) and ('shape_classes' not in enc) and hasattr(cfg, 'num_classes'):
            try:
                enc.shape_classes = int(cfg.num_classes)
            except Exception:
                pass

    return cfg


def _derive_task_and_exp_names(cfg_path: str):
    # Derive task name and experiment name from the config path
    abs_cfg = os.path.abspath(cfg_path)
    task_name = os.path.basename(os.path.dirname(abs_cfg))
    exp_name = os.path.splitext(os.path.basename(abs_cfg))[0]
    return task_name, exp_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser('Classification training')
    parser.add_argument('--cfg', type=str, required=True, help='config file')
    parser.add_argument('--profile', action='store_true', default=False, help='set to True to profile speed')
    args, opts = parser.parse_known_args()

    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.update(opts)

    # Set defaults for LAPA and PPC options
    cfg = _ensure_defaults_for_classification(cfg)

    if cfg.seed is None:
        cfg.seed = np.random.randint(1, 10000)

    # init distributed env first, since logger depends on the dist info.
    cfg.rank, cfg.world_size, cfg.distributed, cfg.mp = dist_utils.get_dist_info(cfg)
    cfg.sync_bn = cfg.world_size > 1

    # init log dir
    cfg.task_name, cfg.exp_name = _derive_task_and_exp_names(args.cfg)
    tags = [
        cfg.task_name,   # task name (the folder name under ./cfgs)
        cfg.mode,
        cfg.exp_name,    # cfg file name (without extension)
        f'ngpus{cfg.world_size}',
        f'seed{cfg.seed}',

    ]
    for i, opt in enumerate(opts):
        if 'rank' not in opt and 'dir' not in opt and 'root' not in opt and 'path' not in opt and 'wandb' not in opt and '/' not in opt:
            tags.append(opt)
    cfg.root_dir = os.path.join(cfg.root_dir, cfg.task_name)

    if cfg.mode in ['resume', 'val', 'test']:
        resume_exp_directory(cfg, pretrained_path=cfg.pretrained_path)
        cfg.wandb.tags = [cfg.mode]
    else:  # resume from the existing ckpt and reuse the folder.
        generate_exp_directory(cfg, tags, additional_id=os.environ.get('MASTER_PORT', None))
        cfg.wandb.tags = tags

    os.environ["JOB_LOG_DIR"] = cfg.log_dir

    cfg_path = os.path.join(cfg.run_dir, "cfg.yaml")
    with open(cfg_path, 'w') as f:
        yaml.dump(cfg, f, indent=2)
        os.system('cp %s %s' % (args.cfg, cfg.run_dir))
    cfg.cfg_path = cfg_path
    cfg.wandb.name = cfg.run_name

    # Select training or pretraining entry
    entry = pretrain if cfg.mode == 'pretrain' else train

    # multi processing.
    if cfg.mp:
        port = find_free_port()
        cfg.dist_url = f"tcp://localhost:{port}"
        print('using mp spawn for distributed training')
        mp.spawn(entry, nprocs=cfg.world_size, args=(cfg, args.profile))
    else:
        entry(0, cfg, profile=args.profile)
