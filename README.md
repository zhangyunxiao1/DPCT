# DPCT: Dynamic Part-Center-based Point Cloud Transformer

Implementation of "[DPCT: Dynamic Part-Center-based Point Cloud Transformer]"

![Figure](./figure/architecture.jpg)
![Figure](./figure/part_center.jpg)

> Qiang Sang <sup>1 </sup>, Yunxiao Zhang <sup>1*</sup> 
> 
> <sup> 1 </sup> Chengdu University of Technology

## Setup
- Clone repository 
```
git clone https://github.com/zhangyunxiao1/DPCT.git
cd DPCT
```
- Install packages with a setup file
```
bash install.sh
```
- Dataset

The ModelNet40 dataset can be downloaded from the [modelnet40_ply_hdf5_2048_data repository](https://github.com/Afragrant/modelnet40_ply_hdf5_2048_data).

The ScanObjectNN and ShapeNetPart datasets can be prepared following the instructions in the [Point-BERT DATASET.md](https://github.com/Julie-tang00/Point-BERT/blob/master/DATASET.md).

The datasets should be organized as follows:

```text
--your_dataset_path--data
    |--ModelNet40Ply2048
    |   |--modelnet40_ply_hdf5_2048
    |   |   |--ply_data_train0.h5
    |   |   |--...
    |   |   |--ply_data_test0.h5
    |   |   |--...
    |   |   |--train_files.txt
    |   |   |--test_files.txt
    |   |   |--shape_names.txt
    |
    |--ScanObjectNN
    |   |--h5_files
    |   |   |--main_split
    |   |   |--main_split_nobg
    |
    |--ShapeNetPart
        |--shapenetcore_partanno_segmentation_benchmark_v0_normal
            |--02691156
            |--...
            |--train_test_split
            |--synsetoffset2category.txt
```

## Run Experiments

### ModelNet40
- Train
```
CUDA_VISIBLE_DEVICES='0' python examples/modelnet/main.py --cfg cfgs/modelnet/dpct.yaml
```
- Inference
```
CUDA_VISIBLE_DEVICES='0' python examples/modelnet/main.py --cfg cfgs/modelnet/dpct.yaml mode=test --pretrained_path log/modelnet/your_train/checkpoint/ckpt_best.pth
```

### ScanObjectNN ( hardest / obj_only / obj_bg )
- Train
```
CUDA_VISIBLE_DEVICES='0' python examples/hardest/main.py --cfg cfgs/hardest/dpct.yaml
```
- Inference
```
CUDA_VISIBLE_DEVICES='0' python examples/hardest/main.py --cfg cfgs/hardest/dpct.yaml mode=test --pretrained_path log/hardest/your_train/checkpoint/ckpt_best.pth
```

### ShapeNetPart
- Train
```
CUDA_VISIBLE_DEVICES='0' python examples/shapenetpart/main.py --cfg cfgs/shapenetpart/dpct.yaml
```
- Inference
```
CUDA_VISIBLE_DEVICES='0' python examples/shapenetpart/main.py --cfg cfgs/shapenetpart/dpct.yaml mode=test --pretrained_path log/shapenetpart/your_train/checkpoint/ckpt_best.pth
```



