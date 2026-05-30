# 实验6：基于 YOLO11 的 VOC2007 目标检测实验

本项目用于完成课程实验：基于 YOLO11 在 PASCAL VOC 2007 上完成目标检测全流程，包括数据预处理、训练、评估、推理可视化、样本量对比、训练策略对比、IoU 阈值影响分析和模型优化实验。

> 当前仓库只放代码与配置，不提交 VOC 数据集、训练权重和 runs 目录。推荐本地写代码、推送 GitHub，AutoDL 服务器拉取后运行。

## 1. 实验设计

### 数据边界

只使用 `PASCAL VOC2007`：

- 小样本组：从 `VOC2007 trainval` 抽取 400 张图像；
- 全量组：使用 `VOC2007 trainval` 全部图像；
- 测试集：统一使用 `VOC2007 test`。

### 必做实验

1. 样本数量对比：`small_400` vs `full_trainval`，模型固定 `YOLO11n`。
2. 训练策略实验：
   - 数据增强：关闭增强 / 默认增强 / 强增强；
   - 超参数：学习率、batch size、epochs、optimizer 小范围搜索；
   - IoU 阈值：自定义匹配阈值 `0.3 / 0.5 / 0.7` 下的 Precision、Recall、mAP。
3. 模型优化实验：`YOLO11n / YOLO11s / YOLO11m` 对比模型大小、训练速度、推理速度与检测精度。

## 2. 目录结构

```text
configs/        实验配置 YAML
scripts/        服务器一键运行脚本
src/dataset/    VOC 下载、转换、抽样、检查、统计
src/train/      YOLO 训练、超参数搜索、模型对比
src/eval/       官方评估、自定义 IoU 阈值评估、结果汇总
src/visualize/  GT/预测框可视化、报告图表
outputs/        结果表格、图片、报告素材
report/         实验报告目录
```

## 3. AutoDL 服务器运行流程

### 3.1 克隆仓库

```bash
git clone <你的 GitHub 仓库地址>
cd <仓库目录>
```

### 3.2 安装依赖

建议进入你自己的 conda 环境后执行：

```bash
bash scripts/server_setup.sh
```

如果 AutoDL 镜像已经预装了合适版本的 PyTorch/CUDA，脚本会保留现有环境，只安装 `requirements.txt` 中的实验依赖。

### 3.3 准备 VOC2007 数据

```bash
bash scripts/01_prepare_data.sh
```

该脚本会：

1. 下载 VOC2007 trainval/test；
2. 将 VOC XML 转为 YOLO 标签；
3. 构建 `small_400` 小样本划分；
4. 检查数据完整性；
5. 生成 `data/yolo/voc2007_full.yaml` 和 `data/yolo/voc2007_small400.yaml`。

如果服务器无法访问 VOC 官网，也可以手动上传 `VOCdevkit/VOC2007` 到：

```text
data/raw/VOCdevkit/VOC2007
```

然后从转换步骤开始运行：

```bash
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
python -m src.dataset.voc_to_yolo --voc-dir data/raw/VOCdevkit/VOC2007 --out-dir data/yolo
python -m src.dataset.build_small_subset --size 400 --seed 42
python -m src.dataset.dataset_check
```

## 4. 分项实验命令

### 样本数量对比

```bash
bash scripts/02_train_sample_size.sh 0
```

### 数据增强对比

```bash
bash scripts/03_train_augmentation.sh 0
```

### 超参数搜索

第二个参数是最多训练组合数，默认建议先跑 6 组：

```bash
bash scripts/04_hparam_sweep.sh 0 6
```

### 自定义 IoU 阈值评估

默认使用全量训练得到的 YOLO11n：

```bash
bash scripts/05_eval_iou_thresholds.sh 0
```

也可以指定权重：

```bash
bash scripts/05_eval_iou_thresholds.sh 0 runs/sample_size/sample_full_yolo11n/weights/best.pt
```

### 模型优化实验

```bash
bash scripts/06_model_compare.sh 0
```

### 可视化和图表

```bash
bash scripts/07_visualize.sh 0
```

## 5. 一键全流程

注意：完整流程会训练多组模型，耗时较长。

```bash
bash scripts/run_all.sh 0
```

建议在 AutoDL 上使用 `tmux`：

```bash
tmux new -s voc_yolo
bash scripts/run_all.sh 0
```

断开后重新进入：

```bash
tmux attach -t voc_yolo
```

## 6. 关键输出

```text
outputs/tables/iou_threshold_results.csv
outputs/tables/model_compare_results.csv
outputs/tables/hparam_results.csv
outputs/tables/all_eval_results.csv
outputs/figures/*.png
outputs/predictions/gt_pred/*.jpg
```

这些文件会直接用于实验报告。

## 7. 说明

`src/eval/eval_iou_thresholds.py` 中的 IoU 阈值是“预测框与真实框是否匹配”的评价阈值，而不是 Ultralytics 验证参数中的 NMS 阈值。这是为了严格对应实验题目中 `IoU=0.3/0.5/0.7` 对 Precision、Recall、mAP 的影响分析。
