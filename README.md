# CPM 复现与消融实验

基于 [CDUM 原始代码](https://github.com/UpliftVideo/CDUM) 复现[论文](https://doi.org/10.1145/3705328.3748070)中的 CPM，比较用户门控、显式特征交互、辅助监督和输出层软共享四项改动。

## 查看结果

可在 `runs/` 中查看 Criteo（种子 42）和 Lazada（种子 41、42、43）的 40 组实验记录。各配置目录下的 `results.json` 包含测试指标，`history.csv` 记录逐轮训练结果，`source.py` 是当次源码。查看结果无需下载权重。

**实验权重**：[CDUM_weights.zip](https://github.com/zhongrongjin/CDUM_code/releases/download/v1.0/CDUM_weights.zip)。将 `CDUM_weights.zip` 解压到项目根目录，`final.weights.h5` 会放回对应的实验目录。

## 从头训练

从 [Criteo 官方数据页](https://huggingface.co/datasets/criteo/criteo-uplift) 下载 v2.1，从 [Lazada 官方发布页（DESCN）](https://github.com/kailiang-zhong/DESCN/tree/main/data/Lazada_dataset) 下载完整训练集和测试集。将解压后的三个 CSV 放入项目根目录下的 `data/`。

在 Linux、Python 3.8 环境下，从项目根目录执行：

```bash
python -m pip install -r requirements.txt
export CPM_RAW_PATH="$PWD/data/criteo-uplift-v2.1.csv"
export CPM_LAZADA_TRAIN="$PWD/data/full_trainset.csv"
export CPM_LAZADA_TEST="$PWD/data/full_testset.csv"

bash run_ablations_author.sh criteo 0 42 10 suite
bash run_ablations_author.sh lazada 0 42 10 suite
```

参数依次为数据集、GPU 编号、训练种子、训练轮数和配置。`suite` 运行全部 10 个配置；只跑基线或完整模型时，改为 `baseline` 或 `all_on`。

**复现 Lazada 41、43**：报告中三个训练种子均使用划分种子 42。根目录脚本默认随训练种子划分数据。请在代码副本中，用 `runs/ablations_lazada_author_seed41_*/baseline/source.py` 替换 `lazada_all_author_holdout.py`，再将上面 Lazada 命令中的 `42` 分别改成 `41` 和 `43` 运行。两组使用同一份源码。
