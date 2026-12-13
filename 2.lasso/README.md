# Person 2 Lasso — Runnable Package

这个目录把代码、数据、Notebook 和已验证输出放在一起，可以在 macOS、Linux 或 Colab 环境中复现 Person 2 的完整实验。

## 目录内容

- `run_person2.py`：推荐的统一运行入口，自动使用当前目录中的相对路径。
- `run_person2_lasso.py`：Individual、pooled、asset-normalized pooled Lasso 的核心实验代码。
- `intraday_prep_v3.py`：数据清理、特征、target 和时间切分代码。
- `data/intraday.zip`：17 个资产的原始 trade、bid、ask 数据。
- `results_verified/`：已经运行并用于报告的结果，不会被新的运行覆盖。
- `results_reproduced/`：重新运行后自动生成的结果目录。
- `cache/`：第一次运行生成清理后的 Feather panel，后续运行会复用。
- `Person2_Lasso_Feature_Selection.ipynb`：Notebook 版本。

## 推荐运行方式

打开 Terminal，进入这个目录：

```bash
cd "/Users/yanlinlv/Documents/Codex/2026-12-11/zh/outputs/Person2_Lasso_Runnable_Package"
```

建议建立独立 Python 环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

当前这台 Mac 已有包含全部依赖的 Anaconda Python，也可以不新建环境，直接使用：

```bash
/opt/anaconda3/bin/python3 run_person2.py --check
/opt/anaconda3/bin/python3 run_person2.py
```

也可以双击 `run.command`。它会依次寻找当前目录的 `.venv`、本机 Anaconda Python，然后才使用系统 `python3`，从而避免误用没有安装 `scikit-learn` 和 `pyarrow` 的 Xcode Python。

先检查环境、代码和数据是否齐全：

```bash
python run_person2.py --check
```

完整运行：

```bash
python run_person2.py
```

运行结束后，新结果位于：

```text
results_reproduced/
```

原来用于报告的结果保留在：

```text
results_verified/
```

## 运行时间和缓存

完整实验包含 3 种 pipeline、2 组 feature set、3 个 horizon，以及 March–June expanding-window alpha tuning。机器性能不同，通常需要约 15–30 分钟。

第一次运行会在 `cache/` 中生成大约 330 MB 的清理后 panel。以后再次运行会直接读取这个缓存，因此不需要重新清理原始 CSV。若想强制从原始 ZIP 开始且不使用缓存，可以运行：

```bash
python run_person2.py --no-cache
```

## 直接运行底层脚本

如果需要自行指定数据、输出和缓存路径：

```bash
python run_person2_lasso.py \
  --zip data/intraday.zip \
  --prep intraday_prep_v3.py \
  --outdir results_reproduced \
  --cache cache/person2_panel.feather
```

## 打开 Notebook

```bash
jupyter lab Person2_Lasso_Feature_Selection.ipynb
```

Notebook 内含完整方法和结果展示；命令行入口更适合稳定地复现全部 CSV/JSON 输出。

## 主要输出

- `test_metrics.csv`：三种 pipeline 在三个 horizon 上的总体表现。
- `per_asset_metrics.csv`：逐资产结果。
- `ablation_summary.csv`：trade-only 与 trade-plus-quote 对比。
- `sparsity.csv`：非零/零系数统计。
- `coefficients.csv`：全部 Lasso 系数。
- `time_of_day_metrics.csv`：open、midday、close 结果。
- `market_regime_metrics.csv`：低、中、高市场波动 regime 结果。
- `cv_results.csv`：alpha tuning 的验证结果。
- `summary.json` 和 `run_metadata.json`：摘要和运行信息。
