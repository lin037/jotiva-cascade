# 训练与评测说明

本目录包含从公开预训练词向量底座与公开语料完整复现模型权重的全部脚本。

训练产物默认写入 `training/packed/`，可直接用于试用、评测和打包；项目默认加载的部署目录为 `models/local/`。

---

## 环境要求

- Python **3.11+**
- Rust 工具链（支持 Edition 2021）
- `curl`（用于拉取固定版本的公开资产与语料）

安装依赖到虚拟环境：

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r training/requirements.txt
cargo build --release --locked
```

---

## 脚本职责一览

| 脚本 | 职责 |
| --- | --- |
| `paths.py` | 统一解析数据目录（支持 `JOTIVA_CASCADE_TRAINING_DATA_DIR`）、模型目录（`JOTIVA_CASCADE_MODEL_DIR`）与 Rust 二进制路径（`JOTIVA_CASCADE_CLASSIFIER_BIN`） |
| `fetch.py` | 拉取固定修订的 `potion-multilingual-128M`、`Banking77`、`MASSIVE 1.1`、`MInDS-14`（加 `--technical` 时拉取 MDN 快照） |
| `pack.py` | 筛选 100,000 子词，逐行量化为 INT8 生成 `lex.bin`，并构建开放寻址前缀哈希表 `prefix.bin` 与 `ids.bin` |
| `train.py` | 估计类内协方差白化矩阵（`center.bin`、`whiten.bin`），并在独立验证类别上拟合通用 `policy.json` |
| `evaluate.py` | 使用部署版 Rust 二进制回放 `MInDS-14` 评测（支持 `--all-langs` 与 `--markdown` 汇总表） |
| `train_technical.py` | 复用通用白化投影，基于 MDN API 参考语料单独拟合可选的 `tech-policy.json` |
| `minds.tsv` | `MInDS-14` 14 个意图的英/中/法/德四语种目录名称与用途描述映射 |

---

## 一、复训通用模型

```sh
python3 training/fetch.py
python3 training/pack.py
python3 training/train.py
```

说明：
- `fetch.py` 默认将数据缓存在 `training/data/`（可设置 `JOTIVA_CASCADE_TRAINING_DATA_DIR` 指向已有缓存目录），已下载文件会自动复用。
- `pack.py` 输出 `training/packed/{lex.bin,prefix.bin,ids.bin}`。
- `train.py` 调用 Rust `binary` 模式提取句向量，在 `Banking77` 训练类 + `MASSIVE` 上估计白化投影，在独立的 `Banking77` 验证类上网格搜索最佳正则化与三参考拒识阈值，输出 `training/packed/{center.bin,whiten.bin,policy.json}` 并打印验证集准确率。

---

## 二、评测模型

```sh
# 1. 快速重放项目自带的 7 条合成回归样例
python3 tools/preview.py --evaluate --model-dir training/packed

# 2. 在 MInDS-14（中文文档 × 英文目录）上输出 JSON 评测报告
python3 training/evaluate.py --model-dir training/packed

# 3. 输出全部 4 语种（含跨语种与同语种）的 Markdown 对比表
python3 training/evaluate.py --model-dir training/packed --all-langs --markdown
```

省略 `--model-dir` 时默认评测 `models/local/`。各指标含义与基线结果见 [EVALUATION.md](../EVALUATION.md)。

---

## 三、复训可选技术模式

技术模式复用通用模型的词表与白化投影，仅额外拟合面向 API 参考文档的 `tech-policy.json`：

```sh
python3 training/fetch.py --technical
python3 training/train_technical.py
```

> **许可提示**：MDN 语料采用 CC BY-SA 2.5+，仅用于拟合这套可选策略。默认打包脚本 `tools/package_model.py` 不包含 `tech-policy.json`，公开发行前请先查阅 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

---

## 四、打包模型发布资产

验证通过后，可将目标模型目录打包为带 `manifest.json`（含文件字节数与 SHA-256）的独立 ZIP 包：

```sh
mkdir -p dist
python3 tools/package_model.py \
  --model-dir training/packed \
  --version 0.1.1 \
  --output dist/jotiva-cascade-model-0.1.1.zip \
  --release-metadata dist/jotiva-cascade-release.json
```

将 ZIP 和 `jotiva-cascade-release.json` 一起上传到同版本的 GitHub Release。
