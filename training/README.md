# 训练与评测说明

本目录包含公开预训练底座、公开语料和自编目录样本的训练与评测脚本。以下命令均从仓库根目录执行。

训练产物默认写入 `training/packed/`，可直接用于试用、评测和打包；项目默认加载的部署目录为 `models/local/`。

---

## 环境要求

- Python **3.11+**
- Rust 工具链（支持 Edition 2021）
- `curl`（用于拉取固定版本的公开资产与语料）

安装 0.1.2 训练环境。只复现 0.1.1 时可以把依赖文件换成 `training/requirements.txt`。

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r training/requirements-compact.txt
cargo build --release --locked
```

---

## 0.1.2 通用模型

### 复训和打包

以下命令将中间文件和包写入新的临时目录。需要从公开源下载数据，首次运行 `compact.py` 还会通过 Transformers 下载固定修订的 BGE 教师。缓存完整后可以设置 `HF_HUB_OFFLINE=1`。教师、PyTorch 和训练语料仅供离线训练使用。

```sh
work="$(mktemp -d)"
export JOTIVA_CASCADE_PACKED_DIR="$work/model"
export TOKENIZERS_PARALLELISM=false
python3 training/fetch.py --compact --news
python3 training/compact.py
python3 training/fit_compact.py
python3 tools/package_model.py --model-dir "$JOTIVA_CASCADE_PACKED_DIR" \
  --version 0.1.2 --output "$work/jotiva-cascade-model-0.1.2.zip" \
  --release-metadata "$work/jotiva-cascade-release.json"
python3 training/check_package.py "$work/jotiva-cascade-model-0.1.2.zip" \
  --extract "$work/checked"
unset JOTIVA_CASCADE_PACKED_DIR
```

`--news` 只准备额外评测数据。训练使用 `JOTIVA_CASCADE_TRAINING_DATA_DIR`，默认缓存目录为 `training/data/`。可设置 `JOTIVA_CASCADE_CLASSIFIER_BIN` 指向原版二进制。验证脚本要求发布 JSON 与 ZIP 在同一目录，解包路径必须尚不存在。整个过程无需发布或改动 `models/local/`。

同机复训环境为 Python 3.14.0、NumPy 2.3.5、SciPy 1.16.3、scikit-learn 1.8.0、tokenizers 0.22.1、PyArrow 21.0.0、PyTorch 2.9.1、Transformers 4.57.3。在本机旧版 NumPy 2.2.6 与 Python 3.14 的组合下，大数组算术曾覆盖输入。`compact.py` 和 `fit_compact.py` 会先自检。不同 BLAS、依赖版本或平台可能改变浮点结果和文件散列。

### 模型各阶段

- `compact.py` 保留训练词和汉字子词，用字符 n-gram 与 T5 词表辅助筛选其他拼写。以 BGE 编码汉语词条，降维、对齐、按主题调整，再通过 MASSIVE 中英平行句对齐。年份、月份和季度的多种写法使用同一组向量。利用原版分词器的空格标记补充词首向量，最后逐行 INT8 量化并重建前缀表。可调参数包括 `--size`、`--blend`、`--shrink`、`--retrofit`、`--rotation`、`--boundary` 和 `--no-calendar`。
- `domains.py` 定义数据分区，读取 `notebooks.tsv`、`topics.tsv`、`boundaries.tsv` 与公开数据。每行笔记包含工作区、名称、用途及六条不同正文。主题词只改变语义距离，推理时接受任意新目录。
- `fit_compact.py` 通过原版 CLI 提取句向量，估计中心与正则化白化矩阵。`contrastive.py` 按目录随机抽取 0–3 篇参考，以正确目录存在和移除两种情形训练线性投影。训练结果合并到 `whiten.bin`。
- 排序时同时比较同一请求的所有目录，结合平衡逻辑回归拟合三项权重。校准时以五个种子各抽样两次，变换目录顺序、候选数与参考，另加入域外请求。多目录且每目录恰有一篇参考使用单参考门槛。单目录且无参考仍遵循原版内置的 0.38 门槛。

### 对照评测

下列命令沿用上一步的 `$work`。直接试用已解压的 0.1.2 模型时可将 `candidate` 改为 `models/0.1.2`。旧版路径需包含 0.1.1 的通用模型文件。

```sh
candidate="$work/checked"
python3 -m unittest discover -s training -v
python3 tools/preview.py --model-dir "$candidate" --evaluate
for model in models/local "$candidate"; do
  python3 training/benchmark.py --model-dir "$model" \
    --suite notes profiles field minds held news --diagnose
  python3 training/benchmark.py --model-dir "$model" \
    --suite notes field minds --shots 0 3 --by-folder --diagnose
done
python3 training/references.py models/local "$candidate" --trials 20
python3 training/sensitivity.py models/local "$candidate"
python3 training/runtime.py models/local "$candidate" --runs 21 --repeat 1000
```

`benchmark.py` 默认跑 0、1、2、3 和混合参考五种配置。可用 `--shots 0 3` 选择子集。`--diagnose` 同时调用原版 `metric-features` 检查排名与拒识。`--by-folder` 按目标目录拆分正负例并跳过独立域外请求，保留所有竞争目录。`references.py` 重抽参考文档，`sensitivity.py` 控制文本长度、目录用词、候选数和参考噪声。`runtime.py` 仅在支持 `wait4` 的 macOS 或 Linux 上运行。评测说明与数据见[0.1.2 实测](../evaluation/0.1.2/README.md)。

只跑自编案例时，`benchmark.py --suite notes profiles field`、`check_package.py` 和 `tools/preview.py` 仅需 Python 标准库与现有 Rust 程序、模型文件。

### 复现消融

移除笔记监督或对比训练时复用候选词表，分别重新拟合投影、排序和门槛。去掉词首扩展时重新生成词表。只换决策参数的对照保留旧版词表、中心和投影。

```sh
for option in no-notebooks no-contrastive; do
  out="$work/$option"
  mkdir "$out"
  cp "$candidate/lex.bin" "$candidate/prefix.bin" "$candidate/ids.bin" "$out/"
  JOTIVA_CASCADE_PACKED_DIR="$out" python3 training/fit_compact.py "--$option"
done
JOTIVA_CASCADE_PACKED_DIR="$work/no-boundary" python3 training/compact.py --boundary 0
JOTIVA_CASCADE_PACKED_DIR="$work/no-boundary" python3 training/fit_compact.py
mkdir "$work/policy-only"
cp models/local/*.bin "$work/policy-only/"
cp "$candidate/policy.json" "$work/policy-only/"
for model in "$work/policy-only" "$work/no-boundary" "$work/no-notebooks" "$work/no-contrastive"; do
  python3 training/benchmark.py --model-dir "$model" --suite notes profiles minds held --shots 0 3
done
```

---

## 原版 0.1.1 训练工具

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

## 四、复现 0.1.1 打包流程

验证通过后，可将目标模型目录打包为带 `manifest.json`（含文件字节数与 SHA-256）的独立 ZIP 包：

```sh
mkdir -p dist
python3 tools/package_model.py \
  --model-dir training/packed \
  --version 0.1.1 \
  --output dist/jotiva-cascade-model-0.1.1.zip \
  --release-metadata dist/jotiva-cascade-release.json
```

以上命令仅用于复现旧版。0.1.2 的打包命令见本文开头，正式发布流程见[模型发布规范](../README.md#模型发布规范与-jotiva-集成)。
