# Jotiva Cascade

面向 Jotiva 的轻量级**本地内存文档归档分类模型与离线推理引擎**。

给定一篇文档（标题 + 正文）与一组候选目录（目录用途描述 + 可选的少量参考文档），模型在本地内存中完成多语种语义匹配并推荐最合适的归档目录；当证据不足或不存在合适目录时，主动返回「暂不推荐」（`null`），避免误归档。

> **首个公开模型版本为 `v0.1.1`**。在支持本地模型的 Jotiva 版本中，打开「设置 → AI 智能归档 → 本地模型」，下载后保存设置即可离线使用。模型权重通过 [GitHub Releases](https://github.com/lin037/jotiva-cascade/releases) 单独分发，也可在本地通过浏览器、CLI 或 Rust 库试用。

---

## 核心特性与 v0.1.0 规格

| 维度 | `v0.1.0` 基线 |
| --- | --- |
| **运行时体积** | 纯 Rust 编译产物约 **659 KB**（仅依赖 `serde`、`serde_json`，无 ONNX / PyTorch / C++ 运行时依赖） |
| **模型磁盘体积** | 展开目录 **32 MB**（ZIP 发布包约 **26 MB**，含 100,000 子词 INT8 量化词表与前缀索引） |
| **峰值内存占用** | 约 **34.1 MB** RSS（完全运行在本地内存，支持完全离线推理） |
| **推理延迟** | 冷启动加载 + 单次推理约 **20–80 ms**；预建目录索引后吞吐约 **0.04 ms / 请求**（500 条含启动约 35 ms） |
| **输入与容量上限** | 读取标题与正文合计前 **6,000** 字符；单次最多 **254** 个候选目录；每目录最多使用前 **3** 篇参考摘录 |
| **多语种支持** | 底座与训练/评测覆盖 **中文（zh-CN）、英文（en-US）、法文（fr-FR）、德文（de-DE）** 及跨语种匹配 |
| **两种归档模式** | **通用模式（默认）**：基于描述 + 参考文档语义与双门控拒识；**技术模式（可选）**：针对 API 参考文档标题规则增强 |
| **目录索引缓存** | 支持将候选目录预编码为原子写入的二进制快照（`JOTS2026` 格式，内嵌投影指纹防版本错配） |

---

## 工作原理

引擎没有依赖重型 Transformer 在线前向计算，而是采用 **静态子词量化编码 + 白化度量投影 + 少样本特征排序 + 双门控拒识** 的四段式端侧流水线：

```mermaid
flowchart LR
    A["输入文档<br/>title + note (≤6000字)"] --> B["全角归一化 + FNV-1a<br/>Unigram Viterbi 分词"]
    B --> C["100K INT8 静态词向量<br/>加权累加 & L2 归一化"]
    C --> D["中心化 + 256×256<br/>白化投影 (center/whiten)"]
    D --> E["3 维候选打分<br/>描述 / 参考中心 / 最近参考"]
    E --> F["线性排序 + Top1/Margin<br/>双门控拒识 (policy.json)"]
    F --> G["输出目录索引 0..N-1<br/>或 null (暂不推荐)"]
```

1. **零外部依赖编码**：词表保留 100,000 个子词，逐行量化为 INT8（`lex.bin`，26 MB），搭配开放寻址前缀哈希表（`prefix.bin` + `ids.bin`，6 MB）执行最长 24 字符的 Viterbi 动态规划分词。若文档中不含任何有效字母/数字/汉字词元（如纯表情或未收录字符），直接短路拒识。
2. **度量学习投影**：基于多语种语料估计类内协方差，离线拟合中心偏移（`center.bin`）与正则化白化矩阵（`whiten.bin`），显著改善端侧静态词向量的语义区分度。
3. **三特征少样本融合**：对每个候选目录计算文档与「目录用途描述」、「参考文档均值中心」、「最相似单篇参考文档」的余弦相似度，经逻辑回归拟合的 `rank` 权重加权排序；无参考文档时自动退化为描述相似度。
4. **保守双门控拒识**：同时考察第一名得分 `top` 与第一、二名分差 `gap = top - second`，仅当 `top * gate[0] + gap * gate[1] >= threshold` 时输出推荐，否则返回 `null`，以高精确率优先避免误归档。

---

## 快速开始

### 1. 准备模型参数

仓库源码通过 `.gitignore` 排除了 `models/`，首次克隆后需要通过以下任一方式准备 `models/local/`：

- **方式 A（推荐，直接试用）**：从 [GitHub Releases](https://github.com/lin037/jotiva-cascade/releases/latest) 下载 `jotiva-cascade-model-0.1.1.zip`，校验 SHA-256 后解压至 `models/local/`。
- **方式 B（完全从零复现）**：参考 [training/README.md](training/README.md)，从公开底座与公开语料重新生成权重（生成在 `training/packed/`，可复制到 `models/local/` 或通过 `--model-dir` 指定）。

> 若本工作副本已包含 `models/local/`，可直接跳过此步进入试用。

### 2. 在浏览器中交互试用

需要 Rust 工具链和 Python 3：

```sh
python3 tools/preview.py
```

打开终端打印的本机地址（仅监听 `127.0.0.1`），所有推理均在本地执行：
- 选择内置案例 **「接口超时」** 并点击 **「查看归档建议」**，模型会推荐 **「技术排查」**。
- 取消勾选 **「使用参考文档」** 再次尝试，当前三参考策略会保守地给出 **「暂不推荐」**。
- 可自由编辑标题、正文、目录用途、每目录参考文档，或移除正确目录观察模型是否成功拒识。

### 3. 一键重放合成回归集

```sh
python3 tools/preview.py --evaluate
```

该命令会自动编译 Release 二进制并重放 [examples/filing-cases.json](examples/filing-cases.json) 中的全部 7 条用例（含推荐、无合适目录、信息不足、纯表情与未收录字符边界），同时对比「无目录示例」与「有目录示例」两组输出。

---

## 给目录编写用途与参考文档（最佳实践）

1. **目录名称与用途**：建议使用 `目录名：用途说明`（同时兼容中文全角冒号 `：` 与英文半角冒号 `:`）。用途相近的目录应写明边界，例如：
   - `会议纪要：项目例会、讨论结论和待办`
   - `技术排查：存放接口报错、日志分析和故障处理记录`
2. **参考文档（强烈推荐）**：为每个目录提供 **1 至 3 篇** 已确认归类正确的代表性正文摘录，优先选择主题略有差异的样本；避免把待分类文档本身放入参考，也不要重复粘贴相同内容。
3. **冷启动空目录**：参考文档完全可选，未提供时传入 `[]` 即可；证据不足时模型会返回 `null`（「暂不推荐」）。在 Jotiva 接入时，可由客户端从用户已确认归档的笔记中自动抽取前 3 条摘录传给模型。

---

## 数据说明与请求示例

本项目的训练、校准与评测均使用公开可复现数据集，并严格隔离训练类别与评测类别（详见 [EVALUATION.md](EVALUATION.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）：

| 阶段 | 数据集 / 来源 | 用途 |
| --- | --- | --- |
| 词向量底座 | MinishLab `potion-multilingual-128M`（固定 commit） | 提取 100,000 子词词表并逐行 INT8 量化 |
| 词频与投影 | `Amazon MASSIVE 1.1`（中/英/法/德训练集）+ `Banking77`（训练类 45 类） | 筛选高频词表、估计类内协方差白化矩阵 |
| 策略拟合与验证 | `Banking77`（训练类 45 类拟合排序 / 独立验证类 16 类选拒识阈值） | 拟合通用 `policy.json` |
| 跨语种零样本评测 | `PolyAI MInDS-14`（中/英/法/德，**零参与训练**）+ [training/minds.tsv](training/minds.tsv) | 评测跨语种/同语种推荐与缺失目录拒识 |
| 功能回归样例 | [examples/filing-cases.json](examples/filing-cases.json)（7 条合成用例） | 快速验证推荐、无合适目录与异常字符拒识 |
| 可选技术策略 | `MDN Content` & `Translated Content`（固定快照） | 单独拟合 API 参考文档 `tech-policy.json` |

### 请求与返回 JSON 示例

标准 JSONL 输入字段：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `note` | `string` | 是 | 待归档文档正文 |
| `title` | `string` | 否 | 文档标题，默认 `""`（与 `note` 拼接后取前 6,000 字符） |
| `folders` | `string[]` | 视模式而定 | 候选目录描述列表（最多 254 个）；`indexed*` 模式下须省略或为空 |
| `support` | `string[][]` | 否 | 与 `folders` 一一对应的参考文档摘录数组，每组最多取前 3 条，无参考传 `[]` |

#### 示例 1：带参考文档的通用归档（命中推荐）

```json
{
  "note": "接口返回 500，日志报数据库连接超时。",
  "folders": [
    "会议纪要：项目例会、讨论结论和待办",
    "技术排查：代码、报错、接口和故障排查"
  ],
  "support": [
    [],
    [
      "网关访问接口返回 502，日志提示上游连接超时。",
      "排查服务故障，数据库查询超时导致请求失败。",
      "分析接口调用异常，核对日志、错误码和配置。"
    ]
  ]
}
```
返回值：`1`（对应候选目录列表索引 1，即「技术排查」）。

#### 示例 2：无合适目录或无有效文字（主动拒识）

```json
{
  "note": "海边灯塔旁的岩层形成于古老的火山活动。",
  "folders": [
    "会议纪要：项目例会、讨论结论和待办",
    "技术排查：代码、报错、接口和故障排查",
    "生活记录：采购清单、日常安排和家庭事务"
  ],
  "support": [[], [], []]
}
```
返回值：`null`（「暂不推荐」）。

---

## 评测结果速览（`v0.1.0`）

完整的评测协议、数据示例、指标公式与一键复现步骤请见 [EVALUATION.md](EVALUATION.md)。

- **合成回归集（[examples/filing-cases.json](examples/filing-cases.json)，7 条用例）**：
  - 使用参考文档：**7 / 7** 全部符合预期（3 条正例全命中，4 条拒识/边界例全正确拒识）
  - 关闭参考文档：**4 / 7** 符合预期（4 条拒识例全正确，3 条正例因无参考被保守拒识，无误推）
- **公开跨语种零样本评测（`MInDS-14` 中文正文 × 英文目录，3 参考，372 条请求 = 186 正例 + 186 目录缺失负例）**：
  - 目标目录存在时：推荐正确 `91`、保守拒识 `94`、推荐错目录 `1` → **存在精确率 98.9%**，**覆盖率 48.9%**
  - 目标目录被移除时：正确拒识 `177`、误推荐 `9` → **缺失正确拒识率 95.2%**（误推率 4.8%）
  - 综合准确决策率：**72.0%**（`268 / 372`），综合精确率：**90.1%**

> **当前适用范围与局限**：当前版本采用偏向高精度、低误推的保守策略，在**目录用途清晰且每目录有 1–3 篇参考文档**时表现最稳健；对于完全没有参考文档的新建目录覆盖率偏低。在正式接入 Jotiva 产品前，仍需补充真实脱敏的 Markdown 笔记评测集，并重点评估空目录冷启动与语义重叠目录场景。

---

## 命令行（CLI）与 Rust 宿主接入

### 编译与 CLI 使用

```sh
cargo build --release --locked
target/release/jotiva-cascade --help
```

通用模式单次推理：

```sh
target/release/jotiva-cascade --model-dir models/local <<'JSON'
{"note":"接口返回 500，日志报数据库连接超时。","folders":["会议纪要：项目例会、讨论结论和待办","技术排查：代码、报错、接口和故障排查"],"support":[[],["网关访问接口返回 502，日志提示上游连接超时。","排查服务故障，数据库查询超时导致请求失败。","分析接口调用异常，核对日志、错误码和配置。"]]}
JSON
```

构建并复用二进制目录索引（适合候选目录相对稳定、高频分类场景）：

```sh
printf '%s\n' '{"note":"","folders":["AudioListener：audio scene listener","MediaRecorder：recording media"]}' |
  target/release/jotiva-cascade --model-dir models/local index demo.bin

printf '%s\n' '{"title":"MediaRecorder：resume() 方法","note":"恢复暂停的录制。"}' |
  target/release/jotiva-cascade --model-dir models/local indexed-tech demo.bin
```

CLI 子命令一览：

| 子命令 | 说明 |
| --- | --- |
| *(留空)* | 通用模式：从 stdin 逐行读取 JSON 请求，输出 `0..N-1` 或 `null` |
| `tech` | 技术模式：使用 `tech-policy.json` 与标题归属规则 |
| `index <PATH>` | 读取一行目录定义 JSON，原子写入二进制目录快照 `PATH` |
| `indexed <PATH>` | 加载目录快照并用通用策略处理 `{title, note}` JSONL 流 |
| `indexed-tech <PATH>` | 加载目录快照并用技术策略处理 `{title, note}` JSONL 流 |
| `encode` / `binary` | 导出 256 维原始句向量（JSON 数组 / little-endian `f32` 二进制） |
| `features` / `metric-features` | 导出原始或白化投影后的 3 维候选特征矩阵（调试/训练用） |

### Rust 宿主库嵌入

```rust
use jotiva_cascade::{Classifier, FilingMode, Request};
use std::path::Path;

fn main() -> std::io::Result<()> {
    let mut classifier = Classifier::load(Path::new("models/local"), FilingMode::General)?;

    let request = Request {
        title: String::new(),
        note: "接口返回 500，日志报数据库连接超时。".into(),
        folders: vec![
            "会议纪要：项目例会、讨论结论和待办".into(),
            "技术排查：代码、报错、接口和故障排查".into(),
        ],
        support: vec![
            vec![],
            vec![
                "网关访问接口返回 502，日志提示上游连接超时。".into(),
                "排查服务故障，数据库查询超时导致请求失败。".into(),
            ],
        ],
    };

    if let Some(folder_idx) = classifier.suggest(&request)? {
        println!("建议归档到候选目录 #{folder_idx}");
    } else {
        println!("暂不推荐");
    }
    Ok(())
}
```

- 建议结果 `Option<usize>` 按本次请求 `folders` 顺序映射到宿主目录 ID。
- 若反复使用同一组候选目录，可用 `build_index` / `open_index` / `suggest_indexed` 避免重复编码目录文本；目录用途或参考文档变动后需重建索引，且索引缓存须按模型版本隔离（引擎亦会校验 `JOTS2026` 投影指纹，不匹配时返回 `InvalidData` / `InvalidInput`）。

---

## 项目结构

```text
.
├── src/                    # 纯 Rust 端侧推理引擎（模型加载、编码、分类、索引、CLI）
├── tests/                  # 不依赖外部权重的集成测试（使用迷你合成模型验证全链路）
├── examples/               # 浏览器试用与功能回归用例（filing-cases.json）
├── tools/
│   ├── preview.py          # 本地浏览器试用服务 & 回归重放脚本
│   ├── preview.html        # 单页交互试用界面
│   └── package_model.py    # 按固定清单打包模型资产并生成 manifest.json + SHA-256
├── training/               # 数据拉取、词表量化打包、投影/策略训练与公开语料评测脚本
├── models/local/           # 本地工作副本的模型权重目录（被 .gitignore 排除，不入库）
├── EVALUATION.md           # 详细数据说明、评测结果与完整复现手册
├── THIRD_PARTY_NOTICES.md  # 上游模型与语料来源及许可说明
├── LICENSE-model2vec.txt   # 上游 Model2Vec MIT 声明
└── CHANGELOG.md            # 版本记录
```

---

## 模型打包与 Jotiva 集成

模型权重与源码、客户端安装包解耦，按独立版本化 ZIP 资产分发：

```sh
mkdir -p dist
python3 tools/package_model.py --version 0.1.1 --output dist/jotiva-cascade-model-0.1.1.zip \
  --release-metadata dist/jotiva-cascade-release.json
```

- 默认仅打包通用模型（`lex.bin`、`prefix.bin`、`ids.bin`、`center.bin`、`whiten.bin`、`policy.json` 及第三方声明），输出含逐文件大小与 SHA-256 的 `manifest.json`。
- 可选技术策略（`tech-policy.json`）需显式传入 `--include-technical`；因该策略基于 MDN 文档（CC BY-SA 2.5+）拟合，公开发行前须独立确认其分发与署名合规条件。
- 将通用 ZIP 和 `jotiva-cascade-release.json` 附到同版本的稳定 GitHub Release（标签 `vX.Y.Z`）。匿名 API 触发限流时，Jotiva 读取同一 Release 的 JSON 资产。Jotiva 使用发布元数据中的 SHA-256 校验下载，并在校验包内文件和加载模型成功后切换。更新失败时仍可使用原先安装的模型。

## 许可与声明

- 上游词向量底座与语料来源详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [LICENSE-model2vec.txt](LICENSE-model2vec.txt)。
- 本仓库公开提供源码供查阅。第三方材料适用各自的许可声明。
