# 模型评测与复现指南（v0.1.0）

> 本文保留原版评测口径。0.1.1 与 0.1.2 的同程序对照、短文本分组、个人目录和资源占用见[v0.1.2 模型实测](evaluation/0.1.2/README.md)。

本文档说明 `jotiva-cascade` `v0.1.0` 的数据集构成与防泄漏划分、评测方法与指标定义、当前实测结果（功能回归、公开跨语种评测、端侧资源开销）以及完整的端到端复现步骤。

---

## 一、评测对象与模型构成

当前基线对应 `v0.1.0` 引擎与本地部署权重 `models/local/`（打包产物见 `tools/package_model.py`）：

| 文件 | 大小 | 说明 |
| --- | ---: | --- |
| `lex.bin` | 26 MB | 100,000 个子词的 FNV-1a 哈希、Unigram 分数、量化缩放因子及 256 维 INT8 权重（272 字节/行） |
| `prefix.bin` | 4.0 MB | 524,288 槽位开放寻址前缀哈希键表（`u64`） |
| `ids.bin` | 2.0 MB | 与前缀槽位对应的词表 ID 映射（`u32`） |
| `whiten.bin` | 256 KB | 256×256 `f32` 类内协方差正则化白化投影矩阵 |
| `center.bin` | 1.0 KB | 256 维 `f32` 全局均值中心偏移向量 |
| `policy.json` | 150 B | 通用模式三特征排序权重 `rank` 与双门控拒识参数 `gate` / `threshold` |
| `tech-policy.json` | 133 B | 可选技术模式策略（仅 `--include-technical` 时打包） |

当前 `models/local/policy.json` 实际参数：
- `rank`: `[4.1248, 7.9982, 2.9659]`（依次对应：目录描述相似度、参考文档均值中心相似度、最相似单篇参考相似度）
- `gate`: `[0.4684, 0.7653]`（依次对应：第一名得分 `top`、第一二名分差 `gap = top - second`）
- `threshold`: `4.8256`

---

## 二、数据集说明与样本示例

所有公开数据的下载来源均锁定了固定修订号（详见 `training/fetch.py` 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)），并采用严格的数据泄漏隔离策略：

| 数据集 | 语种 | 规模与划分方式 | 在本项目中的用途 | 许可 |
| --- | --- | --- | --- | --- |
| **potion-multilingual-128M** | 多语种 | 原始多语种静态模型，裁剪保留 100,000 子词 | 词表与初始 256 维静态词向量底座 | MIT |
| **Amazon MASSIVE 1.1** | `zh-CN`, `en-US`, `fr-FR`, `de-DE` | 仅取 `partition == "train"`，每意图按 SHA-256 稳定排序最多取 65 条 | 统计高频子词频次 + 联合估计白化投影矩阵 | CC BY 4.0 |
| **Banking77** | `en-US` | 77 个类别按类别名 SHA-256 稳定切分为：**训练 45 类** / **验证 16 类** / **留出 16 类**（每类去重后最多 60–65 条且有效字符 ≥ 20） | 训练类用于拟合白化矩阵与 `rank` 排序权重；独立验证类用于网格搜索正则化系数与 `gate`/`threshold` 拒识阈值 | CC BY 4.0 |
| **PolyAI MInDS-14** | `zh-CN`, `en-US`, `fr-FR`, `de-DE` | 14 个银行业务意图，去重且有效字符 ≥ 20；**完全未参与训练** | 零样本公开评测集（重点评测中文正文 × 英文目录跨语种场景） | 公开研究语料 |
| **MDN Content & Translated Content** | `en-us`, `zh-cn`, `ja`, `fr` | 54+ 个 Web API 接口族按 SHA-256 切分训练 / 验证 / 测试 | 仅用于拟合可选的 `tech-policy.json` | CC BY-SA 2.5+ |
| **合成功能回归集** | `zh-CN` + 特殊字符 | 3 个通用目录 + 7 条手工构造边界请求（见 `examples/filing-cases.json`） | 快速回归验证：推荐、无合适目录、信息不足、纯表情、未收录字符 | 随仓库提供 |

### 数据防泄漏与评测构造方法

在 `training/evaluate.py` 的公开语料评测中：
1. **参考样本严格留出**：每个候选目录按文本 SHA-256 稳定选取前 3 条文档作为参考摘录（`support`），这些文档**不会**出现在查询集中（无论 0 参考还是 3 参考模式，查询集合完全一致，保证公平对比）。
2. **正负例严格配对**：对每一条留出的查询文档，都会构造两条请求：
   - **目标目录存在（正例）**：候选列表包含全部 14 个目录；期望模型输出正确目录索引。
   - **目标目录缺失（负例）**：从候选列表与参考列表中同步移除正确目录；期望模型输出 `null`（「暂不推荐」）。

### 数据样例展示

#### 1. 合成回归集目录与请求样例（摘自 `examples/filing-cases.json`）

```json
{
  "folders": [
    {
      "description": "会议纪要：项目例会、讨论结论和待办",
      "examples": [
        "产品评审周会讨论登录页上线顺序，周五跟进验收。",
        "例会决定先修复表单问题，周四同步进度。",
        "项目会议纪要，记录会上待办和负责人。"
      ]
    },
    {
      "description": "技术排查：代码、报错、接口和故障排查",
      "examples": [
        "网关访问接口返回 502，日志提示上游连接超时。",
        "排查服务故障，数据库查询超时导致请求失败。",
        "分析接口调用异常，核对日志、错误码和配置。"
      ]
    }
  ],
  "case": {
    "label": "接口超时",
    "title": "",
    "note": "接口返回 500，日志报数据库连接超时。",
    "expected": 1
  }
}
```

#### 2. MInDS-14 跨语种目录映射样例（摘自 `training/minds.tsv`）

| 意图键 | 英文候选目录描述（`en-US`） | 中文候选目录描述（`zh-CN`） |
| --- | --- | --- |
| `abroad` | `Using cards overseas：access to money while travelling` | `境外用卡：旅行时能否在海外消费和取款` |
| `app_error` | `Mobile banking incident：application crashes or login errors` | `手机银行故障：应用闪退或无法登录` |
| `freeze` | `Block a card：temporarily stop card use` | `挂失冻结：临时停用银行卡` |
| `pay_bill` | `Bill payments：settling bills and invoices` | `缴费：支付账单和发票` |

跨语种评测时，模型读取 `zh-CN` 的用户提问文本，从 14 个 `en-US` 目录描述（搭配每目录 3 条留出的 `zh-CN` 参考文档或 0 条参考）中做出推荐或拒识。

#### 3. 技术模式样例（MDN 风格 API 参考）

```json
{
  "title": "MediaRecorder：resume() 方法",
  "note": "恢复暂停的录制。",
  "folders": [
    "AudioListener：audio scene listener",
    "MediaRecorder：recording media"
  ]
}
```
技术模式会优先识别标题中的声明归属（如 `MediaRecorder:` / `MediaRecorder：` / `MediaRecorder.`）并匹配唯一目录名；若标题未显式声明，则回落到语义相似度 + 标识符精确词匹配打分。

---

## 三、评测指标定义

### 原始计数（`training/evaluate.py` 输出）

| 字段 | 含义 |
| --- | --- |
| `tp` | 目标目录存在，且模型推荐了正确目录 |
| `reject_present` | 目标目录存在，但模型保守返回 `null`（漏推） |
| `wrong_dir` | 目标目录存在，但模型推荐了错误的候选目录（错推） |
| `tn` | 目标目录已被移除，且模型正确返回 `null`（正确拒识） |
| `fp_missing` | 目标目录已被移除，但模型仍推荐了某个其他目录（缺失误推） |

### 衍生业务指标

端侧文档归档的核心体验原则是 **「宁缺毋滥」**：错误归档会破坏用户的知识库结构，因此精确率（低误推）优先级高于覆盖率（高召回）。

- **存在精确率（`precision_present`）**：`tp / (tp + wrong_dir)` —— 在目标目录存在且模型给出建议时，推对的比例
- **存在召回率 / 覆盖率（`recall_present`）**：`tp / (tp + wrong_dir + reject_present)` —— 目标目录存在时，模型成功给出正确建议的比例
- **缺失正确拒识率（`specificity_missing`）**：`tn / (tn + fp_missing)` —— 目标目录不存在时，模型成功保持克制返回 `null` 的比例
- **缺失误推率（`false_positive_missing_rate`）**：`fp_missing / (tn + fp_missing)`
- **综合精确率（`overall_precision`）**：`tp / (tp + wrong_dir + fp_missing)` —— 所有发出推荐的请求中真正正确的比例
- **总体决策准确率（`overall_accuracy`）**：`(tp + tn) / requests`

---

## 四、实测评测结果（v0.1.0）

### 4.1 合成功能回归集（本机实测）

执行 `python3 tools/preview.py --evaluate` 的实际结果：

| 用例标签 | 测试目标 | 预期 | 有参考文档（3 条） | 无参考文档（0 条） |
| --- | --- | --- | --- | --- |
| 接口超时 | 正常推荐（技术排查） | 技术排查 | 技术排查 ✅ | 暂不推荐 ⚠️ |
| 项目例会 | 正常推荐（会议纪要） | 会议纪要 | 会议纪要 ✅ | 暂不推荐 ⚠️ |
| 日常采购 | 正常推荐（生活记录） | 生活记录 | 生活记录 ✅ | 暂不推荐 ⚠️ |
| 缺少合适目录 | 领域外文本拒识 | 暂不推荐 | 暂不推荐 ✅ | 暂不推荐 ✅ |
| 文档信息不足 | 低信息量口语拒识 | 暂不推荐 | 暂不推荐 ✅ | 暂不推荐 ✅ |
| 只有表情 | 纯 Emoji 无有效词元拒识 | 暂不推荐 | 暂不推荐 ✅ | 暂不推荐 ✅ |
| 词表未收录的字符 | OOV 字符无有效词元拒识 | 暂不推荐 | 暂不推荐 ✅ | 暂不推荐 ✅ |
| **汇总通过率** | — | **7 / 7** | **7 / 7（100%）** | **4 / 7（0 误推）** |

> **现象说明**：当前 `policy.json` 是在每目录 3 条参考文档的分布下拟合的（其中参考中心特征权重最高，约 `8.00`）。当完全不提供参考文档时，模型退化为仅依赖目录描述文本相似度，整体打分低于 `threshold = 4.8256`，因此 3 条正例全部触发保守拒识，但同时保持了 **0 误推**。

单一候选目录且没有参考文档时，通用推理使用单独校准的描述相似度门槛 0.38。原策略在只有一个目录时缺少第二名分数，而且其门槛来自三参考场景。新逻辑保留相似度不足时的拒识。有参考文档、多个候选目录以及技术模式继续使用原策略。

在 Banking77 的 16 个留出类别中，每类按文本 SHA-256 选取 60 条去重短文。每条短文以真实目录和一个固定散列选出的其他目录，分别构造单候选正例与负例。960 条正例中，正确推荐从 186 条提升到 546 条。960 条负例中，误推从 0 条增至 30 条。该结果衡量短文本的单目录冷启动，应用于 Markdown 的效果另用真实文档复核。

### 4.2 公开语料跨语种零样本评测（MInDS-14）

场景：**中文文档（`zh-CN`）× 14 个英文候选目录（`en-US`）**，每目录提供 3 条留出的中文参考文档，共 **372 条请求**（186 条目标目录存在 + 186 条目标目录已移除）：

| 指标 | 数值 | 说明 |
| --- | ---: | --- |
| 总请求数（`requests`） | 372 | 186 正例 + 186 目录移除负例 |
| 推荐正确（`tp`） | 91 | 正确命中英文目标目录 |
| 目标存在但保守拒识（`reject_present`） | 94 | 证据不足时返回 `null` |
| 目标存在但推错目录（`wrong_dir`） | 1 | 186 条正例中仅错推 1 条 |
| 目标移除且正确拒识（`tn`） | 177 | 有效拦截无合适目录场景 |
| 目标移除仍误推（`fp_missing`） | 9 | 缺失场景下的误推荐 |
| **存在精确率（`precision_present`）** | **98.9%** | `91 / (91 + 1)` |
| **存在召回率 / 覆盖率（`recall_present`）** | **48.9%** | `91 / 186` |
| **缺失正确拒识率（`specificity_missing`）** | **95.2%** | `177 / 186`（误推率 4.8%） |
| **综合精确率（`overall_precision`）** | **90.1%** | `91 / (91 + 1 + 9)` |
| **总体决策准确率（`overall_accuracy`）** | **72.0%** | `(91 + 177) / 372` |

> **如何获取完整多语种与 0 参考对比表**：下载公开语料后运行 `python3 training/evaluate.py --all-langs --markdown`，脚本会自动输出 `zh-CN → en-US` 及 `en-US` / `zh-CN` / `fr-FR` / `de-DE` 各自同语种下 0 参考 vs 3 参考的完整对比表。

### 4.3 端侧性能与资源开销基准

在 macOS（Apple Silicon）上使用 `target/release/jotiva-cascade` + `models/local/` 实测：

| 指标 | 实测值 | 测量条件 |
| --- | ---: | --- |
| Release 可执行文件体积 | **659 KB** | `cargo build --release --locked` |
| 模型目录磁盘体积 | **32 MB** | `models/local/` 展开体积 |
| 模型 ZIP 压缩包体积 | **26 MB** | `package_model.py`（通用模式默认打包） |
| 进程峰值常驻内存（RSS） | **34.1 MB** | `/usr/bin/time -l` 单次完整推理 |
| 冷启动 + 1 条请求 | **~20–79 ms** | 含首次磁盘读取 32 MB 权重与编码（温缓存约 10–20 ms） |
| 内联批量 100 条请求（含启动） | **23.6 ms** | 均摊约 `0.24 ms/条`（含进程启动与目录缓存） |
| 二进制目录索引体积 | **12.1 KB** | 3 个目录 × 3 篇参考（`JOTS2026` 格式） |
| 索引化 500 条请求（含启动） | **35.0 ms** | 扣除进程启动后稳态吞吐约 **`0.04 ms/条`** |

---

## 五、完整复现步骤

### 路径 A：复现已有模型（`models/local/` 或 Release 模型包）

```sh
# 1. 编译引擎并运行不依赖外部权重的 Rust 集成测试
cargo test --locked
cargo build --release --locked

# 2. 重放合成回归集（无需下载任何公开语料）
python3 tools/preview.py --evaluate

# 3. 如需复现 MInDS-14 公开语料评测，先准备 Python 环境并拉取数据
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r training/requirements.txt
python3 training/fetch.py

# 4. 运行跨语种评测（默认输出 JSON）
python3 training/evaluate.py --model-dir models/local

# 5. 可选：同时评测 4 语种同语种场景并输出 Markdown 表格
python3 training/evaluate.py --model-dir models/local --all-langs --markdown
```

### 路径 B：从零复训模型并评测

完整命令见 [training/README.md](training/README.md)：

```sh
python3 training/fetch.py
python3 training/pack.py
python3 training/train.py
python3 tools/preview.py --evaluate --model-dir training/packed
python3 training/evaluate.py --model-dir training/packed --markdown
```

---

## 六、当前局限与下一步评测计划

1. **空目录冷启动覆盖率偏低**：由于通用策略针对 3 参考文档校准，在 0 参考情况下倾向于保守拒识；后续可评估是否引入自适应策略（根据 `support` 数量动态切换 0-shot 与 few-shot 门控参数）。
2. **需要真实脱敏 Markdown 验收集**：公开语料 `MInDS-14` 属于短句意图分类语料，与 Jotiva 用户的真实长篇 Markdown 笔记（含代码块、列表、中英混排、高度重叠目录用途）仍有分布差异。产品正式上线前建议补充至少 200+ 条真实脱敏笔记，分别验收：
   - 已有 1–3 篇参考文档的成熟目录；
   - 新建无参考的空目录；
   - 目标目录被删除或尚不存在的拒识场景；
   - 用途相近/部分重叠的目录区分能力。
