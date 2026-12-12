# 模型产物来源

- 词表和向量底座来自 MinishLab 的 [potion-multilingual-128M 固定修订](https://huggingface.co/minishlab/potion-multilingual-128M/tree/73908c3438cf03b6a01bcb9611d62b23d0726f08)。本项目筛选子词、调整词向量、逐行量化为 INT8，并生成前缀表。上游模型标注 MIT，随包保留 [MIT 声明](LICENSE-model2vec.txt)。
- 从 0.1.2 起，中文词向量还使用北京智源人工智能研究院的 [BAAI/bge-small-zh-v1.5 固定修订](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) 离线编码、降维和对齐。包内不含教师网络。[FlagEmbedding 许可](https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE) 为 MIT，Copyright (c) 2022 staoxiao，许可和免责条款全文同包内 [MIT 声明](LICENSE-model2vec.txt)。
- 0.1.2 训练时对照 [Google T5-small 的分词器词表](https://huggingface.co/google-t5/t5-small/tree/df1b051c49625cf57a3d0d8d3863ed4d13564fe4)（[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)）检查常用拼写，为已有底座子词计算保留优先级。包内不含 T5 分词器、代码或权重。
- 通用排序、投影和拒识的拟合使用 [Banking77](https://huggingface.co/datasets/PolyAI/banking77) 和 [Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive)。两者的数据集卡均标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。MASSIVE 也用于计算保留子词的频次。
- 0.1.2 还使用 Larson 等人（2019）的 [CLINC150 / OOS](https://github.com/clinc/oos-eval)（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)，[论文](https://aclanthology.org/D19-1131/)）。本项目按意图重新划分、去重、采样，将标签改写为目录名，用于词表筛选、度量学习、排序、拒识校准及留出评测。MASSIVE 训练集额外用于中英对齐和多语种投影。
- [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14)（PolyAI，CC BY 4.0）用于跨语种评测。仓库中的目录名称与用途描述按该数据集的意图标签编写。
- 技术模式的排序与拒识策略使用 [MDN Content](https://github.com/mdn/content) 和 [MDN Translated Content](https://github.com/mdn/translated-content) 的 API 参考资料拟合与校验。数据快照见 `training/fetch.py`。MDN 的文档文本通常采用 [CC BY-SA 2.5 或更高版本](https://developer.mozilla.org/en-US/docs/MDN/Writing_guidelines/Attrib_copyright_license)。首发前需确认对派生策略的分发条件。
- 公开发行的通用模型压缩包包含运行时词表、投影、通用策略及许可声明。研究语料、原文、模型对照基线和本地目录快照留在研究环境。
