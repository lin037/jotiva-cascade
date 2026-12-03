# 模型产物来源

- 词表和量化向量来自 MinishLab 的 [potion-multilingual-128M 固定修订](https://huggingface.co/minishlab/potion-multilingual-128M/tree/73908c3438cf03b6a01bcb9611d62b23d0726f08)。本项目保留 100,000 个子词、逐行量化为 INT8，并生成前缀表。上游模型标注 MIT，随包保留 [MIT 声明](LICENSE-model2vec.txt)。
- 通用排序、投影和拒识的拟合使用 [Banking77](https://huggingface.co/datasets/PolyAI/banking77) 和 [Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive)。两者的数据集卡均标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。MASSIVE 也用于计算保留子词的频次。
- [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14)（PolyAI，CC BY 4.0）用于跨语种评测。仓库中的目录名称与用途描述按该数据集的意图标签编写。
- 技术模式的排序与拒识策略使用 [MDN Content](https://github.com/mdn/content) 和 [MDN Translated Content](https://github.com/mdn/translated-content) 的 API 参考资料拟合与校验。数据快照见 `training/fetch.py`。MDN 的文档文本通常采用 [CC BY-SA 2.5 或更高版本](https://developer.mozilla.org/en-US/docs/MDN/Writing_guidelines/Attrib_copyright_license)。首发前需确认对派生策略的分发条件。
- 公开发行的通用模型压缩包包含运行时词表、投影、通用策略及许可声明。研究语料、原文、模型对照基线和本地目录快照留在研究环境。
