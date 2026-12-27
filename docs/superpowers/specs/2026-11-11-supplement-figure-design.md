# Supplementary 图形：期刊规范与本稿设计依据

核查日期：2026-11-11。用户已授权继续修改本稿；本记录解释设计取舍，不新增审批步骤。

四刊没有规定必须凑齐多少种图型。共同目标是图与科学问题匹配、面板逻辑清楚、统计定义明确、最终尺寸可读。色觉友好、统一变量配色和非颜色编码比装饰更有价值。本稿继续使用既有审稿版 19 cm / 300 dpi / 12 pt；这不是四刊统一的生产规范。

## 期刊差异

| 期刊 | 官方要求与适用边界 |
|---|---|
| Nature 正刊 | 额外研究图通常作为 Extended Data，不能把其他 Nature Portfolio 刊物的 SI 规则直接套用。当前 ED 指南为最大 180 × 170 mm、5–7 pt 文字；旧官方文件尺寸不同，最终投稿需按当时指南核对。面板应按内容和可读性分配空间。 |
| Science | 2025-08-10 官方页面存档要求附图达到正文图标准，按 fig. S1 等顺序引用，图注尽量与图同页。附录单文件 DOCX/PDF 上限 50 MB。其印刷尺寸规则不能解释为附图唯一画布。 |
| Science Advances | 2026-07-09 官方页面存档要求附文、图和表合为一个不超过 25 MB 的 PDF；按 Fig. S1 等顺序引用。附录应辅助理解，不能承担新的正文讨论。2026 制图 PDF 无法获取，因此未声称核实其最新具体字号或尺寸。 |
| Earth's Future / AGU | 支持信息文字、图和图注合为 PDF，按模板组织。官方强调高对比度、避免色觉不友好组合，并用符号或线型辅助颜色。核心论证应留在正文，图源数据与软件应可追溯。 |

官方来源：[Nature 格式指南](https://www.nature.com/nature/for-authors/formatting-guide)、[Nature 当前 ED 指南](https://research-figure-guide.nature.com/figures/extended-data-formatting-guidelines/)、[Nature 面板与输出](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/)、[Science 作者页](https://www.science.org/content/page/instructions-preparing-initial-manuscript)、[Science 页面存档](https://web.archive.org/web/20250810105213id_/https://www.science.org/content/page/instructions-preparing-initial-manuscript)、[Science Advances 作者页](https://www.science.org/content/page/science-advances-information-authors)、[Science Advances 页面存档](https://web.archive.org/web/20260709160938id_/https://www.science.org/content/page/science-advances-information-authors)、[AGU 清单](https://www.agu.org/publications/authors/journals/submission-checklists)、[AGU 图文要求](https://www.agu.org/publications/authors/journals/text-graphics-requirements)。Science.org 实时页面和 2026 制图 PDF 返回 403；AAAS 以上条目以实际读取的官方页面存档为依据。

## 已查看的研究实例

- [Nature, 2025, Hultgren 等](https://www.nature.com/articles/s41586-025-09085-w/figures/4)：ED1 结合条件 RMSE 分布、带区间的响应曲线和变量入选矩阵。启示是用不同编码分别回答分布、响应和选择问题。
- [Science Advances, 2018, Jägermeyr 与 Frieler](https://doi.org/10.1126/sciadv.eaat4517)：与本研究高度相关的物候—产量模拟论文。[NASA 完整正文及 SI](https://ntrs.nasa.gov/api/citations/20190001493/downloads/20190001493.pdf)中的附图包括国家模型误差比较、异常时间序列、累积敏感性曲线、作物日历地图与热浪合成轨迹。
- [Earth's Future, 2023, Abramoff 等](https://doi.org/10.1029/2022EF003190)：[作者保存的出版 PDF](https://rabramoff.github.io/assets/img/Abramoff_et_al_2023_EF.pdf)正文使用适应方案箱线比较、作物分面的贡献图和空间地图。已核查的是正文图；最终 SI 无法获取。
- Science 研究实例的原始图像未完成核查，因此不据其推断图型惯例。

这些实例提供设计思路，不能当作投稿格式保证。没有复制或重绘其中的原始图形。

## 本稿执行设计

| 图 | 科学问题 | 图形 |
|---|---|---|
| S1 | 区域模型差异对空间相关假设是否稳健？ | 保留同时区间森林图；此处区间是研究对象。 |
| S2 | 平均物候误差背后的位置差异有多大？ | 位置平均绝对误差的分半小提琴图，叠加原有总体均值和 95% 区间。完整保留长尾，明确 log(1+error) 坐标与密度尺度。 |
| S3 | 较小的平均偏差是否伴随较小的绝对误差？ | MAE–bias 双变量图，显示原有边际区间，避免假装联合置信域。 |
| S4 | 日期和持续期对暴露差异的贡献在哪些区域更大？ | 统一绝对色标的区域矩阵，直接显示原有估计与区间；低支持区域标注。绝对贡献不是可相加的方差份额。 |
| S5 | 更换评价权重、共同支持或数据来源是否改变结论？ | 两种验证设计的分类策略剖面；只连接相同非限制支持上的四种权重策略，支持限制与来源单独分隔。 |
| S6 | 阈值与模型成员变化如何同时影响归因占比和绝对离散度？ | 两种 SSP 的阈值轨迹：上排物候 SS 占比，下排总集合 SD。保留同一 4,030 个位置；其他 SS 分量保留完整数表。 |

所有推断统计保持原值。不因视觉效果重新拟合、重新抽样或筛去不显著结果。S2 的新分布仅描述原有 MAE 下层的位置均值，每个模型/指标/验证设计的平均值必须与冻结评分逐项一致。工作簿保留全精度数值、区间、支持与来源；Python 源代码和校验随交付包更新。
