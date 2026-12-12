# COMPAT_C_V2 时空固定权重消融 · 结构核查

**核心问题**　在已完成权重中判断空间与时间关系各自对定位的贡献。

**实际数据流**　冻结 DINOv2＋LoRA 原生图块及 RGB 经成熟 A 得到逐像素细节与 1024 维同帧块，Noiseprint++ 格内均值的可训练投影加入块形成 z。局部投影生成 local 增量。z 同时进入一层全片时间注意力，以及四轮共享状态的关系更新。末轮状态、空间与时间证据及支持量一起投影到 1024，增加到 A 块后由原像素 MLP 读出。

**核查结论**　当前可以测量显式空间／时间证据通道的依赖，但现有两条分支不分别对应“只读同帧”和“只读异帧”。用户要求的四组纯时空归因会同时改变参考池、归一化及共享残差。依据本轮“无法保持路径含义时先交付源码核查”的条件，停在结构核查。没有执行模型前向或正式消融评价，也没有编写结果数值。

## 1. 正式身份及历史覆盖

仓库 HEAD 为 762ae98cdc09f23420737004ec081f451dbdb965。正式配置位于 derived/pvst_diffueraser_forensic_compatibility_v2/config.json。固定训练种子为 17／29，末轮权重各 735 更新。扩展清单由 derived/pvst_diffueraser_forensic_compatibility_v2_expanded_eval_v1/manifest.json 冻结，原开发 8 来源／472 帧，新增 8 来源／852 帧，共 16 来源／1,324 帧。

未发现同检查点的本轮四条件评价。既有同权重 local／final 比较覆盖整体关系读出，无法分离空间与时间。

## 2. 逐项实际实现

| 项目 | 实际计算与源码位置 |
|---|---|
| 视觉及取证输入 | DINO patch 为 [1024,18,31]，成熟 A 产生 [T,558,1024] 块和 1024 维点细节。Noiseprint++ 为 [1,240,432]，按有效 14 像素格均值投影到 1024。见 compatibility_v2_run.py prepare，compatibility_v2_model.py:41–47。 |
| 局部定位 | local_state = A_block + local_projection(z)。像素头读取原点细节与所属块，冻结原 A 所有参数。 |
| 时间表示 | compatibility_model.py:113–121 的 temporal 沿每格完整时间轴作双向注意力。输入保留帧号和间隔，输出 [T,558,1024]，在四轮中反复使用同一时间描述。 |
| 空间关系 | RelationRound.evidence，compatibility_model.py:58–60。space 比较当前查询及所有帧参考的状态投影，其边可以是同帧或异帧。 |
| 时间关系 | 同处，time 比较时间描述，并加 context 对原 A 块的对称比较。候选也含同帧及异帧，time 并非只对异帧端点评分。 |
| 边评分 | 两端 LayerNorm 后投影 256，带权逐维乘积及两侧线性项得到兼容 logit。端点交换对称。两类评分独立。 |
| 共同参考选择 | compatibility_v2_model.py:63–68。每帧 8 个固定参考格，完整视频集合不按关系分支区分。compatibility_model.py:61–67 的 Q/K、softmax、中心局部置信度与 support 均共用。只屏蔽自比较，没有同帧／异帧分支掩码。 |
| 更新与跨轮耦合 | compatibility_model.py:68–86。eS、eT 经同一个 Linear(2,1024) 和共同 support 更新 state，含共享 bias。下一轮的 space 评分及选择 Q/K 读取已经混合两路信息的 state。 |
| 最终旁路 | compatibility_v2_model.py:76–82，relation_projection 读取末轮 state（1024）及 eS、eT、support（3）。即便将某个显式证据置零，剩余 state 和 support 仍能保留跨帧依赖。 |

数学上，每轮有
[
alpha_{ij}=mathrm{softmax}_{jin R_{m all}}(q_i k_j),quad
w_{ij}=alpha_{ij},mathrm{stopgrad}(1-p^{local}_j),quad
d_i=sum_j w_{ij},
]
[
e_i^S={sum_j w_{ij}(1-sigma(s^S_{ij}))over max(d_i,epsilon)},quad
e_i^T={sum_j w_{ij}(1-sigma(s^T_{ij}))over max(d_i,epsilon)},
]
[
x_i^{l+1}=x_i^l+
left(W_S^l e_i^S+W_T^l e_i^T+b^light)min(d_i,1).
]
两种证据拥有独立列权重，但共享参考选择、支持量、偏置以及下一轮状态。它们具备可干预通道，却没有互不耦合的同帧和异帧语义。

## 3. 四条件的解释边界

| 目标条件 | 当前可以直接得到什么 | 满足目标定义还要改变什么 |
|---|---|---|
| INTERNAL_LOCAL | 可复用存档 local，关闭整个关系投影 | 已有同权重正式结果，不需重放。 |
| SPATIAL_ONLY | 关闭全部轮次 eT 的有效消息及最后 eT 输入，可测显式时间通道依赖 | 为满足他帧扰动不变，必须同时把 space、选择 Q/K、support 的参考范围改为同帧，逐轮重新 softmax。这同时改变了原 space 的跨帧内容比较。 |
| TEMPORAL_ONLY | 可关闭各轮 eS 列和最终 eS 输入 | 需明确是否保留 time 的同帧候选、context 的空间内容比较、共同 bias／support 和 state 的直接输出。保留时测的是显式 eS 通道，限制到异帧又会改变剩余分支。 |
| FULL | 原模型及存档可复用 | 无需改动。 |

因此 FULL−SPATIAL_ONLY 若按“严格同帧”实施，包含原空间评分的异帧参考贡献、选择归一化变化、support 变化和时间证据通道，不能标成只增加显式时间兼容分支。Temporal-only 仍含成熟视觉网络的空间信息完全合理，问题在于 C 内部两路本来就按不同表示评分同一套全片边。

## 4. 最小后续规格

优先明确为“显式证据通道固定权重依赖”，保留共同全片参考与归一化，从第一轮分别关闭 eS 或 eT 对 state 的列消息，并关闭最后输出相应证据输入。共同 bias、support 和直接 state 通道保留且明确列为共享路径。FULL−关闭 eT 可回答显式时间证据通道是否增益，空间剩余路径仍可能跨帧。该规格不需要重新训练或换结构，但不能要求其空间条件对他帧扰动完全不变。

若坚持四组分别对应严格同帧／跨帧读取，则应将其登记为“参考范围与证据通道的联合干预”，预先承认重新归一化和支持量变化。先明确这一命题，再执行固定权重回放和原阈值评分。本轮不擅自选取其中一种并输出科学结论。

## 5. 本轮执行状态

仅源码、配置与历史记录核查。没有 GPU 任务、短回归、权重加载、模型前向、训练或特征提取。metrics.csv、source_deltas.csv、branch_diagnostics.csv、pixel_transitions.csv、region_metrics.csv 未生成，原因是四组归因定义需先与实际路径对齐。没有据此否定现有定位增量，也没有以非零梯度替代消融证据。
