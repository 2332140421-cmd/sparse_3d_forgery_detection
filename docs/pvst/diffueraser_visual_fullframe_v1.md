# DiffuEraser 全帧同监督预算视觉基线 · 预检交付

**本轮核心问题**　在相同DiffuEraser训练来源、全部合法帧、批次、更新数和评价规则下，项目同帧BASE_A与独立LFE还有多大系统定位差距。只新增BASE_A_FULL两条初始化轨迹，不重训LFE。

**实际工作流**　待测RGB→冻结R0 DINOv2/LoRA图块→RGB＋UV＋零Z联合点编码→1024维原生XY块→同帧空间关系→逐像素MLP；仅读取待测视频。LFE使用其已经完成的第5轮独立头存档，不使用融合头。GT只用于损失及计分。

**已经验证**　历史初值/正式源码/冻结视觉身份已核对；5轮有序批次与LFE逐项相同；4项CPU合同测试通过；RTX4090两个初值各完成普通8帧批及尾批2帧可丢弃更新，关键分支梯度有限非零，恢复和小样本汇总通过。**正式训练尚未启动**，没有本轮定位收益结论。

## 1. 基线身份、查重与前置暴露

历史A是 `pvst_ainpaint_diffueraser_xy_depth_v1/A_XY_VISUAL/epoch03.pt`，经compatibility_v2_run.py:17,51-59及LFE配置绑定。它不是仅A融合读出，不是官方Spatial，也不是R0_MATCHED_HEAD。历史原8来源AP .73283；合并16来源AP .7047575、前景IoU .2918597来自同一历史A。检索既有文档/xyz_pilot入口及指定实验后，未发现这个XYDepth架构的同清单5轮全帧正式结果；早期R0_MATCHED_HEAD架构、来源和预算均不等价。

实际流程与代码：

|阶段|形状/运算|源文件与作用|
|---|---|---|
|RGB前处理|240×432×3；ImageNet标准化后右/下零补到252×434|ainpaint_spatial.py:19-30；原RGB不伸缩|
|视觉骨干|ViT-L/14，24层、16头、1024维、4register；x_norm_patchtokens→1024×18×31|ainpaint_spatial.py:48-69；DINO+LoRA冻结eval|
|局部输入|103680点，DINO1024→128；RGB3→128；5像素十字邻域，1层4头128维|joint_prediction_model.py:19-65，joint_width_model.py:19-45|
|宽联合点|J1024=对齐DINO1024+up(u128−投影外观128)，加绝对UV/零Z编码|xy_depth_model.py:44-61；注意力仍保留原相对UV/零Z接口|
|原生XY汇聚|558格（18×31），103680点恰好归入一格；真实1024值加权求和|xy_depth_model.py:16-40，wide_block_model.py:93-111|
|同帧空间层|1层，内部256维/4头，每格读取最近9个不同格位；返回1024|wide_block_model.py:15-30；无跨帧层|
|像素读出|联合点1024＋所属格状态1024→2048→128→1，全画面240×432|wide_block_model.py:113-157；不读取官方头或缓存R0 logit|

以上文件均在research_tools/xyz_pilot；新增入口 visual_fullframe_run.py 的model_init/frame/forward/update保持原网络，源码SHA见protocol.json。物理缓存即使包含MoGe/R0字段，mmap读取只取patch；代码不索引几何或R0存储。所有像素均由RGB网格定义，无几何有效性筛选。

官方对照版本为 [AINPAINT-CVIU26](https://github.com/MMLab-unitn/AINPAINT-CVIU26)，本机commit `753ae1b700b054c97e15569718690211e36cdf53`；DINO本机commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`。官方Spatial使用LoRA适配DINO及HighResContextHead逐帧解码；项目A则额外含RGB局部注意力、XY块汇聚/同帧关系及MLP像素头。它是项目视觉基线，不能写成官方Spatial复现。未来若做官方对照需独立恢复官方head及官方训练范围/预处理配方，本轮不新增该训练。

冻结图块来自本地 `secondary_datasets/ainpaint_spatial_v1/training/epoch03.pt`（SHA fa8b2f38a1cad2b5cc942a0ba1ac1e2473ac12a9238fd68b8d9b01df553d2489）。先从通用DINO权重加载，再以OPN/STTN适配LoRA及官方头：237训练来源、3920目标/轮、3轮11760呈现，未用DiffuEraser训练。LoRA r4/alpha8/dropout.25，目标qkv/proj/fc1/fc2。该前置适配训练来源与当前定阈、原8、新8及保护来源的交集均为空；按原清单及既有别名group核对，无保护视频内容访问。通用DINO预训练的全网原图来源无法全面追溯，不能宣称整个预训练过程从未接触同源内容。

R0适配阶段保留head BN初始统计且训练affine、骨干eval；本轮该官方头不参与前向，DINO/LoRA全冻结eval、LoRA dropout关闭。项目A的可训练部分仅LayerNorm/Linear等，无BN/Dropout，无输入增强。缓存BF16与当前在线单帧视觉输出抽查最大差 **0.0**。

## 2. 初值与配平范围

首次DiffuEraser监督前历史 `xy_depth_v1/initial.pt` 已按原model_init规则重建并逐张量相同；**不从训练735步的A末轮续训**。历史模型local/pool_score继承B-1024的未训练initial；其余模块按原随机构造。新17/29仍按该规则，固定共享local/pool权重，按17/29初始化其余随机模块（含UV投影、spatial、pixel），故两条真实不同初始化，不能合并成确定性单轨迹。两种网络同号种子不代表共享权重。

|项目|BASE_A_FULL|LFE_FULL（复用）|
|---|---|---|
|目标任务数据|237来源/245片/19394帧；每轮无放回|完全相同有序帧键和批边界|
|每轮更新/尾批|2425；2424×8＋2|同左|
|每初值预算|5轮/12125更新/96970呈现|同左，已完成|
|两条轨迹合计|24250更新/193940呈现|不重训|
|数据顺序/增强|直接读取LFE plan_epoch1..5，逐项核对重建计划；无增强|原冻结计划，无增强|
|监督范围|全432×240相同GT/有效像素；合法边格全部保留|同左；训练无空GT帧|
|损失|原A逐帧balanced BCE＋soft Dice，8帧平均|另有0.25区域软占比辅助，不能称损失完全相同|
|优化器|AdamW lr1e-4/wd.01/clip1；常数LR，无新调度|同峰值与常数形式，原LFE|
|数值|历史A BF16 autocast＋FP32 loss/master；无GradScaler|原FP32确定性执行|
|初始化/预训练|冻结通用DINO＋额外OPN/STTN适配；随机任务层|RGB残差编码器从头训练|
|训练方式|有效batch8，微批1逐帧损失/实际batch帧数归约；无BN批统计影响|全帧协议effective8，保存原记录|

LFE实际有序表和每步日志已存档，本轮不是仅重建名称相同的split。5轮计划SHA、19394帧文件size/mtime与存档逐项核对；开发包帧键和原GT沿用此前独立核查，并在新计分入口逐包核对。模型损失对混合前景/背景各半BCE，只有一类时为全像素均值；Dice每帧平滑项1，按实际8或2帧等权。模型无GT输入、原片参照、方法标签、深度、光流或MSFCL。只有同帧XY空间编码，与旧四轮关系实验无关。

冻结骨干+LoRA **305,952,048**参数；XY任务网络总 **1,733,898**、可训练 **1,665,994**；合计有效网络 **307,685,946**。未使用的官方head **2,094,017**不计入有效定位网络。LFE总/可训练9170982。监督预算配平不等于预训练、参数量、损失、精度或计算量配平。

## 3. 短预检证据与资源

4项CPU合同测试通过：五轮全覆盖/尾批、同形初值与真实种子差异、RGB/patch-only零深度输入、已有LFE浮点计分及真片FPR复算（两种子抽取实际包/帧，误差<1e-12）。完整已有LFE复算证据还可复用fullframe_audit_v1/metrics_execution.json，最大主指标差1.11e-16；没有重新训练LFE。

GPU为NVIDIA GeForce RTX 4090，torch2.5.1+cu124。最终通过预检为4次可丢弃更新（每初值8帧批＋2帧尾批），与正式initial/optimizer/resume隔离；每个关键可训练分支local、pool_score、spatial、pixel都通过有限非零梯度断言，DINO trainable=0。测试过程前两次各完成2步后分别因list输出适配、过严逐位输出比较失败，修复新入口后保留第一次通过与最终通过证据；**本轮累计12次可丢弃更新，正式0步**，不隐瞒失败。

|初值|8帧步时（含读盘）|读盘|尾批2帧|全局梯度范数（8帧）|训练峰值allocated/reserved|
|---|---:|---:|---:|---:|---:|
|W17|1.806s|0.044s|0.397s|4.74915|1.630/1.895 GiB|
|W29|1.670s|0.041s|0.408s|6.00751|1.631/1.885 GiB|

权重/优化器保存并恢复，权重逐项相同。恢复输出最大差17为.00390625、29为.0078125；原模型重复前向噪声分别.005859375/.0078125。保留原CUDA原子汇聚及BF16，未改网络以追求逐位确定；固定通过容差atol=1/128、rtol=.005，不能承诺中断续跑得到逐位相同最终数值。观察模式及RNG恢复、小样本自动汇总已跑通。最后的补充只涉及日志/恢复元数据和CPU报告，前向/损失/逐步更新AST与GPU通过版本相同，记录在CPU_validation.json；没有因汇总代码追加GPU训练。

缓存库存22502帧（19394训练＋460定阈＋1324编辑开发＋1324真实原片），现有兼容patch缓存全部可引用，缺口0，不执行全量特征提取。缓存只读引用，正式若个别缓存丢失才按完全相同冻结R0补齐；无MoGe补算。额外结果盘预计约3.5–5 GB（两初值浮点预测、GT、每轮权重及resume），不复制大骨干或现有缓存。

按两真实普通批均值1.738s估算，两条完整更新约11.71小时，加上固定观察/每轮460帧验证、最终两系统评价、保存和CPU汇总，建议预留 **12–14小时**（独占4090、当前读盘条件）；不是实测正式总耗时。训练阶段约2 GiB显存；全RGB推理/缓存在线核验需额外驻留冻结DINO，建议可用4 GiB以上。此处不拿缓存读头速度与LFE端到端速度比较，也未声明两系统计算量相同。

## 4. 监控、评价、恢复与停止点

步0/500/600/735及每轮末观察固定train64/cal_small/old4；每轮末完整460帧。第735步仅为过程参照。实时输出指标与每步loss/LR/进度/ETA；保存epoch01..05及最近25步/监控点resume，恢复模型/AdamW/RNG/逻辑批次，未落盘更新重放数另记。轮末中断而权重未写完时从同一步resume修复该epoch文件。保留成功更新与AMP_skip=False，不以开发选模/种子，无best/EMA/早停。

正式主权重固定第5轮。独立阈值仅在460帧按历史0.5%背景FPR预算选择，另报cal-IoU-opt迁移；LFE原主IoU .91359/.92396属于该0.5%规则，并非开发逐帧最优。沿相同来源归约：正GT逐帧AP/前景IoU/Dice→片段均值→来源等权；召回/FPR/精确率片段像素合计后来源等权；两种子先来源内平均。不是前景/背景两类mIoU，不混用像素合计和宏平均。并列分数组整体处理、阈值≥。开发1324帧有正GT，真片1324帧无正类AP。

主表BASE_A_FULL/LFE_FULL逐种子与均值，历史BASE_A仅背景；主差值LFE−BASE_A。原8/新8/合并16与逐来源均保留，AP/IoU/匹配召回来源配对Bootstrap10000次及去最大绝对贡献来源。GT扫阈值的匹配FPR仅排序诊断，不作部署阈值。真片使用同来源/同帧原片**单独**输入，沿用各自定阈，不与修复版联合输入；LFE复用上轮实际npy logits。报告真片宏FPR、最差来源/帧，不解释视频级误判率。33保护片段不读。

四帧/小样本预检只证明可训练与接线；独立开发已反复使用。最终比较不能将系统差值归因于一个残差层、DINO原理或全片MSFCL。不自动追加训练或参数搜索。正式状态当前只有initial和smoke，没有model/complete.json或12125步新模型。

启动（用户终端/tmux）：

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_diffueraser_visual_fullframe_v1.sh
```

恢复：

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_diffueraser_visual_fullframe_v1.sh --resume
```

仅重跑CPU汇总（不训练、不重复已存推理）：

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_diffueraser_visual_fullframe_v1.sh --summary-only
```

输出目录 `/media/njupt/8FCD3869E2FAB06F/chenyh/data/sparse_3d_forgery_detection/derived/pvst_msfcl_diffueraser_visual_fullframe_v1`。`protocol.json`为冻结配置，`cache_index.json/cache_inventory.csv`为只读缓存引用，`supervision_pairing.csv`为逐轮配平摘要，`baseline_identity.json`为前置来源/代码身份，`smoke.json`为最终预检，`smoke/metrics_summary.csv`为真实小样本汇总。正式完成后生成report.md、seed_macro/source/paired_summary/matched_macro/real_macro CSV、训练曲线和preview.html，保存每轮权重和浮点预测。脚本flock避免并发覆盖，分别记录Python/tee/process真实退出码；完成阶段恢复跳过，汇总失败可用summary-only重跑，不重训。

仓库已有多项无关未跟踪/修改文件（包含历史依赖）。本次仅提交新增入口/评分/测试/文档及本次授权追加段落，不夹带它们；依赖当前服务器原文件，逐个SHA记录在协议，远端新提交不代表那些历史未跟踪文件已经一并发布。
