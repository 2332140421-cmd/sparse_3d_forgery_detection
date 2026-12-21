# LFE全帧核心模块消融 · 交付与预检

**核心问题**　在固定DiffuEraser全帧训练配方下，区域统计路径、入口约束/尺度及窗口注意力消息是否有可重复定位贡献；本轮不预设它们有效。

**实际数据流**　单帧RGB→3/5/7约束残差→三级卷积与四层窗口→H128→逐通道注意均值/标准差→F_rel256；像素头读取H与区域回填，区域辅助头读取F_rel。本轮只控制指定路径，不接入MSFCL、DINO、Noiseprint++、深度或跨帧。

**已验证范围**　FULL原初值、初始前向、一次更新及两份末轮权重样本回放完全一致；完整1324帧指标复算一致。六个条件双初值GPU普通批/尾批、梯度通断、恢复及两批小样本报告通过，七项CPU测试通过。**正式训练未启动**，本轮没有新的定位收益结论。

## 1. 历史查重及FULL身份

读取指定八组报告、正式清单/训练入口，检索NO_READ/NO_AUX/DENSE_ONLY/FREE_STEM/SINGLE_SCALE/NO_WINDOW：此前无这六个同定义重训结果。全帧FULL为唯一参照；稀疏稳定性、信息保留探针、旧Noiseprint++错位或视觉系统比较均不等价，不重跑。历史产物保持不变。

训练身份来自 `pvst_msfcl_lfe_fullframe_v1/source_identity.json`：**f147f2afc8411cbf1616e905755398cd3f43c8d8**。原encoder SHA `4fac4ca271728b6c25b5b5b5f4b484c88d2afc58b288120be6bb9e4a4bfd658d`，五个正式源码/损失身份与当前文件相符；e7b41f6是结果提交，0c62a0b是一期训练，都不冒充全帧训练版本。

|初值|FULL末轮|AP未舍入|主前景IoU|本次完整复算误差|
|---|---|---:|---:|---:|
|17|epoch05/12125步|0.9843415606195066|0.9135949648501733|0|
|29|epoch05/12125步|0.9873457670582435|0.9239554687083412|0|

FULL不新训练，不使用融合头。初值文件取原protocol.initial路径并核对SHA：W17 `909a319310e2d74843452b88a6047f51b3a8303782f7cdb9f407b99777f0ee53`，W29 `4f6cbe58acad037dba4ab41b7bb73a2d1a22480ca82248c76ec1fe42b76c7790`；末轮权重SHA与frozen身份一致。根FULL_reuse.json绑定两权重SHA、完整指标复算、原预测/真片文件的大小和mtime；这不是对来源泄漏的新增完整审计，沿用此前隔离边界。

## 2. 实际结构与路径

原文件均位于research_tools/xyz_pilot/learnable_forensic_encoder.py：

|模块|实际形状/运算|源码|
|---|---|---|
|RGB|B×3×240×432，PIL RGB/255，无额外缩放、无掩膜输入|lfe_fullframe_run.py:57-61|
|约束残差|三支3/5/7，各12通道、groups3、反射填充；拼接36|encoder.py:7-18,71|
|卷积三级|64×240×432（2残差块）→128×120×216（3块）→256×60×108（3块）|:20-23,72-75|
|窗口|4层256维、8头、8×8窗口，交替移4格，FFN1024；正确屏蔽填充和循环边界|:25-50,76|
|稠密H|多级跳连上采样拼448通道→128×240×432|:77,81-84|
|区域统计|14×14格；B×128×196×558权重/值，FP32逐通道softmax；有效边格排除填充|:52-63|
|F_rel|每通道μ/σ拼256→Linear256＋LayerNorm，B×558×256；σ含1e−5|:54-63|
|区域辅助|Linear256→1，B×558；标签为有效像素编辑比例|:78,86,90-94|
|像素头|H128＋回填F_rel256=B×384×240×432→Conv3×3/128/GELU→Conv1×1/1→B×240×432|:65-67,79,87|

GPU实际记录了B=8的输入、H、F_rel、像素头及logit形状，与上表一致。区域权重 `a=softmax_valid(score(H))`，`μ=ΣaH`，`σ=sqrt(Σa(H−μ)²+1e−5)`，`F_rel=LN(Linear([μ,σ]))`。原生格为18×31，边缘有效面积按原实现处理；所有240×432像素均定位，不只取完整格。

像素损失每帧为balanced BCE＋soft Dice，再按帧平均；有两类时BCE为前/背景均值各半，只有一类时取全均值。Dice平滑项1。区域损失 `Σ A_p BCE(r_p,GT编辑比例_p)/Σ A_p`，λ=.25；NO_AUX/DENSE_ONLY仅λ=0，像素项尺度不改。GT仅进训练损失和事后评价。模型GN/LN、无BN/Dropout，原注意力dropout为0。

## 3. 两批条件与禁用路径保护

|批次|条件|R/S|改动及边界|
|---|---|---|---|
|region|FULL|1/1|复用原全帧独立头|
|region|NO_READ|0/1|像素入口区域256通道同形常零，真实区域损失仍更新pool/region及共享H|
|region|NO_AUX|1/0|区域正常读取；辅助头冻结并排除优化，记录其损失只用detach，不反传|
|region|DENSE_ONLY|0/0|pool/region冻结并排除优化、统计在no_grad下仅供日志；像素只读H＋常零|
|backbone|FREE_STEM|1/1|复制GPU实际有效约束核为自由参数；取消之后的投影，保持3/5/7/groups/通道/填充|
|backbone|SINGLE_SCALE|1/1|三支各自独立5×5；中间原5×5权重照抄，两处新核按原N(0,.01²)规则，用隔离seed+100+分支生成|
|backbone|NO_WINDOW|1/1|仅旁路MHA消息，保留残差、4个FFN和ffnorm；attention与其输入norm保留注册但冻结/不进优化|

新模型在lfe_ablation_model.py:10-65；配置/损失/更新在lfe_ablation_run.py的prepare/build/terms/update，正式训练在train，计分在lfe_ablation_score.py。

关闭R不会只把最后logit相减：在像素头之前填同形零，所有区域投影/归一化均无法传递样本信息；像素头维度、偏置和共享张量保留。禁用整模块requires_grad=False并排除AdamW；R=0时像素Conv对应294912个输入权重的梯度为零，每步恢复其初始值，防止AdamW衰减改变它们。共享H仍按像素损失学习。冻结参数grad必须为None，参与全局clip的仅有效参数；无运行统计或随机分支额外消耗。

NO_WINDOW的FFN是逐点操作，移窗/补边/逆移窗与它可交换，直接在原像素位置执行；CPU边缘/移窗对照与“原Window的attention输出置零”一致，不遗留错位。它减少有效容量，不是等容量卷积比较，也没有删除全部FFN。

FREE_STEM最初CPU投影后搬GPU导致最大logit差.00074047，未通过既定1e−4容差；已修正为复制**GPU实际生效核**，两初值误差均0，不放宽容差。更新后中心偏离−1约.000202，表明已取消持续约束。此条件仍保留残差初始化，不能称完全取消残差先验。GPU核初值单独固定SHA，正式准备阶段不重新投影或用CPU近似替代。

SINGLE_SCALE注册参数比FULL少96，入口最大核7→5、最小3→5，最大入口感受野及尺度多样性一起改变，不能解释为下游多级跳连的贡献；后者保持不变。

### 注册、优化及结构活跃参数

“结构活跃上界”扣除冻结模块、常零输入权重及约束核不生效中心；不是独立自由度或实际每步非零梯度数，外核去均值还有冗余方向。

|条件|注册参数|优化器可训练参数|结构活跃元素上界|
|---|---:|---:|---:|
|FULL|9170982|9170982|9170946|
|NO_READ|9170982|9170982|8876034|
|NO_AUX|9170982|9170725|9170689|
|DENSE_ONLY|9170982|9087909|8792961|
|FREE_STEM|9170982|9170982|9170982|
|SINGLE_SCALE|9170886|9170886|9170850|
|NO_WINDOW|9170982|8116262|8116226|

NO_WINDOW减少1054720个有效优化参数；FREE_STEM注册量不变，但原固定中心/外和的限制取消。不能用这些消融宣称容量配平。

## 4. FULL复用与预检证据

两初值相同真实首批、相同随机状态下：新版无改动FULL与原入口初始logit最大差0，一次更新loss差0、全部参数最大差0。每个末轮权重固定原开发首片首/中两帧回放，logit与归档逐值一致；完整16来源1324帧AP/IoU/Dice/FPR/召回/精确率独立复算误差0（17.34秒CPU）。不只拿文档分数作证据。

六条件×两初值均做8帧普通批及2帧尾批，关键分支梯度有限非零且通断符合R/S：NO_READ像素梯度不进入pool，独立辅助反传到共享dense梯度范数17/29=.330791/.573477；NO_AUX区域头无梯度、pool仍有像素梯度；DENSE_ONLY区域模块/禁用输入权重更新后逐值不变。全部保存/恢复输出误差0。FREE_STEM初始误差0、自由更新后约束偏离非零；NO_WINDOW冻结MHA无梯度，保留FFN有梯度。

最终通过的正确性预检28次可丢弃更新；此前失败到FREE初值检查前有16次，热步成本探针另12次，**本轮总56次可丢弃更新、正式0次**。CPU准备中另一次初值比较因CPU/GPU核表示差异失败，未训练。失败与CPU草案存preflight_history，未覆盖历史FULL。七项CPU测试通过（1）FULL/自由核初始一致，（2）区域梯度边界，（3）禁用权重衰减保护，（4）无消息窗口边缘等价，（5）SINGLE共享初值/常量响应，（6）自由核能偏离，（7）2×2逐来源/种子对比公式。

启动包装 `--smoke`已跑到两批报告和真实退出码0；smoke/pipeline下报告明确为复用训练样本的接口夹具，不是正式定阈/开发结果。最后增加的参照保护、CPU表格/逐视频阈值及错误记录未改变GPU已测模型或更新AST，最终CPU夹具报告再次通过。

## 5. 正式协议与判读

237训练来源/245片段/19394合法帧，每轮按原有序计划无放回，跨来源batch8、保留尾2；每条件每初值5轮12125成功更新、96970帧呈现。每批3个新条件×2初值=6轨迹，共72750更新、581820帧呈现；FULL只读复用。原/新增开发为8/8来源472/852帧、合并1324；真片仍为同来源同帧1324，单独输入，无保护33片内容。

保持原FP32、TF32设置（matmul=False/cudnn=True）、确定性算子、AdamW lr1e−4/wd.01、clip1、常数LR、无增强/EMA/预训练/Dropout。新构造消耗的随机数恢复，SINGLE新核独立随机流；公共初始张量逐项相等并保存SHA，正式优化器重新初始化。5轮逐步键与摘要引用原只读plan（shared_epoch_plans.csv），不以同名split代替逐帧身份。

复用原固定64来源训练观察、cal_small及old4；原监控步和每轮完整460帧，eval不反传且恢复模式/RNG，保存全部1–5轮。主权重固定第5轮，不看开发挑轮；阈值只在460帧按原0.5%背景FPR预算选，原样迁移。另列确定集IoU最优阈值结果。像素AP/前景IoU按正GT帧→片段→来源等权，非两类mIoU；召回/FPR先片段计数再来源等权。两种子先来源内平均，来源配对Bootstrap10000与逐一去来源，不把帧/种子当独立来源。

首要对比FULL−DENSE_ONLY的前景IoU；其余直接读出、辅助监督、交互和backbone三项均探索性。交互=FULL−NO_READ−NO_AUX＋DENSE_ONLY，在逐种子/来源上计算。匹配召回的2×2使用四组共同可达操作点，其实际FPR/预算另存factorial_operating_points.csv；每个FULL−消融配对另按历史501个离散预算（0到.005）匹配实际FPR，真实逐视频阈值、FPR、召回见matched_video_thresholds.csv。并列分数组整体处理；GT扫点仅排名诊断，不是部署阈值。

解释性边界附表：7×7方形结构元（Chebyshev半径3），画面外按背景；GT减侵蚀为内侧3像素带、侵蚀为内部，膨胀减GT为外侧邻近背景。小目标无内部仍保留，空分母记不可计算。逐帧唯一像素计数FULL补回/新漏检及外侧误报，同时列来源宏召回，不把两个种子像素相加冒充独立样本。GT只在事后定义这些层。

本轮不能分辨均值、标准差、学习权重各自作用，不新增小算子扫描；效应也不能相加分摊LFE与视觉基线差距。无增益或种子方向冲突按实报告，不自动追加训练。

## 6. GPU热步与预算

GPU为NVIDIA RTX4090，torch2.5.1+cu124。下表为种子17从已保存两步短测状态恢复后，先一次预热再一次计时的batch8完整更新，**含读盘**；不是首个AdamW状态分配，也不是缓存读头速度。尾批及另一初值另有原预检记录。

|条件|热步s|读盘s|热步峰值allocated/reserved GiB|
|---|---:|---:|---:|
|NO_READ|0.729|0.025|14.899/20.355|
|NO_AUX|0.746|0.024|14.895/20.400|
|DENSE_ONLY|0.697|0.023|13.633/18.027|
|FREE_STEM|0.744|0.023|14.895/20.400|
|SINGLE_SCALE|0.737|0.023|14.896/20.400|
|NO_WINDOW|0.636|0.023|14.872/20.361|

各组完整正确性预检的最高allocated约15.25 GiB、reserved约21.79 GiB；资源探针本身15.48秒。没有降维、改batch或改精度，OOM会保存失败并停止，不静默缩小。区域与前端两批成本分别：

|批次|仅更新估时|含监控/推理/保存/CPU汇总建议预留|新增盘空间|
|---|---:|---:|---:|
|region|14.63小时|16-19小时|12-14 GB|
|backbone|14.26小时|15.5-18.5小时|12-14 GB|

两批都跑合计约31.5–37.5小时；整批建议空余30–35 GB，包含预检约1.5 GB、初值、每轮权重/resume和浮点预测，引用FULL及原RGB不复制。估算基于单个真实热批及当前读盘，不是正式实测，不宣称算力配平。实际成本会记录到各条件curve.csv及每批training_cost.csv/invocations.jsonl。

## 7. 用户启动与恢复

默认仅region：

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_lfe_component_ablation_v1.sh --stage region
```

第二批独立启动，不先跑区域批：

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_lfe_component_ablation_v1.sh --stage backbone
```

恢复示例（另一批同理）：

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_lfe_component_ablation_v1.sh --stage region --resume
```

仅重建报告，不训练/不补推理：

```bash
CUDA_VISIBLE_DEVICES='' bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_lfe_component_ablation_v1.sh --stage region --summary-only
```

脚本顺序执行所选三个条件的双初值，完成条件/阶段跳过；运行时打印条件/种子/epoch/step/loss/LR/耗时/ETA及确定集指标。每25步及监控点保存模型、AdamW、RNG、逻辑位置；中断未落盘步重放并记resume_events。保留每轮checkpoint，固定末轮预测。日志管道分别保存Python/tee/process真实退出码，training/prediction/summary失败分文件；汇总失败可summary-only恢复，不重训。共享锁避免同时写同一实验，不安排后台长任务。

正式产物在 `/media/njupt/8FCD3869E2FAB06F/chenyh/data/sparse_3d_forgery_detection/derived/pvst_msfcl_lfe_component_ablation_v1`：各条件/种子/encoder与predictions，region/report.md、backbone/report.md及相应seed_macro/source/contrast_summary/阈值/真片/边界CSV；训练损失/观察在各encoder。当前根report.md和delivery_report.md是预检交付，smoke报告不代表正式完成。固定配置protocol.json、参数parameters.csv、公共初值initial_parity.csv、FULL_reuse.json、GPU smoke.json、热步hot_probe.json及CPU_validation.json均已保存。

本次登记为“实现与预检完成，正式未启动”。不修改旧模型源码或结果，不上传数据、权重或预测。新增类/入口只服务上述六项固定消融和两批结果；其直接调用者是此终端脚本，输出是新训练权重/指标，原入口写死FULL区域系数与无开关结构，无法直接承担本轮梯度边界控制，因此采用最小独立子类与训练入口，不建设通用平台。
