# LFE与普通RGB卷积定位对照 V1（实现/预检交付）

核心问题：同全帧监督及计分下，普通RGB纯卷积能否接近独立LFE；桥接组只检验自由核的初始条件差异。

实际数据流：RGB_STEM由RGB经普通随机3/5/7自由核、原卷积/窗口主干、H128及F_rel256进入原像素头；RGB_CNN由RGB经普通跨颜色3×3卷积、共用卷积主干及跳连产生H128，直接进入裁剪后的像素头。无外部特征或参考输入。

已验证结论：CPU结构回归、双初值GPU普通批/尾批更新、梯度、保存恢复和训练样本计分/报告接口通过；仅证明可运行，不代表定位收益。正式训练未启动。

## 1. 历史身份与查重

读取current_status、原全帧及audit、component_ablation两批、visual_fullframe、一期/stability与输入干预记录；按RGB_STEM/RGB_CNN及源码链检索，未发现普通随机同形首层或整套纯CNN的等价训练。FREE_STEM仍保留残差初始核，NO_WINDOW保留FFN和区域统计，DENSE_ONLY仍有约束核及窗口，均不等价。旧探针不是重新训练消融。

FULL正式训练身份f147f2afc8411cbf1616e905755398cd3f43c8d8；e7b41f6是报告。FREE_STEM正式身份038347c431a5fba206b80a0a11493c10d340bd7f。prepare逐文件核对两个source_identity的SHA，固定四份epoch5权重SHA及原FULL初值。FREE初始为实际CUDA生效核的复制，证据：旧lfe_ablation_run.py:52–65、lfe_ablation_model.py:24–27及free_initial_materialization.json。旧预检初始像素误差0。历史FULL及FREE全部浮点分数会用相同原计分函数统一复算，不重训、不覆盖旧结果。

## 2. 四条件和解释边界

|条件|输入首层|后端|注册/可训练参数|
|---|---|---|---:|
|FULL（复用）|3/5/7约束残差，中心−1、外围和1|原窗口、H/F_rel、区域监督|9,170,982（含36个无效中心存储参数）|
|FREE_STEM（复用）|复制FULL生效核，自由更新|同FULL|9,170,982|
|RGB_STEM（新）|同形3/5/7自由核，普通随机初值|同FULL|9,170,982|
|RGB_CNN（新）|3→36，3×3，stride1，groups1，无bias，反射填充1|只保留卷积主干/跳连/H和像素头|5,633,933|

所有新首层按Conv2d默认Kaiming uniform(a=√5)规则初始化：RGB_STEM每输出核fan_in=k²，边界±1/k；CNN每输出核fan_in=3×3×3=27，边界±1/√27。独立CPU随机流seed+8100，构造后恢复共同训练随机流；不载入有效残差核再误覆盖随机结果。RGB_STEM保留outer缓冲但自由kernel不使用它，其他公共张量逐值等于归档FULL初值。

RGB_CNN删除全部Window（含MHA/FFN/norm/移窗）、StatisticalPool和区域头，不只是旁路消息。共用64/128/256、2/3/3残差块、最大stride4、多尺度448→H128不变。像素头原首卷积384→128裁为128→128：复制原权重[:, :128]和相同bias，后层逐值相同；与H加256个零通道读出数值等价。无无效注册参数；F_rel返回[batch,0,0]仅兼容监控形状记录，不参与计算、监督或评分。普通残差网络跳接保留。不是U-Net复现，也不宣称等容量。

张量：输入[B,3,240,432]→入口[B,36,240,432]→stage1[B,64,240,432]→stage2[B,128,120,216]→stage3[B,256,60,108]→H[B,128,240,432]。RGB_STEM另有4层256维/8头窗口、格池[B,558,256]，像素头输入384；CNN窗口0层，像素头输入128。输出均[B,240,432]，保持所有原图像素。

模型位置lfe_rgb_model.py:8–38；初始化/协议lfe_rgb_run.py:model/prepare；更新、观察、恢复、预测直接复用lfe_ablation_run.py:update/train/observe/dump/predict，未复制修改历史训练器。新增代码仅服务这两个控制条件，其调用方为本终端入口，输出为本实验权重与指标；原入口没有普通RGB首层或纯CNN结构，需最小子类，不建立通用框架。

## 3. 共同训练与数据核对

|项目|实际固定值|
|---|---|
|训练|237来源、245片段、19394合法RGB/GT帧|
|每轮|原5份有序batch计划逐项相同；无放回，无遗漏/重复；2425步，末批2|
|每条轨迹|5轮、12125更新、96970帧呈现；17/29各自归档W起点，优化器新建|
|新增总量|2条件×2初值，共48500更新、387880帧呈现；历史两组不训练|
|优化|AdamW lr=1e−4常数、wd=.01，clip norm1，FP32，无AMP/EMA/增广/早停|
|随机控制|原共同STREAM=20261218；Torch确定性，matmul TF32关/cuDNN TF32开；不因新模块构造改变训练流|
|损失|原逐帧balanced BCE+soft Dice；RGB_STEM另+.25有效面积加权区域软标签BCE；CNN区域项严格0|
|监控与选模|沿原train64/cal_small/old4及完整460帧轮末；步0/500/600/735等原观察点；固定epoch5，不看开发选模|
|定阈/开发|8来源460帧；原8来源472、新8来源852，共16来源17片段1324帧|
|真片|沿audit real_plan，对应1324帧独立RGB输入，不与编辑片合并|

复用原训练帧清单、每轮plan_epoch*.json及SHA，重新生成mixed_plan逐项相等，核对RGB/GT文件字节数/mtime，不将同名split当逐帧一致。历史无增强，因此没有新增随机增强计划。来源角色及保护ID集合互斥，只查ID，不读保护视频。初值对齐/例外见initial_alignment.csv，各文件SHA见protocol.json。RGB_CNN仅residual参数替换、pixel.0.weight裁剪及显式删除模块；其他张量逐值相等。监督计划属于存档计划与当前重建一致，不冒充未来逐步执行证据；正式curve逐更新保存帧键、损失、LR、成功步及耗时。

保留每25步恢复状态（模型/AdamW/RNG/进度/历史/配置SHA）及每轮checkpoint，恢复可能重放最近未持久化的至多24步，记录resume_events；已成功训练不重训，预测包按检查点SHA跳过。无调度器或Scaler，恢复字段明确为None。正式完整任务只由用户启动。

## 4. 预检证据与资源

CPU4项通过：公共初值与普通核范围、纯CNN没有MHA/区域模块且卷积有梯度、裁剪像素头等价、随机首层可重现。bash语法通过。

GPU RTX4090，Torch2.5.1+cu124；最终20次可丢弃更新，另一次早期同定义20次，累计40次，正式0次。两新条件×17/29均正常batch8与尾batch2通过，恢复logit最大误差0；恢复优化器/RNG后继续一步loss和参数逐项一致。首层常量响应RGB_CNN .51498/.45116，RGB_STEM .43292/.54851，没有被强制为零。RGB_CNN窗口/池/区域梯度0且模块不存在；首层/主干/H/像素头均有限非零。RGB_STEM池/区域/窗口梯度均有限非零。

|条件|热步含读盘秒（17/29）|读盘秒|峰值allocated/reserved GiB|
|---|---|---|---|
|RGB_CNN|.4903/.4941|.0231/.0238|11.926/20.719|
|RGB_STEM|.7380/.7449|.0231/.0240|14.899/20.405|

完整训练样本读出与CPU计分接口夹具通过，smoke/pipeline/RGB_STEM/summary_complete.json退出0。夹具只含少量训练例，不是正式开发结果。预检状态只在smoke保存，正式build重新加载initial.pt并新建AdamW。

同GPU、同一真实RGB、batch1/FP32、预热后5次同步，包含完整编码/解码、排除读盘：FULL约23.03–23.07ms，FREE约22.28–22.89ms，RGB_CNN约15.00–15.10ms，RGB_STEM约22.42–22.95ms。FULL/FREE为正式末轮，其余为丢弃短测权重，属于结构成本预估，不能称正式成绩；完整CSV保存精度与样本键。

四条更新净耗时估约8.31小时，加入固定监控、开发/真片评价、保存与两次报告：RGB_CNN双初值约4–5小时，RGB_STEM双初值约5.5–6.5小时，总约9.5–12小时。实际记录curve/training_cost及invocations。新增预测约5.2GB，权重/恢复/初值与预检另数GB，建议预留12–15GB；旧FULL/FREE以只读路径引用，FREE软链接仅供scorer读取，不进入训练队列。显存reserved是缓存分配，非额外模型参数。未宣称算力配平。

## 5. 计分与科学判断

每系统/初值仅在460帧按原pooled背景FPR≤.005规则定阈，原样迁移编辑/真片，原图432×240全画面。IoU_opt按确定集来源等权全局IoU最优另列。原正GT帧AP、逐帧前景IoU/Dice→片段→来源；FPR/召回等按片段像素统计再来源等权，空GT无前景AP/IoU，不称两类mIoU。真片只报像素FPR。完整阈值与旧公式通过原计分复用，不做最佳口径选择。

主要FULL−RGB_CNN；FREE−RGB_STEM为初始条件（核幅值/尺度/形状的组合，不单归因高频），FULL−FREE引用旧结果，FULL−RGB_STEM为整个入口先验组合。RGB_STEM−CNN仅描述，容量及辅助监督不配平。禁止贡献百分比拆解。

来源内先平均17/29，再来源等权；配对来源Bootstrap10000、升平降、逐一去来源。IoU实用参考±.01预先冻结：95%区间完全在±.01内支持接近、全高于+.01支持FULL实用优势、全低于−.01支持CNN实用优势，其余不确定。还必须看真片与低误报召回，不能称系统等效。历史开发已反复使用，不是最终盲测。

匹配低误报使用原离散逐视频GT扫描、同分整组处理；matched_sources.csv给每组真实FPR及召回，matched_video_thresholds.csv保存阈值/扫描预算；只作排序诊断。各预测包保存原始浮点logits/GT/帧号及checkpoint_sha；CPU评分逐键重读GT核对。边界附表沿原7×7方形结构元，GT仅事后计分。案例按预定首中末加最低IoU选取，白TP/红FP/蓝FN，非代表性抽样。

机制仅统计实际有效核的|sum(w)|/(sum(abs(w))+1e−12)、L2与中心系数分布。CNN按输入颜色单独统计，避免跨色抵消；初始及epoch5分开，缺失的未训练新末轮明确留空。FULL用CPU FP32有效核公式，CUDA尾数差不作机制解释。核和不能证明扩散指纹。不会追加算子、种子或训练。

## 6. 启动、恢复与产物

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen/scripts/run_pvst_msfcl_lfe_rgb_cnn_control_v1.sh
```

默认先RGB_CNN17/29，训练/预测完成即生成阶段报告，再RGB_STEM17/29。恢复加`--resume`；单条件加`--condition RGB_CNN`或`--condition RGB_STEM`；只重建报告加`--summary-only`。汇总失败不重新训练，重建前保留原预测。包装脚本flock防并发，tee保留Python与tee真实退出码及进程退出码，写运行.commit/.arguments/.log；不后台代启动。

派生目录pvst_msfcl_lfe_rgb_cnn_control_v1：protocol.json、source_identity.json、parameters.csv、initial_alignment.csv、historical_metric_verification.json、smoke.json、smoke/inference_cost.csv；正式各条件/初值encoder和predictions；阶段RGB_CNN/report.md与RGB_STEM/report.md，根report.md指向最近可用汇总；逐来源/种子/阈值/真实FPR/边界/监控CSV，kernel_statistics.csv及cases/index.html。delivery_report.md始终为预检交付，正式报告不覆盖它。

状态仅为实现/预检完成、正式待用户启动；不推送数据、权重、预测或本地大缓存。新增源码/测试/文档按本次授权普通提交与推送，旧工作区其他改动不夹带。

补充实测：CPU统一重读FULL/FREE_STEM的定阈、原8/新8开发及真片浮点存档，两个初值各范围的AP、IoU、Dice、FPR、召回、精确率及预测面积与原结果最大误差均0。historical_metric_verification.json退出0，REFERENCE下保存本次原尺度复算表；没有新增开发前向。
