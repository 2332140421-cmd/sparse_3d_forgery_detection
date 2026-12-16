# MSFCL 显式取证输入干预 V1

本轮核心工作是在冻结 VIDEO_MSFCL V2 中干预 Noiseprint++ 格均值，分别观察局部判断、关系修正和最终定位。实际前向仍用完整编辑视频缓存、正式1024维块状态、四轮关系与冻结像素头。主比较 NN−NS 固定正常局部状态；真实22帧短测两种子、存档复现、自己交换和恢复计分已通过，正式未启动。

## 查重、身份和入口

未发现同定义的正式格均值空间置换＋局部/关系交叉读出。信息保留实验是冻结表示探针，冲突实验是真实视频转码边比较，旧mechanism和directional归属分析仅比较正常前向内部局部/最终输出。本轮不重做上述探针或训练。历史来源为V2正式protocol与expanded manifest，配置全部模型源码哈希逐项核对，检查点由expanded_v2.model_for严格加载种子17、29第三轮735更新。

新入口 scripts/diagnose_msfcl_forensic_intervention_v1.py。数据清单只用原8与新增8来源，17片段1324计分帧。各片原frames完整独立上下文，全部240×432像素计分，无510格限制，无新前端。缓存必须已存在，写入正式缓存会报错。

## 数学与源码

compatibility_v2_run.py:72–120 prepare 读取同片正式DINO、Noiseprint++与A状态缓存。原残差按14×14有效面积均值 n，不把padding计入。compatibility_v2_model.py:41–82 的features为

```
z = B + forensic(n)                 # forensic: Linear(1,1024,bias=False)
H = B_selected + local_projection(z_selected)
confidence = 1-sigmoid(base.pixel([anchor_detail, B_anchor+local_projection(z_anchor)]))
state = four_rounds(z, temporal(z), B, confidence, fixed_anchor_ids)
R = relation_projection([state_selected, evidence_selected])
final = base.pixel([point_detail, (H+R)[pixel_cell]])
local = base.pixel([point_detail, H[pixel_cell]])
```

B、点细节独立于干预，均来自冻结A。局部H未读取关系状态，所以内部局部输出严格不受R影响。显式取证的其他入口是confidence和temporal描述器，均由完整干预前向重算。兼容评分和内容选择按compatibility_model.RelationRound:75–90执行，不锁死响应；8T参考身份固定，无随机候选。候选支持相同，自边均屏蔽。group_interaction_run.py:114–133 decode 原样读取点细节和格状态。原片、GT、方法标签不输入模型，GT仅读取后用于身份核对与计分。

NN=D(HN+RN)，NS=D(HN+RS)，SN=D(HS+RN)，SS=D(HS+RS)。每个置换均在同一自然格索引交叉，不能把logit差代替R。NN和SS与原features返回状态解码等价，自交换数值通过。R_S包含局部状态改变经confidence传向关系路径的效果，不能解释为只改变关系输入的一条路径。

S由视频名SHA与101/202/303构造固定随机顺序的循环无固定点置换，全片共享同一位置映射，两个模型种子共用。按510个196像素完整格、17个168像素右边格、30个28像素底边格分别置换，右下24像素单格保留。557/558格交换，标量实际变化比例另录，不保证数值互异。M在这三个面积组分别取同帧均值，保留单格。O在forensic输出处置零，完整关闭该显式加性增量，其余视觉状态保留；本模型forensic无偏置。四轮参数、视觉底座与精度均不改，正式autocast BF16、输入及保存logit FP32。

## 预检和资源

病例 drift_1，完整22上下文帧、22计分帧，种子17/29各N、3S、M、O和所有交叉解码。正常最终及内部局部与存档最大/平均绝对差均0，历史最终阈值翻转0；自交换差0，重复前向差0。置换分组、无固定点、跨种子复用和逐帧标量集合保持由自动测试覆盖。

两种子单片取数7.68/7.17秒。峰值allocated/reserved 4.56/5.00GiB，包含上一病例留存张量时的保守记录。计分恢复约11秒退出0，未计为正式效果。较长完整片段尚未实测，建议空闲显存20GiB，预测约20GiB、总空闲磁盘25GiB；全量预计20–40分钟，计分与磁盘性能会影响时间。

## 计分和输出

历史最终阈值种子17为4.90625，种子29为4.65625，所有条件一致。内部局部旧阈值4.28125/4.3125另列，不用于主差值。expanded_v2.score的正GT逐帧AP/前景IoU与Dice、视频和来源等权不变。逐视频0.5% FPR曲线配对取共同可用上限，保留双方真实FPR和差距，仅作GT排序诊断，不作为新部署阈值。固定阈值预测面积、背景误报和召回同时报告。

主表先同来源内平均三个置换，再模型种子平均，最后来源等权。分原8、新增8、合并16来源Bootstrap10000次，逐一去掉来源范围及逐来源升平降落盘。NN只计一次。NN−NS主终点，NN−SS总体，SN−SS、NN−SN及local_N−local_S辅助。AP/IoU非线性差不作贡献百分比分解。

pixel_counts.csv按每个种子、置换和片段唯一像素保存，正常内部局部在历史最终阈值下锁定FN、TP、TN；NN和NS/SS在同一分母上比较恢复/破坏/新增误报。计数只可在同种子同条件跨片求和，不能累加种子或置换冒充独立像素。分母为零需依据原始计数标为不可计算。机制trace固定第一计分帧，第1/4轮空间/时间兼容概率及参考选择权重的变化，另录关系增量相对L2和最终logit差，不作独立时间归因。预览固定首末病例中间帧，依次RGB、GT、内部局部、NN、NS101、SS101、净补回绿/背景误伤红。

脚本保存protocol.json、每片浮点预测及frame/context_frames/GT、核验JSON、逐来源CSV、计数和自动中文report.md。模型无训练，权重与BN冻结。固定权重响应、定位收益与生成机制识别须分别判断；仅O退化不能支持正确对应有益，NN−NS需结合NN−SS、多来源补检及正常保护解释。

## 启动及恢复

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/data/sparse_3d_forgery_detection/derived/pvst_msfcl_forensic_input_intervention_v1/run.sh --resume
```

不带参数也执行正式流程并复用已完成包。按片段/种子恢复，已完成的短测预测兼容正式流程可复用。日志管道记录真实Python退出码，计分失败再次启动只复用取数，不重做模型计算。正式未启动。

## 长片显存修复

正式恢复日志20261216T212735_1055864_--resume在prepare像素细节时OOM，进程PyTorch allocated18.46GiB。原因是各计分帧的高维detail同时留GPU，22帧短测未覆盖。诊断入口现在在prepare的detail钩子中立即转CPU，decode逐帧转GPU并将logit移回CPU。完整关系上下文、权重、精度、像素及条件不变，正式模型文件未改。

最长计分病例panda_3完整140帧，种子17全部条件与交叉读出通过。69.54秒，allocated/reserved7.39/8.20GiB；正常最终与内部局部对存档最大差0，阈值翻转0，自交换0，重复0。验证输出在memory_regression/predictions/17/panda_3.*。CPU置换测试通过。原--resume命令继续复用完整预测包，失败病例无完成标记会重做。GPU降低以CPU暂存与传输为代价，建议CPU可用内存20GiB以上。本次没有重启正式全量诊断。
