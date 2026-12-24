# PVST 当前状态

## LFE训练稳定性实验二：全帧与互补定位

状态 **正式完成，退出0**。两个编码器各5轮12125更新96970帧；独立AP .98434/.98735，强组未退化、两档差降至.00300。两个原预算融合读出各735步，融合AP .96682/.97512，来源平均16/16提高，净补检+3862540/+4756099但净FP+55298/+79105。融合仍弱于本轮独立LFE。见[正式结果](lfe_fullframe_v1_results.md)及[预检历史](lfe_fullframe_v1.md)。全帧仍为单帧模型，未追加训练。

## MSFCL 学习式取证编码器一期

状态 **正式完成，退出0**。两个编码器及四个读出均735更新/5880帧。16开发来源融合AP0.74439，较A_ONLY+0.03963，13/16来源提高；两种子增量+0.06791/+0.01135，种子29固定IoU和净检出退化，稳定性不足。见[正式结果](msfcl_learnable_forensic_encoder_v1_results.md)及[预检历史](msfcl_learnable_forensic_encoder_v1.md)。

## MSFCL 显式取证输入固定权重干预 V1

状态 **实现与完整视频短测完成，正式未启动**。N/三个S/M/O及局部固定的关系增量交叉读出，存档复现、自交换与恢复计分通过。见[交付说明](msfcl_forensic_intervention_v1.md)。

## MSFCL 内容与处理历史冲突诊断 V1

状态 **实现、单片取数与汇总短测通过，正式未启动**。冻结RGB三元组，四轮原评分跨版本离线比较，见[诊断规格](msfcl_conflict_v1.md)。

## MSFCL 取证信息保留能力诊断 V1

状态 **清单冻结，短测通过，正式诊断未启动**。64 个训练来源、16 个基础开发来源。两个压缩编辑版各排除 drift_1，保留 15 来源。主模型冻结，比较格均值、九统计与残差布局相对 DINO 的区域判别增量。见[取数、预检与命令](msfcl_retention_v1.md)。

## MSFCL 群体支持与局部漏检探针

状态 **完整诊断完成，退出0**。64训练来源、16开发来源1324帧、两个种子、16个CPU探针均收敛；主FN/TN指标13来源有效。同帧支持P2−P1区域AP+0.07049、相近TN FPR恢复+9.448 pp，覆盖受控仍有增量；额外跨帧统计的受控恢复−1.524 pp且区间跨0。P3未稳定超过P0低误报基线，不等于像素定位收益。见[正式结果](msfcl_group_support_probe_v1_results.md)及[交付历史](msfcl_group_support_probe_v1.md)。主模型训练与新前端提取均0。

## MSFCL 归属方向补充统计

状态 **已有CSV补充统计完成**。困难概率子集来源宏排序+0.730 pp、合并对排序−4.913 pp（纠正10、破坏55）；906/916次观测两端概率均低于0.1。traffic_4占41/55次破坏，非重复端点；纯正常端保护率较高。见[补充报告](msfcl_directional_attribution_supplement_v1.md)。未新增模型计算。

## MSFCL 区域对异常归属方向验证

状态 **正式存档CPU分析完成**。两种子、16来源1324帧，内部局部到完整读出的纯E-U对平均分差扩大，但来源宏排序率97.009%→96.057%（−0.952 pp，区间跨零），来源升/平/降5/8/3。代理抽样对不代表实际消息边。见[方向验证](msfcl_directional_attribution_analysis_v1.md)。新增模型计算0。

## MSFCL 异常归属机制源码核查

状态 **只读核查完成**。正式配置保存的6项源码摘要全部一致。兼容评分对称，参考权重与目标消息有方向；存在增强／抑制实证，尚无显式边级异常归属、关系可靠性及重复证据控制。见[专项核查](msfcl_directional_attribution_review_v1.md)。本轮新增训练、前向、特征和深度计算均为0。

## MSFCL 同帧／全视频匹配训练

状态 **实现和真实短预检完成，正式训练未启动**。只新增 FRAME_MSFCL 两种子，复用 LOCAL 和 VIDEO。见[交付报告](msfcl_frame_vs_video_v1.md)。

## PVST V2 时空固定权重消融核查

状态 **源码核查完成，消融未执行**。V2 两类评分共用全片候选与状态，严格同帧条件会同时改变参考范围及归一化。见[核查与最小规格](forensic_compatibility_v2_st_ablation_v1.md)。

## PVST V2 机制专项核查

状态 **CPU 分析完成**。纯块探针得到局部概率之外的增量。同权重读出在合并范围宏召回增加 5.16 pp、FPR 增加 0.076 pp。见[机制报告](forensic_compatibility_v2_mechanism_v1.md)。

## PVST V2 扩展开发评价

状态 **正式扩展评价完成**。8 个新增来源、852 帧，冻结 V2 相对 LOCAL 的 AP／匹配召回差为 +0.00590／+0.47 pp。两项探索性区间均跨零。见[扩展评价说明](forensic_compatibility_v2_expanded_eval_v1.md)。

## PVST Forensic Compatibility V2

状态 **正式训练完成**。以成熟同帧 A 为冻结强基线，两种零初值增量对照。见[V2 交付报告](forensic_compatibility_v2.md)及[前轮专项核查](forensic_compatibility_alignment_v1.md)。

## 时空取证兼容性 C

状态 **正式训练完成**。两种子平均 LOCAL／COMPAT_C AP 0.30553／0.28808。见[交付报告](forensic_compatibility_v1.md)。

## 正常区域关系学习目标

状态 **正式训练完成**。两组 AP 0.74624／0.74677，关系监控未超过关系不变基线。采用已有 EARLY_POOL 定位通路和训练期真实前缀区域对监督。见[设计核对](c_normal_relation_objective_design_v1.md)和[实测交付](c_normal_relation_handoff_v1.md)。

## 历史实验状态

2026-11-03；分支 `pvst-point-voxel-v03`；v0.3起点 `29205c78c85ad5a3e23237b7cf8aae4690fbbc70`。
状态RESOURCE_BLOCKED（v0.3三个候选尺度均超训练预算；未运行GPU探针，模型0/2、轮次0；见[结果](results_v03.md)）

本轮设计：[v0.3尺度与片段协议](design_v03.md)；旧v0.2规格与失败历史以下保留。

## v0.2历史记录（以下保留为背景，不是v0.3待运行流程）

完整规格：[design_v02.md](design_v02.md)；方法决策：[ADR-0029](../decisions/0029-pvst-point-voxel-v02.md)。
本轮限定资源验收：[最终资源与吞吐报告](compact_execution_results_v1.md)、[紧凑执行说明](compact_execution_check_v1.md)。31项测试通过；原失败窗口通过两次更新，最大节点窗口在fine第一层全量LayerNorm的FP32转换申请8.01GiB失败，卸载未解决。任务已退出，不放行4090正式训练。

最新历史运行报错：[node_chunks_v2报告](failure_report_node_chunks_v2.md)。该失败记录保持不变；本轮另用独立资源目录验收。

这是一套独立PVST实现，不覆盖旧V8/V9。实际运行状态以数据目录progress.json为准；本页记录新执行版本；旧失败原因见[报错报告](failure_report_v02.md)，修复范围与验收口径见[FFN执行修复](ffn_execution_fix_v02.md)。

固定数据：[身份清单](manifest_v02.json)、[场景预审](scene_review_v02.json)。
AF训练8 pair/16视频/13,213帧，开发4 pair/8视频/5,799帧；
ANAKIN训练8 pair/16视频/2,138帧，开发4 pair/8视频/924帧。
共32训练、16开发视频，22,074实际帧；保留原角色与全部PTS，不读测试集。
原片固定25/50/75%预审后仅将明显转向相机的AF BTW1H按原seed同角色顺序替换为QNUIU；
初版清单与修订历史保存在数据目录。预审不等于全视频逐帧场景审查。
训练尺度s=1.9888148307800293，仅训练集拟合，见[scale_v02.json](scale_v02.json)。

两条件均为17,821,672可训练参数，其中官方decoder 2,094,017；冻结DINOv2 304,372,736参数。
共同视觉448输入、32×32图像token，无CLS/register、无LoRA合并；既有518/LoRA缓存不兼容，重新提取共享冻结token。
MoGe沿用真实稠密256输出回映至原生分辨率，不重新运行，不以格均值替代点。
128/256/512、双尺度各三层、全部有效点/全部占据体素/81邻居上限保留。
BF16、target8+left16、空间tile256/halo1、attention query512、point32768、ffn_chunk8192；标准SDPA与显式注意力的输出及梯度等价。
仅复用当前窗口无参数路由，所有参数相关特征重算并完整反向。
旧版14项测试及720×1280资源证据仅是历史准备记录，不能用于新版本放行。
以下为上次node_chunks_v2失败执行的验收要求，并非本轮待执行任务。新版本必要测试、缓存复用和协议检查见FFN修复文档。原定重做XYZ、UV完整pair：每次有效更新仍先AF完整视频再ANAKIN完整视频；
随后仅对原高分辨率、失败样本和全48缓存fine/coarse最大节点窗口去重验收。全部通过才进入正式epoch0。

原计划后台流程如下（本次已退出，本轮不续跑）：复用缓存核验 → full-pair checks（XYZ先） → 全缓存坐标计数 → 代表窗口资源验收 → UV_PVST → XYZ_PVST → epoch0/best/last完整训练及开发评价 → 中文报告 → 普通Git发布。
每条件seed20260909，最多30轮/每轮16更新，patience8；仅AF开发视频AUROC选best（包括epoch0，平分取早）。
不增加条件、不用测试集；仅train/dev坐标用于资源计数，不用标签或分数选代表。检查失败保留错误并停止，不自动削减规格。

以下保留原正式训练命令用于历史复现，本轮不得启动；本轮限定入口见紧凑执行说明：

```bash
export PYTHONPATH=/media/njupt/8FCD3869E2FAB06F/chenyh/envs/v8-ainpaint-packages:.
export TORCH_HOME=/media/njupt/8FCD3869E2FAB06F/chenyh/cache/torch
export XFORMERS_DISABLED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
/media/njupt/8FCD3869E2FAB06F/chenyh/envs/v8/bin/python -u -m research_tools.pvst.train --config docs/pvst/config_v02.json
```

历史独立tmux会话（已退出）：`pvst_point_voxel_v02_nodes`，用 `tmux attach -t pvst_point_voxel_v02_nodes` 查看实时日志。
不要重复启动；恢复仅在核查实际退出原因与安全checkpoint后使用显式--resume。

绝对输出目录：
`/media/njupt/8FCD3869E2FAB06F/chenyh/data/sparse_3d_forgery_detection/derived/pvst_point_voxel_v02/`

- `execution_revision.json`：本次`node_chunks_v2`登记；旧协议/状态/日志/退出码1归档在`execution_history/initial_8477da4/`，根exit_history继续追加。
- `protocol.json`：新代码/config/manifest/scale/commit身份，严格匹配，未关闭检查。
- `launch.json`：当前执行实际启动时间、源码commit、命令和PID入口。
- `run.log`：准备、每80目标帧及评价进度；`progress.json`：当前阶段，不要求Codex持续轮询。
- `full_pair_check.json`：新协议下两条件完整视频检查（另有逐条件摘要与逐块JSONL）；`resource_windows.json`：全缓存坐标计数及代表；`resource_*_node_chunks_v2.json`：新资源门槛；`UV_PVST/`、`XYZ_PVST/`：各自checkpoint/history/指标与固定预览。
- `report_zh.md`、`result_summary.json`：仅完成后生成的正式结论。
- `exit_code.txt`、`exit_history.jsonl`保留Python真实退出历史；tmux包装的`process_exit_code.txt`还覆盖系统终止情形。
- `publication.json`：发布状态与实验状态独立；Git网络失败不把已完成实验改成训练失败，也不触发重训。

大媒体、缓存、权重和逐样例图片全部留数据目录；Git仅源码、固定身份、小型证据和最终文档。
正式成本和分数尚未产生，不能用资源探针loss或历史V8指标代填。

2026-11-04单窗口独立资源检查：TIMEOUT；正式模型仍0/2，旧预算结论不变，见[900秒报告](max_window_check_v1.md)。

2026-11-04稀疏attention限定检查：小规模数值和中等规模反向改善，但N65,536候选SIGFPE/退出-8，验收FAILED，未进入完整窗口，正式0/2；见[结果](sparse_attention_check_v1.md)。

2026-11-04 SIGFPE定位：取得gdb原生栈及单算子复现，逻辑空列padding规避PyTorch2.5.1交集kernel整数零除；65,536两宽度及131,072/512单层前反向通过（FIX_VALIDATED），本轮无完整窗口/训练，正式0/2；见[报告](sparse_sigfpe_v1.md)。

2026-11-04修复后稀疏单窗口独立资源检查：OOM；正式模型仍0/2，旧预算结论不变，见[900秒报告](sparse_max_window_check_v1.md)。

2026-11-05 CSR行softmax检查：REPRESENTATION_BLOCKED；直接CSR构造反向在CUDA稠密化，未运行大单层/完整窗口；正式模型0/2。见[报告](csr_softmax_check_v1.md)。

2026-11-05 CSR values桥接限定验收：OOM；正式模型仍0/2。见[报告](csr_values_bridge_check_v1.md)。

逐head输出CPU暂存限定验收：OOM；小图和匹配单层通过，head输出实际CPU暂存；完整窗口在coarse QKV重算cat申请4.25GiB失败，AdamW0，停止训练。正式模型仍0/2。见[报告](head_output_offload_check_v1.md)。

逐head即时QKV限定验收：OOM；全量QKV已消除、匹配单层通过；完整窗口原生反向申请1.42GiB失败，具体底层算子未定位，AdamW0，停止训练。正式模型0/2。见[报告](head_qkv_stream_check_v1.md)。

重复节点切片原生取证/split限定验收：OOM；原诊断确认SliceBackward零缓冲，三处split修复通过，候选转为ToCopyBackward364MiB申请OOM且最终SIGABRT(-6)，AdamW0，停止训练，正式模型0/2。见[报告](split_backward_check_v1.md)。

无用view清理/训练前验收：OOM；前向每层projection与FFN各实释约1.42GiB，但首次反向frame_blocks coarse MLP LayerNorm申请122MiB失败，更新0；第二次及非空GT XYZ/UV跳过，不具备训练贯通条件。正式模型0/2，未训练。见[报告](tensor_lifetime_check_v1.md)。

目标帧4＋4微批资源检查：语义对照通过；A前向通过、反向K.float申请606MiB时OOM，B及第二次未执行，成功更新0次；正式模型0/2，未训练。见[报告](target_microbatch_check_v1.md)。

目标帧组大小2：CUDA小图FP32 decoder.final_conv_block.op.bias梯度超既定容差，语义门槛FAILED；最大窗口四组均未运行，真实更新0次，正式模型0/2，未训练。见[报告](target_microbatch_2_check_v1.md)。

两帧微批梯度归因：FP32基于分组参考通过（原A/C失败保留）、BF16通过；唯一最大窗口组1反向SpMM申请548MiB时OOM，组2–4未运行、真实更新0次，正式模型0/2，未训练。见[报告](target_microbatch_2_gradient_check_v1.md)。

XYZ扩展尺度CPU筛选：NO_CANDIDATE；固定24帧窗口最粗fine1/coarse2为198,398/55,153，coarse超预算10.306%；阶段二未运行，正式XYZ仍null、模型0/2。见[报告](xyz_scale_budget_screen_v1.md)。

<!-- depth-slice-pilot -->

## 深度切片关系首轮训练

已完成；单条件独立新方法，见[结果](depth_slice_relation_pilot_v1.md)。旧PVST资源/模型完成数不变。

<!-- rgbd-slice-pilot -->

## RGB-D切片匹配实验

COMPLETE；见[报告](rgbd_slice_relations_v1.md)。两个条件均使用深度。旧结果保留。

## 完整B限定拟合诊断

补齐原A-only小样本检查，独立结果见[报告](rgbd_slice_b_fit_check_v1.md)。只读审阅正式history，不替换正式模型或分数。

## 最终关系上下文LayerNorm单条件

本轮只改变最终关系token的通道归一化，其余沿原匹配协议；见[实验报告/运行入口](rgbd_slice_context_norm_v1.md)、ADR-0035。原A/B结果及完整B拟合诊断保持不变。

<!-- set-to-set-fit -->

## 集合对集合限定拟合

COMPLETE；更新80/80，见[报告](set_to_set_fit_check_v1.md)。无正式训练或开发/测试评分。

两个训练pair空间拟合有进展（fake Dice .86430/.40926，real像素FPR均0），
但关系单元高度同质化、帧检测尚未拟合；消息置零表明关系被消费，不能据此宣称有效。
worker退出0、约1041.73秒；完整小型汇总见[JSON](set_to_set_fit_check_v1_summary.json)。本轮已停止。

## ANAKIN来源隔离RGB分片对照

COMPLETE；见[报告](rgb_partition_anakin_dev_v1.md)。

## 2026-12-21 DiffuEraser同监督全帧项目视觉基线

**已实现/预检通过，正式训练未启动**。BASE_A_FULL沿用历史A_XY_VISUAL而非官方Spatial/仅A分数读出；配平LFE全部19394帧、五轮12125步/初值，17/29；LFE不重训。最终4次可丢弃GPU更新通过，累计含调试12次；CPU4测试通过，缓存22502帧缺口0。两种子普通批1.67–1.81秒、训练峰值allocated1.63GiB，预计正式12–14小时。用户启动/恢复命令及边界见[交付文档](diffueraser_visual_fullframe_v1.md)、ADR-0079。

## 2026-12-21 LFE全帧核心模块消融

**实现与预检完成，正式未启动**。FULL实际训练f147f2a，两初值初始前向/一步参数/末轮样本回放误差0，1324帧指标复算0。区域NO_READ/NO_AUX/DENSE_ONLY及FREE_STEM/SINGLE_SCALE/NO_WINDOW共六条件的双初值GPU普通/尾批、恢复与两批CPU报告均通过，七项CPU测试通过。FREE修正为GPU有效核初值，误差0；累计56次可丢弃更新，正式0。默认region，backbone独立；每批六条轨迹，每条12125更新。建议region16–19小时、backbone15.5–18.5小时。详见[交付与命令](lfe_component_ablation_v1.md)、ADR-0080。

## 2026-12-24 LFE与普通RGB卷积定位对照

**实现/预检完成，正式未启动**。历史FULL f147f2a及FREE 038347c只读复用；新增RGB_CNN/RGB_STEM各17/29，原19394帧×5轮、12125更新。CPU4测试与最终20次GPU可丢弃更新通过（含先前短测共40次）；正常/尾批、恢复下一步一致，训练样本计分报告通过。热步约.49/.74秒，峰值allocated11.93/14.90GiB；四条预计9.5–12小时。详见[交付与命令](lfe_rgb_cnn_control_v1.md)、ADR-0081。不启动长训练，不将短测登记为定位成绩。
