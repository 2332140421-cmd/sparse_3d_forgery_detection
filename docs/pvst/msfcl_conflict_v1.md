# MSFCL 内容与处理历史冲突诊断 V1

本轮冻结正式 VIDEO_MSFCL 两种子，比较外观近远和已知转码一致性。各版本独立完整前向截取四轮评分前的端点编码，再调用原兼容函数，不将跨版本消息写回。结论限于真实同源画面的统一转码，不能证明局部生成机制或像素定位增量。

清单继承 retention_v1 中真实开发片，16来源17片段，三版均可对应，完整上下文共1600帧每版，目标每片均匀8帧，共136帧。选样固定使用基础RGB的4×4分区平均48维，完整510格，相同平方距离至少4且候选不少于4，每帧种子20261216最多32锚点，共4352三元组。不同版本和种子共用清单，非语义真值。定阈和保护视频不读取。

主终点第四轮 space。兼容函数为对称带可学习对角乘积和端点线性偏置的原始logit，越大越兼容。time为全片描述器的time评分加原B的context评分，不能解释为独立跨帧增量。四轮不共享权重，端点编码1024→256，8头内部参考选择，共8T参考。space第一轮前已有A同帧混合，time全片混合。源文件 research_tools/xyz_pilot/compatibility_model.py 的 Compatibility、RelationRound、Model.temporal 和 compatibility_v2_model.py 的 features；正式身份逐项哈希核对。

目标i不变，j/k同帧同格距近/远，互换版本后同三元组平均。T=((G1-G3)+(G2-G4))/2，V=((G1-G2)+(G3-G4))/2，K=G2-G3=T-V。比较DINO余弦、格均值负绝对差、9统计标准化负欧氏距离。标准化只用retention64训练来源真实基础版，统计公式完全继承其stats函数。不同尺度只比较方向、胜率。无探针拟合。

scores.csv保留原始三元组双向与同版本空白；source_directions.csv种子和方向分别汇总；source.csv先平均方向、锚点、帧、片段，在来源内平均种子，macro.csv来源等权。intervals.csv为old/expanded/combined的来源Bootstrap10000次和逐一删源范围。diagnostics.csv包含分差中位量级、精确并列、重复噪声范围内比例、局部概率差与异版远伙伴分数的相关性。dino_aligned_source.csv为余弦近远同向子集。背景00/01代理历史结果从旧mechanism报告读取，不重拟合。旧P3/P4中新增成对分数的AP增量space约.00996/time约.01046，这不等同本次真实处理一致性诊断。

人为指定边通常不是8锚点正式候选，但原成对标量独立于候选池，端点历史保持原版本完整上下文。在线候选复算与重复前向短测结果见endpoint_features/*/*.json；同版本替代空白T应为0。重复取数误差必须保留并结合细小分差解释。

正式预计15–25分钟，最长260帧尚未GPU实测，建议空闲显存12GiB、磁盘6GiB。按版本包恢复，评分失败重用包。启动命令为输出目录run.sh，无模型训练。正式结束生成report.md。短测单来源区间不作科研结论，正式未启动。

真实预检 mugello_1 共37帧、3版、每版8目标帧，两种子各四轮。实际候选兼容概率的离线/在线复算差0，重复前向截取端点差0，均值误差约2.1e−7。单版取数2.9–5.2秒，峰值allocated约2.0GiB、reserved约2.4GiB；最长片尚未实测。正式入口恢复评分约6秒退出0，统计测试1项通过。脚本早期清单引用、缩进和空分组错误均已修正，不属于正式模型变动。短测CSV放smoke_results，正式结果尚不存在。

固定预览见输出preview.html，原8与新增8来源分别来源等权报告，分片再按来源平均。正式脚本每次记录HEAD，配置身份见feature_identity.json，断点端点包以NPZ＋JSON完成标记复用。原生DINO和原始噪声若无逐上下文压缩版缓存仍需新冻结前端计算，这是本轮主要成本，未拟合44探针或新评分器。

启动绝对命令

```bash
bash /media/njupt/8FCD3869E2FAB06F/chenyh/data/sparse_3d_forgery_detection/derived/pvst_msfcl_content_processing_conflict_v1/run.sh
```
