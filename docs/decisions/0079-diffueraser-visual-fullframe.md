# ADR-0079：DiffuEraser 全帧同监督预算项目视觉参照

状态：用户授权；实现/预检完成，正式未启动。

只新增BASE_A_FULL两个初始化17/29，原XYDepth及冻结R0 DINO/LoRA；不是官方Spatial替代复现。复用LFE19394帧×5轮原始批次和监督范围，2425更新/轮、尾批2帧，12125更新/96970呈现。原balanced BCE+Dice、AdamW1e-4/wd.01/clip1、BF16及微批1；不续训历史735步终点、不重训LFE、不接深度/全片/MSFCL。第5轮主模型、460帧定阈、472+852帧开发和1324配对真片。仅覆盖该实验对历史A稀疏任务预算的替换；ADR-0078的LFE结构、预算、结果及其他历史条款不变。保护测试不读。

新增模块只服务这项监督预算比较：visual_fullframe_run由终端脚本调用，输出新权重/预测；visual_fullframe_score由该入口或summary-only调用，输出同规则配对指标。旧入口写死视频8目标/735步，不能直接复用；模型本身不另建框架或改造。正式长任务由用户启动。详见docs/pvst/diffueraser_visual_fullframe_v1.md。
