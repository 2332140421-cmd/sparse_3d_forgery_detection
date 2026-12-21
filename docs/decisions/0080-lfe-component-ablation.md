# ADR-0080：LFE全帧核心模块消融

状态：用户授权；实现与预检完成，正式训练未启动。

仅新增NO_READ/NO_AUX/DENSE_ONLY的R/S二维控制及FREE_STEM/SINGLE_SCALE/NO_WINDOW三项独立消融，双初值17/29。FULL只读复用ADR-0078真实全帧独立头；同19394帧×5轮/12125更新/96970呈现，原FP32/确定性/AdamW/loss/像素范围。S0仅取消.25区域项；R0像素入口常零，冻结无效模块/保护无效权重免受衰减。FREE从GPU有效核复制自由初值；SINGLE只改入口3/5/7→5/5/5；NO_WINDOW仅去消息、保留FFN。固定epoch5，原460/472/852及对应真片，保护不读。只替换本实验中的指定模块或损失开关，不修改ADR-0078及历史产物、不增加其他消融。Codex可丢弃短预检，用户启动长训练。细节与成本见docs/pvst/lfe_component_ablation_v1.md。

新增模块仅支持本次科学比较：lfe_ablation_model由训练器调用并返回原输出接口；lfe_ablation_run由终端脚本调用并输出本次模型/日志；lfe_ablation_score仅生成两批配对结果。原FULL接口无所需开关且原批次/系数必须保持，因此小型独立入口是必要边界，不建立通用插件/平台。此前区域探针、旧输入错位、初始化实验不与本次重训等价。
