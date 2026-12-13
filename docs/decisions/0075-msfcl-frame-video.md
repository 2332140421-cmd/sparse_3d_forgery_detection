# ADR-0075 MSFCL 同帧／全片匹配对照

本轮授权仅新增 FRAME_MSFCL，从 V2 相同公共初值训练，两配对种子17／29，各3轮735视频更新。复用正式LOCAL_V2与COMPAT_C_V2作为LOCAL与VIDEO_MSFCL。FRAME四轮每帧独立，第二描述器使用同帧格位注意力及UV编码以保留有效QKV参数。候选与代理仅同帧，原全片视频候选及动态观测用于VIDEO。明确这是同帧与全片建模整体比较，候选数和监督时域存在差异。正式训练由用户启动。见[交付报告](../pvst/msfcl_frame_vs_video_v1.md)。
