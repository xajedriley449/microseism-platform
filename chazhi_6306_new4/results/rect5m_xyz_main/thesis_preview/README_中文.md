# 论文样图预览（训练保持暂停）

- 本目录只使用new3规范数据和现有checkpoint；未训练、未选择KDE带宽、未执行全期评价、未生成HTML。
- 暂定版式宽度15.8 cm，正文图字号约8.5–10.5 pt；学校模板尚未提供，不能声称已符合具体学校格式。
- 中文字体优先Microsoft YaHei，PDF使用Type 42嵌入；白底、不透明；预测场用Blues线性色图，零值为最浅色，完整矩形域无缺测掩膜。
- 图B只含两种已有seed42模型；KDE尚未运行，未制作占位结果。各投影内共享色标，跨投影不共享。
- `figure_manifest.csv`记录图文件、数据与权重哈希、量纲、色标范围和源CSV；`captions_中文.md`提供图注。
- pending-data：监测完整性、定位精度和Z绝对基准未知；5m网格不等于5m定位精度。没有全期结果，不下整体性能结论。

## 实际验收

- 5张正式PNG均为15.8 cm宽对应600 dpi、RGBA完全不透明、白色画布；`visual_acceptance_contact_sheet_color.png`与`visual_acceptance_contact_sheet_grayscale.png`为缩至论文宽度/300 dpi的彩色和灰度联系表。
- 5份PDF均为15.8 cm宽，已确认Microsoft YaHei子集字体流与ToUnicode映射嵌入，并由本机Edge成功打开。Edge无头截图只显示PDF查看器壳，因此PDF内容视觉验收不以该截图冒充；视觉检查基于同源600 dpi PNG，PDF检查基于页面、字体资源和可打开性。
- `visual_acceptance.json`保存像素尺寸、不透明性、白底、灰度动态范围、PDF页面和嵌入字体核查。`numeric_audit.json`确认既有文件未改、两模型强协议单日推理、投影总量守恒及与既有诊断容差一致。
- 相关XYZ投影测试5/5通过。Encoder3D测试5/6通过；唯一未通过项要求模块内部训练锁卡变量`LOCKED_UUID`已由训练初始化函数设置，而只读预览仅由外部环境锁定GPU并刻意未调用训练初始化。实际encoder3d seed42强协议加载和单日GPU推理成功；未为通过测试而恢复训练。
