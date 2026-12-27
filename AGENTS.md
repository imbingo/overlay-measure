# SOMA Vision Metrology · 开发约定

先读 [README](README.md) 与本次修改涉及的源码、测试。文档修改只验证文档，算法和交互变更按影响范围选测。

- 物理坐标以图像左下角为原点，X 向右、Y 向上。对位偏差按下层减上层（待测减基准）。图像行号和物理 Y 方向相反。
- 使用合成或已授权的基准图像核对 Dx、Dy、Dxy、Rz 的符号、单位、非等比例标定和无效值。异常或 NaN 不得误判通过。
- 覆盖受影响的 ROI、旧配方、单图与双图及批量导出路径。可从 `python -m pytest tests/test_measurement_service.py` 开始，按改动补测。不得上传客户图像或原始日志。

## 双 Agent 协作 · v1.0.0

用户明确启动后，按[本地协议](docs/ai-dev-workflow/AI协作开发协议.md)执行。保留本项目的专业约束与验收标准。先发[评审方模板](docs/ai-dev-workflow/Antigravity启动提示词.md)，再发[开发方模板](docs/ai-dev-workflow/Codex启动提示词.md)。本仓库为 `imbingo/overlay-measure`。

[中心固定版本](https://github.com/imbingo/tool-software-design-skill/tree/d87bc8b3c7579c4d9bf27ad3493c627a6e929e83) · [离线目录](docs/ai-dev-workflow/README.md)。本地副本可独立使用，不依赖外部仓库。升级需单独提交 PR。默认不启动后台任务，不授权其他仓库，不自动合并或发布。
