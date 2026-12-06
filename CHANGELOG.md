# Changelog

## Unreleased

- **曝光扫描**：改用原始帧索引（`ExposureSweepPoint.source_index`）重排扫描帧，避免不同目录下同名文件因按 `label` 去重而被覆盖为同一帧。
- **Z-stack 形貌平面拟合**：在初始有效掩码与每轮残差剔除后的内点掩码上校验设计矩阵 `[x, y, 1]` 满秩，有效点共线时抛出明确中文错误而非输出失真倾角；同时将平面拟合 Y 坐标统一为 V2.6.6 左下角原点、Y 向上为正约定，使 `Rx` 与主界面坐标系方向一致。
- **Z-stack 中心漂移与悬停坐标**：修正中心漂移 `dy_um = -dy_px * pixel_size_y`（并在漂移图 Y 轴注明“Y 向上为正”）；修正工作台画布鼠标悬停物理坐标 `y_um = (H - y_px) * pixel_size_y`（`sample_topography_at_pixel` 仍使用原始像素行号）。
- **主界面窄窗口工具栏**：在 `_apply_toolbar_density` 中使工具栏按钮与“更多”菜单项互补显隐，避免窄窗口工程模式下“显示增强 / 适应窗口 / 重置测量”失去入口且不重复显示。
- **ROI 灰度剖面**：统计（最小、最大、均值、PV、最大梯度）仅使用有限值，保留曲线 `NaN` 缺口并安全处理全 `NaN` 剖面（不抛异常）；双线性采样零权重项不再受相邻 `NaN` 污染。
- **批量文件夹导入**：文件夹扫描自动跳过非数值矩阵的 `.txt` / `.csv` 说明或报表文件（如 `README.txt`），避免其排在首位导致预览加载异常并使主控图像区空白；批量追加预览失败时自动回退至下一张有效图像，全失败时不污染批量队列。
- **三坐标点云（CMM）主控复用**：主控支持直接导入 `X Y` / `X Y Z` / `X Y Z I J K` 三坐标点云 `.txt`/`.csv`（兼容 `#` 注释、文字表头、点号前缀、UTF-8/GBK 与批量文件夹扫描），跳过图像找边直接对 ROI 内原始 `float64` 物理坐标进行圆/圆环/椭圆/矩形/直线拟合与上下层对位（零像素量化误差）；导入点云时自动显示“三坐标点云参数（CMM）”区（支持 `自动/mm/μm` 单位切换与物理 `μm` 级 RANSAC 离群阈值）并自动置灰不适用的图像找边控件，打开文件对话框默认显示全部支持格式。
- **多图切换与方向键统一**：图像诊断弹窗顶部新增统一紧凑切图栏（`‹ 1/N ›`），在灰度直方图、灰度剖面、曝光扫描全部三个标签页均支持按钮与 `←/→/↑/↓` 切换主控批量图或曝光序列并保留当前剖面线与视图；主界面、图像诊断与 Z-stack 工作台均改为窗口级事件过滤拦截方向键（兼容 `←/→/↑/↓`，不再被按钮/标签页吞掉）；未跑批量测量时切换预览图自动清除上一张图残留的识别叠加。

## V2.6.7 通用调参对比（全部手动 ROI 类型与完整参数集）

- “更多 → 调参对比（全部 ROI）”扩展支持全部 9 种手动 ROI 类型（卡尺圆、圆环、矩形环、圆形、椭圆、矩形、稳健中心、区域中心、近似直线），并在单图模式下自动复用上层图像支持下层 ROI 预览。
- 参数面板扩展至 9 项（高斯 Sigma、Canny 低/高阈值联动、最小梯度、法向剖面半宽、剖面采样步长、RANSAC 阈值、启用 RANSAC、边缘极性），按当前 ROI 算法路径智能启用/置灰控件并显示实际命中子路径。
- 非卡尺圆路径直接复用正式 `detect_manual_roi` 保证 100% 数值零偏差，同时采集 1D 法向诊断剖面（均匀限采样最多 600 条记录并保留完整统计）。
- 画布支持点击任意位置吸附最近采样剖面点，联动 32×32 局部放大镜、底部灰度/梯度选峰曲线、中文筛点原因说明及 4 行自适应主特征指标表；应用参数时将全部 9 项参数同步写回主界面并使旧结果失效。

## V2.6.6 坐标系与对位方向统一及核心稳定性修复

- 统一物理坐标与对位偏差方向：所有识别结果的物理 `中心Y (μm)` 统一按图像左下角原点、Y 向上为正计算（与画布 `X→ Y↑` 坐标轴一致），使 `下层中心Y(μm) − 上层中心Y(μm)` 与对位 `Dy(μm)` 完全一致；全局对位偏差统一为 `下层 − 上层`（待测 − 基准，Y 向上为正），修正双图 Y 轴配准偏置符号及双图自动识别默认跨层配对。
- 修复加载配方时未屏蔽控件信号导致新加载配方参数被旧控件值覆盖的问题；修复加载配方或导图后 `_refresh_auto_selection_combos` 清空配方已保存 `reference_contour_id` / `target_contour_id` 的问题。
- 取消冗余的生产模式锁定与默认密码弹窗，启动即处于完整功能模式；保留跨机 `.sha256` 配方校验、改参脏状态标记、防篡改配方导入拦截及 UTF-8 BOM 兼容。
- 修复 Mark1/Mark2 为 `Invalid`/`Error`/`Trial`/`NaN` 时 `Rz` 仍输出“通过”的问题；修复批量全失败时结果静默消失的问题。
- 修正非等比例像素下 `ellipse_metrics_um`（统一为二次型特征值分解）、卡尺圆/圆拟合、几何投影点与三点圆的物理坐标求解。
- 修复自动识别旋转矩形宽高交换未补 `+90°` 导致四边卡尺精测失败的问题；将整图 `GaussianBlur` + `Sobel` 提取到轮廓循环外预计算；修复 9 点回退后未更新亚像素采样步长 `step`。
- 修复旋转椭圆与旋转矩形环 `Roi.to_int_bounds` 外接框裁剪、`RegionCenter` 左上角 `(0,0)` 前景导致 `floodFill` 清空整个 ROI、运行中关闭窗口 5 秒假死、批量非矩阵文本翻页崩溃、报表像素尺寸截断与公式注入，以及 Inno Setup 卸载删除 `{app}` 与提权启动导致拖拽失效的问题。

## V2.6.5 调参对比与图像全屏

- 工程模式“更多”新增卡尺圆调参对比：冻结基准、叠加/并排、局部放大、点选卡尺联动灰度/梯度及实际筛点原因。
- 独立预览 Sigma、最小梯度及 RANSAC 参数；后台计算可取消过期请求，应用时检查源状态并使旧正式结果失效，不自动保存配方。
- “查看图像”独立窗口新增全屏按钮、F11 切换和 Esc 返回，支持标题栏最大化，保留原有缩放和平移。

## V2.6.4 深色主题

- 生产/工程模式旁新增外观按钮，支持浅色、深色、跟随系统，自动记忆并在下次启动时恢复。
- 深色配色与面型分析工具 V5.0.3 一致，适配主界面、子弹窗、结果表及诊断曲线。
- 保留原图、ROI 颜色、缩放位置与测量数据；Excel/CSV 报告及诊断曲线导出沿用原有配色。

## V2.6.3 批量 ROI 切换视图保持

- 修复批量导入后，放大查看时切换 ROI 导致画面恢复全图、位置跳动的问题。
- 同一批次图片的 ROI 切换复用当前预览；切换图片或重新导入时仍正常重置视图。
- 仅保留各 Mark / 图层的当前预览，避免重复读图，不缓存整批原图。

## V2.6.2 近似直线兼容性修复

- 修复 NumPy 2.5 移除二维 `np.cross` 后，近似直线 ROI 分析报错“Both input arrays must be (arrays of) 3-dimensional vectors”的问题。
- 同步修复几何工具中的直线交点与点到直线距离；计算结果与之前一致。

## V2.6.1 界面打磨与中文用户手册

- 统一下拉框、数值框、滚动条与复选框样式；禁用按钮、进度条 100% 文字与空结果表横向滚动条显示修复。
- 折叠分节改为整行可点、带箭头图标；去除分组框重复标题。
- 窄窗口（约 1120 px）下命令栏自适应收起次要控件，“更多”菜单补齐入口；缩放百分比与批量预览文字不再截断。
- 画布 ROI / 坐标轴 / 比例尺标注增加深色底衬，提升亮背景可读性。
- 新增 `docs/user-guide/` 中文用户手册，按功能分章，含实际界面截图与注意事项提示。

## V2.6.0 主页面驱动的简洁成像诊断

- 诊断入口改为读取当前 Mark / 当前批次上下层图像、主页面检测结果和已选轮廓的只读快照；原始亚像素点不重新检测或拟合。
- 一键使用已有圆心自动平移对齐，已知扫描方向可选择整数 90°/180°旋转；明确标注平移被消除、未知旋转不估计。
- 新页面移除重复导入、ROI 编辑、对应点及配准方法选择，主体为大图与三个联动诊断视图。
- 主工具栏直接显示“成像诊断”；多个轮廓时才显示比较对象选项，单对结果无需额外选择。
- 原正式量测算法、配方和 DX/DY 不变；只读快照、原始点一致性、批次选择及一键流程新增回归验证。

## V2.5.1 Diagnostics 入口修复

- 将实际的“更多”按钮加入工程模式图像工具栏；V2.5.0 仅构建了菜单对象，未呈现按钮。
- 在 1120×720、1366×768 和 1500×920 窗口验证按钮可见、菜单实际点击能打开独立 Diagnostics 窗口，计算期间仍禁用诊断操作。
- 原生产模式布局与量测算法不变。

## V2.5.0 SOMA Diagnostics / 成像诊断

- 新增工程模式独立 A/B 成像诊断工作区，保留原单图灰度剖面入口。
- 共用卡尺核心增加默认关闭的诊断采集，以及从 ROI 参考坐标映射到原生像素的可选采样坐标接口；原生产默认调用、峰选择和拟合口径不变。
- 支持无损整数直角旋转、独立对应点物理坐标刚性配准、独立特征区相位相关与纯平移 ECC 细化，以及仅用于形状的圆心对齐。
- 增加物理角度径向对应、相邻有效卡尺插值、缺失区断线、有效覆盖率、带符号/RMS/P-V/P95/最大差异与圆心/直径变化。
- 灰度/梯度显示原卡尺选峰与候选峰；多峰、非单调或端点不足时不报告 10–90% 宽度。
- 复用现有导出基础设施，新增不舍入的工程数据表接口；生产导出默认舍入与格式不变。
- 版本同步更新至 2.5.0；新增修改前 v2.4.8 数值基线、诊断 pytest 和真实 UI 后台分析/导出 QA 脚本。

## V2.4.8 统一椭圆圆度与长轴角度

- 所有圆形 ROI 使用最终有效轮廓点在标定物理坐标中补充椭圆拟合，圆度统一为 (长轴 - 短轴) / 2。
- 新增长轴与 X 轴的夹角，归一化为 [-90°, 90°)，图像 Y 轴向下，顺时针为正；理想圆无唯一长轴方向，角度留空。
- 修复自动卡尺圆精测缺少圆度的问题；单图、批量、手动和自动路径统一显示。
- 界面与 Excel/明细 CSV 只显示一个“椭圆圆度”列，并增加“长轴角度”列。
- 原有圆心、直径、RANSAC 和椭圆 ROI 圆度公式保持不变；历史 roundness_um 径向包络字段保留在内部结果，不作为椭圆圆度显示。

## V2.4.7 卡尺圆轮廓圆度

- 卡尺圆新增独立圆度：最终有效轮廓点经 X/Y 分别标定后，计算相对拟合中心的 Rmax - Rmin，单位 μm，不乘 2。
- 结果表、批量结果、Excel 识别明细及明细 CSV 贯通 roundness_um；不足 3 个有效点返回空值。
- 保留原有直径 PV、平均/最大直径、椭圆圆度、RANSAC 和配方兼容性。
- 新增 13 项测试，全量 155 项测试通过。

## V2.4.6 批量配对状态与图标规范

- 批量导入表保留原有简洁结构，并新增“配对”列：双图模式明确显示已配对组数或未配对数量；单图模式显示无需配对；状态统一显示就绪、未导入或需检查。
- 上下层数量不一致时继续禁止批量运行，并可直接从表格确认是哪一个 Mark 需要处理。
- 项目设计规则明确：功能图标必须简约、低对比、辅助文字理解；不得使用大面积黑色、拟物化或抢占按钮文字层级的图标。顶部命令继续保持 V2.2.4 的文字/简洁符号风格。

## V2.4.5 批量图像预览切换

- 批量模式下，画布工具栏会在当前 Mark 有两张以上图片时显示紧凑的上一张/下一张预览控件。
- 导入完成后即可逐张检查 ROI 是否覆盖目标，不必等到运行测量程序；切换只改变画布预览，不改动批量队列、ROI、Recipe 或既有结果。
- 双图模式按相同序号同步切换上/下层；控件显示各层当前序号和总数，导入数量不一致时可在运行前发现。

## V2.4.4 批量多文件夹与文件对话框记忆

- 批量导入新增“选择多个文件夹”：在专用目录树中可用 `Ctrl`/`Shift` 多选并追加多个文件夹的图像，继续复用既有递归、自然排序、去重和批量配对逻辑。
- 图像导入、批量图片、批量文件夹和报告导出分别记住本机上一次位置；重新打开时回到该目录，并预选上次单文件或在多文件夹窗口中保留上次文件夹列表。
- 对话框位置数据存放在用户本机应用数据目录，不写入 Recipe，不影响其他操作者或安装升级。

## V2.4.3 独立图像查看器与配方入口整理

- “查看图像”会打开可自由调整大小的独立只读查看器；单图显示一个画布，双图并排显示上下层画布，并保留当前 ROI、识别轮廓和几何标注。
- 查看器支持滚轮缩放、中键或空格拖动、适应窗口和 `1:1` 实际像素查看，不再使用会遮挡图像的局部放大镜。
- 最近文件移动到顶栏，并放在当前配方左侧；“配方管理”和“保存配方”收进当前配方菜单，减少顶栏重复操作入口。
- 修复切换单图/双图模式后，新导入下层图像可能被错误写入上层的状态同步问题。

## V2.4.2 直接图像缩放

- 移除局部放大镜，改用图像工作区自身的直接缩放，避免局部镜片遮挡 ROI、轮廓和标注。
- 工具栏增加 `1:1` 实际像素查看；缩放档位扩展至 800%。单图和双图均支持滚轮缩放、中键或空格拖动画布，以及一键恢复适应窗口。

## V2.4.1 图像查看与最近文件

- 新增可开关的局部放大镜：在全图视图上移动鼠标即可查看局部 3 倍放大，不改变缩放、ROI、诊断或量测结果；单图和双图画布均支持。
- 新增“最近文件”快速导入菜单：记录最近使用的上层/单图与下层文件，显示父文件夹和文件名；重启后仍可用，失效路径自动跳过，并可一键清除记录。
- 最近文件与拖放、常规导入共用同一导入链路，因此不会绕过旧结果失效、批量退出和图像来源追溯规则。

## V2.4.0 自动精测语义、椭圆轴与图像诊断

- 自动识别仍先进行全图候选搜索，但每个候选的精测现在遵循右侧当前 ROI 类型：卡尺圆使用卡尺圆；圆、圆环、椭圆、区域中心和稳健轮廓中心复用对应 ROI 的亚像素测量路径；矩形继续使用四边卡尺精测。
- 选择“椭圆区域（计算圆度）”后，自动孔阵列候选按椭圆拟合输出长轴、短轴、等效直径与椭圆圆度；椭圆圆度仍定义为 `(长轴 - 短轴) / 2`。
- 画布按拟合角度绘制椭圆轮廓，并叠加绿色长轴、青色短轴及物理长度，便于确认圆度结果对应的实际要素。
- “更多”中新增工程模式专用“图像诊断与边缘分析”：在图像上拖动剖面线即可查看原始灰度曲线、长度、最小/最大/平均灰度和 PV；不改变显示增强、ROI 或测量结果。
- 顶部命令恢复以文字和简洁符号为主的 V2.2.4 风格，去除较突出的系统图标；折叠栏继续采用简单方向箭头。

## V2.3.0 性能与孔阵列识别

- 性能改动 1：手动多 ROI 的通用亚像素边缘提取默认均匀限采样为最多 2,000 点，避免大 ROI 或高噪声图无限增加拟合、内存和 UI 绘制成本；RANSAC 和边缘扫描支持在内部循环响应取消。
- 非激活 ROI 默认只绘制识别中心和编号；需要完整拟合轮廓时可开启诊断显示，避免平移、缩放时为大量 ROI 重建复杂路径。
- 识别改动 2：自动孔阵列识别增加局部自适应阈值以适应照明不均；候选去重后保留。
- 自动识别的轮廓数、候选数与时间预算改为 Recipe 参数，默认分别为每个阈值 256、每张图 128 和 12 秒；不再在上下层汇总时静默只精测前 32 个候选，避免规则阵列被截半。

## V2.2.7

- 画布支持文件拖放导入；双图按目标画布选择层，复用单次导入的批量退出和旧结果清理逻辑。计算期间禁止拖入，损坏文件不清除现有数据。
- 发布脚本拒绝不受支持的 Python 版本或 32 位解释器，避免生成无法启动的安装包。
- Windows 发布环境锁定到已验证可打包启动的 PySide6 6.8.3。

- 修复亮环孔在圆形/椭圆 ROI 主区域分割失败或误取光晕外沿的问题：筛选完整闭合边界，亚像素精测后比较梯度强度，不混合内外边缘。
- 椭圆 ROI 使用与画布一致的旋转椭圆蒙版。
- 普通闭合 ROI 自动检查亮暗目标，不再受隐藏的卡尺方向极性影响。
- 新取边路径写入算法路径；椭圆长短轴、直径和圆度继续按物理尺寸显示及导出。
- 增加已知中心、长短轴的带光晕圆孔测试，覆盖极性、旋转蒙版、无目标失败及导出。

## V2.2.6

- Preserved the V2.2.4 command-bar layout and button styling after UI review.
- Added result-table multi-selection, batch copy, Engineering-only deletion and an explicit synchronized horizontal scrollbar.
- Show the compact cancel action only while a calculation is running and place it beside progress.

## V2.2.5

- Added consistent Ctrl/Shift multi-selection and TSV clipboard copy, including an optional header row, across all result tables.
- Restored an always-visible horizontal scrollbar rail, full-text column sizing, per-pixel scrolling and Shift-wheel support without replacing the existing table layout.
- Added Engineering-only context-menu deletion backed by stable row identities; Production mode remains read-only.
- Batch deletion now excludes complete runs and recomputes mean, 3σ, PV and export data; dependent overlay and geometry results are invalidated consistently.

## V2.2.4

- Preserve zoom and pan when ROI selection refreshes the same image.
- Snap measurement picks on detected circle and ellipse contours to their fitted centers.
- Add numbered on-canvas pick feedback and stricter circle/line role validation.
- Prevent center-distance, diameter and two-center coordinate tools from silently converting missed clicks into arbitrary points.

## V2.2.3

- Reworked manual ROI interaction into explicit select, move, resize, create and cancel states with fixed-screen-pixel hit targets and per-shape control handles.
- Added transaction-style ROI editing: drag previews no longer rewrite Recipe data continuously, release commits once by stable ROI ID, and Esc restores the original ROI.
- Constrained Circle, Annulus and Caliper Circle drawing to square bounds; added explicit feedback for undersized ROI drawing.
- Added middle-button and Space+left canvas panning while reserving right-click for ROI and geometry management menus.
- Added readable coordinate-system names, layer/method/rotation/origin/reference metadata, color-coded on-canvas axes and selection highlighting.
- Replaced coordinate-label's ambiguous combo box with a preview selector that rejects invalid or cross-layer coordinate systems and explains invalid references.
- Added deterministic 5 x 4 backlit 120 μm hole-array upper/lower images, ground truth, test Recipe and regeneration script under `sample_data/v2_2_3_hole_array/`.
- Added V2.2.3 Qt offscreen ROI interaction, coordinate selector and sample-ground-truth regression tests.

## V2.2.2

- Simplified manual ROI operation around the image canvas: dragging blank image space creates a new ROI, clicking an ROI selects it, and blank click or Esc clears selection.
- Moved ROI copy/delete and layer-level contour/ROI cleanup into the canvas context menu; removed duplicate add/copy/delete/source/apply/clear controls from the right panel.
- ROI and algorithm parameter edits now invalidate stale results immediately; the next analysis always uses the currently displayed parameters without a separate Apply step.
- Improved geometry interaction with selected-point progress, hover highlighting, Backspace undo, Esc cancel, three-point-circle preview, optional continuous measurement and on-canvas dimension labels.
- Moved geometry/measurement deletion to the image context menu and removed duplicate table-delete and global-clear buttons.
- Image source labels now include the parent folder and file name.
- Excel now exports full input-image measurement views for every run/layer, preserving aspect ratio and showing all ROI outlines plus green fitted contours instead of cropped Mark thumbnails.
- Added V2.2.2 ROI-state, source-display, annotated-export and geometry-interaction regression tests.

## V2.2.0

- Corrected minimum-enclosing-circle and robust-circle metrology to fit in calibrated physical coordinates, including non-square X/Y pixels; minimum-circle diameter is no longer confused with maximum Feret diameter.
- Added ROI-level failure records with stable ROI ID, layer, index, status and error; a bad ROI no longer removes successful contours, and Excel retains every failed ROI.
- Marked auto candidates whose precision refinement fails as diagnostic-only and excluded them from reference/target selection.
- Moved Auto Identify and Analyze ROI preview work to cancellable background threads with real progress and explicit failure feedback.
- Changed batch imports to lightweight path references loaded one image pair at a time, with large-count/data-size warnings.
- Added centralized stale-result invalidation for mode changes and locked both canvas and backend ROI edits in Production mode.
- Changed ROI parameter editing to an explicit Apply action, added context-sensitive controls, and added 20-step Engineering-mode ROI undo/redo.
- Added recovery job IDs and running/completed/archived history, table rebuild suppression, state-aware Run guidance, CSV export warnings, and a first-use default-password warning.
- Added V2.2 regression coverage for calibrated circles, ROI-level failures, production locks, stale-state invalidation, lazy batches and recovery lifecycle.

## V2.1.0

- Added unlimited manual ROIs per Mark/layer with stable IDs, numbered layer-local display labels, and add/copy/delete/switch controls.
- Migrated legacy `upper_roi/lower_roi` recipes to ROI lists while keeping compatibility properties and legacy fitting behavior.
- Changed manual analysis, background measurement, batch snapshots, geometry inputs, recognition details, and Excel exports to retain every ROI result.
- Kept reference/target contour selection as the only overlay pairing mechanism; invalidated selections are never silently rebound to another contour.
- Added canvas selection for ROI/fit contours, selected-ROI highlighting, and per-ROI result invalidation after edits.
- Added reference/target contour names and stable IDs to overlay summary exports while preserving ellipse roundness and quality fields per ROI.

## V2.0.0

- 产品名称升级为 **SOMA Vision Metrology**，加入 `See Once, Measure All` 与“视觉轮廓与对位量测平台”副标题；保留原 AppId、内部 EXE 名称和用户数据目录，支持从 V1.x 原位升级。
- 在 V1.9 单工作区中新增“轮廓测量”步骤，不拆分单图/双图和对位/尺寸界面；顶部“计算对位偏差”统一为“运行测量程序”，原“分析 ROI”继续保留。
- 新增点、直线、圆、最小外接圆、稳健外轮廓圆、交点、中点和投影点要素工具；已创建项目仅显示在画布与底部“尺寸结果”表，不占用右侧参数空间。
- 新增两圆心建轴、两点建轴、点原点加直线轴三种坐标系方式，支持 `-180°~180°` 附加旋转；计算在标定后的物理坐标中完成，X 向右、Y 向上、逆时针为正。
- 新增坐标标注、点点距离、圆心距、点线距离、直线角度、两线夹角和直径测量；坐标标注带引线显示在图像上并随配方保存。
- Recipe 新增可选 `geometry_program`，旧配方无该字段时加载为空程序；批量任务按相同程序逐次执行并保留尺寸结果。
- Excel 新增“尺寸结果”Sheet，导出要素、坐标系、坐标标注、尺寸数值、状态、质量、算法路径和错误信息。
- 通过全量 pytest、Qt 离屏启动和 V2 主界面渲染检查；发布包继续采用完整 Setup 与 SHA256 校验。

## V1.9.0

- 椭圆拟合新增经 X/Y 像素标定和拟合角度换算后的物理长轴、短轴、平均直径与圆度 `(长轴-短轴)/2`；原轴比评分语义保持不变。
- 识别明细和 Excel 增加“椭圆圆度(μm)”及公式说明，圆、卡尺圆和矩形结果不填充该字段。
- 批量任务新增每次识别结果、候选选择、文件名、质量状态和错误信息快照；移除重复保存的卡尺窗口/梯度数组并限制轮廓点数量。
- 识别明细新增批次选择器，支持按次数同步预览图像与轮廓，或在“全部”视图合并所有次数；失败次数同样保留。
- Excel“识别明细”输出全部批次数据；重复性表和最终有效均值的统计定义不变。
- 自动候选改为自适应行聚类后的左上到右下数字编号；双图上下层独立编号，候选质量排序和默认选择优先级保持不变。
- 兼容旧配方 `a/b/c` 候选选择，按旧检测排名映射到新内部标识，映射失败时明确提示并安全回退。
- 通过 76 项 pytest、四种窗口尺寸 Qt 离屏检查、打包后 EXE 冒烟启动、Setup 编译和 SHA256 一致性校验。

## V1.8.3

- 为无边框主窗口增加 Windows 原生 `WM_NCHITTEST` 命中处理，恢复四条边和四个角的自由拖动缩放及系统缩放光标。
- 缩放命中范围按 DPI 换算，并支持负数多显示器坐标；最大化和全屏时不返回缩放命中。
- 保留标题栏拖动、双击最大化、窗口控制按钮和 `1120 × 720` 安全最小尺寸。
- 新增八方向边缘/角落命中与最小尺寸自动回归测试。
- 将“无边框窗口必须完整替代原生窗口交互”加入软件设计 skill，作为后续桌面工具的发布门槛。
- 通过 68 项 pytest、四种窗口尺寸 Qt 渲染检查、实际 Windows 八方向原生命中验证，以及 Setup 安装/启动/卸载验证。

## V1.8.2

- 将手动与自动卡尺从持续显示的测量结果覆盖层改为按需显示的编辑辅助；只要生成识别结果，无论质量等级如何都会自动隐藏。
- 增加固定屏幕像素容差的命中检测；点击拟合圆、矩形、轮廓或中心十字只显示该特征卡尺，点击空白区域再次隐藏。
- 完全识别失败时继续显示手动卡尺；切换上下文或识别结果变化时清除旧选中状态，并保留手动 ROI 的原有编辑行为。
- 将边缘点诊断与卡尺可见性分离，有效点、红色剔除点、拟合轮廓、中心和质量信息可以独立查看。
- 增加专用黑灰光圈/靶标应用图标，覆盖 Qt 窗口、打包 EXE、Setup、开始菜单和桌面快捷方式。
- 不修改测量算法、质量门槛、Recipe 数据结构和导出字段。
- 通过 66 项 pytest、Qt 离屏测试、Setup 实际安装、安装后启动和卸载验证。

## V1.8.1

- Added a reproducible PyInstaller one-folder build that keeps application dependencies isolated while avoiding one-file startup extraction and antivirus friction.
- Added an Inno Setup installer with a stable AppId, Program Files installation, shortcuts, uninstall support, application shutdown during upgrade, and in-place full-installer upgrades.
- Added a release script that runs tests, generates Windows version metadata, builds the application, performs a packaged smoke launch, compiles Setup, and emits SHA256 update metadata.
- Kept recipes, runtime logs, recovery state, and measurement exports outside the installation directory so upgrades do not overwrite operator data.

## V1.8.0

- Split the former 5000-line UI module into focused component, builder, state, workflow, recipe-view, recipe-action, and worker modules.
- Kept `overlay_measure.ui_main.MainWindow`, existing widget imports, `main.py`, recipes, and measurement behavior backward compatible.
- Made worker-to-window signal delivery explicitly queued after the mixin split so all Qt UI updates remain on the GUI thread.
- Kept headless regression runs from invoking unsupported offscreen window capture while preserving production trace screenshots.

## V1.7.2

- Fixed the Analyze ROI button signal so Qt's unchecked-state argument can no longer silently disable user-facing result and error dialogs.
- Restored friendly ROI error translation with actionable guidance for missing edges, caliper failures, excessive residuals, and invalid ROI setup.
- Added immediate analyzing feedback, per-layer stage updates, partial-success warnings, explicit failure dialogs, button-state recovery, and runtime exception logging.

## V1.7.1

- Added Standard, Tolerant, and Ultra-Precise recognition-quality presets; Standard preserves the existing V1.7.0 thresholds.
- Kept the five underlying quality limits editable in engineering mode and marks a preset as adjusted when custom values differ.
- Separated gate validity from actual recognition quality, reporting excellent, standard, tolerant-only, or invalid quality independently of the selected gate.
- Added quality preset, actual quality grade, and detailed metrics to recognition details, overlay results, traceability data, and Excel exports.

## V1.7.0

- Changed three-point circle input to an initialization aid; the reported center and average diameter now come from coherent full-circumference caliper edges, RANSAC rejection, and robust geometric circle refinement.
- Added explicit inner-edge, outer-edge, and globally consistent strongest-edge selection so individual calipers no longer mix concentric boundaries.
- Added a per-caliper-ROI average/maximum diameter selector plus average, maximum Feret, minimum, PV, angular-coverage, and largest-gap statistics in measurement details and Excel exports; diameter choice does not alter the fitted center.
- Corrected the half-pixel mismatch between OpenCV pixel-center coordinates and Qt image rendering that made fitted outlines appear shifted toward the upper-left.
- Hid completed caliper search rings, windows, edge points, and rejected points by default; diagnostics remain available on demand and stay visible for invalid results.
- Changed solid circle and rectangle ROIs from all-edge collection to main-target segmentation followed by subpixel refinement of one connected contour.
- Tightened circle outlier rejection, added robust orthogonal-distance refinement, and made automatic model selection prefer a circle over a nearly circular ellipse.
- Added regression tests for concentric edge selection, noisy solid-ROI isolation, pixel-center rendering, and updated golden measurements.

## V1.6.1

- Added a configurable local recipe-library location in Recipe Manager, separate from the optional shared recipe directory.
- Added “copy, migrate, and switch”, “switch only”, and “restore default” workflows while retaining the original directory as a safety backup.
- Migrated recipe JSON files, SHA256 sidecars, favorites, recent-use history, and shared-directory configuration; conflicting recipes are retained under timestamped names.
- Added rollback behavior so a failed migration does not switch the active library and removes files created by the failed attempt.
- Persisted the selected local-library path in application settings outside the recipe directory, while retaining the existing environment-variable override.
- Locked local/shared directory changes and recipe import in production mode to prevent unapproved recipe publication.
- Added migration, conflict, rollback, persistence, and production-permission regression tests.

## V1.6.0

- Added production and engineering operation modes. The application starts in production mode; entering engineering mode requires a password, initially `admin123`, and authenticated engineers can change it from the product-information page.
- Locked ROI editing, algorithm parameters, diagnostic controls, product configuration, and recipe saving in production mode.
- Added SHA256 recipe sidecars and blocked production calculations when a recipe is unsealed, modified, unvalidated, or missing required production metadata.
- Added explicit `Pass`, `Fail`, `Invalid`, and `Error` result states so specification failures are no longer conflated with recognition failures or runtime exceptions.
- Added batch image pairing checks for missing layers, count mismatches, and accidental use of the same file as both upper and lower images.
- Added automatic measurement archives containing software version, operation mode, recipe hash, parameter snapshots, input-file hashes, per-run results, and a UI screenshot.
- Added rotating runtime logs, unfinished-task recovery, configurable calculation timeout, and cooperative cancellation.
- Added measurement ID, operation mode, recipe hash, and archive path to exported Excel traceability information.
- Added focused regression coverage for access control, recipe integrity, quality verdicts, batch pairing, traceability archives, and production preflight checks.

## V1.5.7

- Added a searchable quick recipe switcher in the frameless title bar, grouped by favorites, recent use, and all recipes.
- Added a managed local recipe library under the user's local application-data directory with validated, draft, and archived categories.
- Preserved direct JSON file loading with an explicit choice between one-time loading and importing a managed library copy.
- Added a recipe manager for filtering recipes, toggling favorites, opening the local library, and configuring an optional company shared recipe directory.
- Made recipe switching preserve imported single/batch images while replacing old ROIs and clearing stale measurement, auto-detection, and repeatability results after confirmation.
- Kept existing recipe JSON fields compatible and stored favorites, history, and shared-library settings in a separate library-state file.

## V1.5.6

- Refined the frameless window against the approved fused measurement-workstation mockup.
- Reduced the custom title bar to 46 px and limited it to product identity, version, recipe actions, and system window controls.
- Moved image import, display mode, reset, zoom, ROI analysis, overlay calculation, and export into a dedicated command bar.
- Added a direct zoom percentage selector while preserving wheel zoom, panning, and fit-to-window behavior.
- Rebalanced the image workspace and right configuration rail, reduced result-table minimum height, and retained a stable four-column result summary.
- Kept task state, current recipe, persistent progress, current stage, algorithm path, and cancellation visible in one non-jumping bottom status row.
- Removed remaining emoji button labels and aligned controls to a restrained neutral-blue industrial visual system.

## V1.5.5

- Reworked the desktop layout into a frameless, light industrial workspace based on the selected fused UI direction.
- Removed the redundant left workflow rail while keeping the numbered 1–5 configuration tabs on the right.
- Added a stable four-column result strip with responsive typography for compact window sizes.
- Consolidated task state, current recipe, live progress, current calculation stage, algorithm path, and cancellation in the bottom status bar.
- Fixed three-point circle creation so right/middle-button panning takes priority after two points without clearing the selected points.
- Ensured top-level single-image imports replace stale batch previews and switch the run back to single-measurement mode.
- Added a full measurement reset that clears imported images, batch lists, results, detections, automatic candidates, and every ROI while preserving reusable parameters.
- Added append-style batch import from multiple folders, direct folder import, optional recursive subfolder scanning, natural ordering, and duplicate-file skipping.
- Removed the redundant expected-repeat-count input; repeat counts now come directly from imported image lists.

## V1.5.4

- Moved single and batch overlay calculations to a `QThread` worker with real stage progress and cooperative cancellation.
- Added per-Mark/per-layer ROI source tracking (`recipe`, `manual`, or unset), source display, and explicit recipe-ROI confirmation before manual calculations.
- Made full-image auto recognition explicitly ignore every stored ROI and clear stale automatic candidates when switching workflows.
- Renamed the ROI fitting option to clarify that automatic model selection is not the full-image auto-recognition workflow.
- Added controls to clear the current ROI or all remaining recipe ROIs.
- Combined the web V1.5.3 display/export improvements with the main branch measurement service, non-square-pixel conversion, golden tests, and automatic-search truncation diagnostics.
- Preserved native image intensity ranges when display enhancement is off and retained failed batch runs in repeatability exports.

## V1.5.3

- Added Rx/Ry angle and material thickness compensation for overlay calculations.
- Added repeatability export rows with per-run results, mean, 3 sigma, and PV statistics.
- Added default export filenames based on the input image name plus `Misalignment_Result` and timestamp.
- Preserved Mark image aspect ratio in Excel exports.
- Added a UI display-enhancement switch, defaulting to raw grayscale display.
- Consolidated detection details, overlay results, and repeatability analysis into one result tab area.
- Added progress feedback and cancel support for Mark/batch overlay calculations.
- Restored algorithm-path traceability in the detection detail table and kept the status-bar popup.
- Removed duplicated top recipe/workflow hints and fixed recipe-name fallback after loading JSON.
- Changed final fit outlines and labels to high-contrast green instead of white.

## V1.5

- Added a service layer for manual ROI detection and Rz summary calculation, reducing UI coupling.
- Added golden-sample pytest coverage for manual ROI measurements, non-square pixel conversion, auto-detection reports, and Rz summaries.
- Added pytest project configuration and dependency constraints, plus a locked requirements file for reproducible production installs.
- Added a status-bar algorithm-path button that opens the actual measurement pipeline in a popup without occupying the main workspace.
- Added auto-detection truncation warnings for time, contour, and candidate limits.
- Improved physical unit conversion for non-square pixels, including radial statistics and rotated rectangle sizing.
- Removed redundant table section title labels to give more vertical space to measurement details and results.
- Added `start_overlay_measure.bat` as a clear Windows startup file while keeping `main.py` as the Python entry point.

## V1.4.2

- Replaced the repository root application with the package from `overlay_mark_measure_v1_4_2.zip`.
- Kept the previous repository version under `legacy/v1.0.5/`.
- Removed tracked `__pycache__` and PyCharm `.idea` files from the active project tree.
- Updated `README.md` to point to the current runnable entry point.
- Updated package metadata in `overlay_measure/__init__.py` to `1.4.2`.

## V1.0.5 / V1.1 lineage

- Previous repository root version before the V1.4.2 replacement.
- Retained as `legacy/v1.0.5/` for reference.
