# DLC FacialLab 本地便携版

## 使用方法

1. 将完整 ZIP 解压到本机文件夹，不要直接在 ZIP 预览窗口中运行。
2. 双击 `START_DLC_FacialLab.cmd`。
3. 等待浏览器自动打开 `http://127.0.0.1:8000`。
4. 上传 BORIS 标签和 DLC 坐标 CSV 后开始分析。
5. 使用 `OPEN_OUTPUTS.cmd` 打开结果目录。
6. 当天不再分析时，双击 `STOP_DLC_FacialLab.cmd`。

每台电脑独立运行，互不共享数据。默认结果保存在当前用户的“文档/DLC_FacialLab_Outputs”中。

训练完成并锁定一个 CTRL 模型后，实验组 BORIS 文件可以不上传。无标签模式会分析整段 DLC 视频：用户需填写视频开头用于 baseline correction 的秒数和真实 FPS。每个视频会独立归一化为 0（视频开始）到 1（视频结束），再按视频等权平均；CTRL 原始 BORIS 若包含 stroking 标签，图中会标出 stroking 开始和结束，实验组没有标签时不会伪造刺激时间点。由于没有真实标签，该模式不会输出 confusion matrix、ROC-AUC、accuracy 或标签显著性检验；重新上传 BORIS 后仍可使用原来的有标签测试流程。

## 重要说明

- 不需要安装 DeepLabCut、Anaconda 或 Python；运行环境已经包含在便携包中。
- 不要把程序放在只读位置或直接从共享网络盘运行。
- 首次启动会校正便携 Python 环境，可能比后续启动稍慢。
- 如果 8000 端口已被其他程序占用，启动器会自动尝试后续端口。
- 网页只绑定到本机 `127.0.0.1`，同一网络中的其他电脑不能访问。
- 关闭浏览器不会停止分析。需要停止后台服务时使用 `STOP_DLC_FacialLab.cmd`。

## 结果与交接

- 每个任务均有独立输出目录和 `task_status.json`。
- 完成后可从网页下载完整 ZIP，或直接复制输出目录。
- 模型和特征清单必须成套保存；应用历史模型时不要只复制 `.joblib` 文件。

## 故障排查

1. 双击 `STOP_DLC_FacialLab.cmd` 后重新启动。
2. 检查“文档/DLC_FacialLab_Outputs/_server_logs”中的当天日志。
3. 确认结果盘至少保留 10 GB 空间。
4. 将日志、报错文字和任务目录中的 `task_status.json` 一并交给维护人员。
