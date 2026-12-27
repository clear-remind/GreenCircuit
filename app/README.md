# GreenCircuit · 双 token IOI 本地推理

[直接查看实验回放](../docs/index.html)可下载 HTML 后用浏览器打开。回放使用预先保存的结果，无需显卡。要更换姓名、场景或赠送者并生成新答案，请运行本地版。两种方式都无需连接作者的电脑。

## Windows 快速启动

准备 64 位 Python 3.12（含 Tcl/Tk）、支持 CUDA 12.8 的 NVIDIA 驱动及可信的 GPT-2 small 权重。第一次安装需要联网。仓库不包含模型权重。

1. 将整个项目解压到可写目录。打开 app，双击 `choose_model.bat`。选“是”指定 OASR 导出的 GPT-2 small 基础权重 .pt 文件，选“否”指定标准 GPT-2 small 本地目录（含 config.json 和 model.safetensors 或 pytorch_model.bin）。不要选择子图掩码文件。
2. 双击 `setup.bat`。脚本在 .gc312 中安装 PyTorch 2.8.0 cu128 和项目依赖，并在 GPU 上用同一道题核对三档子图的参考预测。看到 PASS 后可关闭安装窗口。若失败，查看 setup-log.txt。分享日志前请隐去个人路径。
3. 双击 `start.bat`，浏览器将打开 http://127.0.0.1:8765/ 。进入“实时推理”，选好人物、场景和保留率，点击“运行本地模型”。首次请求会加载模型。使用完毕后在命令行按 Ctrl+C 停止服务并释放模型占用。

以后只需运行 start.bat。更换权重后请重新自检并重启。如果设置了 GPT2_DIR 环境变量，它会优先于选择器保存的 model-dir.txt 生效。两个配置都为空时会依次查找 models/gpt2_small_oasr_base_weights.pt 和 models/gpt2/。

## 如何解读

比较同一通路框架内的完整 GPT-2 small、直接掩码和矩阵路由子图。保留率指计算图的边数比例。直接掩码和路由子图共享同一张掩码，两个预测 token 一致时仍可能答错。可固定题目切换 25%、12.5% 和 6% 观察变化。

实时推理展示当前机器上的两步生成延迟和新增峰值显存。单题计时会波动，显存增量不含常驻权重。性能与能耗页使用已记录的基准测试数据。请勿将两者混合计算节能比例。

## 文件说明

- demo/ 为本地交互页面，需由 server.py 提供推理接口。
- experiment/ 包含任务样本、分词文件、参考预测、掩码与执行代码。
- verify_local.py 执行安装自检。requirements.txt 与 constraints.txt 定义依赖和版本约束。
- ../docs/ 为独立的静态展示页面。发布网页时仅选择该目录。
