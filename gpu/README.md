# GPU 云端修复包

本目录可单独上传。作者选定的主模型为 **Qwen/Qwen3.5-9B**，4-bit NF4/bfloat16、LoRA r=16、group CE、最多 8 候选、3 个 hard negatives、1 epoch、lr=5e-5。文本两类注意力及 MLP 插入 LoRA，视觉编码器冻结；只使用本轮新 adapter。

本次统一上传包为 `../autodl_upload_qwen35_9b_r3.zip`，包含本目录和一套 `../weblinx_data`。按 `../AUTODL_UPLOAD.md` 上传、解压即可。默认数据根目录为本目录同级的 `weblinx_data`，命令建议显式传 `--data ../weblinx_data`。只保留梯度裁剪 10 的主配方。

## 准备

目标硬件为 RTX 5090 32GB，Linux、Python 3.11/3.12、CUDA 12.8+ PyTorch 构建及匹配 torchvision。先安装云镜像匹配的 torch/torchvision，再安装 `requirements.txt`。Transformers 5.18.0、PEFT 0.21.2、bitsandbytes 0.50.2 已固定；本机未执行 CUDA，这些配置仍需云端 preflight。

```bash
cd gpu
python -m pip install -r requirements.txt
```

用以下入口下载 Qwen3.5-9B 的固定 revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`，校验权重和 processor/template 文件，并生成 `model_source.json`。已有同版完整模型可联网核对内容：

```bash
python download_model.py --out /models/Qwen3.5-9B
# 若已经下载，改用此命令，与固定 revision 的远端文件逐件核对：
python download_model.py --out /models/Qwen3.5-9B --verify-existing
```

`--revision` 只能与 freeze.json 中的固定 commit 相同；其他模型或版本会被拒绝。实际内容指纹、库版本在每个阶段记录；后续命令保持相同的 `--model` 路径。

原始数据目录需含 `candidates/train.jsonl`、`candidates/valid.jsonl`、`csv/data_train.csv`、`csv/data_valid.csv`、官方 demonstrations 的 replay 和截图。可以上传正确的原始数据，或执行固定 revision、逐件摘要核验的下载：

```bash
python run_cloud.py download --variant clip10 --data /data/weblinx --model /models/Qwen3.5-9B --run-dir /results/qwen35_9b_clip10_r3
```

下载不凭 HTTP 状态或文件存在宣称成功。候选/CSV 还要匹配原始数据 SHA；网络或内容校验失败就停止，保留错误日志。P0 的 bbox/HTML 下载由本地包另行执行。

## 一个完整新运行

```bash
python run_cloud.py all --variant clip10 --data /data/weblinx --model /models/Qwen3.5-9B --run-dir /results/qwen35_9b_clip10_r3
```

`all` 依次执行环境检查、02 构建、preflight、03 训练、04 评分、Oracle；不自动下载数据。preflight 只用 train 的真实截图做一次前向/反向/优化器步骤，临时权重丢弃；训练再按原种子加载新的 LoRA。clip=1 已撤下，E28 为四项比较；选择原因见 `../GPU_SCOPE.md`。probe 只用于观测，不自动选择 checkpoint 或调参。

训练和评分均使用官方聊天模板 `enable_thinking=False`，在 assistant 非思考答案起点取 `logit(1)-logit(0)`。图像 patch=16、merge=2，64–512 图像 token 对应 65,536–524,288 像素；按实际 grid 验证。评分批次=2，组内训练仍最多八候选。超过 4096 token 直接停，不截断文本。详见 `../QWEN35_9B.md`。

阶段可以分开运行，例如：

```bash
python run_cloud.py build --variant clip10 --data /data/weblinx --model /models/Qwen3.5-9B --run-dir /results/qwen35_9b_clip10_r3
python run_cloud.py preflight --variant clip10 --data /data/weblinx --model /models/Qwen3.5-9B --run-dir /results/qwen35_9b_clip10_r3
python run_cloud.py train --variant clip10 --data /data/weblinx --model /models/Qwen3.5-9B --run-dir /results/qwen35_9b_clip10_r3
python run_cloud.py score --variant clip10 --data /data/weblinx --model /models/Qwen3.5-9B --run-dir /results/qwen35_9b_clip10_r3
python run_cloud.py oracle --variant clip10 --data /data/weblinx --model /models/Qwen3.5-9B --run-dir /results/qwen35_9b_clip10_r3
```

不要对同一目录重复执行已经执行过的阶段。失败日志或未完成阶段需要保留；使用新运行目录重新执行。训练中断暂不支持 checkpoint 续训，以免只加载 adapter 却遗漏 optimizer/scheduler/random state，误称等价续训。

## 关键验收

- 02 直接用 `replay.data[official turn].state.screenshot`，核对目标 UID 和动作类型。缺官方图、打不开图片或时点不一致立即停止；不按 UID Jaccard 推断截图。
- 02 不包含非官方元素步骤；不在池步骤不能训练 Oracle，数量另报。旧 1,278/1,202 不是新分母断言。
- 03 每一步 group 中一个正例记录；多正例 UID 的重复记录显式处理。梯度、loss 非有限或保存权重不完整即失败，不能跳过坏图改变训练总体。
- 04 只读本轮完整训练阶段的 adapter，保留全部已纳入步骤及候选记录，模型分必须有限。输出同时区分正向、负向和未检出；AUC 闸门通过不等于 MRR 优越。
- Oracle 用 target+最多 49 个负例；预算策略是 rank<=K 并列多取，二者不是同一协议。main 还原异常必须逐步解释为边界并列或重复目标记录，不能用“异常比例低于 5%”放行。
- Oracle 复用本次 04 的独立候选标量：输入是当前步骤上下文加一个候选，候选集改变不改变该候选的 prompt；本地重新计算池内融合标准化。无额外 GPU 评分，也不复用旧自然分数。
- 数据、代码、库环境或模型文件变化后不能混用完成标记。JSON、权重、截图、步骤键和上游 manifest 的指纹均需通过。

## 回传

每个运行目录回传完整 `data/`、`preflight/`、`train/`、`score/`、`oracle/`，以及日志。`train/` 包括 adapter 权重，因为本地导入会重新核对完成 manifest。不要只回传两个评分 JSON。

本地使用主包 `run.py import-gpu` 导入；导入后执行 E5/E23/E25/E28。在真实 CUDA 训练、评分和本地导入均成功以前，不把本包称为“GPU 实验已验收”，也不恢复旧收益结论。
