# 智汇客服 Agent

一个能查订单、追踪物流、引用售后政策并办理模拟退款的中文客服。Qwen3 从用户消息中预测结构化任务，LangGraph 编排六个处理阶段。订单、物流和退款工具可作为单独的 FastAPI 服务运行，SQLAlchemy 将会话与模拟账本写入 MySQL 或 SQLite。

![加载 Qwen3 LoRA 后的物流查询与六阶段轨迹](docs/service.png)

所有订单、训练模板和规则都是虚构的。确认操作只写入模拟申请记录。项目没有接通真实用户账号、物流供应商或支付网关。页面只适合在本机使用，请勿输入个人信息。

| 目的 | 入口 | 如何确认 |
| --- | --- | --- |
| 先体验交互 | [离线版](docs/offline.md) · `python app.py` | 访问本机 8011，使用标准库规则引擎 |
| 跑通工作流和数据库 | [FastAPI](zhihui/api.py) · 本机 8111 | `/api/health` 显示 LangGraph，默认 SQLite |
| 训练并替换规划模型 | [Qwen3 + LoRA](zhihui/train.py) | 加载适配器后显示 Qwen + LoRA |
| 独立部署业务服务 | [Compose](compose.yaml) | MySQL 持久化，工具通过内部 HTTP 调用 |

## 1. 先运行工作流

建议使用 Python 3.12，在仓库根目录创建并激活虚拟环境。Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1`，Linux 用 `source .venv/bin/activate`。

```sh
python -m venv .venv
# 激活虚拟环境后执行
python -m pip install -r requirements.txt
python -m uvicorn zhihui.api:create_app --factory --host 127.0.0.1 --port 8111
```

打开[聊天页面](http://127.0.0.1:8111/)或[接口文档](http://127.0.0.1:8111/docs)。没有设置 `QWEN_MODEL` 时，服务只运行规则、工作流及工具，启动时不下载权重。另开终端运行 `python -m zhihui.probe`，将通过 HTTP 创建一个新会话并提交一笔模拟申请。

| 输入 | 可以观察到的结果 |
| --- | --- |
| 查物流 → 退款多久到账 → DEMO-1001 | 缺失单号时先提问，插入政策问答后仍可继续查询物流 |
| 不要退款，先查 DEMO-1001 物流 | 否定语句优先，不创建退款预览 |
| 申请退款 DEMO-1002 | 展示折叠伞和 ¥59.00。点击确认，取得以 SIM 开头的模拟编号 |
| DEMO-1002 退款进度 | 查到本会话此前的申请，重复确认不会再写一条 |
| 申请退款 DEMO-1003 | 定制商品不符合条件 |
| DEMO-1001 和 DEMO-1002 都查一下 | 提醒一次指定一个单号 |

## 2. 从合成数据到 LoRA 适配器

[数据生成器](zhihui/data.py)提供订单、物流、退款、退款进度、政策问答、问候和澄清七类任务。它将固定的问法模板与单号、称呼、结尾组合成 10,000 行训练数据。另有七条不同措辞的留出题用于验证流程。行数不能代表客流规模或真实对话的多样性。

```sh
python -m zhihui.data
```

默认生成 `runtime/train.jsonl` 和 `runtime/holdout.jsonl`。自备已脱敏、获授权的数据时，每行以 UTF-8 保存一个对象，例如 `{"message":"快递到哪了","intent":"tracking"}`。标签见 [LABELS](zhihui/data.py)。先按原始会话与问法模板分组，再切分训练集和评测集，避免同一对话跨集合。模型读取消息的前 256 个字符。

### 在 CPU 上验证微调

首次运行需要下载模型，或将模型名换成含 tokenizer、配置和 safetensors 权重的本地目录。建议使用独立的 CPU 环境。已安装合适的 PyTorch 时可跳过第一行。

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-model.txt
python -m zhihui.train --model Qwen/Qwen3-0.6B --device cpu --steps 10 --threads 4 --output runtime/lora
```

默认每步处理一条样本，10 步只验证训练和保存路径。如果内存紧张，可加 `--last-layers 2` 只训练最后两个块的低秩矩阵。输出目录含适配器权重、配置和逐步记录损失、梯度范数及耗时的 `metrics.json`。重新运行时请为不同实验指定不同的输出目录。

### 本地复现实验

在 Python 3.12、PyTorch 2.8.0 CPU、Transformers 4.57.3 和 PEFT 0.18.0 下运行上面的 0.6B 命令，将步数改为 `--steps 42`。使用默认随机种子 42、秩 8、学习率 0.0002，更新 1,146,880 个参数。每步一条合成指令，本轮实际训练 42 条。保存并重新加载 LoRA 后，运行 `python -m zhihui.evaluate`，对同一组七条留出题分别关闭和开启适配器。

| 规划模型 | 命中 | 宏平均 F1 |
| --- | ---: | ---: |
| Qwen3-0.6B 基座 | 3 / 7 | 0.3571 |
| Qwen3-0.6B + LoRA | 6 / 7 | 0.8095 |

每类只有一道题，微调后仍漏判了优惠券政策问答。这里仅验证训练、加载和评估能否贯通，无法据此预测线上准确率或人工转接率。下方 8B 配置需要另行训练和评估。

### 在 CUDA 机器上训练 Qwen3-8B

先在独立环境安装与本机 CUDA 匹配的 PyTorch，然后安装下列依赖。按显存调整模型、秩、梯度累积和步数。以下设定使用 4 位 NF4、双重量化和梯度检查点，1250 次更新、每次累积 8 条，合计处理 10,000 条样本。

```sh
python -m pip install -r requirements-model.txt bitsandbytes
python -m zhihui.train --model Qwen/Qwen3-8B --device cuda --qlora --data runtime/train.jsonl --preflight
```

[本机预检](zhihui/preflight.py)不会加载或下载模型。它检查依赖、CUDA 可用性、可用显存及数据文件路径。若有错误，进程以状态码 1 退出，需先处理错误。根据模型名称估算，80 亿参数全部按 4 位存储约需 3.73 GiB。实际训练还要容纳未量化层、激活、梯度、优化器和运行时开销。预检通过后建议先在目标 GPU 上用少量步骤试跑。

```sh
python -m zhihui.train --model Qwen/Qwen3-8B --device cuda --qlora --rank 16 --steps 1250 --accumulate 8 --lr 0.0002 --data runtime/train.jsonl --checkpoint-every 50 --output runtime/qwen8b-qlora
```

去掉 `--qlora` 可使用非量化的 LoRA。另有 [Unsloth 路径](zhihui/train.py)，请在单独的 CUDA 环境先安装兼容的 `unsloth` 和 `bitsandbytes`，再安装 `requirements.txt` 并运行 `python -m pip check`。在上面的训练命令中追加 `--unsloth` 即可调用 `FastLanguageModel`。这个分支要求所有层参与，不能和 `--last-layers` 同用。

训练时将 [Jinja2 指令](zhihui/prompts/intent.jinja2)和用户消息传入 Qwen 的对话模板，关闭思考模式。固定 JSON 前缀后，模型学习任务代号、闭合字符和结束标记，提示部分的标签置为 -100。LoRA 更新注意力层的 `q_proj` 和 `v_proj`。推理只比较七个合法代号的下一词元分数，生成如 `{"task":"B"}` 的候选命令。订单号、金额和确认凭证始终由程序校验。

### 从中断处恢复训练

指定 `--checkpoint-every 50` 后，每完成 50 次 AdamW 更新及完成最后一步时，程序会原子替换输出目录的 `checkpoints/latest.safetensors`。只保留最近一个完整快照。中断后从最后保存的更新继续，未保存的批次会重算。默认不开启快照，原有训练和推理命令保持有效。

在上面的 8B 命令中追加 `--resume runtime/qwen8b-qlora/checkpoints/latest.safetensors`，保留相同的基座、数据和训练参数。**`--steps` 表示目标总步数**。例如中断时快照记录为 400，目标 1250，就再更新 850 步。若省略 `--checkpoint-every`，本次续训只导出最终适配器，期间不会刷新快照。

下面用小模型复现一次只跑 1 步，再恢复到第 3 步的实验。另一个目录用于保存连续跑完 3 步的对照组。三条命令中的模型标识可统一替换为相同的本地权重路径。

```sh
python -m zhihui.train --model Qwen/Qwen3-0.6B --device cpu --threads 2 --rank 4 --last-layers 2 --steps 1 --checkpoint-every 1 --output runtime/continue_test/split
python -m zhihui.train --model Qwen/Qwen3-0.6B --device cpu --threads 2 --rank 4 --last-layers 2 --steps 3 --checkpoint-every 2 --resume runtime/continue_test/split/checkpoints/latest.safetensors --output runtime/continue_test/resumed
python -m zhihui.train --model Qwen/Qwen3-0.6B --device cpu --threads 2 --rank 4 --last-layers 2 --steps 3 --output runtime/continue_test/continuous
```

本机的 CPU 对照实验中，两个最终适配器的 8 个张量、共 40,960 个可训练参数逐元素相等。两次训练的三步损失均为 0.42079、2.26955、0.28504，记录的梯度范数也一致。该实验只验证恢复行为。不同硬件、精度或 GPU 算子可能引入数值差异。

[快照实现](zhihui/checkpoint.py)将可训练参数、AdamW 一阶和二阶矩、步数、PyTorch 随机数状态和指标写入同目录的临时文件，刷新到磁盘后再替换前一份快照。恢复时核对训练样本顺序、基座、提示模板、训练参数、主要依赖版本及张量的名称、形状、类型和校验值。校验值只防意外损坏，请仅使用自己保存或来源可信的快照。加载过程不用 pickle。推理用的 `adapter_model.safetensors` 缺少优化器状态，无法直接续训。

安装模型依赖后运行 `python -m unittest discover -s tests -p test_checkpoint.py -v`，可离线检查恢复结果、数据与参数变化、损坏文件、写入失败及 GPU 环境不足等分支。

### 加载、评估与在线验证

先停止原服务，在同一终端设置基座和适配器。必须使用训练时的同一基座。Windows PowerShell 示例如下。

```powershell
$env:QWEN_MODEL="Qwen/Qwen3-0.6B"
$env:QWEN_ADAPTER="runtime/lora"
$env:QWEN_DEVICE="cpu"
```

Linux 用户可执行 `export QWEN_MODEL=Qwen/Qwen3-0.6B QWEN_ADAPTER=runtime/lora QWEN_DEVICE=cpu`。加载前面的 8B QLoRA 实验时，将各项替换为 `Qwen/Qwen3-8B`、`runtime/qwen8b-qlora`、`cuda`，另设 `QWEN_4BIT=1`。直接运行 Python 命令时读取的是进程环境变量。

```sh
python -m zhihui.evaluate
python -m zhihui.verify
python -m uvicorn zhihui.api:create_app --factory --host 127.0.0.1 --port 8111
```

- [评测](zhihui/evaluate.py)在相同的基座上分别关闭和启用适配器，在 `runtime/evaluation.json` 记录准确率、宏平均 F1、各意图 F1 和误判退款的次数。它只测模型候选，不计入规则修正。七条题只用于检查程序，公开效果需要独立且有代表性的评测集。
- 自备数据可用 `python -m zhihui.evaluate --train runtime/train.jsonl --data runtime/holdout.jsonl`。脚本检查消息文本的精确重合，仍需人工审查语义相近的问题。
- [验证](zhihui/verify.py)实际加载模型和适配器，经过 FastAPI 测试客户端验证任务代号、工具路由、引用和防重。默认使用临时 SQLite 数据库。若环境中指定外部地址，则会向该测试服务写入合成记录。
- 在线服务可用 `python -m zhihui.probe --require-adapter` 检查。页面右侧展示本轮处理轨迹，接口返回 `model_plan` 与最终的 `decision_source`。

## 3. MySQL 与独立工具服务

先停止本地 8111 服务。下列命令创建随机工具密钥和数据库口令，已存在的 `.env` 会保留。首次构建需联网。

```sh
python -m zhihui.configure
docker compose up --build -d
docker compose ps
python -m zhihui.probe --require-http-tools
```

[Compose](compose.yaml) 只将客服服务绑定到本机 8111。MySQL 8.4 和内部工具不映射主机端口。默认使用轻量镜像，若要同时验证模型，可先在主机完成 CPU 训练，把同一基座文件放进 `runtime/qwen`，将 [.env 示例](.env.example)对应的三个值在本地 `.env` 中改为下列内容。若终端中已设置同名变量，Compose 优先使用终端值，建议新开终端。

```dotenv
AGENT_TARGET=cpu
QWEN_MODEL=/app/runtime/qwen
QWEN_ADAPTER=/app/runtime/lora
```

再次执行 `docker compose up --build -d`，等待模型加载后运行 `python -m zhihui.probe --require-adapter --require-http-tools`。容器只读挂载 `runtime`，模型和数据不打入镜像。执行 `docker compose down` 停止服务并保留 MySQL 数据卷。已有数据卷的密码不会随 `.env` 自动更新。

| 环境变量 | 用途 |
| --- | --- |
| `DIALOGUE_URL` | 会话库，默认 `sqlite:///runtime/dialogue.db` |
| `STORE_URL` | 订单与模拟账本，默认 `sqlite:///runtime/commerce.db`。使用 SQLite 时两者必须分开 |
| `TOOLS_ENDPOINT`、`TOOLS_KEY` | 配置独立 HTTP 工具和内部鉴权。未指定地址则使用进程内工具 |
| `QWEN_DEVICE`、`QWEN_THREADS` | 推理设备和线程，默认为 auto 和 4 |

## 4. 六个处理阶段与写入边界

[Workflow](zhihui/workflow.py) 在持有数据库行锁前计算模型候选，再用 LangGraph 编排以下步骤。

1. **意图识别**。明确的拒绝、政策问答与补充单号优先。规则未命中时，模型可在候选分数达到 0.55 后选择只读操作或问候。这个阈值只用于演示，受限类别的归一化分数无法代表真实置信概率。
2. **任务规划**。[YAML](zhihui/flows.yaml) 配置工具、缺失参数和是否允许复用之前的订单。退款需要明确表达和单号，模型提出退款时仅要求澄清。
3. **规则校验**。多单、缺参和歧义进入澄清。暂停查询时可以先问政策，暂停的退款任务遇到中途问答会失效。
4. **工具路由**。通过 LangChain StructuredTool 调用[固定工具](zhihui/tools.py)。只有单独的确认操作才能进入 `refund.confirm`，模型不能指定函数名或金额。
5. **业务执行**。[模拟商城](zhihui/store.py)在事务内核对会话、单号、资格、金额与 120 秒一次性凭证。只保存凭证摘要。凭证消费和账本写入处于同一事务，数据库联合主键阻止同一会话对同一订单重复提交。
6. **生成回复**。服务返回经过校验的业务结果，政策答案直接引用[资料](knowledge.json)。[状态管理](zhihui/storage.py)记录会话槽位和轮次状态，不记录完整消息。30 分钟无活动后会话上下文失效。

跨服务调用使用独立事务。工具超时时，客服返回 HTTP 503 并回滚当前会话变更。工具端可能已提交，因此应先查询退款进度。模拟会话编号用于隔离数据，没有实现真实用户认证和商户授权。

## 5. 测试

本机集成测试使用两个独立的 FastAPI 进程、MySQL 8.4 和上面的 0.6B 适配器。先查物流并补充订单号，再申请模拟退款，第一次确认返回 `confirmed`，使用同一凭证重试返回 `invalid_confirmation`，最后查询进度返回 `recorded`。桌面和手机宽度均验证了对话与确认入口。

```sh
python -m unittest discover -v
python verify_demo.py
python -m unittest discover -s tests -v
```

第一、二条验证离线入口。第三条依赖 `requirements.txt`，覆盖接口校验、跨会话隔离、重启续接、凭证过期、金额变化、并发确认、工具异常和模型越权防护。[双服务测试](tests/test_http_services.py)在随机本机端口启动两个独立的 FastAPI 应用，通过真实 HTTP 测试物流查询、模拟退款、重复提交和进度查询，结束后关闭进程内服务。
