# 智汇客服 Agent 离线版

一个可以离线运行的中文电商客服演示。问退款规则会返回资料出处，查物流会调用模拟订单工具，申请退款则要核对订单、金额和一次性凭证。每轮对话都能在页面查看六个处理阶段。

![智汇客服运行界面](preview.png)

## 快速运行

使用 Python 3.10 或更高版本，下载或克隆仓库后在项目根目录运行。只用 Python 标准库，不用安装依赖、准备模型或配置密钥。

```sh
python app.py
```

用浏览器打开 [本地客服页面](http://127.0.0.1:8011/)。Windows 可直接双击 `start_windows.cmd` 启动并打开浏览器。若默认端口被占用，改用 `python app.py --port 8021`，再打开对应端口。按 Ctrl+C 停止服务。

## 试用三分钟

| 在聊天框输入 | 预期结果 |
| --- | --- |
| 查物流 | 提示补充订单号，点击演示订单 DEMO-1001 后显示运输进度 |
| DEMO-1001 退款多久能到账 | 引用 R01 到账规则，无退款预览 |
| 不要退款，先查 DEMO-1001 物流 | 处理物流查询，撤销本会话已有的待确认预览 |
| 申请退款 DEMO-1002 | 显示折叠伞和 ¥59.00，可确认或取消模拟申请 |
| DEMO-1002 退款进度 | 若已确认，返回本会话的同一笔模拟记录编号 |
| 申请退款 DEMO-1003 | 定制商品不符合自助退款条件 |
| 优惠券能叠加吗 | 从本地知识库检索规则，附 C01 文档编号 |

每次新发普通消息都会令本会话的旧预览失效。若想体验不同路径，点击“新会话”切换到新的模拟用户空间。页面刷新会保留当前标签页的会话编号，已显示的气泡与确认按钮不会恢复。

## 实现思路

| 阶段 | 行为 |
| --- | --- |
| 意图识别 | 对中英文标点和大小写做规范化，结合否定、疑问、明确请求和演示单号分流 |
| 任务规划 | 生成含意图、单号、历史话题的计划。只读查询可沿用上次订单，申请退款必须明确给出订单号或按提示补充 |
| 规则校验 | 识别多单歧义、缺参和资格限制。确认时再次核对会话、订单、金额、有效期与凭证 |
| 工具路由 | 独立选择本地订单、物流、知识检索或模拟退款工具 |
| 业务执行 | 对资料做词法检索，或在 SQLite 事务中更新对话状态和模拟凭据 |
| 生成回复 | 输出中文答复、资料引用、六阶段处理轨迹和必要的交互按钮 |

- [engine.py](../engine.py) 中的 `Router.plan` 负责意图和上下文，`Agent.chat` 校验请求并开启事务，`Agent.execute` 执行计划并组织回复。
- [rules.json](../rules.json) 保存路由表达式、合成订单、预览有效期与上下文有效期。修改后重启服务。支持范围以这些规则为准，复杂歧义表达可能需要换一种问法。
- [retrieval.py](../retrieval.py) 先按 [知识库](../knowledge.json) 关键词筛选候选，再结合 BM25 和双字重合度两份排序。优先匹配更长的关键词，等长时用 RRF 融合排名。命中后直接引用原文，缺乏依据时提示更换问题。
- [app.py](../app.py) 仅监听本机回环地址，页面全部使用本地静态文件。默认数据库为 `runtime/state.sqlite3`，可用 `--db` 指定独立的演示库。

### 如何防止误提交

每个会话同一时间仅允许一份预览，默认 120 秒有效。服务端保存随机凭证的 SHA-256 摘要，原始凭证只随预览响应返回。确认或取消时需带上原会话、订单和凭证。只发送“确认”这类文字无法提交申请。

服务端用 `BEGIN IMMEDIATE` 将凭证核对、消费和记录写入放在同一 SQLite 事务中，另有会话与订单联合主键防止重复记录。并发确认只有一次成功。已有记录的订单再次申请会返回原编号。确认后无法用取消预览来删除已记录的模拟申请。

SQLite 保存订单上下文、待补充事项、最近知识话题、凭证摘要与模拟记录，不写入完整聊天文本。上下文默认 30 分钟失效，过期状态在后续请求时清理。模拟记录单独保留。

## 接口示例

| 请求 | 返回 |
| --- | --- |
| `GET /api/health` | 服务状态与本地演示标志 |
| `GET /api/orders` | 演示单号、商品、金额和状态 |
| `POST /api/chat` | 使用 UTF-8 JSON 发送普通消息或确认操作 |

启动服务后，可在另一终端运行以下 Python 代码。省略会话编号会创建新会话，后续请求请复用返回的编号。

```python
import json
from urllib.request import Request, urlopen

def chat(**fields):
    req = Request("http://127.0.0.1:8011/api/chat",
                  data=json.dumps(fields).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=5) as response:
        return json.load(response)

faq = chat(message="DEMO-1001 退款多久能到账")
print(faq["message"], faq["sources"], faq["trace"])

preview = chat(session_id=faq["session_id"], message="申请退款 DEMO-1002")
print(preview["message"])
if preview["requires_confirmation"]:
    action = "confirm_refund" if input("键入 YES 确认模拟申请，其他输入取消 ") == "YES" else "cancel_refund"
    result = chat(session_id=preview["session_id"], action=action,
                  order_id=preview["order_id"], confirmation_token=preview["confirmation_token"])
    print(result["status"], result["message"])
```

普通消息最多 800 字符，消息和确认操作不能一起提交。无效 JSON 或字段返回 HTTP 400。业务分支通过 `status` 区分，包含 `clarify`、`preview`、`confirmed`、`cancelled`、`recorded`、`invalid_confirmation`、`ineligible`、`not_found`、`no_evidence` 和 `ok`。

## 验证

```sh
python -m unittest discover -v
python verify_demo.py
```

单元测试使用临时数据库与内存 HTTP 请求，覆盖缺参补充、上下文恢复、否定句、来源引用、凭证绑定、过期、取消、金额变更和并发防重。独立验收脚本在本机临时端口启动服务，检查真实 HTTP 请求后自动关闭。

## 适用范围

本演示只包含合成订单和自编服务规则。对话规划采用可检查的规则，回答来自本地文本和模板。离线入口未接入外部模型、真实账户、支付接口或第三方物流。会话编号仅用于分隔模拟数据，不提供账户认证。请仅在本机体验，勿输入真实个人资料。
