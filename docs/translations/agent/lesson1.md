---
title: 第 1 课 · 工具调用与 Agent 循环
description: 两件商品需要多少运费？要先确认库存，再把单件重量换成总重量。沿着这个请求，我们会写出一个能自己决定何时停下的工具运行器。
date: '2026-12-30'
layout: article
tags: [Agent, Python, 工程实践]
---

<div class="reader-kicker">Agent Engineering / 01</div>

# 第 1 课　工具调用与 Agent 循环

[课程概览](index.md) · [参考实现](w1_starter/agent.py)

两件商品需要多少运费？要先确认库存，再把单件重量换成总重量。沿着这个请求，我们会写出一个能自己决定何时停下的工具运行器。

先从会议室查询认识协议，再用平方工具验证一次调用，最后回到购物场景。把纸分成两列，左边记模型提出的动作，右边记程序真正执行的函数。遇到参数错误时，左边会多一条请求，右边却没有新执行记录。这个差异正好可以用来检查步骤预算。

**一次调用的完整路径**　用户问题 → 模型给出工具名、参数和调用 ID → 程序检查权限及参数 → 工具返回观察 → 按原 ID 回填历史 → 模型回答或继续查询。后续请求必须能看到动作和结果，才能知道哪个数对应哪次查询。

本课练习组织参考 [Berkeley CS 61A](https://site.cs61a.org/articles/about-61a/)。本地脚本用于检验控制流程，不能据此估计真实模型选择工具的准确率。

## 1.1　工具契约与执行边界（55 分钟）

**学习目标**　能读写工具的 JSON Schema，区分模型给出的动作、程序校验和业务执行。能说明结构化输出可以解决哪些问题，以及哪些问题要由程序和工具处理。对应 Reading R1 的 Ring 1，查阅关键词用 R4。

LLM 擅长把「帮我看看 R07 会议室还有没有空位」转换成可执行意图。当前空位来自实时或模拟的库存数据，程序通过工具读取。通常，应用把工具名、用途说明、输入约束与当前会话一起交给模型。模型可以给出文本，也可以生成包含工具名和实参的结构化动作。编排器取得这条动作后，在本地注册表中查找对应函数，再决定是否向它传参。工具名因此必须同时能被模型理解、被应用精确查找。 [Claude 官方教程 Ring 1](https://platform.claude.com/docs/en/agents-and-tools/tool-use/build-a-tool-using-agent)

可以把这条链路接回已有的 Transformer 知识。推理仍在生成 token，API 把工具调用表示成独立的结构化块，程序可以按块类型读取名称和参数。在支持约束解码的接口中，解码器还可以限制哪些续写符合工具输入约束。工具 Schema 本身只有数据声明，Python 函数体留在客户端，直到编排器分派才开始执行。 [Claude Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)

下面是会议室查询的工具定义。外层的 `name` 和 `description` 帮助模型选工具，内层 `input_schema` 描述实参。

```json
{
  "name": "lookup_room",
  "description": "按房间编号查询当前空位数及楼层。",
  "input_schema": {
    "type": "object",
    "properties": {"room_id": {"type": "string"}},
    "required": ["room_id"],
    "additionalProperties": false
  }
}
```

`properties` 指出字段出现时应满足的约束，`required` 才要求字段出现。`additionalProperties: false` 拒绝拼错或额外的字段。`{"room_id":"R07"}` 通过结构校验，`{}` 缺必填字段，`{"room_id":7}` 类型不符，`{"room_id":"R07","floor":2}` 多传了字段。JSON 解析成功只说明格式合法。`{"room_id":"R99"}` 即使通过 Schema，也可能查不到房间。对空字符串同理，只有声明相应的内容约束或在业务层判断才会得到合适的结果。 [JSON Schema 官方指南 Object](https://json-schema.org/understanding-json-schema/reference/object)

| 校验阶段                      | 负责的问题                           | 会议室例子                   |
| ----------------------------- | ------------------------------------ | ---------------------------- |
| 公共注册表（registry）        | 这次运行允许执行什么                 | 查找已注册的 `lookup_room` |
| 输入契约（schema validation） | 这个工具接受怎样的参数               | `room_id` 必填且为字符串   |
| 业务逻辑（domain validation） | 参数指向的对象是否存在，规则是否允许 | 查找 R99 后发现房间不存在    |

本周的验证器只解释练习中定义的 Schema 关键词。比如，Python 的 `bool` 是 `int` 的子类，`isinstance(True, int)` 为真，若直接使用这项检查就会把 JSON 的 `true` 当成整数。练习把 `integer` 限制为解码后类型为 `int` 的值，拒绝 `True` 和 `3.0`。标准 JSON Schema 以数学值判定整数，允许 `3.0` 这样的整数值。这个差异在对接通用校验器时要明确。提供商的 Strict Tool Use 可约束参数形状，房间编号是否真实仍由数据或业务层确定。 [JSON Schema 数值类型](https://json-schema.org/understanding-json-schema/reference/numeric) · [Claude Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)

**推演练习**　先把上面四份输入各写出「是否允许分派、由哪层负责」。再假设用户只说「查会议室」，比较主动问房间号与先传空对象再等校验错误的轨迹。建议用 35 分钟学习讲义和示例，20 分钟自己推演并写出一份工具契约。

## 1.2　一次调用如何闭合（65 分钟） { #review-target }

**学习目标**　能手推从模型动作到下一次模型响应的完整过程，懂得保存消息历史、按调用 ID 回传成功与错误，并区分提供商协议和内部表示。对应 Reading R2，以及 R1 Ring 1 的响应处理部分。

一次 API 响应携带调用意图时，应用先保存这次模型响应，再执行工具并追加结果。下一次模型请求携带原问题、原动作和工具结果。模型可以据此给出答案或发起新调用。把模型视为消费历史的 `model(messages, tools)`，更容易理解它为什么能看到数据。应用发送了更新后的 `messages`，模型才能依据工具输出继续决策。

以下是会议室示例在内部表示中的一轮轨迹。`assistant` 动作和 `tool` 结果是历史中的两条消息。

```text
user       查 R07 有几个空位
assistant  tool_call(id="room-17", name="lookup_room", arguments={"room_id":"R07"})
tool       {"call_id":"room-17", "ok":true, "data":{"free_seats":4}}
assistant  answer(text="R07 还有 4 个空位。")
```

调用 ID 标识一次调用实例。同一个工具可以先后查询 R07、R09，名称相同，实参和调用 ID 各自独立。即使模型修正了同一个工具的参数，新的调用也使用新的 ID。只保存工具输出会丢失它所回答的动作，只按工具名匹配会在同名调用时串线。应原样保存调用记录，并让成功或失败的结果携带原 ID。用户缺房间号时，合理的首个动作是 `clarify`。若模型已经发出具有合法 ID 的缺参调用，运行器仍要把参数错误回给模型，由它再决定追问、修正调用或结束。

| 运行情况                     | 返回或终止方式                    | 工具函数是否进入         |
| ---------------------------- | --------------------------------- | ------------------------ |
| 名称未知或参数不符           | 向模型返回同 ID 的错误结果        | 否                       |
| 参数合法，工具查无房间       | 向模型返回同 ID 的业务失败        | 是                       |
| 参数合法，查询成功           | 向模型返回同 ID 的数据            | 是                       |
| 调用 ID 缺失或在本次运行重复 | 本地停止并记录 `protocol_error` | 否，针对有问题的那次动作 |

Claude Messages API 使用 `assistant` 消息中的 `tool_use.id` 表示调用。在紧随其后的 `user` 消息中放 `tool_result` block，令 `tool_use_id` 等于原值。客户端工具失败可用 `is_error: true`，并附能指导下一步的简短原因。一个响应里若有多个客户端调用，按文档把每个结果放进同一条紧接的结果消息，且结果 blocks 先于其中的文本。本周离线模型每次只产生一个动作。本地练习的 `role: "tool"` 和 `call_id` 是本地表示，对接 Claude 时逐项映射，原生响应中的 `assistant.content` 应完整回放。生产 API 的 `end_turn`、截断等 `stop_reason` 要各自解释，本周的 `answer` 和 `clarify` 是 Mock 动作类型。 [Claude Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)

同一例子在 Claude 的下一次请求中，`messages` 的末两条会是下面这样。前面的用户提问仍在数组中。

```json
[
  {"role":"assistant","content":[{"type":"tool_use","id":"room-17","name":"lookup_room","input":{"room_id":"R07"}}]},
  {"role":"user","content":[{"type":"tool_result","tool_use_id":"room-17","content":"{\"free_seats\":4}"}]}
]
```

**常见调试点**　模型说「我去查一下」的文本可能和工具请求同时出现，出现文本不能作为退出依据。收到合法 ID 和未知工具时，跳过执行并返回错误，保留原 ID。遇到无效 ID 时，编造一个 ID 会使结果无法对应原动作。

**推演练习**　给上面的 `room-17` 增加一个 `room-18`，逐次写下每次请求携带的历史。然后让 R07 的查询失败，自己写一条保留原 ID 的失败结果。建议用 40 分钟读讲义并跟踪消息，25 分钟手写成功与失败轨迹。

## 1.3　Agent 循环的控制权、反馈与终止（60 分钟）

**学习目标**　能解释固定工作流与模型驱动循环的适用条件，沿着反馈推演后续动作；能定义一个不会多跑一步的计数和停止策略。对应 Reading R1 的 Ring 2 和 R3 的 Workflows / Agents。

一个固定工作流可以编排「读房间号 → 查空位 → 查设备 → 汇总」，也可以在缺房间号时走程序写好的追问分支。只要分支和后续能力由代码规定，调用了 LLM 也仍然是固定工作流。模型驱动的 Agent 则把后续工具选择交给模型。比如「看看四楼有没有能投屏且还有位的会议室」可以先找候选房间，逐个查余量，必要时再查设备，实际步数取决于工具返回值。模型选择行动，程序规定可以执行的范围、验证规则和终止条件。已知路径简单、需要可预测延迟和行为时，固定工作流通常更容易验证。模型驱动路线增加灵活性，也增加延迟、调用成本和分支组合。 [Anthropic Building effective agents](https://www.anthropic.com/research/building-effective-agents)

把循环看成一个状态转换过程。请求前的状态至少包含有序历史、允许的工具、已使用的步数及本次运行见过的调用 ID。追加工具结果后，下一轮看到的状态发生变化。比如第一轮只返回某房间还有两个座位，第二轮可能决定换房，或根据用户要求直接回答。模型拿到错误时也有机会修正参数，但每次错误反馈同样占用已经发生的模型步骤。

```text
请求模型 → 收到并保存动作
             ├─ answer / clarify → 返回用户文本，结束本次运行
             ├─ 调用 ID 无效      → protocol_error，停止
             └─ tool_call        → 校验 → 执行或生成错误 → 追加对应结果
                                                     ├─ 还有预算 → 请求模型
                                                     └─ 预算已用完 → step_limit
```

**计步约定**　本周一个模型响应记一步，含纯文本、追问、非法参数或错误动作。一次模型响应最多携带一个工具动作。第 4 步若是工具动作，仍按契约处理，合法 ID 对应的成功或失败结果照常保存，随后停止。因此最多请求模型 4 次、最多执行工具 4 次。第 4 步若已经回答或追问，保留正常终态。常见的一次调用后回答是 2 步，两次调用后回答是 3 步。明确把停止检查放在第 5 次请求之前，可以避免再请模型「最后总结一次」导致超额。

追问以用户可见文本结束当前运行。如果要处理用户的下一条回答，应启动新的处理过程并提供需要的对话上下文。本周验收到生成追问为止。固定响应可检查运行器是否保存历史、分派正确函数并遵守终止规则。真实模型能否选对工具、会不会在缺参时追问，是另一项需要真实模型样本才能衡量的能力。

**推演练习**　写出一个 3 步完成的轨迹，再写一个第 4 步仍在调用的轨迹。分别列出模型请求数、工具实际进入次数、末条消息和状态。建议用 35 分钟学习讲义，25 分钟在纸上推演并对比两种控制流。

## 1.4　延伸阅读

三份必读合计 **90 分钟**。每份用指定的核对任务读源材料，已经在讲义练过的定义可以快速浏览。链接于 2026 年 12 月 9 日核验。

| 资料                                                                  | 指定阅读范围和阅读重点                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 时间                                |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------- |
| **R1 必读** · Claude 官方教程 *Build a tool-using agent*     | Python 标签页的 **Ring 1: Single tool, single turn** 和 **Ring 2: The agentic loop**。圈出工具定义、实际执行点、两次请求共有的字段。比较 Ring 2 如何保留不断增长的 `messages`，浏览到 `final_text` 即可。 [教程直达](https://platform.claude.com/docs/en/agents-and-tools/tool-use/build-a-tool-using-agent#ring-1-single-tool-single-turn)                                                                                                                           | 35 分钟，Ring 1 约 20，Ring 2 约 15 |
| **R2 必读** · Claude 官方文档 *Handle tool calls*            | 读 **Handling results from client tools** 的客户端消息顺序及错误排布示例，接着读 **Handling errors with is_error**。对照一条正确与一条错误消息，指出 role、block 类型、ID、相邻顺序。跳过 server tools 和其它 API 的例子。 [文档直达](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls#handling-results-from-client-tools)                                                                                                                 | 25 分钟                             |
| **R3 必读** · Anthropic 工程文章 *Building effective agents* | 读 **What are agents?**，再读 **Building blocks, workflows, and agents** 中的 *The augmented LLM*、*Workflow: Routing*、*Agents*。用库存及运费需求举一个规则能完全决定路径的例子，再举一个依赖环境反馈决定下一步的例子。其它工作流模式了解标题即可。 [架构定义](https://www.anthropic.com/research/building-effective-agents#what-are-agents) · [构建模块与架构](https://www.anthropic.com/research/building-effective-agents#building-blocks-workflows-and-agents) | 30 分钟                             |
| **R4 选读** · JSON Schema 官方指南 *Object*                  | 读 **Properties**、**Additional Properties**、**Required Properties**。对照 Lab 测试，找出哪个关键词决定字段可以缺省、哪个决定额外字段是否可用。 [Object 指南](https://json-schema.org/understanding-json-schema/reference/object#required-properties)                                                                                                                                                                                                              | 10–15 分钟，不计入核心时间         |

## 1.5　讨论

用 **30 分钟**独立写下推演过程，或口述给同伴。把每道题的判断依据写到具体字段、状态或消息位置。

1. **从 Schema 到执行（7 分钟）**　某个 `lookup_room` 使用第 1 讲的 Schema，注册表里只有它。模型依次提交 `{"room_id":"R99"}`、`{"room_id":false}`、`{"floor":2}`。数据中没有 R99。分别判断是否进入工具函数、错误应来自哪一层。假设用户最初没有提供房间号，解释模型直接追问和模型先产生第三种调用时，用户与运行器各会看到什么。**提示**　对照对象存在性、必填字段和类型检查。
2. **追踪配对与消息顺序（8 分钟）**　模型第一次调用 `lookup_room(id="c1", room_id="R07")` 得到空位 4，第二次调用 `lookup_room(id="c2", room_id="R09")` 得到空位 0。某实现只保存了第一次的工具结果，在第二次回传时又写成 `tool_use_id: "c1"`。画出第一次回传后的下一次请求，以及第二次回传后的下一次请求。指出 Claude 协议下原实现各缺什么，说明 `name` 为什么不能消除歧义。**提示**　写出每个消息的 role 和 block 类型。
3. **谁决定下一步（7 分钟）**　设计甲用代码先查库存，只有库存满足数量才计算运费；设计乙每步由模型读取历史后选择工具或输出文本。对照「固定规则的批量报价」和「支持查库存、估运费、组合提问的聊天入口」，讨论哪种设计更容易分别满足两种需求，给出一个可观察的代价和一个测试。**提示**　定位控制权，再说调用次数与路径变化。
4. **第四步的边界（8 分钟）**　前三个动作分别是合法调用、带合法 ID 的未知工具、合法调用。第四步考虑两个版本，模型直接回答，或使用新 ID 再发一个合法调用。分别写出实际工具执行数、最后一条历史消息的 role、最终状态与模型调用数。若把第四步的 ID 改成第一次用过的 ID，再推演一次。**提示**　分开统计模型响应与实际进入工具函数。

## 1.6　实验

### 用平方工具闭合一轮调用（60 分钟）

从用户问「3 的平方是多少」出发，收到模型动作，调用本地 `square`，把 `9` 连同原调用 ID 交回模型。只修改 [agent.py](w1_starter/agent.py)。平方函数和它的注册表由 [test_lab.py](w1_starter/test_lab.py) 提供。[mock_model.py](w1_starter/mock_model.py) 会顺序发出固定响应，并在 `after_result` 出现时核对模型调用前的最后一条消息。

在 `w1_starter` 目录中运行以下命令。先运行参考实现作为基准，再在练习副本里分别重写输入校验、调用分派和主循环。每完成一个函数就重跑相应测试。

```bash
cd w1_starter
python3 -B -m unittest -v test_lab
```

### 输入输出契约

模型动作有三种。`answer` 与 `clarify` 都携带 `text`。`tool_call` 携带 `id`、`name`、`arguments`。注册表的每个条目有 description、schema 和 handler。`tool_definitions` 只把前两者和工具名传给模型。模型返回 JSON 对象。工具动作的 `name` 为字符串，`arguments` 可以是任一 JSON 值，由输入校验决定是否通过。可用的动作类型与文本字段由 Mock 提供，Homework 另外检查调用 ID。

```python
# 学员补齐这三个接口。模型和注册表从外部传入。
def validate_input(schema: JsonObject, arguments: object) -> str | None: ...
def execute_call(call: JsonObject, registry: Registry) -> tuple[JsonObject, bool]: ...
def run_agent(question: str, model: Model, registry: Registry, *, max_steps: int = 4) -> JsonObject: ...
```

| 输入                                                                         | 对应输出                                                                                                   |
| ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `{"type":"tool_call","id":"square-1","name":"square","arguments":{"n":3}}` | `({"call_id":"square-1","ok":True,"data":{"value":9}}, True)`                                            |
| 同一动作传 `{"n":"3"}`                                                     | `({"call_id":"square-1","ok":False,"error":{"code":"INVALID_ARGUMENTS","message":"n 应为整数"}}, False)` |
| 工具名为 `missing`，其余同第一行                                           | 同 ID 的错误，`error.code` 为 `UNKNOWN_TOOL`，消息包含 `missing`，执行标记为 `False`               |

`ok` 表示取到业务数据，元组中的布尔值记录 handler 是否实际进入。错误消息可用自己的简短措辞。非对象输入的错误包含 `arguments`，字段错误包含相关字段名。一次调用若有多个参数问题，只需返回一条。

初始消息为 `{"role":"user","content":question}`。每次收到的动作完整加入 `{"role":"assistant","content":action}`。工具结果紧跟其后，作为 `{"role":"tool","content":result}`。`run_agent` 返回以下五项。

| 字段                  | 含义                                                                         |
| --------------------- | ---------------------------------------------------------------------------- |
| `status`            | `answer`、`clarify`、`step_limit` 或 `protocol_error`                |
| `text`              | 用户可见文本。`answer`、`clarify` 保留动作原文。运行器停止时提供简短提示 |
| `steps`             | 已消费的模型响应数，从 1 开始计首次响应                                      |
| `messages`          | 从原问题开始的有序历史，包含已收到的动作和已追加的结果                       |
| `executed_call_ids` | 按执行顺序记录实际进入 handler 的调用 ID                                     |

### 操作步骤与验收

1. **15 分钟，完成 `validate_input`。** 输入先检查是否为对象，再检查 `required`、`additionalProperties: false`、已有字段的 `string` 或 `integer` 类型。关键词以配套测试中的扁平对象 Schema 为准，整数采用第 1 讲的本地约定。合法时返回 `None`。
2. **15 分钟，完成 `execute_call`。** 先在注册表查名称，找到后检查实参。检查通过才调用 handler。按输入输出表组装同 ID 的结果，用 `Mock.assert_not_called()` 确认坏参数未执行。
3. **30 分钟，完成 `run_agent` 的基本循环。** 先让直接回答测试通过。再让 Mock 出一次 `tool_call`，检查测试中的 `after_result`。把调用和结果放入历史后再次请求模型。Lab 的验收集中在直接回答与一轮往返，保留 `max_steps` 参数供后续加固。

**通过标准**　`test_lab` 的 4 个测试方法全部通过。直接回答消耗 1 步、执行 0 次。一次平方调用后回答消耗 2 步、执行 1 次。未知工具及各类坏参数都返回同 ID 的错误，实际执行数为 0。

## 1.7　作业

用 **90 分钟**扩展同一个 [agent.py](w1_starter/agent.py)。提交修改后的文件，通过 Lab 回归测试和 [Homework 测试](w1_starter/test_homework.py)。

### H1　区分输入错误与工具失败（40 分钟）

扩展 `validate_input(schema, arguments) -> str | None` 和 `execute_call(call, registry) -> tuple[JsonObject, bool]`。样例工具 `check_items` 接受 `quantity` 和 `size`，前者为整数且 `minimum: 1`，后者应在 `enum: ["small", "large"]` 之内。通用验证器根据注册信息解释 `minimum` 和 `enum`，也应兼容未声明这些关键字的 Lab 工具。保留原来的错误码与短消息。handler 抛出参考实现中的 `ToolFailure(code, message)` 时，保留该错误码和消息并返回同 ID 的错误，将 `executed` 记为 `True`。一般 Python 程序错误可直接暴露，便于定位实现问题。

| 输入或工具行为                                                      | 预期                                                           |
| ------------------------------------------------------------------- | -------------------------------------------------------------- |
| `quantity=0, size="small"`                                        | `INVALID_ARGUMENTS`，消息含 `quantity`，`executed=False` |
| `quantity=1, size="medium"`                                       | `INVALID_ARGUMENTS`，消息含 `size`，`executed=False`     |
| `quantity=1, size="small"`                                        | handler 收到原参数，成功结果带原 ID，`executed=True`         |
| 参数合法，handler 抛出 `ToolFailure("UNAVAILABLE", "该尺寸缺货")` | `ok=false`，错误原样回传，`executed=True`                  |

```bash
python3 -B -m unittest -v test_lab test_homework.HomeworkValidationTests
```

**通过标准**　H1 的 2 个测试方法与 Lab 全部通过。测试用 spy 区分拒绝执行和执行后失败，另覆盖本地整数规则下的 `1.0`。

### H2　加固循环、错误恢复与停止条件（50 分钟）

扩展 `run_agent(question, model, registry, *, max_steps=4)`，按 Lecture 的计步约定处理多轮。`max_steps` 应为 1 至 4 的 Python 整数，非法值在请求模型前抛出 `ValueError`。收到 `clarify` 立即返回这些用户可见文本。收到有合法 ID 的工具动作后，无论工具层成功、拒绝或业务失败，都把结果加入历史，预算允许时继续请求模型。工具调用 ID 在一次运行内必须是非空、非纯空白字符串且唯一，错误参数的调用也会占用该 ID。遇到缺失、非字符串、空白或重复 ID，记录当前原始动作并结束为 `protocol_error`，不分派这次调用，也不追加无法配对的结果。

| 模型响应顺序                                      | 预期                                                                  |
| ------------------------------------------------- | --------------------------------------------------------------------- |
| `bad-1` 数量为 0 → `good-1` 实参有效 → 回答 | 3 步，`answer`，回传两个结果，实际执行 ID 只有 `good-1`           |
| 两次请求使用相同 ID                               | 第 2 步 `protocol_error`，只执行第 1 个有效动作，只产生一条工具结果 |
| 连续发四次合法调用，脚本还备有第五条响应          | 4 步，`step_limit`，最后仍保留第 4 次的工具结果，第 5 条响应未消费  |
| 第 4 步收到 `answer`                            | 4 步，状态为 `answer`                                               |

```bash
python3 -B -m unittest -v test_lab test_homework
```

**通过标准**　Homework 的 9 个测试方法与 Lab 全部通过。修正参数前模型确实收到错误结果，第四步的两种终态都正确。额外检查 `max_steps=2` 的运行，模型第二次仍请求工具时应保留该次结果并结束。

## 1.8　综合项目

### Project Overview

**A1 双工具助手（180 分钟）**。商品咨询入口接收查库存、估运费及组合问题。助手判断是否要直接答、追问或调用工具。组合问题可能要先查数量和单件重量，才能根据总重算运费。实现复用 Lab/HW 的注册表、验证、分派、ID、反馈和预算，在离线可重放的场景中验收。

### Requirements

用 [shop.py](w1_starter/shop.py) 的本地常量作为数据源，以表中的参数契约创建 JSON Schema。两个 Schema 都是扁平对象，表内参数均必填，拒绝额外字段。工具只读数据，结果可 JSON 序列化。

| 工具               | 参数与返回                                                                                                             | 规则与样例                                                                                                                                                                                                            |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `get_inventory`  | `sku: string` → `sku`、`stock`、`unit_weight_g`                                                               | A100 → `{"sku":"A100","stock":5,"unit_weight_g":750}`。B200 合法且库存是 0。未知 SKU 抛出 `ToolFailure("SKU_NOT_FOUND", message)`                                                                                |
| `quote_shipping` | `destination: string`，取 `local` 或 `remote`。`weight_g: integer`，最小为 1。返回 `currency` 与 `fee_fen` | 首个 500 克计基础运费，`local` 600 分、`remote` 1000 分。每多一个 500 克区间加 200 分，未满按一个区间计。`local` 500 克为 600 分，501 克为 800 分。`remote` 1500 克返回 `{"currency":"CNY","fee_fen":1400}` |

业务场景允许直接回答、缺字段时追问、一次调用、依赖反馈的两次调用，以及库存不足时只返回库存。组合样例「A100 有两件的话，发往 remote 多少钱？」先得到库存 5 和单重 750 克，第二次调用传入 1500 克，结论为 14 元。平行的 B200 样例依据库存为 0 返回无法报价。工具选择由传入的模型动作决定。固定脚本按场景给出动作，并检查关键结果已经进入历史。

使用已有运行器处理未知工具、参数错误、业务失败和 ID 错误。验收默认最多 4 步。课堂范围使用本地 CLI 和 Mock，结束于当次运行。**选做**　完成核心验收后，可接一次真实模型的只读演示并标明来源，对照 Mock 轨迹记录一次选工具或参数差异。

### Implementation

```text
w1_starter/
├── agent.py           # Lab 与 Homework 的运行器和协议
├── mock_model.py      # 给定的固定响应模型
├── shop.py            # 两个工具、数据和注册表
├── replay.py          # 场景运行、记录与 CLI
├── cases.json         # 给定的可重复输入
├── test_lab.py
├── test_homework.py
├── test_project.py
└── traces.jsonl       # 由完成后的项目生成
```

```python
# shop.py
def get_inventory(sku: str) -> JsonObject: ...
def quote_shipping(destination: str, weight_g: int) -> JsonObject: ...
def make_registry() -> dict[str, ToolSpec]: ...

# replay.py
def replay_case(case: JsonObject) -> JsonObject: ...
```

1. **45 分钟，实现并注册两个工具。** 先核对返回键、货币单位和 500/501 克边界。使用现有分派接口接入函数，运行项目的业务边界用例。
2. **60 分钟，接入场景与重放。** `replay_case` 从单个 case 读取 `id`、`question`、`script`，构造新的 `ScriptedModel` 和工具注册表，运行一次 `run_agent`。返回记录包含 `case`（场景 ID）、`question`、`script`、`model_source`（`"mock"`）、`tool_source`（`"local_mock"`）、`model_calls`（Mock 的请求计数）、`run`（完整运行结果）。每次重放从全新状态开始。给定的 CLI 能把每条记录写为一行 JSON，再从记录的输入重新运行并比较整条记录。
3. **75 分钟，验收并复盘。** 运行全套测试并生成 JSONL，手查 `two_step` 和 `step_limit` 的消息顺序、执行 ID 与计步。用 5–10 行写一份项目复盘，选一条失败轨迹说明为什么会停、怎样检查 handler 是否进入，并说明 Mock 的证据范围。

### Evaluation

配套 [场景输入](w1_starter/cases.json) 和 [项目测试](w1_starter/test_project.py) 已给出。以下「执行」指真正进入 handler。含错误的两条场景仍会各回传一条工具结果。

| 场景             | 可观察结果                                         | 步数 / 实际执行次数 |
| ---------------- | -------------------------------------------------- | ------------------- |
| `direct`       | `answer`，说明助手能力                           | 1 / 0               |
| `clarify`      | `clarify`，追问 SKU                              | 1 / 0               |
| `inventory`    | `answer`，A100 库存 5                            | 2 / 1               |
| `shipping`     | `answer`，`local` 500 克为 600 分              | 2 / 1               |
| `two_step`     | 先 `inv-1` 后 `ship-1`，运费 1400 分           | 3 / 2               |
| `unknown_tool` | `UNKNOWN_TOOL` 同 ID 回传，随后结束为 `answer` | 2 / 0               |
| `bad_args`     | `INVALID_ARGUMENTS` 同 ID 回传，随后 `clarify` | 2 / 0               |
| `step_limit`   | 第 4 个结果已保存，未消费第 5 个模型动作           | 4 / 4               |
| `out_of_stock` | B200 库存为 0，未调用运费工具                      | 2 / 1               |

```bash
python3 -B -m unittest -v test_project.ProjectTests.test_business_and_shipping_edges
python3 -B -m unittest -v
python3 -B replay.py --output traces.jsonl
python3 -B replay.py --replay traces.jsonl
```

**验收门槛**　全套 16 个测试方法通过。`traces.jsonl` 至少有 6 条可重放记录，使用给定测试集应生成上表的 9 条。每条都标明模型与工具的模拟来源。所有具有合法 ID 的场景中，每个调用动作之后紧随一条同 ID 的结果。未知工具和参数错误的实际执行数为 0。重放比较需要通过，篡改一条记录时 CLI 应报出不一致及行号。

**交付物**　完成后的 Python 代码、测试运行结果、`traces.jsonl`、5–10 行项目复盘。演示 `two_step` 时指出第二个动作之前的库存结果，再演示 `step_limit` 并核对 `model_calls`。

| 评分项                                   | 分值 |
| ---------------------------------------- | ---: |
| 正常路径、追问和两步依赖达到预期         |   30 |
| 工具契约与错误分层正确，非法动作未执行   |   25 |
| 历史顺序、ID 配对和四步上限正确          |   25 |
| 记录可重放、来源明确，复盘有可核对的解释 |   20 |

## 1.9　复习与验收

用 **30 分钟**复习。前 10 分钟从一条轨迹倒推机制，中间 15 分钟口述下面四题，最后 5 分钟执行验收命令并检查 Checklist。

### 核心知识总结

工具调用是模型输出的结构化动作。注册表决定可调用函数，JSON Schema 约束参数形状，业务层检查数据和规则。程序保存原动作，回传具有相同调用 ID 的结果，模型再依据完整历史继续、追问或回答。固定工作流由代码预设路径，模型驱动循环由模型选下一动作。程序负责边界和停止条件，区分次数、错误来源与用户终态。

### 知识掌握 Checklist

- [ ] 能写一个含 `required`、`additionalProperties`、类型与取值范围的工具定义。
- [ ] 能解释合法 JSON、符合 Schema、业务上存在三个检查如何分别失败。
- [ ] 能手写一次成功与一次失败的回传消息，指出 `id` 和 `tool_use_id` 如何配对。
- [ ] 能根据日志解释主动追问、参数错误后追问、业务失败及 `step_limit`。
- [ ] 能从空文件重建一个有限步运行器的主流程，并说明测试如何验证没有额外执行。
- [ ] 能重放双工具轨迹，并说明固定响应测试验证的是执行链路。

### 面试题与回答要点

1. **模型支持 Tool Calling 时，从生成调用到工具真正运行之间发生了什么？** 模型基于问题、上下文和工具声明产生结构化调用。程序通过注册表查找、校验实参、调用函数，再追加结果重新请求模型。可以用模型提出的 SKU 与工具返回的当前库存解释职责分工。
2. **怎样处理工具参数有误、以及参数合法但业务失败？** 两者都可附原 ID 返回结构化错误。参数有误时在分派前拦截，业务失败说明 handler 已运行。用错误码、可解释消息和执行轨迹支持恢复与排障。提供商的参数约束仍需配合业务校验。
3. **为什么调用 ID 和完整历史都要保留？** ID 区分同名的多次调用，历史保留结果所对应的原始请求和后续决策所需上下文。以 Claude 为例，`assistant` 中的 `tool_use` 紧接携带对应 `tool_result` 的 `user` 消息。
4. **怎样说明 Agent 循环不会无限重试，如何测？** 先定义一步是一次模型响应，再定义正常终止与步数终止的优先级。固定响应测试待处理的第 4 步和从未获取的第 5 步，独立统计实际 handler 调用次数。若已有确定业务路径，也可以用固定工作流降低分支与延迟。

**进入下一章前的最低要求**　给定两份工具定义和一份 Mock 响应序列，能独立写出校验、分派、同 ID 回传和有界循环。能用轨迹证明坏调用未执行、第二个工具依赖第一份结果，以及第四步后的停止边界。

## 一周学习安排

| 日期           | 学习内容               | 实践任务                                 |                                   预计耗时 | 验收目标                         |
| -------------- | ---------------------- | ---------------------------------------- | -----------------------------------------: | -------------------------------- |
| 周一      | 第 1 讲，R1 Ring 1     | 手写工具契约，推演四类参数               |                               1 小时 15 分 | 能区分 Schema 与业务失败         |
| 周二      | 第 2 讲，R2            | 写调用和成功、失败回传                   |                               1 小时 30 分 | 会保留历史并配对 ID              |
| 周三      | 第 3 讲，R1 Ring 2，R3 | 画出固定工作流和模型驱动路径，推演第四步 |                               1 小时 45 分 | 能解释两种控制方式和终止边界     |
| 周四     | Discussion，Lab        | 做四道推演题，补全单轮运行器             |                               1 小时 30 分 | 通过 4 个 Lab 测试               |
| 周五     | Homework               | 实现约束、错误恢复、ID 检查与终止        |                               1 小时 30 分 | 通过 Homework 与 Lab 测试        |
| 周六     | Project 阶段 1–2      | 接入库存、运费和重放                     |                   1 小时 45 分，预留 30 分 | 双工具路径可本地运行             |
| 周日     | Project 阶段 3，Review | 生成记录，跑全套测试，口述面试题         |                   1 小时 45 分，预留 30 分 | 重放通过并能解释至少一条失败轨迹 |
| **合计** |                        |                                          | **核心 11 小时，含机动最多 12 小时** |                                  |

---

[课程概览](index.md) · [下一课　RAG、BM25 与引用](lesson2.md)
