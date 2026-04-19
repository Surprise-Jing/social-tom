# Social ToM — Theory of Mind Reasoning Framework

一个独立的 Python 框架，为任意 AI 对话系统提供 **Theory of Mind (ToM)** 能力：追踪信念、偏好、承诺、社会关系，并防止视角泄漏。

可作为工具集成到任何聊天机器人、多 Agent 系统、游戏 NPC 或 ToM 研究项目中。

## 快速开始

### 安装

```bash
# 安装依赖
pip install -e .

# 安装开发依赖（测试、lint）
pip install -e ".[dev]"
```

要求 Python >= 3.11。核心依赖仅两个：`httpx`（HTTP 客户端）、`aiosqlite`（异步 SQLite）。

### 运行测试

```bash
pytest tests/ -v
```

59 个测试，< 1 秒通过。不需要网络连接或 API key。

### 基本用法

```python
import asyncio
from social_mind import (
    MindEngine, MemoryStore, ReasoningRegistry, ReasoningConfig,
    Scope, Message,
)
from social_mind.reasoning.backends.relational import RelationalBackend
from social_mind.reasoning.strategies.rule_based import RuleBasedStrategy
from social_mind.reasoning.engines.template import TemplateEngine

async def main():
    # 1. 初始化状态存储
    store = MemoryStore()
    await store.init()

    # 2. 组装推理管线
    registry = ReasoningRegistry()
    registry.register_backend("relational", RelationalBackend.factory(store))
    registry.register_strategy("rules", lambda _: RuleBasedStrategy())
    registry.register_engine("template", lambda _: TemplateEngine())
    pipeline = registry.create(ReasoningConfig(preset="default"))

    # 3. 创建引擎
    engine = MindEngine(pipeline, store)

    # 4. 处理对话消息
    scope = Scope(agent_id="my-bot", session_key="chat-001")
    messages = [
        Message(role="user", content="I prefer formal communication.",
                sender_id="alice", sender_name="Alice"),
        Message(role="user", content="I promise to send the report by Friday.",
                sender_id="bob", sender_name="Bob"),
    ]
    await engine.process_inbound(scope, messages)

    # 5. 获取推理上下文（注入到 LLM prompt 中）
    ctx = await engine.build_context(scope)
    print(ctx.text)

    # 6. 验证 AI 输出安全性
    decision = await engine.verify_output(scope, "Bob secretly dislikes Alice.")
    print(f"Action: {decision.action}, Reasons: {decision.reasons}")

asyncio.run(main())
```

### 集成到对话系统

Social ToM 可以嵌入到任何对话循环中：

```python
# 伪代码 — 适用于任何聊天框架
async def on_user_message(user_id, text):
    scope = Scope(agent_id="bot", session_key=user_id)

    # 1. 提取社会事件 + 更新心智状态
    await engine.process_inbound(scope, [Message(role="user", content=text, sender_id=user_id)])

    # 2. 获取社会上下文，注入到 LLM prompt
    ctx = await engine.build_context(scope)
    system_prompt = f"You are a helpful assistant.\n\n{ctx.text}"

    # 3. 调用 LLM 生成回复
    reply = await call_llm(system_prompt, text)

    # 4. 验证回复是否安全
    decision = await engine.verify_output(scope, reply)
    if decision.action == "block":
        return decision.safe_reply
    return reply
```

### 运行 ToMBench 评测

[ToMBench](https://arxiv.org/abs/2402.15052) (ACL 2024) 是 Theory of Mind 能力的标准化评测基准，包含 20 种任务类型、400 个样本。

```bash
# 需要 OpenRouter API Key
export OPENROUTER_API_KEY=sk-or-...

# Baseline（纯 LLM，无 ToM 增强）
python -m benchmark.tombench_eval --mode baseline --max-per-task 5

# AutoToM — 贝叶斯逆向规划（NeurIPS 2025）
python -m benchmark.tombench_eval --mode auto-tom --max-per-task 5

# Decompose-ToM — 递归视角分解（COLING 2025）
python -m benchmark.tombench_eval --mode decompose-tom --max-per-task 5

# Ensemble — 任务自适应路由（最高准确率）
python -m benchmark.tombench_eval --mode ensemble --max-per-task 5

# 全部 6 种模式一起跑
python -m benchmark.tombench_eval --mode all --max-per-task 5
```

评测参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | `baseline` | baseline / smr / smr-v2 / auto-tom / decompose-tom / ensemble / all |
| `--tasks` | 全部 | 逗号分隔的任务名过滤 |
| `--max-per-task` | `20` | 每个任务最多采样数，0 为全量 |
| `--model` | `anthropic/claude-haiku-4-5` | OpenRouter 模型 |
| `--language` | `en` | en / zh |
| `--output` | `tombench-results.json` | 结果 JSON 输出路径 |
| `--cot` | off | 启用 Chain-of-Thought |
| `--data-dir` | `benchmark/data/` | ToMBench JSONL 数据目录 |

---

## 架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                        MindEngine                           │
│   process_inbound → build_context → verify_output           │
└─────────┬───────────────┬──────────────────┬────────────────┘
          │               │                  │
   ┌──────▼──────┐  ┌────▼─────────┐  ┌─────▼─────────┐
   │  Extraction  │  │  Reasoning   │  │  Verification  │
   │              │  │  Pipeline    │  │                │
   │ rule_extract │  │  (3 Layers)  │  │ OutputVerifier │
   │ hybrid_extract│ │              │  │                │
   └──────────────┘  └────┬────────┘  └────────────────┘
                          │
            ┌─────────────┼─────────────┐
            │             │             │
     ┌──────▼──────┐ ┌───▼────┐ ┌──────▼──────┐
     │ Layer 1     │ │Layer 2 │ │ Layer 3     │
     │ StateBackend│ │Update  │ │ Inference   │
     │             │ │Strategy│ │ Engine      │
     │ Relational  │ │        │ │             │
     │ Epistemic   │ │ Rules  │ │ Template    │
     └──────┬──────┘ └────────┘ │ SimToM      │
            │                   └─────────────┘
     ┌──────▼──────┐
     │ StateStore  │
     │ Memory      │
     │ SQLite      │
     └─────────────┘
```

### 三层可插拔推理引擎

三个层次独立替换，通过 `ReasoningRegistry` 注册 + preset 组合：

| 层 | 抽象接口 | 职责 | 内置实现 |
|----|----------|------|----------|
| Layer 1 | `StateBackend` | 心智状态的存取 | `RelationalBackend`、`EpistemicBackend` |
| Layer 2 | `UpdateStrategy` | 社会事件 → 状态变更 | `RuleBasedStrategy` |
| Layer 3 | `InferenceEngine` | 状态 → prompt 上下文 + 验证信号 | `TemplateEngine`、`SimToMEngine` |

6 种预设（Preset）：

| Preset | Backend | Strategy | Engine | 适用场景 |
|--------|---------|----------|--------|----------|
| `default` | relational | rules | template | 通用场景 |
| `perspective_aware` | relational | rules | simtom | 需要视角推理 |
| `belief_tracking` | belief_graph | recursive | klevel | 多层信念追踪 |
| `privacy_strict` | kripke | del | epistemic | 严格隐私控制 |
| `probabilistic` | probabilistic | bayesian | bayesian | 概率推理 |
| `enhanced` | epistemic | hybrid_v2 | simtom_v2 | 最大能力 |

> `default` 和 `perspective_aware` 已内置；其余预设的组件需自行注册，缺少组件时自动降级到 `default`。

### 事件提取

从对话消息中提取 7 类基础社会事件（纯正则，< 10ms），支持中英文：

- `preference_declared` — 偏好声明（"I prefer...", "我喜欢..."）
- `commitment_made` — 承诺建立（"I will...", "我保证..."）
- `commitment_completed` — 承诺完成（"Done!", "已完成"）
- `fact_shared` — 事实共享（"Did you know...", "你知道吗"）
- `private_fact_detected` — 隐私事实（"Don't tell anyone...", "别告诉别人"）
- `relationship_signal` — 关系信号（"Thank you", "I trust you"）
- `misunderstanding_repair` — 误解修复（"I meant...", "我的意思是"）

混合提取器（`hybrid_extract`）可选调用 LLM 补充提取 6 类扩展事件：
`desire_conflict`、`knowledge_gap`、`emotional_state_inferred`、`social_dynamic_detected`、`novelty_signal`、`scalar_implicature`。

### 输出验证

`OutputVerifier` 三维验证，防止 AI 生成违反社会认知规则的回复：

| 维度 | 检测内容 | 示例 |
|------|----------|------|
| **视角一致性** | 回复是否泄漏了某人不知道的信息 | Alice 不知道惊喜派对，但回复写 "Alice knows about the party" |
| **因果连贯** | 回复是否包含逻辑矛盾 | 同一人在同一段中既 happy 又 sad |
| **置信度校准** | 低置信度的信念是否被确定性地陈述 | confidence=0.3 的传言被写成 "definitely" |

### 状态存储

两种实现，接口相同：

- **`MemoryStore`** — 内存 dict，适合测试和短生命周期场景
- **`SqliteStore`** — aiosqlite 持久化，6 张表（entities、beliefs、relations、preferences、commitments、events）

### 认知状态扩展（Epistemic Extension）

`EpistemicState` 在基础心智状态之上提供四维认知建模：

- **Knowledge Map** — 谁知道 / 不知道什么事实
- **Desire Conflicts** — 实体间的欲望冲突
- **Emotional States** — 表面情绪 vs 深层情绪
- **Novelty Map** — 对新奇事物的感知

### Eval 框架

内置评测框架（`social_mind.eval`）：

- 定义 `BenchmarkCase` 测试案例
- 通过 `EvalRunner.run()` 批量跑测
- 通过 `EvalRunner.compare()` 对比两套配置的结果
- 按 ToM order 分组统计准确率
- 9 个内置案例覆盖视角安全、偏好追踪、承诺追踪、委托边界、误解修复

---

## 项目结构

```
social-tom/
├── pyproject.toml
├── README.md
├── LICENSE
│
├── social_mind/                       # 核心库
│   ├── __init__.py                    # 公开 API（28 个导出）
│   ├── models.py                      # 数据模型（dataclass）
│   ├── config.py                      # 配置定义
│   ├── engine.py                      # MindEngine 顶层入口
│   ├── extraction/                    # 事件提取
│   │   ├── patterns.py                # 正则规则集（EN + CN）
│   │   ├── rule_extractor.py          # 纯规则提取
│   │   ├── hybrid_extractor.py        # 规则 + LLM 混合提取
│   │   └── prompts.py                 # LLM 提取 prompt
│   ├── reasoning/                     # 三层推理引擎
│   │   ├── interfaces.py              # ABC 接口
│   │   ├── registry.py                # 组件注册 + preset 映射
│   │   ├── orchestrator.py            # DefaultPipeline 协调器
│   │   ├── backends/                  # relational / epistemic
│   │   ├── strategies/                # rule_based
│   │   └── engines/                   # template / simtom
│   ├── state/                         # 状态存储
│   │   ├── base.py                    # StateStore ABC
│   │   ├── memory.py                  # 内存存储
│   │   ├── sqlite.py                  # SQLite 持久化
│   │   └── epistemic_ext.py           # 认知状态扩展
│   ├── verification/                  # 输出验证
│   │   └── verifier.py                # 三维验证器
│   ├── llm/                           # LLM 抽象层
│   │   ├── base.py                    # LlmProvider ABC
│   │   ├── openrouter.py              # OpenRouter 实现
│   │   └── noop.py                    # 空实现（测试用）
│   └── eval/                          # 评测框架
│       ├── runner.py                  # EvalRunner
│       └── builtin_cases.py           # 内置评测案例
│
├── benchmark/                         # ToMBench 评测
│   ├── tombench_eval.py               # CLI 入口
│   ├── data/                          # 20 个 JSONL 数据文件
│   ├── strategies/                    # 6 种 ToM 推理策略
│   ├── prompts.py                     # 系统 prompt（EN/ZH）
│   ├── data_loader.py                 # JSONL 数据加载
│   └── scoring.py                     # 答案提取 + 打分
│
└── tests/                             # 59 个测试
```

## 核心概念

### Scope

```python
Scope(agent_id="my-bot", session_key="chat-001")
```

所有状态操作以 Scope 为键。`agent_id` 标识 AI Agent，`session_key` 标识会话。同一 Agent 不同会话的状态互相隔离。

### MentalState

心智状态的完整快照，包含信念（Belief）、关系（Relation）、偏好（Preference）、承诺（Commitment）、实体（Entity）、近期事件（SocialEvent），以及可选的认知扩展（extensions）。

### Pipeline 工作流

```
Messages → [Extraction] → SocialEvents → [Strategy] → StateDelta → [Backend] → Store
                                                                         ↓
                                          PromptContext ← [Engine] ← MentalState
```

1. **提取**：消息 → 社会事件
2. **更新**：事件 → 状态变更（通过 Strategy）
3. **存储**：变更写入 Backend → StateStore
4. **推理**：从当前状态生成 prompt 上下文（通过 Engine）
5. **验证**：检查 AI 回复是否违反社会认知约束
