# BioTrans-Audit

[English](README.md) | 中文

[![tests](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-GPL--3.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

**检查临床试验文本英译中的规则门禁。** 它找的是读着通顺的错误：数字换了、单位变了、“无”字丢了。拿不准的段落会被拦下，每条发现都写明是哪条规则、证据是什么。

在本机运行，不调用模型，同样的输入得到同样的结果。

## 它能拦下什么

句子是自编的。下面每句中文都通顺，其中四句是错的。

| 英文 | 中文 | 改了什么 | 结果 | 规则 |
|---|---|---|---|---|
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为60%，对照组为20%。 | 没改 | ✅ `PASS` | – |
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为**20%**，对照组为**60%**。 | 两组的数对调 | ⛔ `HARD_FAIL` | `ARM_VALUE_SWAP` |
| Patients received 5.4 mg/kg Q3W. | 患者每3周接受 5.4 **mg/m2** 给药。 | 单位变了 | ⛔ `HARD_FAIL` | `DOSING_UNIT_CONSERVATION`, `VALUE_DIMENSION_UNVERIFIED` |
| The hazard ratio was 0.68. | 风险比为**0.86**。 | 两位数字对调 | ⛔ `HARD_FAIL` | `NUMERIC_CONSERVATION` |
| The difference was not statistically significant. | 差异**具有**统计学意义。 | 否定丢了 | ⛔ `HARD_FAIL` | `CLINICAL_LOGIC_NEGATION` |

`PASS` 只表示没有规则报错，不表示译文正确。

## 怎么工作

```mermaid
flowchart LR
    A["英文原文<br/>分段并编号"] --> B["本地模型<br/>加受控词表"]
    B --> C{"段落<br/>一一对齐？"}
    C -- 否 --> X["整份拒收"]
    C -- 是 --> D["规则门禁"]
    D --> H["HARD_FAIL<br/>隔离"]
    D --> W["WARN<br/>转给人看"]
    D --> P["PASS<br/>放行"]
    H --> R["报告<br/>带 SHA-256 指纹"]
    W --> R
    P --> R
```

门禁检查：数字、单位和给药方案、数值属于哪个组、否定和统计限定语、比较的方向、受控术语。

## 目前的结果

所有数字都是机器标记。没有人判定过译文，所以都不是准确率或错误率。

| 跑了什么 | 结果 |
|---|---|
| 在验证集上按锁定配置跑一次（门禁 v0.5.4，一个 9B 本地模型） | 529 篇、3,261 段：判严重 141，提醒 341，通过 2,779；处理失败 0 篇。通过的段没有抽查。 |
| 数字规则的盲测：由没看过规则的 AI 模型出自编句 | 先漏 1/6，修过之后漏 2/8。门禁仍然会漏。 |
| 两个 AI 评审对“有没有严重错误”的一致性（开发集） | 60 个单元上 Cohen's kappa 0.57，低于事先定的 0.60，所以正式评分暂停。 |
| 本仓库背后、没有公开的部分：由大模型从 181 个试验族摘出、脚本回到出处查找的数值，没有人工逐条核对（开发集） | 18,116 个值：找到 16,882，推导 189，待核 784，拒识 261。“找到”指在引用的位置找到了这个数，不表示人群、时点和分母都核过。 |
| 想让译文少出错的三次尝试（32 段自选开发集段落，全部由模型判断） | 都没达到事先定的标准，保留现行提示词。[对照表](docs/PLAN-C-RESULTS.zh.md) |

## 试一试

需要 Python 3.10 或更新版本。不需要模型，也不用下载数据。

```bash
python -m pip install -e . pytest
python walkthrough.py     # 九句自编句子，从发现追到规则
python -m pytest -q       # 596 通过，73 跳过，6 已知仍漏，0 失败（2026 年 12 月 27 日）
```

要翻译并检查自己的文件，先在本机起一个兼容 OpenAI 接口的服务（LM Studio 或 llama.cpp），加载 `models/profiles.yaml` 里的模型：

```bash
python -m biotrans_audit.cli --input your_text.txt --profile index-translate-9b
```

## 从哪里看起

| 你关心的 | 看这里 |
|---|---|
| 规则和它们怎么测 | [`src/biotrans_audit/gate.py`](src/biotrans_audit/gate.py)、[`tests/test_gate_v053.py`](tests/test_gate_v053.py)（已知会漏的留在测试里，标为已知仍漏） |
| 从一条发现追到规则和词表条目 | [`WALKTHROUGH.md`](WALKTHROUGH.md) |
| 评测设计：抽样、仲裁、分层估计 | [`protocols/evaluation_protocol_v1.md`](protocols/evaluation_protocol_v1.md)、[`src/biotrans_audit/stats.py`](src/biotrans_audit/stats.py) |
| 防止评测数据被误读 | [`src/biotrans_audit/split_guard.py`](src/biotrans_audit/split_guard.py)、[`INVARIANTS.md`](INVARIANTS.md) |
| 受控术语 | [`glossary/core_v0.5.yaml`](glossary/core_v0.5.yaml) |
| 一条登记记录做成的研读页，每个数都有锚点 | [`examples/`](examples/)（一条 ClinicalTrials.gov 记录，数据处理日期 2026-12-17，按该站条款使用，做了摘录和翻译；由 AI 模型撰写，不是本程序生成） |
| 用自编数据做的临床运营练习 | [`examples/cra_practice/`](examples/cra_practice/)：面向受试者材料的四处翻译错误，其中两处门禁会漏；以及一个研究中心文件与对账检查的小程序。两份都不是临床监查。 |

## 局限

- **没有真人评审。** 没有双语审校人员判定过任何译文。
- **没有正式评测。** 验证集只作为诊断跑过一次。预先登记的评测没有跑，留出集仍然封存，因为没有真人评审就得不出错误率。
- **门禁 v0.5.4 是候选版。** 两个负责签字的 AI 模型里，一个附条件同意；另一个拒了前两稿，最后一稿没有送它。项目负责人决定放行，只用于那一次诊断。
- **已知会漏的。** 两个同类的数互换位置（比如缓解率和疾病控制率）看不出来。不认识的单位、错误的临床推断、用错义项的缩写，常常会漏。
- **范围。** 只做英译中；材料是试验摘要和登记结果。上面的运行里没有药品说明书。
- **不是合规工具。** SHA-256 只说明输入有没有变，不是电子签名。

## 关于这个仓库

它由一个私有工作仓库按允许清单导出生成，所以每次发布是一个提交。原始文献、模型译文、评测集和内部记录不在这里：出版商的摘要有版权，评测清单公开了就不能再用。`RELEASE_MANIFEST.json` 列出了每个文件和它的指纹。

规则、测试和文档由 AI 编码代理在一位项目负责人主持下编写。

许可：主体为 GPL-3.0（仅 3.0 版）；`tools/`、`scripts/` 下的小工具和 `walkthrough.py` 为 MIT，见 [`REUSE.toml`](REUSE.toml)。2026 年 12 月 27 日及之前的版本（到提交 `fa12743`）按 Apache-2.0 发布。
