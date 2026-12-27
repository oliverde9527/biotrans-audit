# BioTrans-Audit

[English](README.md) | 中文

[![tests](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverde9527/biotrans-audit/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

一个在本机运行、基于规则的检查程序：核对临床试验和药品说明书文本的英译中结果，把信不过的段落拦下来。

## 它能拦下什么

五对编造的句子，照英文首页“Try it”一节的写法送进门禁。第一句译文忠实，其余四句各改了一处。

| 英文原文 | 中文译文 | 改了什么 | 门禁结果 | 报警的规则 |
|---|---|---|---|---|
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为60%，对照组为20%。 | 没改 | ✅ `PASS` | – |
| The ORR was 60% in the treatment group and 20% in the control group. | 治疗组的客观缓解率为**20%**，对照组为**60%**。 | 两组数字对调 | ⛔ `HARD_FAIL` | `ARM_VALUE_SWAP` |
| Patients received 5.4 mg/kg Q3W. | 患者每3周接受 5.4 **mg/m2** 给药。 | 单位变了 | ⛔ `HARD_FAIL` | `DOSING_UNIT_CONSERVATION`、`VALUE_DIMENSION_UNVERIFIED` |
| The hazard ratio was 0.68. | 风险比为**0.86**。 | 数字颠倒 | ⛔ `HARD_FAIL` | `NUMERIC_CONSERVATION` |
| The difference was not statistically significant. | 差异**具有**统计学意义。 | 否定丢了 | ⛔ `HARD_FAIL` | `CLINICAL_LOGIC_NEGATION` |

这五句中文读起来都通顺。`PASS` 的意思是没有规则报警，不是译文正确；门禁还会漏掉什么，见[局限](#局限)。

## 要解决的问题

出错的临床译文很少看起来像出错。它读起来通顺，只是有一个单位、一个数字或一个“不”字变了。只看中文的读者发现不了；再请一个模型来评判，多的只是一个意见，不是一项可以重复的检查。本项目想弄清楚：在人读到译文之前，朴素、可重复的规则能拦住什么。

## 工作方式

```mermaid
flowchart TD
    A["英文原文（.txt）<br/>切成段落，每段一个固定锚点 P001、P002……"] --> B["本地翻译模型"]
    G["受控词表<br/>英文术语 → 推荐译法 / 禁用译法"] --> B
    B --> C{"对齐检查"}
    C -- "有段落缺失、多出或为空" --> X["整篇拒收"]
    C -- "对齐" --> D["规则门禁，逐段检查<br/>数字 · 单位和给药方案 · 数值是否对应正确的组别<br/>否定和统计限定语 · 比较方向 · 受控术语"]
    D --> H["HARD_FAIL<br/>隔离"]
    D --> W["需要复核的 WARN<br/>留给人裁定（有记录）"]
    D --> P["PASS / 轻微 WARN<br/>放行：没有规则报警，不等于译文正确"]
    H --> R["报告（JSON / HTML）<br/>带原文、词表和模型设置的 SHA-256 指纹"]
    W --> R
    P --> R
```

门禁本身不调用模型。同样的输入得到同样的结果，每条发现都写明是哪条规则、依据是什么。

## 已经测过什么

以下都是开发集诊断，标明“验证集”的一行除外。标记由机器给出，没有人判定过译文。

| 内容 | 结果 | 怎么读 |
|---|---|---|
| 三个本地模型加一个对照配置，在 8 GB 显存的电脑上 | 运行失败 0 次；每个配置 15 篇、184 段 | 流程能跑通；12 篇摘要加 3 篇登记结果，没有药品说明书 |
| 被标为 HARD_FAIL 的段（门禁 v0.5.2，词表写进提示词） | Index-Translate-9B 5/184，Qwen3.6-35B-A3B 3/184，Qwen4-35B-A3B 1/184 | 机器标记，不是模型排名；同一批样本既用来发现规则错误，也用来修规则 |
| 用锁定配置在验证集上跑一次（门禁 v0.5.4，词表 v0.5，Index-Translate-9B） | 529 篇、3,261 段：HARD_FAIL 141，WARN 341，PASS 2,779；529 篇里处理失败 0 篇 | 验证集 / 诊断；机器标记，没有人工判定；放行的段没有抽查，漏了多少不知道；526 篇摘要加 3 篇登记结果，没有药品说明书 |
| 两轮数字互换的编造句子，由一个没看过规则的 AI 模型出题 | 第一轮 6 句漏 1 句，第二轮 8 句漏 2 句 | 门禁仍会漏；第一轮漏的那一类在第二轮之前修过，所以两轮测的是不同版本 |
| 两个 AI 评审对“有没有严重错误”的一致性 | 60 个单元上 Cohen's kappa 0.57；事先定的门槛是 0.60 | 没过门槛，正式评分按约定暂停；这不是人与人的一致性 |

## 试一试（不需要模型，也不用下载数据）

需要 Python 3.10 或更新版本。安装时会从 PyPI 取几个包，之后示例可以离线运行。在仓库根目录执行：

```bash
python -m pip install -e . pytest
python walkthrough.py
```

[`WALKTHROUGH.md`](WALKTHROUGH.md) 用九个编造的句子，从报警一路讲回规则和词表条目，其中两个是已知漏拦。英文首页 [`README.md`](README.md) 里另有一个五句话的最小例子，可以直接复制运行。

要翻译并检查自己的文件，需要一个本地的 OpenAI 兼容服务（LM Studio 或 llama.cpp），并加载 `models/profiles.yaml` 里的某个模型：

```bash
python -m biotrans_audit.cli --input your_text.txt --profile index-translate-9b
```

[`examples/`](examples/) 里有一份做好的研读页和审计页，取自一条 ClinicalTrials.gov 记录（数据处理日期 2026-12-17），按该站条款使用，做了摘录和翻译。它由 AI 模型撰写，不是本程序的输出。

[`examples/cra_practice/`](examples/cra_practice/) 里有两份用自编数据做的练习样板：面向受试者材料的四处翻译错误（[中文](examples/cra_practice/ICF-PATIENT-PROOFREAD.zh.md)、[English](examples/cra_practice/ICF-PATIENT-PROOFREAD.en.md)），其中两处规则门禁会漏；以及一个研究中心文件与对账检查的小程序（[中文](examples/cra_practice/SITE-TRACKER-SAMPLE.zh.md)、[English](examples/cra_practice/SITE-TRACKER-SAMPLE.en.md)）。两份都不是临床监查。

## 测试

```bash
python -m pytest -q
```

本副本导出时（2026 年 12 月 27 日）：590 通过，73 跳过，6 条预期失败，0 失败。跳过的测试依赖没有公开的文件，并会说明缺的是哪个文件。预期失败的是保留下来的已知漏拦。

## 局限

- **没有真人评审。** 没有外部双语评审参与，原定由项目负责人做的复核已取消，也没有独立仲裁。
- **没有正式评测。** 验证集只在 2026 年 12 月 25 日跑过一次，仅作诊断。[`protocols/`](protocols/evaluation_protocol_v1.md) 里的正式评测没有运行，留出集保持封存，因为没有真人评审就得不出错误率。
- **这里的门禁版本 v0.5.4 是候选版。** 它只为那次验证集诊断锁定。两个被请来签字的 AI 模型里，一个附条件同意；另一个否决了前两稿，最后一稿没有送它。由项目负责人裁定继续。这个裁定不延伸到正式评测。
- **已知缺口。** 两个同类数字互换位置可能不被发现（比如缓解率和疾病控制率）。它不认识的单位、错误的临床推断和别扭的转述都在规则之外。原文从未写出全称时，缩写用错含义常常漏掉。
- **只做英译中**，针对试验摘要、登记结果和说明书文本设计。上面的模型运行里没有说明书文本。
- **它不是合规工具。** SHA-256 只说明输入有没有变，不是电子签名。

## 这个仓库里没有什么

原始文献、模型译文、评测集及其清单、内部工作记录。出版商摘要有版权，不能转发；公开评测清单会让它们失效。代码里受保护集合的名字在生成本副本时换成了中性标签。`RELEASE_MANIFEST.json` 列出每个文件及其哈希。

本仓库由一个私有的工作仓库按名单导出生成，不在这里手改，所以每次发布只有一个提交。必须守住的规则见 [`INVARIANTS.md`](INVARIANTS.md)。

规则、测试和文档由 AI 编码代理在一位项目负责人主持下写成。

许可：Apache-2.0。
