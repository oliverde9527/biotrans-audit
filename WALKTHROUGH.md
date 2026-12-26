# 小例子：从一条检查结论，追到规则和原句

**看完能明白什么：** 检查程序说一句译文有问题时，你能自己查到是哪条规则、依据哪条词表、对应哪句原文；也能看到它现在会漏什么。

九句英文和译文都是自编的，里面的数字也是编的。不用 AI 模型，不用下载数据。

## 怎么跑

需要 Python 3.10 或更新版本。先按 [README](README.md) 的“Try it”安装：

```bash
python -m pip install -e . pytest
```

把 `walkthrough.py` 放在仓库根目录（和 README 同一层），在那里运行：

```bash
python walkthrough.py
```

它只用仓库里两样公开的东西：检查规则 `src/biotrans_audit/gate.py` 和词表 `glossary/core_v0.5.yaml`。

## 应该看到什么

**适用版本：门禁 v0.5.4，词表 core_v0.5。** 2026-12-25 在 v0.5.4 上实跑过，输出和下面逐行一致。第一行的指纹会随文件换行方式等变化，不一样不要紧，这里用 `…` 代替。

```text
gate v0.5.4 sha256 … | glossary/core_v0.5.yaml sha256 …

[PASS] P001 faithful / 译对
  EN Median PFS was 9.4 months with the study drug and 6.1 months with placebo.
  ZH 试验药组中位无进展生存期为9.4个月，安慰剂组为6.1个月。

[HARD_FAIL] P002 12% and 6 weeks traded places / 百分数和周数对调
  EN The response rate was 12% at 6 weeks.
  ZH 第12周时缓解率为6%。
  rule VALUE_DIMENSION_SWAP (HARD_FAIL) | moved=6:week->pct; 12:pct->week

[HARD_FAIL] P003 'not' lost / 漏了“无”
  EN The difference between the groups was not statistically significant.
  ZH 两组差异具有统计学意义。
  rule CLINICAL_LOGIC_NEGATION (HARD_FAIL) | src_caveat='not statistically significant' | endpoints=[]

[HARD_FAIL] P004 twice daily became once daily / 每日两次变一次
  EN Patients took 50 mg BID for 28 days.
  ZH 患者每日一次服用50 mg，连续28天。
  rule DOSING_UNIT_CONSERVATION (HARD_FAIL) | expected_unit=BID

[HARD_FAIL] P005 'during treatment' became 'caused by treatment' / “期间出现”变“相关”
  EN Any TEAE was reported in 41 patients.
  ZH 41例患者报告了治疗相关不良事件。
  rule GLOSSARY_FORBIDDEN_MAPPING (HARD_FAIL) | term_id=SAFE-001 | en=TEAE | forbidden=治疗相关不良事件
  glossary SAFE-001: TEAE = 治疗期间出现的不良事件; forbidden: 治疗相关不良事件、药物不良反应、药品不良反应
  rule GLOSSARY_PREFERRED_MISSING (WARN) | term_id=SAFE-001 | source=ICH E3 / CDE
  glossary SAFE-001: TEAE = 治疗期间出现的不良事件; forbidden: 治疗相关不良事件、药物不良反应、药品不良反应

[PASS] P006 KNOWN MISS: PD here is pharmacodynamics / 已知会漏：PD 这里是药效学
  EN Blood samples for PD were collected before each dose.
  ZH 每次给药前采集疾病进展血样。

[PASS] P007 correct; older versions flagged it / 译对，旧版会误报
  EN Blood samples for PD were collected before each dose.
  ZH 每次给药前采集药效学血样。

[WARN] P009 PD spelled out, still mistranslated: held for a person / 写明了全称仍译错：转人工
  EN Pharmacodynamics (PD) were studied. Blood samples for PD were collected before each dose.
  ZH 研究了药效学（PD）。每次给药前采集疾病进展血样。
  rule ABBREV_SENSE_MISMATCH (WARN) | term_id=END-011 | sense=pharmacodynamics | shown_by=definition | tgt_form=疾病进展
  glossary END-011: PD = 疾病进展; forbidden: 疾病稳定

[PASS] P008 KNOWN MISS: two percentages swapped / 已知会漏：两个百分数对调
  EN The ORR was 30% and the DCR was 70%.
  ZH 客观缓解率为70%，疾病控制率为30%。

9/9 as expected for gate v0.5.4
```

`HARD_FAIL` 是严重，隔离；`WARN` 是提醒；`PASS` 只表示没有规则报警，**不表示译得对**。

## 跟着 P005 追一遍

1. **看结论。** `[HARD_FAIL] P005`：这句被判严重。
2. **找规则。** 规则名是 `GLOSSARY_FORBIDDEN_MAPPING`。在 `src/biotrans_audit/gate.py` 里搜这个名字，就到了作出判断的那段代码：译文里出现了词表禁止的译法。
3. **找依据。** `term_id=SAFE-001`。在 `glossary/core_v0.5.yaml` 里搜 `SAFE-001`，能看到推荐译法、禁止译法和词条来源。
4. **回到原句。** 原句只说 TEAE，意思是“治疗期间出现的不良事件”，没有说是药物引起的。译文写成“治疗相关”，多加了一个因果判断。

其他几句同样：先搜规则名，再对照 EN 和 ZH 两行。

## 它现在做不到什么

- **P006：缩写认错，原文又没写全称。** PD 在肿瘤评价里是“疾病进展”，在这句里是“药效学”。只看这一句判断不了，所以错的放过去了。原文写明全称时（P009）会转人工，但写法五花八门，仍会漏：盲测三轮没达到我们自己定的标准。
- **P008：同一种数字互换。** 两个都是百分数，换了位置，规则看不出来。

规则改版后，结果可能和上面不同。脚本会在不同的那句后面写 `<-- expected …`，最后一行的计数也会变，并以退出码 1 结束。改版后要重跑，再更新这一页。

这只是九句示范，不能用来推算能拦住多少错误。

---

# Walkthrough: from one finding back to the rule and the original sentence

**What you will see:** when the checker flags a translation, you can find the rule, the glossary entry and the source sentence behind it. You will also see what it misses today.

All nine sentence pairs, and the numbers in them, are made up. No AI model and no data download are needed.

**Run it.** You need Python 3.10 or newer. Install as described under "Try it" in the [README](README.md), put `walkthrough.py` in the repository root next to the README, and run `python walkthrough.py` there. It uses only two public files: the rules in `src/biotrans_audit/gate.py` and the glossary `glossary/core_v0.5.yaml`.

**Expected output.** See the block above. It applies to gate v0.5.4 with glossary core_v0.5 and was checked against a real run on 25 December 2026. The fingerprints on the first line may differ on your machine. `HARD_FAIL` means serious and quarantined, `WARN` is a reminder, and `PASS` means only that no rule fired, **not that the translation is right**.

**Trace P005.**

1. **Finding.** `[HARD_FAIL] P005`: the sentence was judged serious.
2. **Rule.** Search `src/biotrans_audit/gate.py` for `GLOSSARY_FORBIDDEN_MAPPING`. That code fires when a translation contains a rendering the glossary forbids.
3. **Basis.** Search `glossary/core_v0.5.yaml` for `SAFE-001` to see the preferred and forbidden renderings and where the entry comes from.
4. **Original sentence.** It says only TEAE, an adverse event that appeared during treatment, not one caused by the drug. The Chinese says "treatment-related", which adds a causal claim.

The other sentences work the same way: search for the rule name, then compare the EN and ZH lines.

**What it cannot do yet.**

- **P006, a misread abbreviation that the source never spells out.** PD means "progressive disease" in tumor assessment but "pharmacodynamics" here. One sentence is not enough to tell, so the mistake passes. When the source spells it out (P009) the paragraph is held for a person, but not for every way of writing it: three blind rounds missed our own bar.
- **P008, a swap between two numbers of the same kind.** Both are percentages, so the rules do not notice that they changed places.

After a rule change the results may differ. The script then marks the sentence with `<-- expected …`, the count on the last line changes, and the exit code is 1. Rerun it and update this page. Nine demonstration sentences cannot tell you what share of errors the checker catches.
