# Three attempts at fewer translation errors: none worked

English | [中文](PLAN-C-RESULTS.zh.md)

**Development set / diagnostic. Everything was judged by models, no person was involved, and none of these figures is an accuracy.**

We tried three changes to how a local model translates English trial text into Chinese. None met the standard set before its run, so the current prompt stays.

| | Step 1 | Step 2 | Step 3 |
|---|---|---|---|
| What changed | The prompt lists every number in the source | Numbers are replaced by placeholders before translation and restored afterwards | Paragraphs the gate stopped are translated once more, with the gate's message and the matching glossary entries |
| Compared with | Current prompt | Current prompt, run again in the same session | The same paragraphs before retranslation |
| Paragraphs compared | 32 | 32 | 10 of the 32: those the gate marked `HARD_FAIL` |
| **Paragraphs with a severe error, before → after** | **10 → 11** | **11 → 17** | **3 → 3** |
| Severe error only before the change | 3 | 2 | 0 |
| Severe error only after the change | 4 | 8 | 0 |
| Severe error in both | 7 | 9 | 3 |
| Severe error in neither | 18 | 13 | 7 |
| Paragraphs left without a usable translation | 0 | 9 | 0 |
| Gate `HARD_FAIL` findings in all 32 paragraphs, before → after | 11 → 9 | 12 → 2 (the 9 without a translation could not be checked) | 12 → 12 |
| Translations on which the two reviewers disagreed | 17 of 64 | 18 of 55 | 2 of 20 |
| Standard set before the run | Not met: 3 or more paragraphs with an error only after the change means no | Not met: the paired comparison failed, numbers were fully restored in only 23 of 32 paragraphs, and 3 paragraphs contained stray numbers | Not met: at least half had to be repaired, and 0 of 10 were. Nothing was made worse. |

## What the table shows

- **Step 1.** 4 against 3 is no visible difference. It does not show that the new prompt is worse.
- **Step 2.** The gate reports far fewer findings, but that is no improvement. Each placeholder is swapped back for its own number, so number findings drop by design, and 9 paragraphs lost a placeholder or gained something extra. Those 9 were not sent to the reviewers and count as severe errors.
- **Step 3.** The model mostly repeated itself: 8 of the 10 retranslations were identical to the previous version.
- **Fewer gate findings did not mean better translations.** In steps 1 and 2 the findings went down and the severe errors did not.

## How severe errors were counted

Two models from different vendors (OpenAI and Google) read each translation without knowing which version it was. A third model (Anthropic) decided where they disagreed. Gate counts are from gate v0.5.3; the v0.5.4 candidate gave the same `HARD_FAIL` counts.

## Limits

- **Sample.** 32 self-selected development-set paragraphs, the same ones in all three steps. They are not a random sample, so the proportions do not carry over to other text.
- **The reviewers are not a fixed yardstick.** In step 2, one found severe errors in 20 of the 32 current-prompt translations and the other in 9. Read the difference between versions, not the level.
- **Step 2 had an advantage.** Its placeholder rules had been adjusted on these same 32 paragraphs. It still failed.
- **Step 3 was not next in line.** By its own rule, step 2 did not lead on to step 3. Step 3 was run anyway and starts from the current prompt's translations, not from step 2's. Its prompt was written after seeing some of the first translations and a summary of the gate's findings.
- **The gate can be wrong.** Of the 10 paragraphs it stopped in step 3, the reviewers found a severe error in 3. The others may be false alarms or errors the reviewers missed; no person has settled which.
- **Same vendor.** The third model comes from the same vendor as the model that wrote the scripts. All code was written by AI agents.
