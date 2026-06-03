# legal-qa-lora

> 基于 Qwen2.5-1.5B-Instruct 的中文法律问答系统，结合 LoRA 微调与 Dense RAG 检索增强。

![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)
![PyTorch nightly cu128](https://img.shields.io/badge/pytorch-nightly%20cu128-orange.svg)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)

## TL;DR

在 DISC-Law-SFT 法律 QA 数据集上，用 **LoRA 微调（仅训练 0.59% 参数）** 让 Qwen2.5-1.5B-Instruct 适配法律领域，再叠加 **Dense RAG 检索**进一步注入精确法条信息。100 条 test 样本上：

- **BLEU-4: 0.0701 → 0.2100（+200%）**，其中 LoRA 贡献 +106%、RAG 进一步 +46%
- **ROUGE-2: 0.1282 → 0.3074（+140%）**
- 29% 样本的法条号被 RAG 修复（LoRA 引错或漏引），仅 3% 反向退化
- LoRA adapter 仅 37 MB（vs. 全模型 3.1 GB），单 RTX 5070 Ti 训练 45 分钟

技术亮点：

1. **Hypothesis 驱动的评估**：开跑前预测 RAG 会优先提升 ROUGE-2（精确法条号 = 高阶 n-gram），实测 ROUGE-2 (+38.5%) > ROUGE-L (+23.3%) > ROUGE-1 (+16.8%)，**预测顺序与实际完全一致**
2. **检索器三路消融的 negative result**：实现并对比 BM25 / Dense / Hybrid (RRF)，发现 Hybrid 的 mean_n_hits 优势未传导至生成层，**Dense 即够用**
3. **避免 data leakage 的 RAG 知识库设计**：从清洗后 66,347 条中排除 train/val/test 的 8,000 条，留 58,347 条作检索源

## Pipeline

```mermaid
flowchart LR
    A[DISC-Law-SFT<br/>79,692 条原始 QA] --> B[清洗去重<br/>66,347 条]
    B --> C{抽样 8,000}
    C -->|训练集| D[train<br/>7,200]
    C -->|开发集| E[val<br/>400]
    C -->|测试集| F[test<br/>400]
    B -->|排除 8,000| G[RAG 知识库<br/>58,347 条]

    D --> H[LoRA 微调<br/>Qwen2.5-1.5B-Instruct<br/>r=8, alpha=16, 7 层全覆盖]
    H --> I[LoRA adapter<br/>37 MB]

    F --> J[BLEU-4 / ROUGE-1/2/L 评估]

    G --> K[BGE-base-zh<br/>FAISS Dense 索引]
    I --> L[LoRA + RAG 推理<br/>top-5 检索注入 prompt]
    K --> L
    L --> J
```

## 核心结果

100 条 test 样本上，三方对比（baseline / LoRA / LoRA + Dense RAG）：

| Metric | baseline | LoRA | LoRA+RAG | LoRA vs Baseline | RAG vs LoRA | 累积 vs Baseline |
| --- | --- | --- | --- | --- | --- | --- |
| BLEU-4 | 0.0701 | 0.1441 | **0.2100** | +105.7% | +45.7% | **+199.6%** |
| ROUGE-1 | 0.3376 | 0.4416 | **0.5159** | +30.8% | +16.8% | +52.8% |
| ROUGE-2 | 0.1282 | 0.2219 | **0.3074** | +73.2% | +38.5% | **+139.8%** |
| ROUGE-L | 0.2251 | 0.3135 | **0.3865** | +39.3% | +23.3% | +71.7% |

> 数值取自 Dense RAG（端到端最优）。Hybrid RAG 结果相近（详见 §4 检索器消融实验）。

两层信号都通过：

- **LoRA 层**：把法律行文风格、专业术语、结构化回答模板装进了模型（BLEU-4 翻倍、ROUGE-L 提升 39%）
- **RAG 层**：补 SFT 学不会的精确事实（具体法条号），主要体现在 n-gram 级别的 ROUGE-2 与 BLEU-4 的进一步提升

### Hypothesis 验证

跑 RAG 实验**前**记录的预测（详见 `NOTES.md`）：

> *"RAG 主要补 SFT 短板（精确法条号）。这是 n-gram 级别的事实匹配，所以 ROUGE-2 应该是受益最大的指标，ROUGE-L 次之，ROUGE-1 最小。"*

实测 RAG 相对 LoRA-only 的提升率：

| 指标 | 预测排名 | 实际提升率 | 实际排名 | 命中 |
| --- | --- | --- | --- | --- |
| ROUGE-2 | #1 | +38.5% | #1 | ✅ |
| ROUGE-L | #2 | +23.3% | #2 | ✅ |
| ROUGE-1 | #3 | +16.8% | #3 | ✅ |

**三项预测，三项命中，顺序完全一致**。这给"SFT 学风格、RAG 补事实"这一直觉提供了具体而可证伪的实验证据。
