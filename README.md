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

## 1. 核心结果

100 条 test 样本上，三方对比（baseline / LoRA / LoRA + Dense RAG）：

<table>
  <thead>
    <tr>
      <th>Metric</th>
      <th>baseline</th>
      <th>LoRA</th>
      <th>LoRA+RAG</th>
      <th>LoRA vs Baseline</th>
      <th>RAG vs LoRA</th>
      <th>累积 vs Baseline</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>BLEU-4</td>
      <td>0.0701</td>
      <td>0.1441</td>
      <td><b>0.2100</b></td>
      <td>+105.7%</td>
      <td>+45.7%</td>
      <td><b>+199.6%</b></td>
    </tr>
    <tr>
      <td>ROUGE-1</td>
      <td>0.3376</td>
      <td>0.4416</td>
      <td><b>0.5159</b></td>
      <td>+30.8%</td>
      <td>+16.8%</td>
      <td>+52.8%</td>
    </tr>
    <tr>
      <td>ROUGE-2</td>
      <td>0.1282</td>
      <td>0.2219</td>
      <td><b>0.3074</b></td>
      <td>+73.2%</td>
      <td>+38.5%</td>
      <td><b>+139.8%</b></td>
    </tr>
    <tr>
      <td>ROUGE-L</td>
      <td>0.2251</td>
      <td>0.3135</td>
      <td><b>0.3865</b></td>
      <td>+39.3%</td>
      <td>+23.3%</td>
      <td>+71.7%</td>
    </tr>
  </tbody>
</table>

> 数值取自 Dense RAG（端到端最优）。Hybrid RAG 结果相近，详见 §4 检索器消融实验。

两层信号都通过：

- **LoRA 层**：把法律行文风格、专业术语、结构化回答模板装进了模型（BLEU-4 翻倍、ROUGE-L 提升 39%）
- **RAG 层**：补 SFT 学不会的精确事实（具体法条号），主要体现在 n-gram 级别的 ROUGE-2 与 BLEU-4 的进一步提升

### Hypothesis 验证

跑 RAG 实验**前**记录的预测（见 `NOTES.md`）:

> *"RAG 主要补 SFT 短板（精确法条号）。这是 n-gram 级别的事实匹配，所以 ROUGE-2 应该是受益最大的指标，ROUGE-L 次之，ROUGE-1 最小。"*

实测 RAG 相对 LoRA-only 的提升率：

<table>
  <thead>
    <tr>
      <th>指标</th>
      <th>预测排名</th>
      <th>实际提升率</th>
      <th>实际排名</th>
      <th>命中</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ROUGE-2</td>
      <td>#1</td>
      <td><b>+38.5%</b></td>
      <td>#1</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>ROUGE-L</td>
      <td>#2</td>
      <td>+23.3%</td>
      <td>#2</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>ROUGE-1</td>
      <td>#3</td>
      <td>+16.8%</td>
      <td>#3</td>
      <td>✅</td>
    </tr>
  </tbody>
</table>

**三项预测，三项命中，顺序完全一致**。这给"SFT 学风格、RAG 补事实"这一直觉提供了具体而可证伪的实验证据。

---

## 2. 数据

**数据源**：[DISC-Law-SFT](https://huggingface.co/datasets/ShengbinYue/DISC-Law-SFT) 中的 `DISC-Law-SFT-Pair-QA-released.jsonl`，共 79,692 条法律 QA。

**清洗规则**：
- input 长度 ≤ 200 字符（过滤无意义的超长 query）
- output 长度 ∈ [30, 1500]（output < 30 字符通常是无信息量回答；> 1500 是异常长样本）
- input 去重

清洗后保留 **66,347 条（83.3%）**。

**划分**：从 66,347 条中抽样 8,000 条，划分为 train 7,200 / val 400 / test 400。

**为什么是 8,000 不是 66,347**：单 epoch 30 分钟 vs 4 小时。先小后大原则——8,000 条已经能让 BLEU-4 翻倍，证明小数据可行后再扩大才是工程上对的选择。

**为什么 input 去重而 output 不去重**：output 重复可能是不同问法学到相同答案模板（合理的"风格归一"），input 重复才是真正的样本冗余。

### RAG 知识库的关键设计

**从清洗后 66,347 条中排除已用于 train/val/test 的 8,000 条**，剩 **58,347 条**作为检索源。

为什么这样设计？若知识库包含训练样本，会有两个问题：

1. **检索可能命中训练样本本身** → LoRA+RAG 的提升将无法与"模型记住训练数据"的效应分离
2. **评估时拿 test query 检索 → 检索到 test 样本本身** → 等于把答案直接送进 prompt，结果完全失真

这个设计在 Day 6 实施前已经写进 NOTES.md 的 hypothesis 段，是防"data leakage"质疑的关键。

---

## 3. 方法

### 3.1 LoRA 微调

**基座**：Qwen2.5-1.5B-Instruct。选 Instruct 而非 Base：已经经过对齐，作 SFT 起点更好；选 1.5B 而非 7B：RTX 5070 Ti 16GB 显存约束，1.5B + LoRA 训练显存约 10GB，7B 全参微调需要 80GB+。

**LoRA 超参**：

<table>
  <thead>
    <tr><th>超参</th><th>取值</th><th>说明</th></tr>
  </thead>
  <tbody>
    <tr><td>r (rank)</td><td>8</td><td>sweet spot：r=4 表达力不够，r=16+ 参数增多但收益递减</td></tr>
    <tr><td>alpha</td><td>16</td><td>经验值 alpha = 2 * r</td></tr>
    <tr><td>dropout</td><td>0.05</td><td>轻量正则</td></tr>
    <tr><td>target_modules</td><td>q,k,v,o,gate,up,down 共 7 层</td><td>全覆盖；显存够用时比仅 [q,v] 更稳</td></tr>
    <tr><td>learning rate</td><td>1e-4</td><td>LoRA 比全参微调 (5e-5) 可用更大 lr，因 LoRA 初始接近零</td></tr>
    <tr><td>batch size</td><td>2 × grad_accum 4 = 8 effective</td><td>显存约束下的等效 batch</td></tr>
    <tr><td>epochs</td><td>3</td><td>2700 steps，约 45 分钟</td></tr>
    <tr><td>scheduler</td><td>cosine, warmup 5%</td><td>标准配置</td></tr>
  </tbody>
</table>

**训练结果**：
- trainable_params: 9.23M / 1.55B = **0.59%**
- eval_loss: 1.335 → **1.225**（epoch 2.0 时最低 1.217，之后轻微反弹——经典早停信号）
- LoRA adapter: **37 MB**

### 3.2 SFT 数据格式与 Label Masking

每条样本用 Qwen2.5 的 chat template 拼成：

```
<|im_start|>system
你是一个专业的法律顾问，请根据用户的法律问题给出专业、准确的回答。<|im_end|>
<|im_start|>user
{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>
```

**关键点**：prompt 部分（system + user）的 labels 全部设为 `-100`（PyTorch CrossEntropyLoss 的忽略标记），**只在 assistant 回答部分计算 loss**。这避免模型学到"复读 user query"的副作用。

`output` 末尾显式追加 `tokenizer.eos_token`，让模型学会"在哪里停"。

### 3.3 RAG 检索器栈

**最终采用：Dense (BAAI/bge-base-zh-v1.5) + FAISS**。

实现路径上同时实现了三种检索器，并做了完整消融（见 §4）：

- **BM25**：jieba 分词后 + `rank_bm25` 库（中文必须 jieba，空格分词不可用）
- **Dense**：BGE-base-zh-v1.5（768 维），query 加 BGE 推荐的中文前缀 `为这个句子生成表示以用于检索相关文章：`，passage 不加；FAISS IndexFlatIP 内积检索
- **Hybrid**：BM25 + Dense 各取 top-100 候选，用 Reciprocal Rank Fusion (k=60) 融合后取 top-k

### 3.4 RAG Prompt 模板

```
[system]
你是一位专业的法律咨询助手。请参考下面提供的相关资料回答用户的法律问题。
如果资料与问题不相关，请基于你自己的法律知识回答；不要强行引用不相关的资料。
回答应当准确、专业、有理有据。

[user]
相关参考资料：

【参考资料 1】
问题：{retrieved_doc_1.input}
参考回答：{retrieved_doc_1.output}

【参考资料 2】
...

---

用户问题：{query}
```

**设计要点**：
- 明确告诉模型"资料可能不相关，可忽略"——降低被噪声带偏的概率
- 把检索文档放在用户问题**之前**，让模型先看材料再回答
- top-5 文档 + max_length=1024 + max_new_tokens=512，整体长度控制在 LoRA 训练时见过的范围内（避免超出训练分布）

### 3.5 评估方法

- **分词**：中文必须 jieba 分词后再算 BLEU/ROUGE，否则按字符算的指标偏低且不准
- **BLEU-4**：4-gram 精确匹配，smoothing_function=method1（避免短句被零匹配过度惩罚）
- **ROUGE-1/2/L**：F1 score（`rouge-chinese` 库）
- **公平对比**：所有三方都用 `do_sample=False`，保证生成确定性

---

## 4. 检索器消融实验

> 这一节是本项目最有故事性的部分。最初我预期 Hybrid 会全面胜过单路（Hybrid RAG 项目在 SciFact 上确实如此），结果完全不是这样。

### 4.1 Retrieval Recall

100 条 test query，用"法条号弱标签"评估 recall@5（弱标签定义：reference 中的法条号正则匹配 ∩ 检索到的文档中的法条号正则匹配 ≠ ∅）。59 条 reference 含法条号正则匹配，参与评估：

<table>
  <thead>
    <tr><th>Retriever</th><th>recall@5</th><th>mean_n_hits@5</th><th>检索耗时（100 query）</th></tr>
  </thead>
  <tbody>
    <tr><td>BM25 (jieba)</td><td>0.6441</td><td>1.76</td><td>12.8s</td></tr>
    <tr><td>Dense (bge-base-zh)</td><td><b>0.7119</b></td><td>1.73</td><td><b>0.7s</b></td></tr>
    <tr><td>Hybrid (RRF, k=60)</td><td>0.7119</td><td><b>1.93</b></td><td>15.5s</td></tr>
  </tbody>
</table>

**三个观察**：

1. **Dense 比 BM25 高 7 个百分点**——印证"中文短 query + 同义表达多"场景下 Dense 占优
2. **Hybrid 的 recall@5 = Dense**——意味着 BM25 没有 Dense 之外的独立信号（BM25 命中的 query 是 Dense 命中的子集）
3. **Hybrid 的 mean_n_hits 比 Dense 高 11.6%（1.93 vs 1.73）**——它的价值不在召回多，而在密度高（top-5 里塞了更多相关文档）

### 4.2 End-to-End: hybrid vs dense

那 mean_n_hits 多出来的 +0.2 条相关文档，能不能转化为生成质量提升？

<table>
  <thead>
    <tr><th>Metric</th><th>baseline</th><th>LoRA</th><th>LoRA+RAG (hybrid)</th><th>LoRA+RAG (dense)</th><th>hybrid vs dense</th></tr>
  </thead>
  <tbody>
    <tr><td>BLEU-4</td><td>0.0701</td><td>0.1441</td><td>0.2075</td><td><b>0.2100</b></td><td>-1.2%</td></tr>
    <tr><td>ROUGE-1</td><td>0.3376</td><td>0.4416</td><td><b>0.5167</b></td><td>0.5159</td><td>+0.1%</td></tr>
    <tr><td>ROUGE-2</td><td>0.1282</td><td>0.2219</td><td>0.3031</td><td><b>0.3074</b></td><td>-1.4%</td></tr>
    <tr><td>ROUGE-L</td><td>0.2251</td><td>0.3135</td><td><b>0.3943</b></td><td>0.3865</td><td>+2.0%</td></tr>
  </tbody>
</table>

**4 个指标 2 赢 2 输，平均差距 -0.11%**——hybrid 和 dense 在端到端上**统计意义等价**。

### 4.3 这个 negative result 怎么解释

检索层 hybrid 有 +11.6% mean_n_hits 的优势；生成层却几乎完全没体现。这个 "+11.6% → -0.11%" 的传导失败本身就是个有意思的发现。三个候选解释：

1. **信息饱和**（最可信）：top-5 里有 1.73 条相关文档已经够了，多 0.2 条几乎是同主题文档的冗余，没有新信息。这是检索 metric 与生成 metric 不同步的根本原因——检索追求"有多少相关"，生成只需要"够用就行"
2. **BM25 引入次相关文档稀释了高质量 dense 文档**：RRF 融合可能挤掉了 dense 的高排名结果，模型读了 BM25 的弱匹配反而被带偏
3. **模型容量瓶颈**：1.5B 模型对额外检索证据的吸收能力有限——但这个解释较弱，否则 RAG 整体也不该有 +44% 的 BLEU-4 提升

### 4.4 最终选择：Dense

基于以上消融，最终采用 **Dense 检索器**：
- 端到端指标略好（BLEU-4 0.2100 vs 0.2075）
- 检索速度 **18x 更快**（0.7s vs 12.8s 单路 BM25；vs 15.5s Hybrid）
- 代码简单，无需融合逻辑
- **奥卡姆剃刀**：当 hybrid 没明显好于 dense 时，选 dense

**这个发现的意义**：检索器堆叠不是免费午餐。简单的语义检索可能就够，特别是在 query 和 knowledge 同分布的窄领域（如本项目的法律 QA）。

---

## 5. Case Study

挑两个最具代表性的 case：一个 RAG 修复 LoRA 错误的成功案例，一个 RAG 引入退化的失败案例。

<details>
<summary><b>Case 1（成功）：RAG 修复 LoRA 引错的法条号</b> — id=43565, ROUGE-L 0.265→0.629</summary>

**Query**：某公司计划发行股票，需要在证券登记结算机构进行股份登记和结算账户设立，请问证券登记结算机构需要具备哪些条件？

**Gold（参考答案）摘要**：根据《证券法》**第一百四十六条**：自有资金不少于 2 亿元 + 必要场所设施 + 监管机构规定的其他条件；**第一百四十七条**：证券账户设立、存管过户、清算交收等 7 项职能。

**LoRA-only 预测**：
> 根据《证券法》**第一百五十九条**的规定，证券登记结算机构应当具备以下条件：[列出 4 条条件] ... 此外，《证券法》**第一百六十条**规定了证券登记结算机构不得从事的行为...

LoRA 引用了 159、160 条——**编造的法条号**。模板（"根据《XX法》第 X 条"）学会了，但具体数字不对，且条件内容也是凑出来的。

**LoRA+RAG 预测**：
> 根据《证券法》**第一百四十六条**的规定，证券登记结算机构需要具备以下条件：[正确的 3 项条件] ... 根据《证券法》**第一百四十七条**，证券登记结算机构的职能包括：[正确的 7 项职能]

法条号、条件内容、职能列表——全部正确。

**检索证据**：top-5 检索文档中有 5/5 命中目标法条号（146 或 147）。模型确实是从检索文档学到的，不是凑巧：

- `kb_028072`: "根据《证券法》第一百四十六条规定，要成立一个证券登记结算机构，需要满足以下条件：1. 自有资金不少于人民币二亿元..."

**为什么这个 case 是"金矿"**：它清晰地分离了 SFT 和 RAG 的不同价值——SFT 学的是"什么样的答案是合规的法律行文"（结构、术语、模板），RAG 学的是"具体的法条号和具体内容"（事实）。两者互补，不冗余。

</details>

<details>
<summary><b>Failure 1（失败）：RAG 触发模型重复退化</b> — id=76127, ROUGE-L 0.431→0.070</summary>

**Query 类型**：一条具体罪名 + 询问处罚标准的样本（涉及未成年人保护，原文细节略）

**Gold**：刑法第 301 条第 2 款相关规定（一段约 60 字的简洁条文表述）

**LoRA-only 预测**（简洁的 2 句话，基本正确）：ROUGE-L = 0.431。

**LoRA+RAG 预测**（节选）：
> 根据《中华人民共和国刑法》的相关规定，处罚标准如下：
> 1. ...处五年以下有期徒刑、拘役或者管制；
> 2. 如果 [一句关于该罪名构成的描述]；
> 3. 如果 [前述同一句话的细微变体]...
> [此模式重复 13 次直到 max_new_tokens 截断]

ROUGE-L = 0.070（**比 baseline 还低**）。这是经典的**重复退化（repetition collapse）**：模型陷在某个表达模板里出不来，同一句话被反复改写后输出，直至生成长度上限被截断。

**这个失败暴露什么**：
- 检索文档可能提供了某种"句式诱导"，让模型反复生成同一结构
- LoRA-only 时这种退化没出现，**说明退化是 RAG 引入的**
- 当前的 RAG prompt 模板没有内置防退化机制（如检测重复 n-gram、提高 repetition_penalty）

**这个 case 在简历项目里的价值**：诚实展示失败比展示完美成功更让面试官信任。如果被问"RAG 有什么缺点"，这是个具体的、可量化的回答，而不是泛泛而谈"会增加延迟"。

</details>

### 全局 case 统计

100 条 test 样本上的 LoRA-only vs LoRA+RAG 对比统计：

<table>
  <thead>
    <tr><th>类别</th><th>数量</th><th>占比</th></tr>
  </thead>
  <tbody>
    <tr><td>RAG 修复了法条号（LoRA 引错或漏引，RAG 引对）</td><td><b>29</b></td><td>29%</td></tr>
    <tr><td>RAG 丢失了法条号（LoRA 引对了，RAG 反而漏）</td><td>3</td><td>3%</td></tr>
    <tr><td>ROUGE-L 明显提升 (Δ &gt; 0.05)</td><td>45</td><td>45%</td></tr>
    <tr><td>ROUGE-L 明显下降 (Δ &gt; 0.05)</td><td>12</td><td>12%</td></tr>
  </tbody>
</table>

**净收益**：法条号修复 vs 丢失 = 29:3 ≈ **10:1**；ROUGE-L 提升 vs 下降 = 45:12 ≈ **3.75:1**。

---

## 6. 工程细节与踩坑

实操中遇到的问题，按时间顺序：

### 6.1 RTX 5070 Ti 是 Blackwell 架构（sm_120），PyTorch stable 不支持

第一次跑 baseline 推理时报 `no kernel image is available for execution on the device`。原因：5070 Ti 的 CUDA capability 是 sm_120（2025 年初发布），而 PyTorch stable 在项目期间最高只支持 sm_100。

**解决**：安装 PyTorch nightly cu128（`torch 2.12.0.dev20260408+cu128`）。

**教训**：新 GPU 出来 PyTorch stable 滞后 6-12 个月是常态。如果项目用最新硬件，第一步一定先验证 `torch.cuda.is_available()` 和 `torch.zeros(1).cuda()` 能否真的跑通——`is_available()` 返回 True 不代表能用，还得能跑一个 op。

### 6.2 save_total_limit=2 删了 epoch 2 的 best checkpoint

LoRA 训练时设了 `save_total_limit=2`（只保留最近 2 个 checkpoint）。Trainer 在 epoch 1.5、2.0、2.5 各保存一次，等 epoch 3.0 保存时，epoch 1.5 和 2.0 都被删了。但 epoch 2.0 的 eval_loss 是全程最低的 1.217，最终 epoch 3.0 的 1.225 反而高一点点。

**正确做法**：用 `load_best_model_at_end=True` + `metric_for_best_model="eval_loss"` + `greater_is_better=False`，配合 `save_strategy="steps"` 和 `evaluation_strategy="steps"`。

**教训**：生产代码必须保最优而不是保最近。本项目影响不大（差距 0.008），但生产场景可能差很多。

### 6.3 中文 BM25 必须用 jieba，不能复用英文 BM25 的空格分词

复用另一个 Hybrid RAG 项目（SciFact 英文）的 BM25 时，初版直接 `text.split()`。中文文本被切成一整个 token（因为中文不带空格），BM25 完全失效。

**修正**：所有 tokenize 改为 `jieba.lcut()`。

### 6.4 BGE 中文模型的 query prefix

BGE 中文模型在 query 端推荐加前缀 `为这个句子生成表示以用于检索相关文章：`，passage 端不加。这个细节对短 query 检索有显著提升，但 BGE 英文版（`bge-small-en-v1.5`）不需要——所以从英文项目迁移代码时容易漏掉。

### 6.5 Windows cmd 中文乱码

`type` 命令显示 jsonl 内容时中文乱码（GBK 解码 UTF-8 文件）。用 `chcp 65001` 切到 UTF-8 码页可解决，或者直接用 Python 一行命令读：

```cmd
python -c "import io,sys; sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8'); print(open('file.jsonl',encoding='utf-8').read())"
```

---

## 7. 局限与未来工作

### 7.1 评估的局限

- **41% test reference 不含法条号正则匹配**：法条号 recall@5 评估只能在 59% 样本上算，对剩下 41%（程序咨询、流程说明类问题）的检索质量没有直接度量
- **ROUGE-L 偏好冗长输出**：观察到部分 case（如 id=41055）LoRA 输出了 9 条编造法条但 ROUGE-L 反而较高——因为长且结构化的文本和 gold 的 LCS 更长。BLEU-4 对此更敏感（高阶 n-gram 必须精确匹配），所以本项目结论中 BLEU-4 是更可信的"准确性"代理

### 7.2 RAG 的失败模式

- **重复退化**（如 Case 76127）：12% 样本上 RAG 让 ROUGE-L 明显下降。缓解方案：在推理时设置 `repetition_penalty>1.1` 或加入重复 n-gram 检测
- **次相关文档稀释**：Hybrid vs Dense 的 negative result 暗示，盲目"塞更多文档"可能反而稀释信号

### 7.3 Query 端无处理

当前 RAG pipeline 对 query 是**直接拿原始 input 检索**——只有 BM25 的 jieba 分词和 Dense 的 BGE query 前缀（这两个都是检索器本身的需求，不算 query 优化）。**没有做**：

- **Query Rewriting**：用 LLM 把口语化 query 改写成检索友好形式（如"我老公背着我借钱" → "夫妻一方未告知配偶举债"）
- **Query Decomposition**：把复合 query 拆成子 query 分别检索后合并
- **HyDE**（Hypothetical Document Embeddings）：先让 LLM 生成"假设答案"，用假设答案而非原 query 检索
- **Multi-Query**：让 LLM 生成 query 变体，多次检索后融合

**当前的简化是合理的**：本项目 query 和知识库 key 同分布（都是中文短法律问题），Dense 检索器已经达到 recall@5 = 71%，query 优化的边际收益不大；而且 1.5B 模型本身有 hallucination 风险，让它做 HyDE 反而可能引入错误法条号污染检索。

**未来如果扩展，最值得先试的方向**：用更可靠的小模型（如不开 LoRA 的原版 Qwen-Instruct）做 query 的语义扩展，而非用本项目微调后的 LoRA 模型——避免微调可能引入的领域偏见污染检索。

### 7.4 SFT 的本质限制

- LoRA 学风格而不学事实——这是 SFT 的本质，不是本项目可解的。RAG 是当下的补丁，未来可能的方向：
  - **DPO 偏好对齐**：让模型学会"准确"vs"模板"的偏好
  - **更大数据**：8000 条已经能让 BLEU-4 翻倍，66000 条可能继续提升
  - **更大模型**：7B 或 14B 在 fact recall 上通常显著强于 1.5B

---

## 8. 项目结构

```
legal-qa-lora/
├── configs/
│   └── lora_config.yaml          # 超参配置
├── data/processed/
│   ├── train.jsonl               # 7,200 条
│   ├── val.jsonl                 # 400 条
│   ├── test.jsonl                # 400 条
│   └── knowledge_base.jsonl      # 58,347 条 RAG 检索源
├── scripts/
│   ├── prepare_data.py           # Day 1
│   ├── infer_baseline.py         # Day 2
│   ├── train_lora.py             # Day 3
│   ├── infer_lora.py             # Day 4
│   ├── evaluate.py               # Day 5
│   ├── prepare_rag_kb.py         # Day 6
│   ├── retrieval_ablation.py     # Day 6
│   ├── infer_lora_rag.py         # Day 6
│   ├── three_way_comparison.py   # Day 6
│   ├── four_way_comparison.py    # Day 6
│   └── case_study.py             # Day 6
├── src/
│   ├── dataset.py                # SFT Dataset 类
│   └── retrievers/
│       ├── bm25_retriever.py
│       ├── dense_retriever.py
│       └── hybrid_retriever.py
└── outputs/                       # gitignored
    ├── lora-final/                # LoRA adapter
    ├── *_predictions_full.jsonl   # 三方推理结果
    ├── retrieval_ablation.json
    ├── three_way_comparison.json
    ├── four_way_comparison.json
    └── case_studies.md
```

### 复现指南

```bash
# 1. 环境
conda create -n lora python=3.10 -y && conda activate lora
pip install torch --pre --index-url https://download.pytorch.org/whl/nightly/cu128
pip install transformers peft trl accelerate datasets
pip install jieba rouge-chinese nltk rank-bm25 sentence-transformers faiss-cpu pyyaml

# 2. 数据
export HF_ENDPOINT=https://hf-mirror.com  # 国内镜像
python scripts/prepare_data.py             # train/val/test 划分
python scripts/prepare_rag_kb.py           # RAG 知识库

# 3. 训练（约 45 分钟）
python scripts/train_lora.py

# 4. 推理 + 评估
python scripts/infer_baseline.py
python scripts/infer_lora.py
python scripts/infer_lora_rag.py --retriever dense --n-test 100
python scripts/evaluate.py

# 5. 消融与对比
python scripts/retrieval_ablation.py
python scripts/four_way_comparison.py
python scripts/case_study.py --lora-rag outputs/lora_rag_dense_predictions_full.jsonl
```

---

## 9. 致谢

- **数据集**: [DISC-Law-SFT](https://github.com/FudanDISC/DISC-LawLLM)（复旦 DISC 实验室）
- **基座模型**: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（阿里通义千问）
- **Embedding 模型**: [BAAI/bge-base-zh-v1.5](https://huggingface.co/BAAI/bge-base-zh-v1.5)（北京智源 BAAI）
- **方法**:
  - LoRA: [Hu et al., 2021](https://arxiv.org/abs/2106.09685)
  - Reciprocal Rank Fusion: [Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)

License: MIT
