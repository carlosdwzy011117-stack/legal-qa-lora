"""
Day 1: 数据清洗 + 训练集构造

输入：data/disc-law-sft/DISC-Law-SFT-Pair-QA-released.jsonl（原始数据，约 9 万条）
输出：
  - data/processed/train.jsonl  训练集
  - data/processed/val.jsonl    验证集
  - data/processed/test.jsonl   测试集（少量，做 case study 用）

清洗规则：
  1. 过滤 input 或 output 为空的样本
  2. 过滤 input 过长（>200 字符）或 output 过长（>1500 字符）的样本
     —— 控制训练显存 + 4070 Ti 12G 友好
  3. 过滤 output 过短（<30 字符）的样本（太短没法学到东西）
  4. 去重（input 完全一致的只保留一条）
"""

import json
import random
from pathlib import Path

# ========== 配置 ==========
INPUT_PATH = "data/disc-law-sft/DISC-Law-SFT-Pair-QA-released.jsonl"
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 抽样数量（为了快速训练，不用全 9 万条）
SAMPLE_SIZE = 8000     # 总共抽 8000 条，4070 Ti 训练 1 个 epoch 约 30 分钟
TRAIN_RATIO = 0.9
VAL_RATIO = 0.05
# TEST = 剩余 0.05

# 清洗阈值
MAX_INPUT_LEN = 200
MIN_OUTPUT_LEN = 30
MAX_OUTPUT_LEN = 1500

# 固定随机种子（可复现）
RANDOM_SEED = 42


def load_raw(path):
    """加载原始 jsonl"""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def clean(samples):
    """清洗：长度过滤 + 去重"""
    seen_inputs = set()
    cleaned = []
    stats = {
        "total": len(samples),
        "empty": 0,
        "too_long_input": 0,
        "too_long_output": 0,
        "too_short_output": 0,
        "duplicate": 0,
        "kept": 0,
    }

    for s in samples:
        inp = s.get("input", "").strip()
        out = s.get("output", "").strip()

        # 空过滤
        if not inp or not out:
            stats["empty"] += 1
            continue

        # 长度过滤
        if len(inp) > MAX_INPUT_LEN:
            stats["too_long_input"] += 1
            continue
        if len(out) > MAX_OUTPUT_LEN:
            stats["too_long_output"] += 1
            continue
        if len(out) < MIN_OUTPUT_LEN:
            stats["too_short_output"] += 1
            continue

        # 去重
        if inp in seen_inputs:
            stats["duplicate"] += 1
            continue
        seen_inputs.add(inp)

        cleaned.append(s)
        stats["kept"] += 1

    return cleaned, stats


def split(samples, train_ratio, val_ratio):
    """随机切分 train/val/test"""
    random.seed(RANDOM_SEED)
    random.shuffle(samples)

    n = len(samples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = samples[:n_train]
    val = samples[n_train:n_train + n_val]
    test = samples[n_train + n_val:]

    return train, val, test


def save_jsonl(samples, path):
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main():
    print(f"[1/4] Loading raw data from {INPUT_PATH}...")
    raw = load_raw(INPUT_PATH)
    print(f"      Loaded {len(raw)} samples.\n")

    print(f"[2/4] Cleaning...")
    cleaned, stats = clean(raw)
    print(f"      Stats: {json.dumps(stats, indent=2, ensure_ascii=False)}\n")

    print(f"[3/4] Sampling {SAMPLE_SIZE} from {len(cleaned)} cleaned samples...")
    random.seed(RANDOM_SEED)
    if len(cleaned) > SAMPLE_SIZE:
        sampled = random.sample(cleaned, SAMPLE_SIZE)
    else:
        sampled = cleaned
        print(f"      WARN: cleaned size ({len(cleaned)}) <= SAMPLE_SIZE, using all.")
    print(f"      Sampled: {len(sampled)}\n")

    print(f"[4/4] Splitting into train/val/test...")
    train, val, test = split(sampled, TRAIN_RATIO, VAL_RATIO)
    print(f"      train: {len(train)}, val: {len(val)}, test: {len(test)}\n")

    save_jsonl(train, OUTPUT_DIR / "train.jsonl")
    save_jsonl(val, OUTPUT_DIR / "val.jsonl")
    save_jsonl(test, OUTPUT_DIR / "test.jsonl")
    print(f"Done. Saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()