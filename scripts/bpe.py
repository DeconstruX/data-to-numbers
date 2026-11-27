"""Byte-level BPE（字节对编码）：训练合并表、编码、解码。

纯 Python，不依赖第三方库。文本先转成 UTF-8 字节序列，初始词表就是
0..255 这 256 个字节；训练时反复找出现次数最多的相邻字节对，把它合并成
一个新符号（编号 256 起）。因此任何文本都能编码 —— 没有「未登录词」，
最差情况退回单个字节。
"""

from collections import Counter


def to_bytes(text):
    return list(text.encode("utf-8"))


def merge_pair(seq, a, b, new_id):
    """把 seq 中所有不重叠的相邻 (a, b) 换成 new_id，从左到右扫描。"""
    out = []
    i = 0
    n = len(seq)
    while i < n:
        if i < n - 1 and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def count_pairs(seqs):
    pairs = Counter()
    for s in seqs:
        for i in range(len(s) - 1):
            pairs[(s[i], s[i + 1])] += 1
    return pairs


def train_bpe(texts, num_merges):
    """返回 (merges, seqs, stats)。

    merges: [(a, b, new_id, count, example_ids)]，按学习顺序排列。
    之后编码必须按同样顺序套用这些合并。
    """
    seqs = [to_bytes(t) for t in texts]
    merges = []
    next_id = 256
    for _ in range(num_merges):
        pairs = count_pairs(seqs)
        if not pairs:
            break
        best_count = max(pairs.values())
        # 频次并列时取字典序最小的对，保证可复现
        a, b = min(p for p, c in pairs.items() if c == best_count)
        new_id = next_id
        next_id += 1
        example = None
        for s in seqs:
            if any(s[i] == a and s[i + 1] == b for i in range(len(s) - 1)):
                example = merge_pair(s, a, b, new_id)
                break
        seqs = [merge_pair(s, a, b, new_id) for s in seqs]
        merges.append((a, b, new_id, best_count, example))
    return merges, seqs


def encode(text, merges, as_new_ids=True):
    """按训练顺序套用合并表。as_new_ids=False 时返回原始字节。"""
    seq = to_bytes(text)
    for a, b, new_id, *_ in merges:
        seq = merge_pair(seq, a, b, new_id)
    if as_new_ids:
        return seq
    return seq


def vocab_bytes(merges):
    """编号 -> 字节串。0..255 是单字节，>=256 由合并表递归拼出。"""
    table = {i: bytes([i]) for i in range(256)}
    for a, b, new_id, *_ in merges:
        table[new_id] = table[a] + table[b]
    return table


def decode(ids, merges):
    table = vocab_bytes(merges)
    return b"".join(table[i] for i in ids).decode("utf-8")


def byte_label(chunk):
    """给一段字节做可读标签：能解成 UTF-8 就显示字符，否则显示十六进制。"""
    try:
        s = chunk.decode("utf-8")
        if s.isprintable() or s in ("\n", "\t"):
            return s
    except UnicodeDecodeError:
        pass
    return "⟨" + chunk.hex().upper() + "⟩"
