"""从零实现「数据变成数字」用到的全部特征提取，并导出 web/data.js。

只依赖 numpy（以及标准库 json / base64）。每个阶段都是手写的：

  文本  : one-hot、词袋、TF-IDF、字节级 BPE（见 bpe.py）、共现 + SVD 词向量
  图像  : 灰度、高斯模糊、Sobel 梯度、HOG、Canny（NMS + 双阈值 + 滞后）
  声音  : 分帧、Hann 窗、STFT、mel 滤波器组、对数、DCT-II → MFCC

运行：  .venv/bin/python scripts/build_data.py
"""

import base64
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpe  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web", "data.js")

GLYPH = 64


# ───────────────────────────── 基础工具 ─────────────────────────────


def b64_u8(arr):
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        raise ValueError("b64_u8 expects uint8")
    return base64.b64encode(a.tobytes()).decode("ascii")


def pack_u8(arr, vmin=None, vmax=None):
    """把浮点矩阵线性量化到 0..255，连同 min/max 一起导出，便于前端还原。"""
    a = np.asarray(arr, dtype=np.float64)
    lo = float(np.min(a)) if vmin is None else float(vmin)
    hi = float(np.max(a)) if vmax is None else float(vmax)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    q = np.clip((a - lo) / (hi - lo), 0, 1)
    return {"rows": int(q.shape[0]), "cols": int(q.shape[1]),
            "min": round(lo, 4), "max": round(hi, 4), "b64": b64_u8((q * 255).round().astype(np.uint8))}


# ───────────────────────────── 图像：字形 ─────────────────────────────


STROKES = [
    # (polyline in 0..1 坐标, 线宽, y 向下)
    ([(0.500, 0.055), (0.575, 0.145)], 0.075),                    # 点
    ([(0.215, 0.255), (0.680, 0.230), (0.645, 0.430)], 0.055),     # 横折
    ([(0.495, 0.220), (0.455, 0.790), (0.345, 0.705)], 0.055),     # 竖钩
    ([(0.455, 0.440), (0.120, 0.620)], 0.048),                     # 撇
    ([(0.500, 0.470), (0.885, 0.830)], 0.052),                     # 捺
    ([(0.235, 0.555), (0.375, 0.625)], 0.038),                     # 提
]


def seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    denom = vx * vx + vy * vy
    t = np.clip((wx * vx + wy * vy) / max(denom, 1e-12), 0.0, 1.0)
    dx = wx - t * vx
    dy = wy - t * vy
    return np.sqrt(dx * dx + dy * dy)


def build_glyph(size=GLYPH):
    """用若干条笔画折线 + 距离场抗锯齿，渲染出一个 64×64 灰度字形。

    笔画走向参考「永」字的八法（点、横、竖、钩、撇、捺、提），但这是程序合成
    的样本，不是字体渲染的原字。
    """
    ys, xs = np.mgrid[0:size, 0:size]
    px = (xs + 0.5) / size
    py = (ys + 0.5) / size
    ink = np.zeros((size, size), dtype=np.float64)
    for pts, width in STROKES:
        d = np.full((size, size), 1e9)
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            d = np.minimum(d, seg_dist(px, py, ax, ay, bx, by))
        # 软边缘：距离在 width/2 以内为 0，向外 1.5 像素内淡出
        edge = 1.5 / size
        alpha = np.clip((width / 2 - d) / edge + 0.5, 0.0, 1.0)
        ink = np.maximum(ink, alpha)
    ink = np.clip(ink, 0, 1)
    return ink


def to_u8(img):
    return np.clip(np.round(img * 255), 0, 255).astype(np.uint8)


# ───────────────────────────── 图像：梯度与 HOG ─────────────────────────────


def gaussian_kernel(sigma, radius=None):
    if radius is None:
        radius = max(1, int(round(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def convolve_sep(img, k):
    """可分离卷积：先横后竖，边界用 edge 复制。"""
    r = len(k) // 2
    pad = np.pad(img, ((0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(img)
    for i, w in enumerate(k):
        tmp += w * pad[:, i:i + img.shape[1]]
    pad2 = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(img)
    for i, w in enumerate(k):
        out += w * pad2[i:i + img.shape[0], :]
    return out


def sobel(img):
    """返回 gx, gy（未归一化，Sobel 3×3）。"""
    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)
    pad = np.pad(img, 1, mode="edge")
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    for i in range(3):
        for j in range(3):
            patch = pad[i:i + img.shape[0], j:j + img.shape[1]]
            gx += kx[i, j] * patch
            gy += ky[i, j] * patch
    return gx, gy


def hog_features(img, cell=8, bins=9, block=2):
    """方向梯度直方图。

    - 每个 cell×cell 像素统计 9 个方向 bin（0..180°，无符号梯度）
    - 2×2 个 cell 组成一个 block，block 内 4×9 维拼起来后做 L2 归一化
    - block 以 stride=1 滑动，所以 8×8 cell 的图得到 7×7 个 block
    返回 (descriptor, cell_hists)，cell_hists 形状 (cells_y, cells_x, bins)。
    """
    gx, gy = sobel(img)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    h, w = img.shape
    cy, cx = h // cell, w // cell
    hist = np.zeros((cy, cx, bins), dtype=np.float64)
    bin_idx = np.minimum((ang / (180.0 / bins)).astype(int), bins - 1)

    for yy in range(cy):
        for xx in range(cx):
            m = mag[yy * cell:(yy + 1) * cell, xx * cell:(xx + 1) * cell]
            b = bin_idx[yy * cell:(yy + 1) * cell, xx * cell:(xx + 1) * cell]
            np.add.at(hist[yy, xx], b.ravel(), m.ravel())

    blocks = []
    for by in range(cy - block + 1):
        for bx in range(cx - block + 1):
            v = hist[by:by + block, bx:bx + block].reshape(-1)
            v = v / math.sqrt(float((v ** 2).sum()) + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks), hist


# ───────────────────────────── 图像：Canny ─────────────────────────────


def bilinear(mm, x, y):
    """双线性插值采样，坐标越界时夹到边缘。"""
    h, w = mm.shape
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    return (mm[y0, x0] * (1 - fx) * (1 - fy) + mm[y0, x1] * fx * (1 - fy) +
            mm[y1, x0] * (1 - fx) * fy + mm[y1, x1] * fx * fy)


def non_max_suppression(mag, gx, gy):
    """沿梯度方向比较两侧邻居，只保留局部极大值。

    不用把角度量化成 4 个桶，而是直接沿 (gx, gy) 单位向量走 ±1 像素，
    用双线性插值取邻居值。这样 30° 这样的斜边也不会被分错桶。
    """
    safe = np.maximum(mag, 1e-12)
    dx = gx / safe
    dy = gy / safe
    h, w = mag.shape
    yy, xx = np.mgrid[0:h, 0:w]
    ahead = bilinear(mag, xx + dx, yy + dy)
    behind = bilinear(mag, xx - dx, yy - dy)
    keep = (mag >= ahead) & (mag >= behind)
    return np.where(keep, mag, 0.0)


def hysteresis(strong, weak):
    """从强边缘出发，沿 8 邻域把相连的弱边缘点亮。"""
    h, w = strong.shape
    keep = strong.copy()
    stack = list(zip(*np.nonzero(strong)))
    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and weak[ny, nx] and not keep[ny, nx]:
                    keep[ny, nx] = True
                    stack.append((ny, nx))
    return keep


def canny(img, sigma=1.4, low_ratio=0.4, high_pct=88.0):
    g = gaussian_kernel(sigma)
    blur = convolve_sep(convolve_sep(img, g), g)
    gx, gy = sobel(blur)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    nms = non_max_suppression(mag, gx, gy)
    nz = nms[nms > 0]
    high = float(np.percentile(nz, high_pct)) if nz.size else 0.0
    low = high * low_ratio
    strong = nms >= high
    weak = (nms >= low) & ~strong
    edges = hysteresis(strong, weak)
    return {
        "blur": blur, "mag": mag, "nms": nms, "dir": ang,
        "strong": strong, "weak": weak, "edges": edges,
        "high": high, "low": low,
    }


# ───────────────────────────── 声音 ─────────────────────────────


def synth_vowel(sr=8000, dur=1.0, f0=120.0):
    """合成一个元音：谐波源 + 三个共振峰（source-filter 模型）。

    共振峰就是声道对不同频率的放大倍数，用简单的共振曲线
    1 / (1 + ((f - F) / (BW/2))²) 叠出包络。这里用接近 /ɑ/ 的
    F1≈700 Hz、F2≈1150 Hz、F3≈2500 Hz。
    """
    formants = [(700.0, 130.0), (1150.0, 150.0), (2500.0, 240.0)]
    t = np.arange(int(sr * dur)) / sr
    f0_t = f0 * (1.0 + 0.010 * np.sin(2 * np.pi * 5.0 * t))
    phase = 2 * np.pi * np.cumsum(f0_t) / sr

    sig = np.zeros_like(t)
    for h in range(1, 40):
        fh = h * f0
        if fh >= sr / 2:
            break
        gain = 0.0
        for (F, BW) in formants:
            gain += 1.0 / (1.0 + ((fh - F) / (BW / 2.0)) ** 2)
        sig += (gain / h ** 0.7) * np.sin(h * phase)
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur - t) / 0.10)
    sig = sig * env
    sig = sig / max(np.max(np.abs(sig)), 1e-9)
    rng = np.random.default_rng(7)
    sig = sig + 0.004 * rng.standard_normal(sig.size)
    return sig / max(np.max(np.abs(sig)), 1e-9), formants


def stft_mag(x, n_fft=256, hop=64):
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)  # 周期 Hann
    frames = 1 + (len(x) - n_fft) // hop
    out = np.empty((n_fft // 2 + 1, frames), dtype=np.float64)
    for i in range(frames):
        seg = x[i * hop:i * hop + n_fft] * win
        out[:, i] = np.abs(np.fft.rfft(seg))
    return out, win


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr, n_fft, n_mels=40, fmin=50.0, fmax=None):
    fmax = sr / 2.0 if fmax is None else fmax
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        lo, ce, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (freqs - lo) / max(ce - lo, 1e-9)
        down = (hi - freqs) / max(hi - ce, 1e-9)
        fb[m] = np.clip(np.minimum(up, down), 0.0, None)
    return fb, edges


def dct_matrix(n_in, n_out):
    """DCT-II（正交归一化）。"""
    n = np.arange(n_in)
    k = np.arange(n_out)[:, None]
    d = np.cos(np.pi * (2 * n + 1) * k / (2 * n_in)) * np.sqrt(2.0 / n_in)
    d[0] /= np.sqrt(2.0)
    return d


def build_audio():
    sr, dur = 8000, 1.0
    x, formants = synth_vowel(sr, dur)
    n_fft, hop = 256, 64
    spec, _ = stft_mag(x, n_fft, hop)
    fb, edges = mel_filterbank(sr, n_fft, n_mels=40, fmin=50.0, fmax=3800.0)
    mel = fb @ (spec ** 2)
    logmel = 20.0 * np.log10(np.maximum(mel, 1e-10))
    D = dct_matrix(40, 13)
    mfcc = D @ logmel
    spec_db = 20.0 * np.log10(np.maximum(spec, 1e-6))

    # 波形画图用：每 10 个采样取一个峰值，保留形状
    step = 10
    n = x.size // step
    wave = x[:n * step].reshape(n, step)
    wave_pts = wave[np.arange(n), np.argmax(np.abs(wave), axis=1)].tolist()

    return {
        "sr": sr, "dur": dur, "nfft": n_fft, "hop": hop,
        "samples": int(x.size), "frames": int(spec.shape[1]),
        "wave": [round(v, 4) for v in wave_pts],
        "waveStep": step,
        "formants": [[round(f, 1), round(bw, 1)] for f, bw in formants],
        "spec": pack_u8(spec_db),
        "mel": pack_u8(logmel),
        "mfcc": pack_u8(mfcc),
        "filterbank": pack_u8(fb),
        "melEdges": [round(float(f), 1) for f in edges],
        "dct": {"nIn": 40, "nOut": 13},
    }


# ───────────────────────────── 文本 ─────────────────────────────

CORPUS = [
    "数据要变成数字，模型才能计算。",
    "文本、图像和声音都能写成数字。",
    "一个词可以表示成一个向量。",
    "向量里的每个数是一个特征。",
    "图像的像素是亮度采样值。",
    "把图像切成小块，每块变成一个向量。",
    "声音先分帧，再做傅里叶变换得到频谱。",
    "频谱经过梅尔滤波器组变成梅尔频谱。",
    "对梅尔频谱取对数，再做离散余弦变换。",
    "得到的十三个系数叫 MFCC。",
    "分词决定了一个句子被切成多少块。",
    "字节对编码从字符开始合并高频片段。",
    "中文的一个汉字通常占三个字节。",
    "词表越大，独热向量越长、越稀疏。",
    "词袋模型丢掉词序，只数词频。",
    "TF-IDF 降低常见词的权重。",
    "共现矩阵记录哪些词经常一起出现。",
    "词向量让意思相近的词靠得更近。",
    "上下文化的词向量会随句子变化。",
    "图像特征曾经靠手工设计。",
    "方向梯度直方图统计边缘的方向。",
    "Canny 边缘检测先平滑再求梯度。",
    "非极大值抑制把粗边变细。",
    "双阈值和滞后连接去掉零散噪点。",
    "深度学习把特征提取也交给模型学习。",
    "卷积网络直接吃像素，不需要手工特征。",
    "Vision Transformer 把图像切成 patch。",
    "每个 patch 展平后投影成一个 token。",
    "声音也可以被离散成 token。",
    "视频是很多帧图像，再加时间维。",
    "动作可以被离散成动作 token。",
    "同一个模型可以处理多种模态。",
    "token 是模型处理信息的基本单位。",
    "把一切变成 token，就可以用同一个架构。",
    "数字的精度和范围也是设计的一部分。",
    "采样率决定了声音每秒被记录多少次。",
    "比特深度决定了每个采样有多少级。",
    "颜色通常用三个通道表示。",
    "灰度图只有一个通道。",
    "特征归一化让不同量纲的数值可比。",
    "稀疏向量存储时可以只存非零位置。",
    "嵌入矩阵把编号映射成稠密向量。",
    "训练时嵌入矩阵的每一行都会被更新。",
    "BPE 的合并表就是一份可复用的分词规则。",
    "没有见过的字会退回成字节。",
    "像素、采样点和字符都是离散符号。",
    "模型看到的永远是数字张量。",
    "特征工程是把人类知识写进输入。",
    "表示学习是从数据里自己找特征。",
    "一个好的表示让后面的任务更容易。",
]

BPE_MERGES = 300

PRESET_SENTENCES = [
    "模型把数据变成向量。",
    "声音变成频谱。",
    "词表越大，向量越稀疏。",
]

FALLBACK_TEXT = "龘"


def load_label(chunk):
    return bpe.byte_label(chunk)


def build_tokenizer():
    merges, final_seqs = bpe.train_bpe(CORPUS, BPE_MERGES)
    table = bpe.vocab_bytes(merges)
    vocab_size = 256 + len(merges)

    sentences = []
    for text in PRESET_SENTENCES:
        ids = bpe.encode(text, merges)
        assert bpe.decode(ids, merges) == text
        sentences.append({
            "text": text,
            "ids": ids,
            "chars": len(text),
            "bytes": len(text.encode("utf-8")),
            "tokens": len(ids),
        })

    fb_ids = bpe.encode(FALLBACK_TEXT, merges)
    fallback = {
        "text": FALLBACK_TEXT,
        "ids": fb_ids,
        "bytes": len(FALLBACK_TEXT.encode("utf-8")),
    }

    walk = []
    for rank, (a, b, new_id, count, example) in enumerate(merges[:14], start=1):
        walk.append({
            "rank": rank,
            "count": int(count),
            "a": load_label(table[a]),
            "b": load_label(table[b]),
            "token": load_label(table[new_id]),
            "hex": table[new_id].hex(),
            "example": "".join(load_label(table[i]) for i in example[:24]) if example else "",
        })

    merge_table = [[a, b] for a, b, *_ in merges]
    return {
        "vocabSize": vocab_size,
        "baseVocab": 256,
        "merges": merge_table,
        "sentences": sentences,
        "fallback": fallback,
        "walk": walk,
        "corpusLines": len(CORPUS),
        "corpusBytes": sum(len(t.encode("utf-8")) for t in CORPUS),
        "tokensFinal": sum(len(s) for s in final_seqs),
    }


# ───────────────────────────── TF-IDF ─────────────────────────────

TFIDF_DOCS = [
    ("d1", "图像 像素 网格 亮度 通道".split()),
    ("d2", "图像 边缘 梯度 纹理 像素".split()),
    ("d3", "声音 波形 频率 频谱 分帧".split()),
    ("d4", "声音 频谱 梅尔 滤波器 系数".split()),
    ("d5", "文本 分词 词表 向量 句子".split()),
]


def build_tfidf():
    docs = [set(t) for _, t in TFIDF_DOCS]
    vocab = sorted({w for _, t in TFIDF_DOCS for w in t})
    idf = {}
    n = len(TFIDF_DOCS)
    for w in vocab:
        df = sum(1 for d in docs if w in d)
        idf[w] = math.log((1 + n) / (1 + df)) + 1.0
    rows = []
    for name, toks in TFIDF_DOCS:
        counts = {w: toks.count(w) for w in toks}
        total = len(toks)
        row = {}
        for w in vocab:
            tf = counts.get(w, 0) / total
            row[w] = round(tf * idf[w], 4)
        rows.append({"id": name, "tokens": toks, "tfidf": row})
    return {"docs": rows, "idf": {k: round(v, 4) for k, v in idf.items()},
            "vocab": vocab}


# ───────────────────────────── 共现矩阵 ─────────────────────────────

EMBED_WORDS = ["像素", "边缘", "纹理", "轮廓", "颜色",
               "波形", "频率", "共振峰", "噪声", "节奏",
               "词语", "句子", "词表", "语法", "标点",
               "参数", "损失", "梯度", "学习率", "迭代"]

TOPICS = {
    "图像": ["像素", "边缘", "纹理", "轮廓", "颜色"],
    "声音": ["波形", "频率", "共振峰", "噪声", "节奏"],
    "文本": ["词语", "句子", "词表", "语法", "标点"],
    "训练": ["参数", "损失", "梯度", "学习率", "迭代"],
}

# 29 句人工撰写的小语料：每句都含有多个目标词，这样共现矩阵不会太稀疏。
COOC_CORPUS = [
    "像素组成图像，边缘和纹理勾出轮廓，颜色决定明暗。",
    "图像里每个像素都有颜色，边缘处的像素变化最快。",
    "纹理是重复的图案，轮廓是闭合的边界。",
    "提取边缘之前，先看像素的颜色和纹理。",
    "颜色和纹理一起决定表面的外观，边缘把它们分开。",
    "像素网格越密，边缘和轮廓越清楚。",
    "波形随时间起伏，频率决定音高。",
    "频率越高，波形越密，共振峰决定音色。",
    "噪声会污染波形，也会让频率更难估计。",
    "节奏是时间上的模式，和频率、共振峰都不同。",
    "一段波形里可以找到频率、共振峰和噪声。",
    "共振峰的位置决定元音，节奏决定快慢。",
    "词语组成句子，词表记录所有词语。",
    "语法决定词语的顺序，标点帮助断句。",
    "句子越长，词表里出现的词语越多。",
    "标点不是词语，但会影响句子的切分。",
    "语法规则描述句子如何由词语构成。",
    "词表越大，词语和句子的编号越多。",
    "参数沿着负梯度更新，学习率决定步长。",
    "损失衡量误差，梯度指出下降方向。",
    "迭代很多次，参数逐渐稳定，损失下降。",
    "学习率太大，参数会越过损失的最小值。",
    "梯度由损失对参数求导得到，迭代重复这个过程。",
    "损失不降时，可以调小学习率再迭代。",
    "图像的像素和声音的波形都是采样值。",
    "词表和码本都是离散索引，损失和梯度都来自训练。",
    "像素、词语和波形最后都变成向量。",
    "颜色通道和频率通道是两种不同的维度。",
    "边缘和轮廓描述形状，共振峰和节奏描述声音。",
]


def build_cooccurrence(window=4):
    """统计目标词在窗口内的共现次数。

    中文没有空格，这里在每句里按字符位置扫描目标词，把命中的词按出现顺序
    排成一个序列，再对相距 window 以内的词对计数。这不是分词器，只是为
    20 个词构造共现矩阵的演示代码。
    """
    words = EMBED_WORDS
    V = len(words)
    co = np.zeros((V, V), dtype=np.int64)
    for line in COOC_CORPUS:
        pos = []
        for w in words:
            start = 0
            while True:
                j = line.find(w, start)
                if j < 0:
                    break
                pos.append((j, words.index(w)))
                start = j + len(w)
        pos.sort()
        seq = [w for _, w in pos]
        for i in range(len(seq)):
            for j in range(i + 1, min(i + window, len(seq))):
                if seq[i] == seq[j]:
                    continue
                co[seq[i], seq[j]] += 1
                co[seq[j], seq[i]] += 1

    top = []
    for i in range(V):
        order = sorted(((int(c), words[j]) for j, c in enumerate(co[i]) if c > 0),
                       key=lambda t: (-t[0], t[1]))[:4]
        top.append([{"w": w, "count": c} for c, w in order])

    return {
        "words": words,
        "matrix": co.tolist(),
        "sentences": len(COOC_CORPUS),
        "pairs": int((co > 0).sum() // 2),
        "total": int(co.sum() // 2),
        "topics": [{"name": k, "words": v} for k, v in TOPICS.items()],
        "top": top,
    }


# ───────────────────────────── 主流程 ─────────────────────────────


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    glyph = build_glyph()
    gx, gy = sobel(glyph)
    gmag = np.hypot(gx, gy)

    desc, cell_hist = hog_features(glyph, cell=8, bins=9, block=2)
    blocks = (glyph.shape[0] // 8 - 1) * (glyph.shape[1] // 8 - 1)
    block_norms = [float(np.linalg.norm(desc[i * 36:(i + 1) * 36])) for i in range(blocks)]

    can = canny(glyph)

    # 每个 cell 直方图归一化后导出（前端画 9 根柱子）
    hist_norm = cell_hist / np.maximum(cell_hist.sum(axis=2, keepdims=True), 1e-9)

    data = {
        "meta": {
            "glyphSize": GLYPH,
            "generatedBy": "scripts/build_data.py",
            "corpusLines": len(CORPUS),
        },
        "glyph": {"size": GLYPH, "b64": b64_u8(to_u8(glyph))},
        "gradient": {
            "mag": pack_u8(gmag, 0.0, float(gmag.max())),
            "max": round(float(gmag.max()), 3),
        },
        "hog": {
            "cell": 8, "bins": 9, "block": 2,
            "cellsX": int(cell_hist.shape[1]), "cellsY": int(cell_hist.shape[0]),
            "blocks": blocks, "dim": int(desc.size),
            "cellHists": [[round(float(v), 4) for v in row] for row in hist_norm.reshape(-1, 9)],
            "blockNormMin": round(min(block_norms), 4),
            "blockNormMax": round(max(block_norms), 4),
        },
        "canny": {
            "blur": pack_u8(can["blur"], 0.0, 1.0),
            "mag": pack_u8(can["mag"], 0.0, float(can["mag"].max())),
            "nms": pack_u8(can["nms"], 0.0, float(can["nms"].max())),
            "dir": pack_u8(can["dir"], 0.0, 180.0),
            "strong": {"size": GLYPH, "b64": b64_u8(can["strong"].astype(np.uint8) * 255)},
            "weak": {"size": GLYPH, "b64": b64_u8(can["weak"].astype(np.uint8) * 255)},
            "edges": {"size": GLYPH, "b64": b64_u8(can["edges"].astype(np.uint8) * 255)},
            "low": round(can["low"], 3),
            "high": round(can["high"], 3),
            "strongCount": int(can["strong"].sum()),
            "weakCount": int(can["weak"].sum()),
            "edgeCount": int(can["edges"].sum()),
        },
        "audio": build_audio(),
        "tokenizer": build_tokenizer(),
        "tfidf": build_tfidf(),
        "cooccurrence": build_cooccurrence(),
    }

    payload = "window.D2N_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(payload)

    size = os.path.getsize(OUT)
    print("wrote", OUT, f"{size/1024:.1f} KiB")
    print("glyph ink px:", int((glyph > 0.2).sum()), "| hog dim:", desc.size,
          "| edges:", data["canny"]["edgeCount"])
    print("bpe vocab:", data["tokenizer"]["vocabSize"],
          "| tokens:", [s["tokens"] for s in data["tokenizer"]["sentences"]])


if __name__ == "__main__":
    main()
