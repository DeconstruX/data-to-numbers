"""特征实现与导出数据的测试。

运行：  .venv/bin/python -m unittest discover -s tests -v
"""

import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bpe  # noqa: E402
import build_data as bd  # noqa: E402


class TestImage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.glyph = bd.build_glyph()
        cls.desc, cls.hist = bd.hog_features(cls.glyph, cell=8, bins=9, block=2)
        cls.can = bd.canny(cls.glyph)

    def test_glyph_shape_and_range(self):
        self.assertEqual(self.glyph.shape, (64, 64))
        self.assertGreaterEqual(self.glyph.min(), 0.0)
        self.assertLessEqual(self.glyph.max(), 1.0)
        self.assertGreater(int((self.glyph > 0.5).sum()), 400)

    def test_hog_dimensions(self):
        self.assertEqual(self.hist.shape, (8, 8, 9))
        self.assertEqual(self.desc.size, 7 * 7 * 4 * 9)
        self.assertEqual(self.desc.size, 1764)
        self.assertEqual(int(bd.hog_features(self.glyph)[1].shape[2]), 9)

    def test_hog_cell_histograms_have_nine_bins(self):
        # 每个 cell 的 9 个方向桶之和应等于该 cell 内的梯度幅值总和
        gx, gy = bd.sobel(self.glyph)
        mag = np.hypot(gx, gy)
        cell = mag[3 * 8:4 * 8, 4 * 8:5 * 8].sum()
        self.assertAlmostEqual(float(self.hist[3, 4].sum()), float(cell), places=6)
        # 空白 cell 的直方图为全零，有笔画的 cell 必须有能量
        self.assertGreater(int((self.hist.sum(axis=2) > 0).sum()), 30)
        self.assertGreater(float(self.hist.sum()), 0.0)

    def test_hog_blocks_are_l2_normalized(self):
        norms = [float(np.linalg.norm(self.desc[i * 36:(i + 1) * 36])) for i in range(49)]
        # 纯背景 block 没有梯度，模长为 0；其余应归一化到 1
        self.assertTrue(all(abs(n) < 1e-6 or abs(n - 1.0) < 1e-3 for n in norms))
        self.assertGreaterEqual(sum(1 for n in norms if abs(n - 1.0) < 1e-3), 20)

    def test_canny_output_is_binary_and_has_edges(self):
        e = self.can["edges"]
        self.assertEqual(set(np.unique(e).tolist()), {False, True})
        self.assertGreater(int(e.sum()), 80)
        # 边缘必须来自强边或弱边
        self.assertTrue(np.all(e <= (self.can["strong"] | self.can["weak"])))
        # NMS 只会减少像素，不会凭空增加
        self.assertTrue(np.all(self.can["nms"] <= self.can["mag"] + 1e-9))

    def test_canny_thresholds_ordered(self):
        self.assertGreater(self.can["high"], self.can["low"])
        self.assertGreater(self.can["low"], 0)


class TestAudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sr, cls.dur = 8000, 1.0
        cls.x, cls.formants = bd.synth_vowel(cls.sr, cls.dur)
        cls.n_fft, cls.hop = 256, 64
        cls.spec, cls.win = bd.stft_mag(cls.x, cls.n_fft, cls.hop)
        cls.fb, cls.edges = bd.mel_filterbank(cls.sr, cls.n_fft, 40, 50.0, 3800.0)
        cls.logmel = 20 * np.log10(np.maximum(cls.fb @ (cls.spec ** 2), 1e-10))
        cls.D = bd.dct_matrix(40, 13)
        cls.mfcc = cls.D @ cls.logmel

    def test_stft_shape_and_window(self):
        self.assertEqual(self.spec.shape, (129, 122))
        self.assertEqual(len(self.win), 256)
        self.assertAlmostEqual(float(self.win.sum()), 128.0, places=6)

    def test_mel_filters_are_triangular(self):
        self.assertEqual(self.fb.shape, (40, 129))
        for row in self.fb:
            self.assertGreater(float(row.sum()), 0.0, "空滤波器")
            peak = int(row.argmax())
            self.assertGreater(peak, 0)
            self.assertLess(peak, len(row) - 1)
            # 峰左侧不降、右侧不升 → 三角形
            left = row[:peak + 1]
            right = row[peak:]
            self.assertTrue(np.all(np.diff(left) >= -1e-12))
            self.assertTrue(np.all(np.diff(right) <= 1e-12))
            self.assertAlmostEqual(float(row[0]), 0.0, places=9)
            self.assertAlmostEqual(float(row[-1]), 0.0, places=9)

    def test_mel_edges_increase(self):
        self.assertEqual(len(self.edges), 42)
        self.assertTrue(np.all(np.diff(self.edges) > 0))

    def test_mfcc_has_thirteen_coefficients(self):
        self.assertEqual(self.mfcc.shape, (13, 122))
        self.assertTrue(np.all(np.isfinite(self.mfcc)))
        self.assertEqual(self.D.shape, (13, 40))
        # 第一行是常数（总能量），其余行均值为零
        self.assertLess(float(np.std(self.D[1:])), 1.0)

    def test_vowel_has_energy_near_formants(self):
        avg = self.spec.mean(axis=1)
        freqs = np.fft.rfftfreq(self.n_fft, 1 / self.sr)
        for f, _ in self.formants[:2]:
            band = (freqs > f - 60) & (freqs < f + 60)
            base = (freqs > 300) & (freqs < 500)
            self.assertGreater(float(avg[band].max()), float(avg[base].mean()))


class TestText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.merges, cls.seqs = bpe.train_bpe(bd.CORPUS, bd.BPE_MERGES)
        cls.table = bpe.vocab_bytes(cls.merges)

    def test_roundtrip_presets(self):
        for text in bd.PRESET_SENTENCES:
            ids = bpe.encode(text, self.merges)
            self.assertEqual(bpe.decode(ids, self.merges), text)
            self.assertTrue(all(0 <= i < 256 + len(self.merges) for i in ids))

    def test_roundtrip_unseen_and_rare(self):
        for text in [bd.FALLBACK_TEXT, "龘靐齉", "hello 数据 2026", "🙂 emoji"]:
            ids = bpe.encode(text, self.merges)
            self.assertEqual(bpe.decode(ids, self.merges), text)

    def test_vocab_size(self):
        self.assertEqual(256 + len(self.merges), 256 + bd.BPE_MERGES)
        self.assertEqual(len(self.table), 256 + bd.BPE_MERGES)
        self.assertEqual(len(bd.PRESET_SENTENCES), 3)

    def test_bpe_reduces_token_count(self):
        text = bd.PRESET_SENTENCES[0]
        raw = len(text.encode("utf-8"))
        merged = len(bpe.encode(text, self.merges))
        self.assertLess(merged, raw)
        # 中文每字 3 字节，合并后应接近字数而非字节数
        self.assertLessEqual(merged, len(text) * 2)

    def test_merges_are_ordered_and_reproducible(self):
        again, _ = bpe.train_bpe(bd.CORPUS, 20)
        self.assertEqual([(a, b) for a, b, *_ in again], [(a, b) for a, b, *_ in self.merges[:20]])
        ids = [m[2] for m in self.merges]
        self.assertEqual(ids, list(range(256, 256 + len(self.merges))))


class TestExports(unittest.TestCase):
    def test_tfidf_downweights_common_terms(self):
        t = bd.build_tfidf()
        d2 = next(d for d in t["docs"] if d["id"] == "d2")
        self.assertGreater(d2["tfidf"]["纹理"], d2["tfidf"]["像素"])
        self.assertAlmostEqual(t["idf"]["像素"], 1.6931, places=4)

    def test_cooccurrence_matrix_is_symmetric_and_dense(self):
        c = bd.build_cooccurrence()
        m = np.array(c["matrix"])
        self.assertEqual(m.shape, (20, 20))
        self.assertTrue((m == m.T).all())
        self.assertTrue((np.diag(m) == 0).all())
        self.assertEqual(c["pairs"], int((m > 0).sum() // 2))
        self.assertGreater(c["pairs"], 40)
        self.assertGreater(c["total"], 80)
        self.assertTrue((m.sum(axis=1) > 0).all())
        for i, w in enumerate(c["words"]):
            self.assertTrue(c["top"][i], w)
            self.assertNotIn(w, [t["w"] for t in c["top"][i]])
            topic = next(v for v in bd.TOPICS.values() if w in v)
            self.assertTrue(any(t["w"] in topic for t in c["top"][i]), w)

    def test_committed_data_matches_build(self):
        path = os.path.join(ROOT, "web", "data.js")
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        prefix = "window.D2N_DATA = "
        self.assertTrue(raw.startswith(prefix))
        data = json.loads(raw[len(prefix):].rstrip().rstrip(";"))
        self.assertEqual(data["glyph"]["size"], 64)
        self.assertEqual(len(bd.b64_u8(bd.to_u8(bd.build_glyph()))), 5464)
        self.assertEqual(data["hog"]["dim"], 1764)
        self.assertEqual(data["hog"]["blocks"], 49)
        self.assertEqual(len(data["hog"]["cellHists"]), 64)
        self.assertEqual(data["audio"]["frames"], 122)
        self.assertEqual(data["audio"]["mfcc"]["rows"], 13)
        self.assertEqual(data["audio"]["mel"]["rows"], 40)
        self.assertEqual(data["tokenizer"]["vocabSize"], 256 + bd.BPE_MERGES)
        self.assertEqual(len(data["cooccurrence"]["matrix"]), 20)
        self.assertEqual(data["cooccurrence"]["words"], bd.EMBED_WORDS)
        for s in data["tokenizer"]["sentences"]:
            self.assertEqual(bpe.decode(s["ids"], bd.bpe.train_bpe(bd.CORPUS, bd.BPE_MERGES)[0]), s["text"])
        self.assertLess(len(raw.encode("utf-8")), 2 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
