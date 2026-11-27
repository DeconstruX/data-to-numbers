/* DeconstruX · data-to-numbers — 页面交互，纯原生 JS */

(() => {
  "use strict";

  const D = window.D2N_DATA;
  if (!D) return;

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const C = {
    amber: "#f2b544",
    sky: "#7dd3fc",
    rose: "#fb7185",
    green: "#34d399",
    ink: "#ece9e2",
    prose: "#c6cbd4",
    muted: "#98a2b3",
    dim: "#6b7280",
    line: "rgba(255,255,255,.10)",
    grid: "rgba(255,255,255,.06)",
    panel: "#090c11",
  };
  const MONO = '11px "SFMono-Regular", Menlo, Consolas, monospace';
  const MONO_S = '9.5px "SFMono-Regular", Menlo, Consolas, monospace';
  const SANS = '12px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';

  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const pad2 = (n) => String(n).padStart(2, "0");

  /* ───────── 解码 ───────── */

  function b64bytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function unpack(p) {
    const q = b64bytes(p.b64);
    const data = new Float32Array(q.length);
    const span = p.max - p.min;
    for (let i = 0; i < q.length; i++) data[i] = p.min + (span * q[i]) / 255;
    return { data, rows: p.rows, cols: p.cols, min: p.min, max: p.max };
  }

  const glyph = b64bytes(D.glyph.b64);
  const GSIZE = D.glyph.size;

  /* ───────── 画布 ───────── */

  function fit(canvas, height) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width || canvas.parentElement.clientWidth || 320));
    const h = Math.max(1, Math.round(height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function text(ctx, value, x, y, color = C.dim, align = "left", font = MONO) {
    ctx.fillStyle = color;
    ctx.font = font;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(value, x, y);
  }

  function line(ctx, x1, y1, x2, y2, color = C.grid, width = 1) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  /* ───────── 色带 ───────── */

  function ramp(stops, t) {
    const v = clamp(t, 0, 1);
    for (let i = 1; i < stops.length; i++) {
      const [p0, c0] = stops[i - 1];
      const [p1, c1] = stops[i];
      if (v <= p1) {
        const k = (v - p0) / Math.max(p1 - p0, 1e-6);
        return [0, 1, 2].map((j) => Math.round(c0[j] + (c1[j] - c0[j]) * k));
      }
    }
    return stops[stops.length - 1][1];
  }

  const HEAT = [
    [0, [7, 9, 13]],
    [0.2, [15, 37, 58]],
    [0.44, [31, 111, 139]],
    [0.66, [125, 211, 252]],
    [0.85, [242, 181, 68]],
    [1, [255, 246, 220]],
  ];

  const DIVERGE = [
    [0, [251, 113, 133]],
    [0.38, [80, 36, 48]],
    [0.5, [10, 13, 19]],
    [0.62, [26, 60, 84]],
    [1, [125, 211, 252]],
  ];

  const GRAYRAMP = [
    [0, [10, 12, 17]],
    [1, [244, 238, 226]],
  ];

  function bitmap(rows, cols, fn) {
    const c = document.createElement("canvas");
    c.width = cols;
    c.height = rows;
    const cx = c.getContext("2d");
    const img = cx.createImageData(cols, rows);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const rgb = fn(x, y);
        const i = (y * cols + x) * 4;
        img.data[i] = rgb[0];
        img.data[i + 1] = rgb[1];
        img.data[i + 2] = rgb[2];
        img.data[i + 3] = 255;
      }
    }
    cx.putImageData(img, 0, 0);
    return c;
  }

  function drawBitmap(ctx, bmp, x, y, w, h) {
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(bmp, x, y, w, h);
    ctx.restore();
  }

  const cache = new Map();
  function glyphBmp() {
    if (!cache.has("glyph")) {
      cache.set("glyph", bitmap(GSIZE, GSIZE, (x, y) =>
        ramp(GRAYRAMP, glyph[y * GSIZE + x] / 255)));
    }
    return cache.get("glyph");
  }

  function packedBmp(key, pack, stops, flipY = false) {
    if (!cache.has(key)) {
      const p = pack.data ? pack : unpack(pack);
      cache.set(key, bitmap(p.rows, p.cols, (x, y) => {
        const yy = flipY ? p.rows - 1 - y : y;
        const v = p.data[yy * p.cols + x];
        const t = (v - p.min) / Math.max(p.max - p.min, 1e-9);
        return ramp(stops, t);
      }));
    }
    return cache.get(key);
  }

  function binBmp(key, arr, size, onColor) {
    if (!cache.has(key)) {
      cache.set(key, bitmap(size, size, (x, y) => {
        const v = arr[y * size + x];
        return v > 0 ? onColor : [9, 12, 17];
      }));
    }
    return cache.get(key);
  }

  /* ───────── 按钮组 ───────── */

  function buildSeg(container, labels, active, onPick) {
    container.innerHTML = "";
    labels.forEach((label, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.setAttribute("aria-pressed", String(i === active));
      b.addEventListener("click", () => {
        $$("button", container).forEach((el) => el.setAttribute("aria-pressed", "false"));
        b.setAttribute("aria-pressed", "true");
        onPick(i);
      });
      container.appendChild(b);
    });
  }

  /* ───────── 00 · 图 → 数字 ───────── */

  function drawRepr() {
    const canvas = $("#reprCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 260);
    const side = Math.min(h - 44, w * 0.42);
    const gx = 12;
    const gy = 26;
    drawBitmap(ctx, glyphBmp(), gx, gy, side, side);
    ctx.strokeStyle = C.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(gx + 0.5, gy + 0.5, side - 1, side - 1);
    text(ctx, "64 × 64", gx + side / 2, gy - 12, C.dim, "center", MONO_S);

    const nx = gx + side + 22;
    const cell = Math.min((w - nx - 12) / 8, (h - gy - 14) / 8);
    const ox = nx;
    const oy = gy + 2;
    text(ctx, "第 24–31 行 / 第 20–27 列", ox, gy - 12, C.dim, "left", MONO_S);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const v = glyph[(24 + r) * GSIZE + (20 + c)];
        const x = ox + c * cell;
        const y = oy + r * cell;
        const t = v / 255;
        ctx.fillStyle = `rgba(242,181,68,${0.04 + t * 0.5})`;
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
        text(ctx,
          String(v),
          x + cell / 2,
          y + cell / 2,
          t > 0.5 ? "#1a1305" : (v > 20 ? C.ink : C.dim),
          "center", `${Math.max(8, Math.min(10, cell * 0.34))}px monospace`);
      }
    }
    text(ctx, "→ 排成一维向量，长度 4096", w / 2, h - 8, C.muted, "center", MONO_S);
  }

  /* ───────── 01 · 分词与独热 ───────── */

  const enc = new TextEncoder();
  const decFatal = new TextDecoder("utf-8", { fatal: true });

  const vocab = [];
  for (let i = 0; i < 256; i++) vocab[i] = [i];
  D.tokenizer.merges.forEach((m, k) => {
    vocab[256 + k] = vocab[m[0]].concat(vocab[m[1]]);
  });

  function hexLabel(bytes) {
    return "⟨" + bytes.map((b) => b.toString(16).toUpperCase().padStart(2, "0")).join("") + "⟩";
  }

  function tokenLabel(id) {
    const bytes = vocab[id];
    if (!bytes) return "?";
    try {
      const s = decFatal.decode(new Uint8Array(bytes));
      if (s.length && !/[\u0000-\u0008]/.test(s)) return s;
    } catch (e) { /* 解不出来就显示十六进制 */ }
    return hexLabel(bytes);
  }

  function encodeBPE(str, upto) {
    let seq = Array.from(enc.encode(str));
    const merges = D.tokenizer.merges;
    const n = Math.min(upto == null ? merges.length : upto, merges.length);
    for (let k = 0; k < n; k++) {
      const a = merges[k][0];
      const b = merges[k][1];
      const out = [];
      for (let i = 0; i < seq.length;) {
        if (i < seq.length - 1 && seq[i] === a && seq[i + 1] === b) {
          out.push(256 + k);
          i += 2;
        } else {
          out.push(seq[i]);
          i += 1;
        }
      }
      seq = out;
    }
    return seq;
  }

  const tokState = { sent: 0, sel: 0 };

  function chip(id, extraClass) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip" + (extraClass ? " " + extraClass : "");
    const label = document.createElement("span");
    label.textContent = tokenLabel(id);
    const sub = document.createElement("span");
    sub.className = "id";
    sub.textContent = String(id);
    b.appendChild(label);
    b.appendChild(sub);
    return b;
  }

  function drawOneHot(id) {
    const canvas = $("#onehotCanvas");
    const { ctx, w, h } = fit(canvas, 120);
    const cols = w < 420 ? 32 : 62;
    const rows = Math.ceil(D.tokenizer.vocabSize / cols);
    const cw = w / cols;
    const ch = (h - 20) / rows;
    const cell = Math.min(cw - 1.5, ch - 1.5);
    const ox = (w - cols * cw) / 2;
    for (let i = 0; i < D.tokenizer.vocabSize; i++) {
      const r = Math.floor(i / cols);
      const c = i % cols;
      const x = ox + c * cw + (cw - cell) / 2;
      const y = 4 + r * ch + (ch - cell) / 2;
      ctx.fillStyle = i === id ? C.amber : "rgba(255,255,255,.075)";
      ctx.fillRect(x, y, cell, cell);
    }
    text(ctx, `${D.tokenizer.vocabSize} 维中的第 ${id} 位`, ox + 2, h - 8, C.muted, "left", MONO_S);
    text(ctx, `其余 ${D.tokenizer.vocabSize - 1} 位 = 0`, w - 2, h - 8, C.dim, "right", MONO_S);
  }

  function renderTokens() {
    const s = D.tokenizer.sentences[tokState.sent];
    $("#tokSentence").textContent = s.text;
    const ids = encodeBPE(s.text);
    const box = $("#tokChips");
    box.innerHTML = "";
    if (tokState.sel >= ids.length) tokState.sel = 0;
    ids.forEach((id, i) => {
      const c = chip(id);
      if (i === tokState.sel) c.classList.add("on");
      c.addEventListener("click", () => {
        tokState.sel = i;
        $$(".chip", box).forEach((el, k) => el.classList.toggle("on", k === i));
        drawOneHot(id);
        $("#onehotCaption").textContent =
          `第 ${i + 1} 个 token「${tokenLabel(id)}」→ id ${id}。整条带子里只有这一格是 1。`;
      });
      box.appendChild(c);
    });

    const bytes = enc.encode(s.text).length;
    const dens = (1 / D.tokenizer.vocabSize) * 100;
    $("#tokStats").innerHTML =
      `<span>字符</span> <b>${s.chars}</b>` +
      `<span>字节</span> <b>${bytes}</b>` +
      `<span>token</span> <b>${ids.length}</b>` +
      `<span>词表</span> <b>${D.tokenizer.vocabSize}</b>` +
      `<span>非零占比</span> <b>${dens.toFixed(3)}%</b>`;
    $("#tokSparsity").textContent = `1 / ${D.tokenizer.vocabSize} = ${dens.toFixed(2)}% 非零`;

    const fb = D.tokenizer.fallback;
    const fbIds = encodeBPE(fb.text);
    const fbBox = $("#fallbackRow");
    fbBox.innerHTML = `<b>字节回退</b>：「${fb.text}」不在任何一次合并的结果里，但不会报错 —— 它退化成 ${fb.bytes} 个字节 token。`;
    const wrap = document.createElement("div");
    wrap.className = "chips";
    wrap.style.margin = "6px 0 0";
    fbIds.forEach((id) => wrap.appendChild(chip(id, "byte")));
    fbBox.appendChild(wrap);
    drawOneHot(ids[tokState.sel] ?? ids[0]);
  }

  function initTokens() {
    const preset = $("#tokPresets");
    if (!preset) return;
    buildSeg(preset, D.tokenizer.sentences.map((_, i) => "句子 " + (i + 1)), 0, (i) => {
      tokState.sent = i;
      tokState.sel = 0;
      renderTokens();
    });
    renderTokens();
  }

  /* ───────── 02 · TF-IDF ───────── */

  const tfState = { doc: 0 };

  function drawTfidf() {
    const canvas = $("#tfidfCanvas");
    if (!canvas) return;
    const doc = D.tfidf.docs[tfState.doc];
    const items = Object.entries(doc.tfidf)
      .filter(([, v]) => v > 0)
      .sort((a, b) => b[1] - a[1]);
    const { ctx, w, h } = fit(canvas, 230);
    const left = Math.min(70, w * 0.22);
    const maxV = Math.max(...items.map(([, v]) => v), 0.0001);
    const rowH = Math.min(26, (h - 26) / items.length);
    items.forEach(([word, v], i) => {
      const y = 14 + i * rowH;
      text(ctx, word, left - 8, y + rowH / 2 - 4, C.prose, "right", SANS);
      const bw = ((w - left - 54) * v) / maxV;
      ctx.fillStyle = "rgba(242,181,68,.62)";
      ctx.fillRect(left, y + 2, Math.max(2, bw), rowH - 10);
      text(ctx, v.toFixed(3), left + Math.max(2, bw) + 6, y + rowH / 2 - 4, C.muted, "left", MONO_S);
    });
    text(ctx, `文档 ${doc.id} · ${doc.tokens.length} 个词`, 2, h - 7, C.dim, "left", MONO_S);
    $("#tfidfReadout").textContent = `d${tfState.doc + 1} · 峰值 ${maxV.toFixed(3)}`;

    const body = $("#idfTable tbody");
    body.innerHTML = "";
    Object.entries(D.tfidf.idf)
      .sort((a, b) => b[1] - a[1])
      .forEach(([word, idf]) => {
        const df = D.tfidf.docs.filter((d) => d.tfidf[word] > 0).length;
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${word}</td><td>${df}</td><td>${idf.toFixed(3)}</td>`;
        body.appendChild(tr);
      });
  }

  function initTfidf() {
    const box = $("#tfidfDocs");
    if (!box) return;
    buildSeg(box, D.tfidf.docs.map((d) => d.id), 0, (i) => {
      tfState.doc = i;
      drawTfidf();
    });
    drawTfidf();
  }

  /* ───────── 03 · 共现矩阵 ───────── */

  const COOC = D.cooccurrence;
  const coocState = { row: 0, cell: null };

  const COOC_RAMP = [
    [0, [12, 15, 22]],
    [0.16, [44, 33, 18]],
    [0.46, [150, 104, 30]],
    [0.74, [242, 181, 68]],
    [1, [255, 241, 208]],
  ];

  function coocLayout(w, h) {
    const n = COOC.words.length;
    const padL = Math.min(58, Math.max(46, w * 0.16));
    const padT = 12;
    const padB = 8;
    const size = Math.min(w - padL - 14, h - padT - padB);
    return { n, padL, padT, size, cell: size / n, x0: padL, y0: padT + (h - padT - padB - size) / 2 };
  }

  function drawCooc() {
    const canvas = $("#coocCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 360);
    const L = coocLayout(w, h);
    const words = COOC.words;
    const max = Math.max(1, ...COOC.matrix.map((r) => Math.max(...r)));

    for (let r = 0; r < L.n; r++) {
      for (let c = 0; c < L.n; c++) {
        const v = COOC.matrix[r][c];
        const rgb = ramp(COOC_RAMP, v === 0 ? 0 : 0.1 + 0.9 * Math.sqrt(v / max));
        ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
        ctx.fillRect(L.x0 + c * L.cell, L.y0 + r * L.cell, L.cell + 0.6, L.cell + 0.6);
      }
    }

    ctx.strokeStyle = "rgba(9,12,17,.9)";
    ctx.lineWidth = 1.5;
    [5, 10, 15].forEach((i) => {
      const p = L.x0 + i * L.cell;
      ctx.beginPath();
      ctx.moveTo(p, L.y0);
      ctx.lineTo(p, L.y0 + L.size);
      ctx.stroke();
      const q = L.y0 + i * L.cell;
      ctx.beginPath();
      ctx.moveTo(L.x0, q);
      ctx.lineTo(L.x0 + L.size, q);
      ctx.stroke();
    });

    words.forEach((word, r) => {
      text(ctx, word, L.x0 - 6, L.y0 + (r + 0.5) * L.cell,
        r === coocState.row ? C.amber : C.muted, "right", '9.5px "SFMono-Regular", monospace');
    });

    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2;
    ctx.strokeRect(L.x0 - 0.5, L.y0 + coocState.row * L.cell - 0.5, L.size + 1, L.cell + 1);

    if (coocState.cell) {
      const [r, c] = coocState.cell;
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(L.x0 + c * L.cell + 1, L.y0 + r * L.cell + 1, L.cell - 2, L.cell - 2);
    }

    const lx = L.x0 + L.size + 12;
    if (w - lx > 30) {
      const gh = L.size * 0.6;
      for (let i = 0; i < gh; i++) {
        const t = 1 - i / gh;
        const rgb = ramp(COOC_RAMP, 0.1 + 0.9 * Math.sqrt(t));
        ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
        ctx.fillRect(lx, L.y0 + i, 7, 1.2);
      }
      text(ctx, String(max), lx + 11, L.y0 + 4, C.dim, "left", MONO_S);
      text(ctx, "0", lx + 11, L.y0 + gh - 2, C.dim, "left", MONO_S);
      text(ctx, "次", lx + 11, L.y0 + gh / 2, C.dim, "left", MONO_S);
    }

    text(ctx, "共现窗口 4 · 20 × 20", 4, h - 8, C.dim, "left", MONO_S);
    text(ctx, `最亮 = ${max} 次`, w - 4, h - 8, C.dim, "right", MONO_S);
    $("#coocReadout").textContent = `${COOC.sentences} 句 · ${COOC.pairs} 对非零`;
    renderCoocList();
  }

  function renderCoocList() {
    const list = $("#coocList");
    if (!list) return;
    const row = coocState.row;
    list.innerHTML = "";
    const head = document.createElement("div");
    head.className = "nb";
    head.innerHTML = `<b>${COOC.words[row]}</b><span>共现 ${COOC.matrix[row].reduce((a, b) => a + b, 0)} 次</span>`;
    list.appendChild(head);
    if (coocState.cell && coocState.cell[0] === row && coocState.cell[1] !== row) {
      const c = coocState.cell[1];
      const el = document.createElement("div");
      el.className = "nb";
      const n = COOC.matrix[row][c];
      el.innerHTML = `<b>${COOC.words[row]} × ${COOC.words[c]}</b><span>${n ? n + " 次" : "没有共现"}</span>`;
      list.appendChild(el);
    }
    COOC.top[row].forEach((t) => {
      const el = document.createElement("div");
      el.className = "nb";
      el.innerHTML = `<b>${t.w}</b><span>${t.count} 次</span>`;
      list.appendChild(el);
    });
  }

  function initCooc() {
    const canvas = $("#coocCanvas");
    if (!canvas) return;
    canvas.addEventListener("click", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      const L = coocLayout(w, h);
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const c = Math.floor((x - L.x0) / L.cell);
      const r = Math.floor((y - L.y0) / L.cell);
      if (r < 0 || r >= L.n) return;
      coocState.row = r;
      coocState.cell = (c >= 0 && c < L.n && c !== r) ? [r, c] : null;
      drawCooc();
    });
    drawCooc();
  }

  /* ───────── 04 · BPE 合并走查 ───────── */

  function initMerge() {
    const table = $("#mergeTable tbody");
    if (!table) return;
    D.tokenizer.walk.forEach((m) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${m.rank}</td><td>${m.a} + ${m.b}</td><td>${m.count}</td><td>${m.token}</td>`;
      table.appendChild(tr);
    });

    const slider = $("#mergeSlider");
    const chips = $("#mergeChips");
    const out = $("#mergeSliderOut");
    const readout = $("#mergeStepOut");
    const caption = $("#mergeCaption");
    const sentence = D.tokenizer.sentences[0].text;
    const maxMerges = D.tokenizer.merges.length;
    slider.max = String(maxMerges);

    function render() {
      const k = Number(slider.value);
      const ids = encodeBPE(sentence, k);
      out.textContent = String(k);
      readout.innerHTML = `词表 <b>${256 + k}</b> · token <b>${ids.length}</b>`;
      chips.innerHTML = "";
      ids.forEach((id) => chips.appendChild(chip(id, id < 256 ? "byte" : "")));
      caption.textContent =
        k === 0
          ? "0 步：句子就是 UTF-8 字节流，一个汉字三个 token，数字是字节的十六进制值。"
          : `已应用前 ${k} 次合并，合并表前缀里的常见片段被粘成了更长的 token。`;
      if (ids.length > 60) chips.scrollTop = 0;
    }

    slider.addEventListener("input", render);
    render();
  }

  /* ───────── 05 · 图像管线 ───────── */

  const imgState = { mode: 0, cell: 3 * 8 + 4 };
  const MODES = ["原图", "梯度幅值", "HOG", "Canny"];
  const HOG = D.hog;
  const CEL = HOG.cell;
  const NC = HOG.cellsX;

  function cellHist(idx) {
    return HOG.cellHists[idx];
  }

  function drawHogOverlay(ctx, x0, y0, size) {
    const cellPx = size / NC;
    for (let r = 0; r < NC; r++) {
      for (let c = 0; c < NC; c++) {
        const h = cellHist(r * NC + c);
        const cx = x0 + (c + 0.5) * cellPx;
        const cy = y0 + (r + 0.5) * cellPx;
        for (let b = 0; b < 9; b++) {
          const ang = (b * Math.PI) / 9;
          const len = h[b] * cellPx * 1.7;
          if (len < 0.4) continue;
          const dx = Math.cos(ang) * len;
          const dy = -Math.sin(ang) * len;
          line(ctx, cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2,
            `rgba(242,181,68,${0.35 + 0.6 * (h[b] / Math.max(...h, 1e-6))})`, 1.1);
        }
      }
    }
  }

  function drawCellGrid(ctx, x0, y0, size, alpha) {
    const cellPx = size / NC;
    ctx.strokeStyle = `rgba(255,255,255,${alpha})`;
    ctx.lineWidth = 1;
    for (let i = 0; i <= NC; i++) {
      const p = Math.round(x0 + i * cellPx) + 0.5;
      ctx.beginPath();
      ctx.moveTo(p, y0);
      ctx.lineTo(p, y0 + size);
      ctx.stroke();
      const q = Math.round(y0 + i * cellPx) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x0, q);
      ctx.lineTo(x0 + size, q);
      ctx.stroke();
    }
  }

  function drawImg() {
    const canvas = $("#imgCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 340);
    const size = Math.min(w - 24, h - 28);
    const x0 = Math.round((w - size) / 2);
    const y0 = 8;

    if (imgState.mode === 0) {
      drawBitmap(ctx, glyphBmp(), x0, y0, size, size);
    } else if (imgState.mode === 1) {
      drawBitmap(ctx, packedBmp("gmag", D.gradient.mag, HEAT), x0, y0, size, size);
    } else if (imgState.mode === 2) {
      drawBitmap(ctx, glyphBmp(), x0, y0, size, size);
      ctx.fillStyle = "rgba(9,12,17,.55)";
      ctx.fillRect(x0, y0, size, size);
      drawHogOverlay(ctx, x0, y0, size);
    } else {
      drawBitmap(ctx, binBmp("edges", b64bytes(D.canny.edges.b64), GSIZE,
        [236, 233, 226]), x0, y0, size, size);
    }

    drawCellGrid(ctx, x0, y0, size, imgState.mode === 2 || imgState.mode === 0 ? 0.09 : 0.14);

    const r = Math.floor(imgState.cell / NC);
    const c = imgState.cell % NC;
    const cellPx = size / NC;
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2;
    ctx.strokeRect(x0 + c * cellPx + 1, y0 + r * cellPx + 1, cellPx - 2, cellPx - 2);

    text(ctx, MODES[imgState.mode], 6, h - 8, C.muted, "left", MONO_S);
    text(ctx, "64 × 64 · 8×8 cell", w - 6, h - 8, C.dim, "right", MONO_S);

    $("#imgCaption").textContent = {
      0: "原图：4096 个灰度整数。网格是 HOG 的 8×8 cell 划分。",
      1: "梯度幅值 |g|：亮的地方灰度变化快，笔画边缘最亮。颜色越亮幅值越大。",
      2: "HOG：每个 cell 里 9 条线段代表 9 个方向桶的强度，长度已按 cell 内总和归一化。",
      3: "Canny 边缘：329 个像素，基本就是笔画的轮廓。",
    }[imgState.mode];

    drawCellHist();
  }

  function drawCellHist() {
    const canvas = $("#cellHistCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 120);
    const hist = cellHist(imgState.cell);
    const max = Math.max(...hist, 1e-6);
    const base = h - 20;
    const top = 12;
    const bw = (w - 24) / 9;
    hist.forEach((v, i) => {
      const bh = ((base - top) * v) / max;
      const x = 12 + i * bw;
      ctx.fillStyle = v === max ? C.amber : "rgba(242,181,68,.45)";
      ctx.fillRect(x + 3, base - bh, bw - 6, bh);
      text(ctx, String(i * 20), x + bw / 2, base + 9, C.dim, "center", MONO_S);
    });
    line(ctx, 10, base + 0.5, w - 10, base + 0.5, C.line);
    text(ctx, "方向桶 (0°–160°)", 4, 6, C.dim, "left", MONO_S);

    const r = Math.floor(imgState.cell / NC);
    const c = imgState.cell % NC;
    const sum = hist.reduce((a, b) => a + b, 0);
    const pk = hist.indexOf(max);
    $("#cellStats").innerHTML =
      `<span>cell</span> <b>(${r}, ${c})</b>` +
      `<span>主方向</span> <b>${pk * 20}°</b>` +
      `<span>最大桶占比</span> <b>${(max / Math.max(sum, 1e-9) * 100).toFixed(1)}%</b>` +
      `<span>9 桶之和</span> <b>${sum.toFixed(3)}</b>`;
    $("#imgReadout").textContent = `1764 维 · ${HOG.blocks} 个 block`;
  }

  function initImg() {
    const box = $("#imgModes");
    if (!box) return;
    buildSeg(box, MODES, 0, (i) => {
      imgState.mode = i;
      drawImg();
    });
    const canvas = $("#imgCanvas");
    canvas.addEventListener("click", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      const size = Math.min(w - 24, h - 28);
      const x0 = (w - size) / 2;
      const y0 = 8;
      const cx = ev.clientX - rect.left;
      const cy = ev.clientY - rect.top;
      if (cx < x0 || cx > x0 + size || cy < y0 || cy > y0 + size) return;
      const c = clamp(Math.floor(((cx - x0) / size) * NC), 0, NC - 1);
      const r = clamp(Math.floor(((cy - y0) / size) * NC), 0, NC - 1);
      imgState.cell = r * NC + c;
      drawImg();
    });
    drawImg();
  }

  /* ───────── 06 · Canny ───────── */

  const STAGES = [
    { name: "灰度", key: "gray" },
    { name: "高斯", key: "blur" },
    { name: "幅值", key: "mag" },
    { name: "方向", key: "dir" },
    { name: "NMS", key: "nms" },
    { name: "双阈值", key: "both" },
    { name: "滞后", key: "edges" },
  ];
  const canState = { stage: 6 };

  function angleColor(deg) {
    const stops = [
      [0, [242, 181, 68]],
      [0.33, [52, 211, 153]],
      [0.66, [125, 211, 252]],
      [1, [251, 113, 133]],
    ];
    const t = clamp(deg / 180, 0, 1);
    for (let i = 1; i < stops.length; i++) {
      if (t <= stops[i][0]) {
        const [p0, c0] = stops[i - 1];
        const [p1, c1] = stops[i];
        const k = (t - p0) / (p1 - p0);
        return [0, 1, 2].map((j) => Math.round(c0[j] + (c1[j] - c0[j]) * k));
      }
    }
    return stops[stops.length - 1][1];
  }

  function drawCanny() {
    const canvas = $("#cannyCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 340);
    const size = Math.min(w - 24, h - 30);
    const x0 = (w - size) / 2;
    const y0 = 8;
    const st = STAGES[canState.stage];

    if (st.key === "gray") {
      drawBitmap(ctx, glyphBmp(), x0, y0, size, size);
    } else if (st.key === "blur") {
      drawBitmap(ctx, packedBmp("blur", D.canny.blur, GRAYRAMP), x0, y0, size, size);
    } else if (st.key === "mag") {
      drawBitmap(ctx, packedBmp("cmag", D.canny.mag, HEAT), x0, y0, size, size);
    } else if (st.key === "dir") {
      // 方向用色相表示：只在梯度明显的位置着色
      if (!cache.has("dirbmp")) {
        const magData = unpack(D.canny.mag).data;
        const dirData = unpack(D.canny.dir).data;
        cache.set("dirbmp", bitmap(GSIZE, GSIZE, (x, y) => {
          const i = y * GSIZE + x;
          const m = magData[i] / Math.max(D.canny.mag.max, 1e-9);
          if (m < 0.12) return [9, 12, 17];
          const rgb = angleColor(dirData[i]);
          return rgb.map((c) => Math.round(c * (0.35 + 0.65 * Math.min(1, m))));
        }));
      }
      drawBitmap(ctx, cache.get("dirbmp"), x0, y0, size, size);
    } else if (st.key === "nms") {
      drawBitmap(ctx, packedBmp("nms", D.canny.nms, HEAT), x0, y0, size, size);
    } else if (st.key === "both") {
      const strong = b64bytes(D.canny.strong.b64);
      const weak = b64bytes(D.canny.weak.b64);
      const bmp = bitmap(GSIZE, GSIZE, (x, y) => {
        const i = y * GSIZE + x;
        if (strong[i]) return [242, 181, 68];
        if (weak[i]) return [125, 211, 252];
        return [9, 12, 17];
      });
      drawBitmap(ctx, bmp, x0, y0, size, size);
    } else {
      drawBitmap(ctx, binBmp("edges", b64bytes(D.canny.edges.b64), GSIZE,
        [236, 233, 226]), x0, y0, size, size);
    }

    text(ctx, `${canState.stage + 1}/7 · ${st.name}`, 6, h - 8, C.muted, "left", MONO_S);
    text(ctx, "64 × 64", w - 6, h - 8, C.dim, "right", MONO_S);

    const desc = {
      gray: "第 1 步：只有一个通道的灰度图，每个格子 0–255。",
      blur: "第 2 步：5×5 高斯核，σ = 1.4。笔画边缘变软，孤立噪点被压低。",
      mag: "第 3 步：Sobel 求 gx、gy，取幅值。笔画轮廓变成亮带。",
      dir: "第 3 步的另一半：梯度方向，0–180°。颜色表示方向，亮度表示强度。",
      nms: "第 4 步：沿梯度方向只保留局部最大值。亮带被压成单像素宽的脊。",
      both: "第 5 步：高阈值以上的强边（琥珀）与低阈值以上的弱边（天蓝）。",
      edges: "第 6 步：从强边出发，沿 8 邻域把相连的弱边点亮，其余丢掉。",
    };
    $("#cannyCaption").textContent = desc[st.key];

    const s = D.canny;
    if (st.key === "both" || st.key === "edges") {
      $("#cannyStats").innerHTML =
        `<span>高阈值</span> <b>${s.high}</b>` +
        `<span>低阈值</span> <b>${s.low}</b>` +
        `<span>强边</span> <b>${s.strongCount}</b>` +
        `<span>弱边</span> <b>${s.weakCount}</b>` +
        `<span>最终边缘</span> <b>${s.edgeCount}</b>`;
    } else if (st.key === "gray" || st.key === "blur") {
      $("#cannyStats").innerHTML = `<span>σ</span> <b>1.4</b><span>核</span> <b>5 × 5</b>` +
        `<span>像素</span> <b>4096</b>`;
    } else if (st.key === "dir") {
      $("#cannyStats").innerHTML = `<span>范围</span> <b>0°–180°</b>` +
        `<span>无符号</span> <b>是的</b><span>桶</span> <b>连续角度</b>`;
    } else {
      $("#cannyStats").innerHTML = `<span>非零像素</span> <b>${st.key === "nms" ? "—" : s.edgeCount}</b>` +
        `<span>阈值</span> <b>${(s.high * 0.88).toFixed(2)}…</b>`;
    }
    $("#cannyReadout").textContent = st.key === "both" || st.key === "edges"
      ? `${s.edgeCount} 个边缘像素`
      : st.name;
  }

  function initCanny() {
    const box = $("#cannyStages");
    if (!box) return;
    buildSeg(box, STAGES.map((s, i) => `${i + 1} ${s.name}`), 6, (i) => {
      canState.stage = i;
      drawCanny();
    });
    drawCanny();
  }

  /* ───────── 07 · 音频 ───────── */

  const AUD = D.audio;
  const spec = unpack(AUD.spec);
  const mel = unpack(AUD.mel);
  const mfcc = unpack(AUD.mfcc);
  const auState = { view: 1, frame: 46 };

  const VIEWS = ["波形", "频谱", "梅尔", "MFCC"];

  function audioPlot(ctx, w, h) {
    const pad = { l: 34, r: 10, t: 10, b: 22 };
    return { ...pad, pw: w - pad.l - pad.r, ph: h - pad.t - pad.b };
  }

  function drawAudio() {
    const canvas = $("#audioCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 280);
    const p = audioPlot(ctx, w, h);

    if (auState.view === 0) {
      ctx.strokeStyle = "rgba(242,181,68,.9)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      AUD.wave.forEach((v, i) => {
        const x = p.l + (i / (AUD.wave.length - 1)) * p.pw;
        const y = p.t + p.ph / 2 - v * p.ph * 0.46;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      line(ctx, p.l, p.t + p.ph / 2, p.l + p.pw, p.t + p.ph / 2, "rgba(255,255,255,.12)");
      text(ctx, "1.0", p.l - 6, p.t + 6, C.dim, "right", MONO_S);
      text(ctx, "0", p.l - 6, p.t + p.ph / 2, C.dim, "right", MONO_S);
      text(ctx, "-1.0", p.l - 6, p.t + p.ph - 4, C.dim, "right", MONO_S);
      text(ctx, "0 s", p.l, h - 8, C.dim, "left", MONO_S);
      text(ctx, "1 s", p.l + p.pw, h - 8, C.dim, "right", MONO_S);
      const fx = p.l + (auState.frame / (AUD.frames - 1)) * p.pw;
      line(ctx, fx, p.t, fx, p.t + p.ph, "rgba(125,211,252,.7)", 1.5);
    } else {
      const map = auState.view === 1 ? { key: "spec", pack: spec, stops: HEAT }
        : auState.view === 2 ? { key: "mel", pack: mel, stops: HEAT }
          : { key: "mfcc", pack: mfcc, stops: DIVERGE };
      drawBitmap(ctx, packedBmp(map.key, map.pack, map.stops, true), p.l, p.t, p.pw, p.ph);
      ctx.strokeStyle = "rgba(255,255,255,.14)";
      ctx.strokeRect(p.l + 0.5, p.t + 0.5, p.pw - 1, p.ph - 1);

      const fx = p.l + ((auState.frame + 0.5) / AUD.frames) * p.pw;
      line(ctx, fx, p.t, fx, p.t + p.ph, "rgba(255,255,255,.9)", 1.5);

      const labels = auState.view === 1
        ? ["4 kHz", "2 kHz", "0"]
        : auState.view === 2 ? ["3.8 kHz", "1.9 kHz", "50 Hz"] : ["c12", "c6", "c0"];
      labels.forEach((lb, i) => {
        const y = p.t + (p.ph * i) / 2;
        text(ctx, lb, p.l - 5, y + (i === 0 ? 5 : i === 2 ? -5 : 0), C.dim, "right", MONO_S);
      });
      text(ctx, "0 s", p.l, h - 8, C.dim, "left", MONO_S);
      text(ctx, "1 s", p.l + p.pw, h - 8, C.dim, "right", MONO_S);
    }

    const t = auState.frame * (AUD.hop / AUD.sr);
    $("#audioReadout").textContent = `${VIEWS[auState.view]} · ${AUD.samples} 点`;
    $("#audioCaption").textContent = {
      0: "波形：1 秒 8000 个采样，每 10 点取一个峰值画出来。竖线是当前选择的帧。",
      1: "STFT 幅度谱（dB）：122 帧 × 129 个频点，频率间隔 31.25 Hz。亮条纹是 120 Hz 的谐波。",
      2: "梅尔频谱（dB）：40 个三角滤波器把 129 个频点压成 40 个频带，低频更密。",
      3: "MFCC：13 维倒谱系数。c0 基本是总能量，后面几维描述频谱包络的形状。",
    }[auState.view];
    $("#audioStats").innerHTML =
      `<span>帧</span> <b>${auState.frame + 1}/${AUD.frames}</b>` +
      `<span>时间</span> <b>${(t * 1000).toFixed(0)} ms</b>` +
      `<span>c1 / c2</span> <b>${mfcc.data[mfcc.cols + auState.frame].toFixed(2)} / ${mfcc.data[2 * mfcc.cols + auState.frame].toFixed(2)}</b>`;

    drawAudioBars();
  }

  function drawAudioBars() {
    const f = auState.frame;

    const melCanvas = $("#melBars");
    if (melCanvas) {
      const { ctx, w, h } = fit(melCanvas, 120);
      const row = [];
      for (let m = 0; m < mel.rows; m++) row.push(mel.data[m * mel.cols + f]);
      const lo = Math.min(...row);
      const hi = Math.max(...row);
      const bw = (w - 16) / mel.rows;
      const base = h - 14;
      row.forEach((v, i) => {
        const bh = ((base - 10) * (v - lo)) / Math.max(hi - lo, 1e-9);
        ctx.fillStyle = `rgba(125,211,252,${0.35 + 0.55 * (i / mel.rows)})`;
        ctx.fillRect(8 + i * bw, base - bh, Math.max(1, bw - 1.2), bh);
      });
      text(ctx, `${lo.toFixed(0)} … ${hi.toFixed(0)} dB`, 8, 7, C.dim, "left", MONO_S);
      text(ctx, "50 Hz", 8, h - 5, C.dim, "left", MONO_S);
      text(ctx, "3.8 kHz", w - 8, h - 5, C.dim, "right", MONO_S);
    }

    const mfCanvas = $("#mfccBars");
    if (mfCanvas) {
      const { ctx, w, h } = fit(mfCanvas, 120);
      const row = [];
      for (let k = 0; k < mfcc.rows; k++) row.push(mfcc.data[k * mfcc.cols + f]);
      const amp = Math.max(...row.map((v) => Math.abs(v)), 1e-6);
      const zero = h / 2 + 2;
      line(ctx, 8, zero, w - 8, zero, "rgba(255,255,255,.14)");
      const bw = (w - 16) / row.length;
      row.forEach((v, i) => {
        const bh = (v / amp) * (h / 2 - 12);
        ctx.fillStyle = i === 0 ? C.amber : (v >= 0 ? "rgba(242,181,68,.65)" : "rgba(251,113,133,.7)");
        ctx.fillRect(8 + i * bw, zero - Math.max(bh, 0), Math.max(1, bw - 2), Math.abs(bh));
        text(ctx, String(i), 8 + i * bw + bw / 2, h - 5, C.dim, "center", MONO_S);
      });
      text(ctx, "系数 0–12 · 相对幅度", 8, 7, C.dim, "left", MONO_S);
    }
  }

  function initAudio() {
    const box = $("#audioViews");
    if (!box) return;
    buildSeg(box, VIEWS, 1, (i) => {
      auState.view = i;
      drawAudio();
    });
    const canvas = $("#audioCanvas");
    canvas.addEventListener("click", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      const pad = audioPlot(null, w, h);
      const x = ev.clientX - rect.left;
      const t = clamp((x - pad.l) / pad.pw, 0, 1);
      auState.frame = clamp(Math.round(t * (AUD.frames - 1)), 0, AUD.frames - 1);
      drawAudio();
    });
    drawAudio();
  }

  /* ───────── 08 · patch 网格 ───────── */

  function drawPatch() {
    const canvas = $("#patchCanvas");
    if (!canvas) return;
    const { ctx, w, h } = fit(canvas, 300);
    const size = Math.min(w - 30, h - 34);
    const x0 = (w - size) / 2;
    const y0 = 10;
    drawBitmap(ctx, glyphBmp(), x0, y0, size, size);
    const cells = 4;
    const cp = size / cells;
    ctx.strokeStyle = "rgba(125,211,252,.55)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= cells; i++) {
      const p = x0 + i * cp;
      line(ctx, p, y0, p, y0 + size, "rgba(125,211,252,.55)");
      line(ctx, x0, y0 + i * cp, x0 + size, y0 + i * cp, "rgba(125,211,252,.55)");
    }
    for (let r = 0; r < cells; r++) {
      for (let c = 0; c < cells; c++) {
        const lx = x0 + c * cp + 4;
        const ly = y0 + r * cp + 4;
        ctx.fillStyle = "rgba(9,12,17,.72)";
        ctx.fillRect(lx, ly, 24, 13);
        text(ctx, `p${r * cells + c + 1}`, lx + 12, ly + 7, C.amber, "center", '9px "SFMono-Regular", monospace');
      }
    }
    text(ctx, "16 × 16 patch → 16 个 token", w / 2, h - 8, C.dim, "center", MONO_S);
  }

  /* ───────── resize ───────── */

  let rt = 0;
  function drawAll() {
    drawRepr();
    renderTokens();
    drawTfidf();
    drawCooc();
    drawImg();
    drawCanny();
    drawAudio();
    drawPatch();
  }

  window.addEventListener("resize", () => {
    clearTimeout(rt);
    rt = setTimeout(drawAll, 140);
  });

  initTokens();
  initTfidf();
  initCooc();
  initMerge();
  initImg();
  initCanny();
  initAudio();
  drawRepr();
  drawPatch();
})();
