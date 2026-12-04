# /// script
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "torch",
#     "traitlets",
# ]
# requires-python = ">=3.12"
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import altair as alt
    import anywidget
    import traitlets
    import torch
    from torch import nn
    import torch.nn.functional as F

    return F, alt, anywidget, mo, nn, np, pd, torch, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md("# Transformers, one matrix at a time: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/zxQyTK8quyY" title="StatQuest: Transformer Neural Networks" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on seven StatQuest videos by Josh Starmer:
    [Transformer Neural Networks](https://youtu.be/zxQyTK8quyY) ·
    [Decoder-Only Transformers](https://youtu.be/bQ5BoolX9Ag) ·
    [Encoder-Only Transformers (like BERT) for RAG](https://youtu.be/GDN649X_acE) ·
    [Tensors for Neural Networks](https://youtu.be/L35fFDpwIM4) ·
    [Essential Matrix Algebra for Neural Networks](https://youtu.be/ZTt9gsGcdDo) ·
    [The matrix math behind transformers](https://youtu.be/KphmOJnLAdI) ·
    [Coding a ChatGPT-like Transformer from scratch in PyTorch](https://youtu.be/C9QSpl5nmrY).

    A transformer turns tokens into numbers (**word embedding**), adds word order (**positional encoding**),
    lets every token look at the other tokens (**self-attention**) and keeps the original numbers with **residual connections**.
    All of it is matrix multiplication. Previous notebook: `07_word_embeddings_seq2seq_attention.py` (embeddings, seq2seq, the first attention).
    Next notebook: `09_reinforcement_learning_and_rlhf.py` (how a model like ChatGPT is tuned after this pre-training).

    **Color language used throughout:** <span style="color:#6c5b7b">**purple = tokens and attention weights**</span> ·
    <span style="color:#F18F01">**orange = queries / positive numbers**</span> ·
    <span style="color:#2E86AB">**blue = keys / negative numbers**</span> ·
    <span style="color:#2a9d8f">**green = values**</span> ·
    <span style="color:#e4572e">**red = the selected item / the mask**</span> ·
    <span style="color:#999">**gray = masked out**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "tok": "#6c5b7b",
        "q": "#F18F01",
        "k": "#2E86AB",
        "v": "#2a9d8f",
        "sel": "#e4572e",
        "ghost": "#999999",
    }

    def softmax(z, axis=-1):
        _z = z - np.max(z, axis=axis, keepdims=True)
        _e = np.exp(_z)
        return _e / _e.sum(axis=axis, keepdims=True)

    def position_encoding(max_len, d_model):
        """Sine / cosine squiggles, the same formula as the PyTorch code in v33."""
        pe = np.zeros((max_len, d_model))
        _pos = np.arange(max_len)[:, None]
        _i2 = np.arange(0, d_model, 2)[None, :]
        _div = 10000 ** (_i2 / d_model)
        pe[:, 0::2] = np.sin(_pos / _div)
        pe[:, 1::2] = np.cos(_pos / _div)[:, : d_model // 2]
        return pe

    def attention_steps(X, Wq, Wk, Wv, masked):
        """All intermediate matrices of one (masked) self-attention head."""
        Q, K, V = X @ Wq, X @ Wk, X @ Wv
        sims = Q @ K.T
        dk = K.shape[1]
        scaled = sims / np.sqrt(dk)
        n = len(X)
        M = (
            np.where(np.triu(np.ones((n, n)), 1) == 1, -np.inf, 0.0)
            if masked
            else np.zeros((n, n))
        )
        P = softmax(scaled + M)
        A = P @ V
        return {
            "Q": Q,
            "K": K,
            "V": V,
            "sims": sims,
            "scaled": scaled,
            "M": M,
            "P": P,
            "A": A,
            "out": A + X,
        }

    def cosine(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    return COLORS, attention_steps, cosine, position_encoding, softmax


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0. Tensors and the matrix algebra a transformer needs (v26, v27)

    **Tensors** (machine-learning meaning) are containers for the input data, the weights and the biases.
    The names only change: a scalar is a **0-dimensional** tensor, an array is **1-dimensional**, a matrix is **2-dimensional**, video is **n-dimensional**.
    Two things make tensors more than arrays: they run fast on **GPUs / TPUs**, and they do **automatic differentiation**, so backpropagation needs no hand-written derivatives.
    """)
    return


@app.cell
def tensor_demo(mo, torch):
    _dose = torch.tensor(0.5)
    _flower = torch.tensor([0.5, 0.4])
    _image = torch.zeros(6, 6)
    _video = torch.zeros(10, 3, 256, 256)
    _w = torch.tensor(-2.5, requires_grad=True)
    _y = (_flower[0] * _w) ** 2
    _y.backward()
    mo.md(
        f"""
    | tensor | shape | dimensions |
    |---|---|---|
    | drug dose `torch.tensor(0.5)` | `{tuple(_dose.shape)}` | {_dose.dim()} |
    | petal and sepal width | `{tuple(_flower.shape)}` | {_flower.dim()} |
    | 6 × 6 black-and-white image | `{tuple(_image.shape)}` | {_image.dim()} |
    | 10 frames of 256 × 256 color video | `{tuple(_video.shape)}` | {_video.dim()} |

    Automatic differentiation: for $y = (0.5\\,w)^2$ at $w = -2.5$, `y.backward()` gives $dy/dw$ = **{_w.grad.item():.3f}** (by hand: $2 \\cdot 0.25 \\cdot w = -1.25$).
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Matrix multiplication = combining linear transformations

    Taylor Swift turns the stage 180°, then 90° clockwise. Squatch's seat is at $(2, 1)$.
    Each turn is a **linear transformation**: put the old coordinates in a **row matrix** $a$ (1 × 2) and the coefficients of each equation in one **column** of $W$ (2 × 2).
    Multiplication goes **row by column**. Multiplying the two transformation matrices first gives one combined matrix that does both turns.
    """)
    return


@app.cell
def seat_controls(mo):
    seat_x = mo.ui.slider(-3, 3, step=0.5, value=2, label="seat x", show_value=True)
    seat_y = mo.ui.slider(-3, 3, step=0.5, value=1, label="seat y", show_value=True)
    mo.hstack([seat_x, seat_y], justify="start")
    return seat_x, seat_y


@app.cell
def mat_html():
    def mat_html(M, rl=None, cl=None, name="", digits=2):
        """Small HTML table for a matrix with optional row / column labels."""
        _rows = []
        if cl is not None:
            _rows.append(
                "<tr><td></td>"
                + "".join(f"<td style='font-size:11px;opacity:.7'>{c}</td>" for c in cl)
                + "</tr>"
            )
        for _j, _r in enumerate(M):
            _lab = rl[_j] if rl is not None else ""
            _cells = "".join(
                f"<td style='padding:2px 6px;border:1px solid rgba(128,128,128,.35)'>{v:.{digits}f}</td>"
                for v in _r
            )
            _rows.append(
                f"<tr><td style='font-size:11px;opacity:.7;text-align:right'>{_lab}</td>{_cells}</tr>"
            )
        return (
            f"<div style='display:inline-block;text-align:center;margin:0 6px'><b>{name}</b>"
            f"<table style='border-collapse:collapse;font-family:monospace'>{''.join(_rows)}</table></div>"
        )

    return (mat_html,)


@app.cell
def seat_view(COLORS, alt, mat_html, mo, np, pd, seat_x, seat_y):
    _a = np.array([[seat_x.value, seat_y.value]])
    _W180 = np.array([[-1.0, 0.0], [0.0, -1.0]])
    _W90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    _Wc = _W180 @ _W90
    _p1, _p2, _pc = _a @ _W180, _a @ _W180 @ _W90, _a @ _Wc
    _df = pd.DataFrame(
        {
            "x": [_a[0, 0], _p1[0, 0], _p2[0, 0]],
            "y": [_a[0, 1], _p1[0, 1], _p2[0, 1]],
            "seat": ["original", "after 180°", "after 180° then 90°"],
        }
    )
    _chart = (
        alt.Chart(_df)
        .mark_circle(size=220)
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-3.5, 3.5])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-3.5, 3.5])),
            color=alt.Color(
                "seat:N",
                scale=alt.Scale(
                    domain=["original", "after 180°", "after 180° then 90°"],
                    range=[COLORS["ghost"], COLORS["k"], COLORS["sel"]],
                ),
            ),
        )
        .properties(width=280, height=260, title="Squatch's seat (stage at the origin)")
    )
    mo.hstack(
        [
            _chart,
            mo.vstack(
                [
                    mo.Html(
                        mat_html(_a, name="a")
                        + " × "
                        + mat_html(_W180, name="W₁₈₀")
                        + " × "
                        + mat_html(_W90, name="W₉₀")
                        + " = "
                        + mat_html(_p2, name="new seat")
                    ),
                    mo.Html(
                        mat_html(_a, name="a")
                        + " × "
                        + mat_html(_Wc, name="W₁₈₀ W₉₀ (combined)")
                        + " = "
                        + mat_html(_pc, name="same seat")
                    ),
                    mo.md(
                        "Shapes: (1 × 2)(2 × 2) = (1 × 2). The number of **columns** of the first matrix must equal the number of **rows** of the second. "
                        "To swap the order, transpose everything: $W^T a^T = b^T$."
                    ),
                ]
            ),
        ],
        justify="start",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A layer of a neural network is the same thing: $\text{ReLU}(a W_1 + b_1)$

    The iris network from v27 multiplies the petal width by −2.5 and −1.5 and the sepal width by 0.6 and 0.4, then adds the biases 1.6 and 0.7.
    PyTorch's `nn.Linear` documents this as $y = xA^T + b$: it stores the weights in **rows**, so it transposes them.
    """)
    return


@app.cell
def iris_controls(mo):
    petal = mo.ui.slider(
        0, 1, step=0.05, value=0.5, label="petal width", show_value=True
    )
    sepal = mo.ui.slider(
        0, 1, step=0.05, value=0.4, label="sepal width", show_value=True
    )
    mo.hstack([petal, sepal], justify="start")
    return petal, sepal


@app.cell
def iris_view(mat_html, mo, np, petal, sepal):
    _a = np.array([[petal.value, sepal.value]])
    _W1 = np.array([[-2.5, -1.5], [0.6, 0.4]])
    _b1 = np.array([[1.6, 0.7]])
    _z = _a @ _W1
    mo.Html(
        mat_html(_a, name="a (1×2)")
        + " × "
        + mat_html(_W1, rl=["petal", "sepal"], name="W₁ (2×2)")
        + " = "
        + mat_html(_z, name="aW₁")
        + " + "
        + mat_html(_b1, name="b₁")
        + " → ReLU → "
        + mat_html(np.maximum(0, _z + _b1), name="hidden")
        + "<p>With 0.5 and 0.4 the video gets −1.0, −0.6, then 0.6 and 0.1. The next layer is another $W_2$, $b_2$ (its numbers are only on screen in the video).</p>"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Word embedding and positional encoding (v20, v21, v33)

    **Word embedding** is a tiny network with one input per token and identity activation functions. A one-hot row times the weight matrix picks out one row: the token's embedding values.
    In v20, *let's* becomes 1.87, 0.09 and *go* becomes −0.78, 0.27.

    Embeddings ignore order: *Squatch eats pizza* and *pizza eats Squatch* contain the same numbers. **Positional encoding** adds a value from a sine or cosine **squiggle** to every embedding value:

    $$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

    $pos$ is the token position (0, 1, 2, …), $i$ the index of the sine–cosine pair, and $d_{model}$ the number of embedding values per token.
    Later pairs have wider squiggles, so even if one value repeats, the whole vector is unique for each position.

    **Drag the red (A) and purple (B) markers** on the heatmap or on the squiggles.
    """)
    return


@app.cell
def pe_class(anywidget, traitlets):
    class PEExplorer(anywidget.AnyWidget):
        """Heatmap of PE values (rows = positions, columns = embedding dimensions) plus the squiggles."""

        _esm = r"""
    function render({ model, el }) {
      const NS = "http://www.w3.org/2000/svg";
      const W = 700, T = 30, L = 46, HW = 280, HH = 300, SX = 380, SW = 300;
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      const info = document.createElement("div"); info.style.cssText = "font:13px monospace;margin-top:4px"; el.appendChild(info);
      const mk = (tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; };
      const toSvg = e => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const col = v => v < 0 ? `rgba(46,134,171,${0.1 + 0.85 * Math.abs(v)})` : `rgba(241,143,1,${0.1 + 0.85 * v})`;
      const peAt = (p, k, d) => { const i2 = k - (k % 2); const a = p / Math.pow(10000, i2 / d); return k % 2 === 0 ? Math.sin(a) : Math.cos(a); };
      let drag = null;
      function draw() {
        const pe = model.get("pe"), n = pe.length, d = pe[0].length, A = model.get("pos_a"), B = model.get("pos_b");
        const ch = HH / n, cw = HW / d, nS = Math.min(d, 6), sh = HH / nS;
        svg.setAttribute("viewBox", `0 0 ${W} ${T + HH + 30}`); svg.innerHTML = "";
        mk("text", { x: L, y: 16, "font-size": 12, fill: "currentColor" }).textContent = "PE matrix: rows = position, columns = dimension";
        mk("text", { x: SX, y: 16, "font-size": 12, fill: "currentColor" }).textContent = "first " + nS + " squiggles (x = position)";
        for (let p = 0; p < n; p++) {
          mk("text", { x: L - 6, y: T + p * ch + ch / 2 + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = p;
          for (let k = 0; k < d; k++) mk("rect", { x: L + k * cw, y: T + p * ch, width: cw - 1, height: ch - 1, fill: col(pe[p][k]) });
        }
        for (let k = 0; k < d; k++) if (d <= 16 || k % 4 === 0) mk("text", { x: L + k * cw + cw / 2, y: T + HH + 14, "text-anchor": "middle", "font-size": 10, fill: "currentColor" }).textContent = k;
        [[A, "#e4572e", "A"], [B, "#6c5b7b", "B"]].forEach(([p, c, lab]) => {
          mk("rect", { x: L - 1, y: T + p * ch, width: HW + 1, height: ch - 1, fill: "none", stroke: c, "stroke-width": 3 });
          mk("text", { x: L + HW + 6, y: T + p * ch + ch / 2 + 4, "font-size": 12, fill: c, "font-weight": "bold" }).textContent = lab;
        });
        const px = p => SX + p / (n - 1) * SW;
        for (let k = 0; k < nS; k++) {
          const y0 = T + k * sh + sh / 2, amp = sh * 0.38;
          mk("line", { x1: SX, x2: SX + SW, y1: y0, y2: y0, stroke: "rgba(128,128,128,0.3)" });
          let pts = []; for (let s = 0; s <= 200; s++) { const p = s / 200 * (n - 1); pts.push(`${px(p)},${y0 - amp * peAt(p, k, d)}`); }
          mk("polyline", { points: pts.join(" "), fill: "none", stroke: k % 2 === 0 ? "#2a9d8f" : "#F18F01", "stroke-width": 2 });
          mk("text", { x: SX - 4, y: y0 + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = (k % 2 === 0 ? "sin " : "cos ") + k;
          [[A, "#e4572e"], [B, "#6c5b7b"]].forEach(([p, c]) => mk("circle", { cx: px(p), cy: y0 - amp * pe[p][k], r: 5, fill: c }));
        }
        [[A, "#e4572e"], [B, "#6c5b7b"]].forEach(([p, c]) => mk("line", { x1: px(p), x2: px(p), y1: T, y2: T + HH, stroke: c, "stroke-dasharray": "4 3" }));
        const f = v => (v >= 0 ? " " : "") + v.toFixed(2);
        info.innerHTML = `<span style="color:#e4572e">PE(pos ${A}) = [${pe[A].slice(0, 8).map(f).join(", ")}${d > 8 ? ", …" : ""}]</span><br>` +
                         `<span style="color:#6c5b7b">PE(pos ${B}) = [${pe[B].slice(0, 8).map(f).join(", ")}${d > 8 ? ", …" : ""}]</span>`;
      }
      function posFrom(e) {
        const q = toSvg(e), n = model.get("pe").length;
        if (q.x >= SX - 10) return Math.max(0, Math.min(n - 1, Math.round((q.x - SX) / SW * (n - 1))));
        return Math.max(0, Math.min(n - 1, Math.floor((q.y - T) / (HH / n))));
      }
      svg.addEventListener("pointerdown", e => {
        const p = posFrom(e); drag = Math.abs(p - model.get("pos_a")) <= Math.abs(p - model.get("pos_b")) ? "pos_a" : "pos_b";
        svg.setPointerCapture(e.pointerId); model.set(drag, p); draw();
      });
      svg.addEventListener("pointermove", e => { if (!drag) return; const p = posFrom(e); if (p !== model.get(drag)) { model.set(drag, p); draw(); } });
      const stop = () => { if (drag) { drag = null; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:pe", draw); model.on("change:pos_a", draw); model.on("change:pos_b", draw); draw();
    }
    export default { render };
    """
        pe = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        pos_a = traitlets.Int(0).tag(sync=True)
        pos_b = traitlets.Int(2).tag(sync=True)

    return (PEExplorer,)


@app.cell
def pe_controls(mo):
    pe_d = mo.ui.slider(
        2, 32, step=2, value=4, label="d_model (values per token)", show_value=True
    )
    pe_len = mo.ui.slider(
        4, 24, step=1, value=12, label="max_len (positions)", show_value=True
    )
    mo.hstack([pe_d, pe_len], justify="start")
    return pe_d, pe_len


@app.cell
def pe_widget(PEExplorer, mo, pe_d, pe_len, position_encoding):
    pe_matrix = position_encoding(pe_len.value, pe_d.value)
    pe_widget = mo.ui.anywidget(
        PEExplorer(pe=pe_matrix.round(4).tolist(), pos_a=0, pos_b=2)
    )
    pe_widget
    return pe_matrix, pe_widget


@app.cell
def pe_readout(cosine, mo, np, pd, pe_d, pe_matrix, pe_widget):
    _rng = np.random.default_rng(3)
    _vocab = {w: _rng.normal(0, 1, pe_d.value) for w in ["Squatch", "eats", "pizza"]}
    _a, _b = pe_widget.value["pos_a"], pe_widget.value["pos_b"]
    _pa, _pb = _vocab["pizza"] + pe_matrix[_a], _vocab["pizza"] + pe_matrix[_b]

    def _encode(words):
        return [
            np.round(_vocab[w] + pe_matrix[p], 2)[:4].tolist()
            for p, w in enumerate(words)
        ]

    _tbl = pd.DataFrame(
        {
            "position": [0, 1, 2],
            "Squatch eats pizza": [
                f"{w}: {v}"
                for w, v in zip(
                    ["Squatch", "eats", "pizza"], _encode(["Squatch", "eats", "pizza"])
                )
            ],
            "pizza eats Squatch": [
                f"{w}: {v}"
                for w, v in zip(
                    ["pizza", "eats", "Squatch"], _encode(["pizza", "eats", "Squatch"])
                )
            ],
        }
    )
    mo.vstack(
        [
            mo.md(
                f"**Same word, two positions.** The word *pizza* (one fixed, reconstructed embedding) at position A = {_a} and B = {_b}: "
                f"distance between the two encoded vectors = **{np.linalg.norm(_pa - _pb):.2f}**, cosine similarity = **{cosine(_pa, _pb):.3f}**. "
                "Without positional encoding the distance would be 0."
            ),
            mo.md(
                "**Word order.** First four encoded values per token (embeddings are random stand-ins):"
            ),
            mo.ui.table(_tbl, selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Put A on position 0 with d_model = 4: the vector is **[0, 1, 0, 1]**, the values v33 computes by hand (sin 0 = 0, cos 0 = 1).
    2. Set d_model = 2 and max_len = 24. Drag B until its first value nearly equals A's: with only one squiggle pair, positions can look alike. Increase d_model and the wide squiggles separate them again.
    3. In the table, *eats* has identical numbers in both sentences, but *Squatch* and *pizza* change: the encoding follows the position, not the word.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Self-attention as matrix math, one step at a time (v28)

    v28 translates **<SOS> Let's go** with $d_{model} = 2$. After embedding and positional encoding, every token is one row of $X$ (3 × 2). Then

    $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V, \qquad Q = XW_q,\; K = XW_k,\; V = XW_v$$

    - $QK^T$ holds every **dot-product similarity** between a query and a key. $K$ is transposed so that row *i* of $Q$ meets the key of token *j* as a column.
    - $\sqrt{d_k}$ scales the similarities ($d_k = 2$ here).
    - The **mask** $M$ adds 0 where a token may look and $-\infty$ where it would peek at a later token. The encoder uses no mask; the decoder uses it.
    - **softmax** turns each row into percentages that sum to 1; multiplying by $V$ mixes the value rows by those percentages.

    The video labels the weights $W^T$ because PyTorch stores them transposed; below they are shown in the orientation that multiplies directly.

    *Reconstructed numbers:* the transcript gives $X_{SOS} = [1.16, 0.23]$ and the query weights $[2.22, 0.17]$, $[0.41, -0.51]$.
    The other rows of $X$ and the key and value weights were rebuilt so that the stated results come out: $q_{SOS} = [2.61, 0.36]$,
    similarities **−4.49, 2.05, −27.4**, scaled range **5.01 … −66.2**, softmax **1 %, 99 %, 0 %** and first attention value **1.54**.
    """)
    return


@app.cell
def v28_data(np, position_encoding):
    V28_TOKENS = ["<SOS>", "let's", "go"]
    V28_X = np.array([[1.16, 0.23], [1.68, 2.05], [3.87, -1.72]])
    V28_PE = position_encoding(3, 2)
    V28_EMB = V28_X - V28_PE
    V28_WQ = np.array([[2.22, 0.41], [0.17, -0.51]])
    V28_WK = np.array([[-1.638, -1.623], [2.009, -0.74]])
    V28_WV = np.array([[0.53, -0.39], [0.32, 0.87]])
    return V28_EMB, V28_PE, V28_TOKENS, V28_WK, V28_WQ, V28_WV, V28_X


@app.cell
def stepper_class(anywidget, traitlets):
    class MatrixStepper(anywidget.AnyWidget):
        """Show a row of matrices for each step; None in a cell means minus infinity."""

        _esm = r"""
    function render({ model, el }) {
      const ctl = document.createElement("div"), title = document.createElement("div"), view = document.createElement("div"), cap = document.createElement("div");
      el.append(ctl, title, view, cap);
      title.style.cssText = "font:bold 15px sans-serif;margin-top:6px";
      view.style.cssText = "display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:8px 0;font:13px monospace";
      cap.style.cssText = "font:14px sans-serif;line-height:1.4";
      let timer = null;
      const go = d => { const n = model.get("states").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀ step", -1], ["step ▶", 1], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      play.onclick = () => {
        if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; }
        if (model.get("i") >= model.get("states").length - 1) { model.set("i", 0); model.save_changes(); }
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("i") >= model.get("states").length - 1) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; } go(1); }, 1600);
      };
      const fmt = v => v === null ? "−∞" : (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
      const bg = (v, kind) => {
        if (v === null) return "rgba(128,128,128,0.35)";
        if (kind === "prob") return `rgba(108,91,123,${0.08 + 0.8 * v})`;
        const a = 0.06 + 0.5 * Math.min(1, Math.abs(v) / 10);
        return v < 0 ? `rgba(46,134,171,${a})` : `rgba(241,143,1,${a})`;
      };
      function table(m) {
        const wrap = document.createElement("div"); wrap.style.textAlign = "center";
        const h = document.createElement("div");
        h.innerHTML = `<b style="color:${m.color || "inherit"}">${m.name}</b> <span style="opacity:.7">${m.shape}</span>`;
        wrap.appendChild(h);
        const t = document.createElement("table"); t.style.cssText = "border-collapse:collapse;margin:2px auto";
        if (m.cl) { const tr = document.createElement("tr"); tr.appendChild(document.createElement("td"));
          m.cl.forEach(c => { const td = document.createElement("td"); td.textContent = c; td.style.cssText = "font-size:10px;opacity:.7;padding:0 3px"; tr.appendChild(td); }); t.appendChild(tr); }
        m.rows.forEach((r, j) => {
          const tr = document.createElement("tr"), th = document.createElement("td");
          th.textContent = m.rl ? m.rl[j] : ""; th.style.cssText = "font-size:10px;opacity:.7;padding-right:4px;text-align:right"; tr.appendChild(th);
          r.forEach(v => { const td = document.createElement("td"); td.textContent = fmt(v);
            td.style.cssText = `padding:3px 6px;border:1px solid rgba(128,128,128,.3);background:${m.hl ? bg(v, m.kind) : "transparent"}`; tr.appendChild(td); });
          t.appendChild(tr);
        });
        wrap.appendChild(t); return wrap;
      }
      function draw() {
        const S = model.get("states"), i = model.get("i"), s = S[i];
        view.innerHTML = "";
        s.mats.forEach((m, k) => { view.appendChild(table(m));
          if (k < s.ops.length) { const o = document.createElement("div"); o.textContent = s.ops[k]; o.style.cssText = "font:bold 18px sans-serif"; view.appendChild(o); } });
        title.textContent = `step ${i}/${S.length - 1}: ${s.title}`; cap.innerHTML = s.caption;
      }
      model.on("change:i", draw); model.on("change:states", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        states = traitlets.List(traitlets.Dict()).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)

    return (MatrixStepper,)


@app.cell
def stepper_mask(mo):
    stepper_masked = mo.ui.switch(
        value=False, label="use the decoder's mask (masked self-attention)"
    )
    stepper_masked
    return (stepper_masked,)


@app.cell
def attention_stepper(
    MatrixStepper,
    V28_EMB,
    V28_PE,
    V28_TOKENS,
    V28_WK,
    V28_WQ,
    V28_WV,
    V28_X,
    attention_steps,
    mo,
    np,
    stepper_masked,
):
    _s = attention_steps(V28_X, V28_WQ, V28_WK, V28_WV, stepper_masked.value)
    _tk = V28_TOKENS

    def _m(name, M, rl=None, cl=None, hl=False, kind="num", color=None):
        _rows = [
            [None if np.isneginf(v) else round(float(v), 4) for v in r]
            for r in np.atleast_2d(M)
        ]
        return {
            "name": name,
            "shape": f"({np.atleast_2d(M).shape[0]}×{np.atleast_2d(M).shape[1]})",
            "rows": _rows,
            "rl": rl,
            "cl": cl,
            "hl": hl,
            "kind": kind,
            "color": color,
        }

    _vocab = ["<SOS>", "let's", "to", "go"]
    _WE = np.array([V28_EMB[0], V28_EMB[1], [-1.45, 1.50], V28_EMB[2]])
    _onehot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    _d = ["d1", "d2"]
    _mask_txt = (
        "The mask adds −∞ above the diagonal: <b>&lt;SOS&gt;</b> may only look at itself, <b>let's</b> at &lt;SOS&gt; and itself."
        if stepper_masked.value
        else "The encoder uses <b>no mask</b> (M = 0): every token sees every token. Flip the switch to see the decoder's mask."
    )
    _states = [
        {
            "title": "word embedding: one-hot rows × embedding weights",
            "mats": [
                _m("one-hot tokens", _onehot, _tk, _vocab),
                _m("W_E", _WE, _vocab, _d),
                _m("embeddings", _onehot @ _WE, _tk, _d, hl=True),
            ],
            "ops": ["×", "="],
            "caption": "Each one-hot row picks one row of the weights. (3×4)(4×2) = (3×2). The vocabulary is &lt;SOS&gt;, let's, to, go.",
        },
        {
            "title": "add positional encoding (element by element)",
            "mats": [
                _m("embeddings", _onehot @ _WE, _tk, _d),
                _m("PE (pos 0, 1, 2)", V28_PE, _tk, ["sin", "cos"]),
                _m("X", V28_X, _tk, _d, hl=True),
            ],
            "ops": ["+", "="],
            "caption": "The PE values are precomputed in a lookup table. Row 1 of X is the video's <b>1.16, 0.23</b>.",
        },
        {
            "title": "queries: Q = X W_q",
            "mats": [
                _m("X", V28_X, _tk, _d),
                _m("W_q", V28_WQ, _d, _d, color="#F18F01"),
                _m("Q", _s["Q"], _tk, _d, hl=True, color="#F18F01"),
            ],
            "ops": ["×", "="],
            "caption": "1.16 × 2.22 + 0.23 × 0.17 = <b>2.61</b> and 1.16 × 0.41 + 0.23 × (−0.51) = <b>0.36</b>: the query for &lt;SOS&gt;. (3×2)(2×2) = (3×2).",
        },
        {
            "title": "keys: K = X W_k",
            "mats": [
                _m("X", V28_X, _tk, _d),
                _m("W_k", V28_WK, _d, _d, color="#2E86AB"),
                _m("K", _s["K"], _tk, _d, hl=True, color="#2E86AB"),
            ],
            "ops": ["×", "="],
            "caption": "Same X, different weights. The same weights are reused for every token.",
        },
        {
            "title": "values: V = X W_v",
            "mats": [
                _m("X", V28_X, _tk, _d),
                _m("W_v", V28_WV, _d, _d, color="#2a9d8f"),
                _m("V", _s["V"], _tk, _d, hl=True, color="#2a9d8f"),
            ],
            "ops": ["×", "="],
            "caption": "Q, K and V can all be calculated at the same time, which is why transformers train fast on GPUs.",
        },
        {
            "title": "similarities: Q Kᵀ",
            "mats": [
                _m("Q", _s["Q"], _tk, _d, color="#F18F01"),
                _m("Kᵀ", _s["K"].T, _d, _tk, color="#2E86AB"),
                _m(
                    "Q Kᵀ",
                    _s["sims"],
                    ["q " + t for t in _tk],
                    ["k " + t for t in _tk],
                    hl=True,
                ),
            ],
            "ops": ["×", "="],
            "caption": "(3×2)(2×3) = (3×3): one dot product per query–key pair. Row 1: <b>−4.49, 2.05, −27.4</b>. Without the transpose, (3×2)(3×2) cannot be multiplied.",
        },
        {
            "title": "scale by √d_k = √2",
            "mats": [
                _m("Q Kᵀ", _s["sims"], _tk, _tk),
                _m("√d_k", np.array([[np.sqrt(2)]])),
                _m("scaled", _s["scaled"], _tk, _tk, hl=True),
            ],
            "ops": ["÷", "="],
            "caption": "The range is still wide: <b>5.01 … −66.2</b>. The original authors found this small scaling improved training.",
        },
        {
            "title": "add the mask M",
            "mats": [
                _m("scaled", _s["scaled"], _tk, _tk),
                _m("M", _s["M"], _tk, _tk, hl=True, color="#e4572e"),
                _m("scaled + M", _s["scaled"] + _s["M"], _tk, _tk, hl=True),
            ],
            "ops": ["+", "="],
            "caption": _mask_txt,
        },
        {
            "title": "softmax of every row",
            "mats": [
                _m("scaled + M", _s["scaled"] + _s["M"], _tk, _tk),
                _m("softmax", _s["P"], _tk, _tk, hl=True, kind="prob", color="#6c5b7b"),
            ],
            "ops": ["→"],
            "caption": "Each row sums to 1. Without the mask, &lt;SOS&gt; is <b>1 %</b> itself, <b>99 %</b> let's, <b>0 %</b> go. e^(−∞) = 0, so masked cells get 0 %.",
        },
        {
            "title": "attention = percentages × V",
            "mats": [
                _m("softmax", _s["P"], _tk, _tk, kind="prob"),
                _m("V", _s["V"], _tk, _d, color="#2a9d8f"),
                _m("attention", _s["A"], _tk, _d, hl=True),
            ],
            "ops": ["×", "="],
            "caption": "(3×3)(3×2) = (3×2). Each output row is a weighted mix of the value rows. Unmasked, the first value for &lt;SOS&gt; is 0.01 × 0.69 + 0.99 × 1.55 = <b>1.54</b>.",
        },
        {
            "title": "residual connection: attention + X",
            "mats": [
                _m("attention", _s["A"], _tk, _d),
                _m("X", V28_X, _tk, _d),
                _m("encoder output", _s["out"], _tk, _d, hl=True),
            ],
            "ops": ["+", "="],
            "caption": "Adding X back lets attention model relationships without also having to keep the embedding and position information.",
        },
    ]
    attention_stepper = mo.ui.anywidget(MatrixStepper(states=_states, i=0))
    attention_stepper
    return (attention_stepper,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Predict, then reveal.** Without the mask, row 1 of the softmax is 1 %, 99 %, 0 %. With the mask, what share of its attention does **<SOS>** give to itself?
    """)
    return


@app.cell
def predict_controls(mo):
    mask_guess = mo.ui.slider(
        0,
        100,
        step=1,
        value=50,
        label="your guess: % <SOS> → itself (masked)",
        show_value=True,
    )
    mask_lock = mo.ui.run_button(label="Lock in guess")
    mo.hstack([mask_guess, mask_lock], justify="start")
    return mask_guess, mask_lock


@app.cell
def predict_reveal(
    V28_WK, V28_WQ, V28_WV, V28_X, attention_steps, mask_guess, mask_lock, mo
):
    mo.stop(not mask_lock.value, mo.md("_Make a guess, then lock it in._"))
    _p = 100 * attention_steps(V28_X, V28_WQ, V28_WK, V28_WV, True)["P"][0, 0]
    mo.md(
        f"Answer: **{_p:.0f} %**. Your guess was off by {abs(_p - mask_guess.value):.0f} points. "
        "The first token has only one unmasked score in its row, and the softmax of one number is always 1. "
        "This is the 'world's lamest softmax' from v27, and the reason the first token's attention output is just its own value row."
    )
    return


@app.cell
def torch_check(V28_WK, V28_WQ, V28_WV, V28_X, attention_steps, mo, np, torch):
    _x = torch.tensor(V28_X)
    _q, _k, _v = (
        _x @ torch.tensor(V28_WQ),
        _x @ torch.tensor(V28_WK),
        _x @ torch.tensor(V28_WV),
    )
    _mask = torch.tril(torch.ones(3, 3)) == 0
    _sims = (_q @ _k.T) / _k.size(1) ** 0.5
    _att = torch.softmax(_sims.masked_fill(_mask, -1e9), dim=1) @ _v
    _ours = attention_steps(V28_X, V28_WQ, V28_WK, V28_WV, True)["A"]
    mo.md(
        f"Cross-check with PyTorch tensors (`masked_fill(mask, -1e9)` as in v33): identical to the numpy stepper with the mask: **{np.allclose(_att.numpy(), _ours)}**."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Step to **Q Kᵀ** and check the shapes: (3×2)(2×3) = (3×3), one similarity for every pair of tokens.
    2. Step to **softmax** and flip the mask switch. With the mask the upper triangle becomes 0 %, so no token can use a later token. This is how training on a whole known sentence at once stays honest.
    3. Step to **attention**: each output row is close to the value row of the token with the highest percentage. The unmasked rows are almost all *let's*.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Masked self-attention in a decoder-only transformer (v21)

    ChatGPT is a **decoder-only** transformer: one unit encodes the prompt **and** generates the answer, and it always uses **masked** self-attention, on the prompt and on the output.
    The prompt is *What is StatQuest?*, then **<EOS>** starts the answer *awesome*.

    v21 states three similarities: is·is = **5.9**, is·what = **−25.7**, what·what = **−12.4**, and the values for *what* are **−2.9, −1.3**. v21 does not scale by $\sqrt{d_k}$. The other scores and values are reconstructed.

    **Drag any cell up or down** to change its raw score $q_i \cdot k_j$. **Click a row label** to choose the query. The arcs show where the selected token looks.
    """)
    return


@app.cell
def attn_class(anywidget, traitlets):
    class AttentionDrag(anywidget.AnyWidget):
        """Draggable similarity scores -> softmax per row (computed in JS while dragging) + arc view."""

        _esm = r"""
    function render({ model, el }) {
      const NS = "http://www.w3.org/2000/svg", W = 680, CELL = 64, L = 120, T = 175;
      const bar = document.createElement("div"); bar.style.cssText = "font:13px sans-serif;margin-bottom:4px"; el.appendChild(bar);
      const mkBox = (label, key) => { const lab = document.createElement("label"); lab.style.marginRight = "16px";
        const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = model.get(key);
        cb.onchange = () => { model.set(key, cb.checked); model.save_changes(); draw(); };
        lab.append(cb, " " + label); bar.appendChild(lab); return cb; };
      const cbM = mkBox("mask later tokens", "masked"), cbS = mkBox("scale by √d_k (d_k = 2)", "scaled");
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      const mk = (tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; };
      const toSvg = e => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      let drag = null;
      function weights() {
        const S = model.get("scores"), m = model.get("masked"), sc = model.get("scaled") ? Math.SQRT2 : 1;
        return S.map((row, r) => { const z = row.map((v, c) => (m && c > r) ? -Infinity : v / sc);
          const mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); });
      }
      function draw() {
        cbM.checked = model.get("masked"); cbS.checked = model.get("scaled");
        const tok = model.get("tokens"), n = tok.length, S = model.get("scores"), P = weights(), sel = model.get("sel"), m = model.get("masked");
        const H = T + n * CELL + 10; svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = "";
        const tx = j => L + j * CELL + CELL / 2, ty = 125;
        mk("text", { x: 4, y: 14, "font-size": 12, fill: "currentColor" }).textContent = `query: "${tok[sel]}" · arc width = attention percentage`;
        P[sel].forEach((w, j) => {
          if (w < 0.005) return;
          const x1 = tx(sel), x2 = tx(j), h = j === sel ? 30 : Math.max(20, Math.abs(x2 - x1) * 0.4);
          const d = j === sel ? `M${x1 - 8},${ty} C${x1 - 22},${ty - h} ${x1 + 22},${ty - h} ${x1 + 8},${ty}` : `M${x1},${ty} C${x1},${ty - h} ${x2},${ty - h} ${x2},${ty}`;
          mk("path", { d, fill: "none", stroke: "#6c5b7b", "stroke-width": 1 + 12 * w, opacity: 0.3 + 0.7 * w, "stroke-linecap": "round" });
          mk("text", { x: (x1 + x2) / 2, y: ty - 0.75 * h - 6, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = (100 * w).toFixed(0) + "%";
        });
        tok.forEach((t, j) => {
          const g = mk("text", { x: tx(j), y: ty + 18, "text-anchor": "middle", "font-size": 13, fill: j === sel ? "#e4572e" : "#6c5b7b", "font-weight": "bold" });
          g.textContent = t; g.style.cursor = "pointer"; g.addEventListener("click", () => { model.set("sel", j); model.save_changes(); draw(); });
          mk("text", { x: tx(j), y: T - 6, "text-anchor": "middle", "font-size": 11, fill: "#2E86AB" }).textContent = "k: " + t;
          const rl = mk("text", { x: L - 8, y: T + j * CELL + CELL / 2 + 4, "text-anchor": "end", "font-size": 12, fill: j === sel ? "#e4572e" : "#F18F01", "font-weight": "bold" });
          rl.textContent = "q: " + t; rl.style.cursor = "pointer"; rl.addEventListener("click", () => { model.set("sel", j); model.save_changes(); draw(); });
        });
        for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
          const off = m && c > r, w = P[r][c], x = L + c * CELL, y = T + r * CELL;
          const rect = mk("rect", { x: x + 1, y: y + 1, width: CELL - 2, height: CELL - 2, rx: 5,
            fill: off ? "rgba(128,128,128,0.22)" : `rgba(108,91,123,${0.06 + 0.85 * w})`, stroke: r === sel ? "#e4572e" : "none", "stroke-width": 2 });
          mk("text", { x: x + CELL / 2, y: y + CELL / 2 - 2, "text-anchor": "middle", "font-size": 13, fill: "currentColor", "pointer-events": "none" }).textContent = off ? "−∞" : (100 * w).toFixed(0) + "%";
          mk("text", { x: x + CELL / 2, y: y + CELL / 2 + 14, "text-anchor": "middle", "font-size": 10, fill: "currentColor", opacity: 0.7, "pointer-events": "none" }).textContent = "s = " + S[r][c].toFixed(1);
          if (!off) { rect.style.cursor = "ns-resize";
            rect.addEventListener("pointerdown", e => { drag = { r, c, y0: toSvg(e).y, v0: S[r][c] }; svg.setPointerCapture(e.pointerId); }); }
        }
      }
      svg.addEventListener("pointermove", e => {
        if (!drag) return;
        const S = model.get("scores").map(r => [...r]);
        S[drag.r][drag.c] = Math.round((drag.v0 + (drag.y0 - toSvg(e).y) * 0.25) * 10) / 10;
        model.set("scores", S); draw();
      });
      const stop = () => { if (drag) { drag = null; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      ["scores", "masked", "scaled", "sel", "tokens"].forEach(k => model.on("change:" + k, draw)); draw();
    }
    export default { render };
    """
        tokens = traitlets.List(traitlets.Unicode()).tag(sync=True)
        scores = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        masked = traitlets.Bool(True).tag(sync=True)
        scaled = traitlets.Bool(False).tag(sync=True)
        sel = traitlets.Int(1).tag(sync=True)

    return (AttentionDrag,)


@app.cell
def attn_widget(AttentionDrag, mo, np):
    DO_TOKENS = ["what", "is", "StatQuest", "<EOS>", "awesome"]
    DO_V = np.array([[-2.9, -1.3], [1.2, 2.4], [-1.8, 0.6], [0.4, -2.0], [2.5, 1.1]])
    _scores = [
        [-12.4, 3.1, -4.0, 1.5, -2.0],
        [-25.7, 5.9, 0.8, -1.2, 2.2],
        [-3.0, 1.5, 4.2, -0.5, 0.3],
        [2.0, -1.0, 3.5, 1.0, -0.8],
        [-1.5, 0.5, 2.8, 4.1, 1.9],
    ]
    attn_drag = mo.ui.anywidget(
        AttentionDrag(
            tokens=DO_TOKENS, scores=_scores, masked=True, scaled=False, sel=1
        )
    )
    attn_drag
    return DO_TOKENS, DO_V, attn_drag


@app.cell
def attn_readout(DO_TOKENS, DO_V, attn_drag, mo, np, pd, softmax):
    _S = np.array(attn_drag.value["scores"])
    _n = len(_S)
    _Z = _S / (np.sqrt(2) if attn_drag.value["scaled"] else 1.0)
    if attn_drag.value["masked"]:
        _Z = np.where(np.triu(np.ones((_n, _n)), 1) == 1, -np.inf, _Z)
    _P = softmax(_Z)
    _A = _P @ DO_V
    _sel = attn_drag.value["sel"]
    _peek = float(np.triu(_P, 1).sum())
    mo.vstack(
        [
            mo.md(
                f"Selected query **{DO_TOKENS[_sel]}**: attention output = "
                + " + ".join(
                    f"{_P[_sel, j]:.2f}·v({DO_TOKENS[j]})"
                    for j in range(_n)
                    if _P[_sel, j] > 0.005
                )
                + f" = **[{_A[_sel, 0]:.2f}, {_A[_sel, 1]:.2f}]** · total weight on *later* tokens, summed over all rows: **{_peek:.2f}**"
            ),
            mo.ui.table(
                pd.DataFrame(
                    {
                        "token": DO_TOKENS,
                        "value v (green, reconstructed)": [
                            f"[{a:.1f}, {b:.1f}]" for a, b in DO_V
                        ],
                        "attention output": [f"[{a:.2f}, {b:.2f}]" for a, b in _A],
                    }
                ),
                selection=None,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Select **what**: with the mask its only score is −12.4, the softmax gives 100 %, and the output is its own value **[−2.9, −1.3]**, as in v21.
    2. Select **is**: 5.9 against −25.7 gives 100 % / 0 %. Drag the *what* cell up to about 5 and watch the arc to *what* grow.
    3. Untick **mask**: *later* tokens now get weight and the "peek" total rises above 0. During generation those tokens do not exist yet, so a model trained without the mask would cheat.
    4. Tick **scale by √d_k**: the same scores give softer percentages.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Three kinds of transformer (v20, v21, v22)

    | | encoder–decoder (v20, v28) | decoder-only, e.g. ChatGPT (v21, v33) | encoder-only, e.g. BERT (v22) |
    |---|---|---|---|
    | units | encoder for the input, decoder for the output | one unit for prompt and answer | encoder only |
    | attention | self-attention in the encoder; masked self-attention + **encoder–decoder attention** in the decoder | **masked** self-attention everywhere | self-attention (no mask) |
    | encoder–decoder attention | $Q$ from the decoder, $K$ and $V$ from the encoder output | – | – |
    | output | translation: *Let's go* → *Vamos <EOS>* | next token: *What is StatQuest <EOS>* → *awesome <EOS>* | **context-aware embeddings** for clustering, classification, RAG |
    | start of decoding | <SOS> or <EOS> | <EOS> after the prompt | – |

    During training, the decoder of v28 gets the known output (*<SOS> vamos*) as input at once. This is **teacher forcing**. The mask keeps <SOS> from seeing *vamos*:
    the scaled similarity between them (−0.12 / √2 = −0.08) is replaced with −∞.
    After attention, a **fully connected layer** maps the 2 values per token to one output per vocabulary token, and a softmax picks the next token.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Encoder-only transformers and RAG (v22)

    An encoder-only transformer combines word embedding, positional encoding and (unmasked) self-attention. The result is a **context-aware embedding** for every token.
    Averaging them gives one vector per sentence or document. Similar documents get similar vectors, so a question can **retrieve** the closest chunks.
    This is **retrieval-augmented generation (RAG)**: split documents into chunks, embed each chunk, embed the prompt, return the chunks with the highest **cosine similarity**

    $$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert\, \lVert b \rVert}$$

    (the dot product from attention, scaled to lie between −1 and 1).

    The embeddings below are built from scratch, with no training by backpropagation: word vectors come from a word co-occurrence count over the small corpus (factorized with SVD),
    then one self-attention pass with $Q = K = V = X$ (plus positional encoding and a residual connection) mixes in the context, and the token vectors are averaged.
    """)
    return


@app.cell
def rag_model(np, position_encoding, softmax):
    RAG_DOCS = [
        "pizza is great and the pizza tasted good",
        "the pizza came out of the oven and it tasted good",
        "squatch eats pizza with cheese every friday",
        "transformers use attention to relate words to other words",
        "statquest is awesome for learning statistics and neural networks",
        "the oven needs cleaning after baking bread",
        "neural networks learn weights with backpropagation",
    ]
    _extra = [
        "pizza is awesome",
        "pizza is great",
        "statquest is great",
        "cheese pizza is good food",
        "bread is good food",
        "attention helps transformers relate words",
        "backpropagation trains neural networks",
        "learning statistics with statquest is great",
    ]
    _sents = [s.split() for s in RAG_DOCS + _extra]
    RAG_VOCAB = sorted({w for s in _sents for w in s})
    _ix = {w: i for i, w in enumerate(RAG_VOCAB)}
    _C = np.zeros((len(RAG_VOCAB), len(RAG_VOCAB)))
    for _s in _sents:
        for _i, _w in enumerate(_s):
            for _j in range(max(0, _i - 2), min(len(_s), _i + 3)):
                if _j != _i:
                    _C[_ix[_w], _ix[_s[_j]]] += 1
    _tot = _C.sum()
    _pmi = np.log(
        (_C * _tot + 1e-12)
        / (_C.sum(1, keepdims=True) @ _C.sum(0, keepdims=True) + 1e-12)
    )
    _ppmi = np.maximum(_pmi, 0)
    _U, _sv, _ = np.linalg.svd(_ppmi)
    RAG_DIM = 12
    RAG_WORDVEC = _U[:, :RAG_DIM] * np.sqrt(_sv[:RAG_DIM])
    _pe = position_encoding(20, RAG_DIM)

    def rag_embed(text, context=True):
        """Context-aware embedding: word vectors + 0.1·PE -> self-attention (Q=K=V=X) + residual -> mean."""
        _words = [w for w in text.lower().replace("?", "").split() if w in _ix]
        if not _words:
            return None, []
        _X = np.array([RAG_WORDVEC[_ix[w]] for w in _words]) + 0.1 * _pe[: len(_words)]
        if context:
            _P = softmax(_X @ _X.T / np.sqrt(RAG_DIM))
            _X = _P @ _X + _X
        return _X.mean(0), _words

    def rag_word(w):
        return RAG_WORDVEC[_ix[w]]

    return RAG_DOCS, rag_embed, rag_word


@app.cell
def rag_controls(mo):
    rag_query = mo.ui.text(value="what is pizza", label="prompt", full_width=True)
    rag_context = mo.ui.switch(value=True, label="context-aware (self-attention pass)")
    mo.vstack([rag_query, rag_context])
    return rag_context, rag_query


@app.cell
def rag_view(
    COLORS, RAG_DOCS, alt, cosine, mo, pd, rag_context, rag_embed, rag_query, rag_word
):
    _q, _used = rag_embed(rag_query.value, rag_context.value)
    mo.stop(
        _q is None,
        mo.md(
            "_None of the prompt's words are in the vocabulary. Try words like pizza, oven, statquest, attention._"
        ),
    )
    _sims = [cosine(_q, rag_embed(d, rag_context.value)[0]) for d in RAG_DOCS]
    _df = pd.DataFrame({"document": RAG_DOCS, "cosine similarity": _sims})
    _best = int(_df["cosine similarity"].idxmax())
    _df["retrieved"] = ["top match" if i == _best else "other" for i in range(len(_df))]
    _chart = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            y=alt.Y("document:N", sort="-x", title=None, axis=alt.Axis(labelLimit=420)),
            x=alt.X("cosine similarity:Q", scale=alt.Scale(domain=[-1, 1])),
            color=alt.Color(
                "retrieved:N",
                scale=alt.Scale(
                    domain=["top match", "other"], range=[COLORS["sel"], COLORS["tok"]]
                ),
                legend=None,
            ),
            tooltip=["document", alt.Tooltip("cosine similarity:Q", format=".3f")],
        )
        .properties(
            width="container",
            height=230,
            title="Cosine similarity between the prompt and each document chunk",
        )
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Words used from the prompt: {', '.join(_used)} · retrieved chunk: **{RAG_DOCS[_best]}** · "
                f"word-level check: cos(great, awesome) = **{cosine(rag_word('great'), rag_word('awesome')):.2f}**, "
                f"cos(great, oven) = **{cosine(rag_word('great'), rag_word('oven')):.2f}** (similar words, similar vectors)."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. The default prompt is v22's **what is pizza**: a pizza chunk wins.
    2. Type **when is the oven cleaning** or **what is backpropagation**: different chunks win, although no chunk repeats the prompt exactly.
    3. Type **is statquest awesome**, then **statquest is awesome**: with the context switch on the vectors differ a little (positions change the attention mix); a real BERT model learns much stronger context effects.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Coding a ChatGPT-like transformer in PyTorch (v33)

    The training data teaches two prompts the same answer:

    | input tokens | labels (the next token for every input token) |
    |---|---|
    | what is statquest <EOS> awesome | is statquest <EOS> awesome <EOS> |
    | statquest is what <EOS> awesome | is what <EOS> awesome <EOS> |

    Every input token must predict the next one, so the labels are the inputs shifted by one place. The model uses $d_{model} = 2$ and `max_len = 6`.
    The classes below follow v33 line by line. v33 makes the top class a `LightningModule`; here it is a plain `nn.Module` with an explicit training loop.
    """)
    return


@app.cell
def torch_data(torch):
    token_to_id = {"what": 0, "is": 1, "statquest": 2, "awesome": 3, "<EOS>": 4}
    id_to_token = dict(map(reversed, token_to_id.items()))
    tq_inputs = torch.tensor(
        [
            [token_to_id[t] for t in ["what", "is", "statquest", "<EOS>", "awesome"]],
            [token_to_id[t] for t in ["statquest", "is", "what", "<EOS>", "awesome"]],
        ]
    )
    tq_labels = torch.tensor(
        [
            [token_to_id[t] for t in ["is", "statquest", "<EOS>", "awesome", "<EOS>"]],
            [token_to_id[t] for t in ["is", "what", "<EOS>", "awesome", "<EOS>"]],
        ]
    )
    return id_to_token, token_to_id, tq_inputs, tq_labels


@app.cell
def torch_model(F, nn, torch):
    class PositionEncoding(nn.Module):
        def __init__(self, d_model=2, max_len=6):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(start=0, end=max_len, step=1).float().unsqueeze(1)
            embedding_index = torch.arange(start=0, end=d_model, step=2).float()
            div_term = 1 / torch.tensor(10000.0) ** (embedding_index / d_model)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe)

        def forward(self, word_embeddings):
            return word_embeddings + self.pe[: word_embeddings.size(0), :]

    class Attention(nn.Module):
        def __init__(self, d_model=2):
            super().__init__()
            self.W_q = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
            self.W_k = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
            self.W_v = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
            self.row_dim = 0
            self.col_dim = 1

        def forward(self, encodings_for_q, encodings_for_k, encodings_for_v, mask=None):
            q = self.W_q(encodings_for_q)
            k = self.W_k(encodings_for_k)
            v = self.W_v(encodings_for_v)
            sims = torch.matmul(q, k.transpose(dim0=self.row_dim, dim1=self.col_dim))
            scaled_sims = sims / torch.tensor(k.size(self.col_dim) ** 0.5)
            if mask is not None:
                scaled_sims = scaled_sims.masked_fill(mask=mask, value=-1e9)
            attention_percents = F.softmax(scaled_sims, dim=self.col_dim)
            return torch.matmul(attention_percents, v)

    class DecoderOnlyTransformer(nn.Module):
        def __init__(self, num_tokens=5, d_model=2, max_len=6):
            super().__init__()
            self.we = nn.Embedding(num_embeddings=num_tokens, embedding_dim=d_model)
            self.pe = PositionEncoding(d_model=d_model, max_len=max_len)
            self.self_attention = Attention(d_model=d_model)
            self.fc_layer = nn.Linear(in_features=d_model, out_features=num_tokens)
            self.loss = nn.CrossEntropyLoss()

        def forward(self, token_ids):
            word_embeddings = self.we(token_ids)
            position_encoded = self.pe(word_embeddings)
            mask = torch.tril(
                torch.ones((token_ids.size(dim=0), token_ids.size(dim=0)))
            )
            mask = mask == 0
            self_attention_values = self.self_attention(
                position_encoded, position_encoded, position_encoded, mask=mask
            )
            residual_connection_values = position_encoded + self_attention_values
            return self.fc_layer(residual_connection_values)

    return (DecoderOnlyTransformer,)


@app.cell
def generate_fn(torch):
    def generate(model, prompt_ids, id_to_token, max_length=6, eos_id=4):
        """Greedy generation as in v33: append the argmax token until <EOS> or max_len."""
        model.eval()
        _ids = torch.tensor(prompt_ids)
        _out = []
        with torch.no_grad():
            while len(_ids) < max_length:
                _next = int(torch.argmax(model(_ids)[-1]))
                _out.append(id_to_token[_next])
                _ids = torch.cat([_ids, torch.tensor([_next])])
                if _next == eos_id:
                    break
        return _out

    return (generate,)


@app.cell
def untrained_run(
    DecoderOnlyTransformer, generate, id_to_token, mo, token_to_id, torch
):
    torch.manual_seed(42)
    _m = DecoderOnlyTransformer(num_tokens=len(token_to_id), d_model=2, max_len=6)
    _p = [token_to_id[t] for t in ["what", "is", "statquest", "<EOS>"]]
    mo.md(
        f"**Untrained** model, prompt *what is statquest <EOS>* → **{' '.join(generate(_m, _p, id_to_token))}** (random weights, so a random answer)."
    )
    return


@app.cell
def train_controls(mo):
    train_epochs = mo.ui.slider(
        5, 100, step=5, value=30, label="epochs (v33 uses 30)", show_value=True
    )
    train_button = mo.ui.run_button(label="▶ train the decoder-only transformer")
    mo.hstack([train_epochs, train_button], justify="start")
    return train_button, train_epochs


@app.cell
def train_run(
    DecoderOnlyTransformer,
    mo,
    token_to_id,
    torch,
    tq_inputs,
    tq_labels,
    train_button,
    train_epochs,
):
    mo.stop(
        not train_button.value,
        mo.md("_Press the button to train (about one second on a laptop CPU)._"),
    )
    from torch.optim import Adam
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    trained_model = DecoderOnlyTransformer(
        num_tokens=len(token_to_id), d_model=2, max_len=6
    )
    _loader = DataLoader(TensorDataset(tq_inputs, tq_labels))
    _opt = Adam(trained_model.parameters(), lr=0.1)
    train_losses = []
    for _epoch in range(train_epochs.value):
        _total = 0.0
        for _x, _y in _loader:
            _opt.zero_grad()
            _loss = trained_model.loss(trained_model(_x[0]), _y[0])
            _loss.backward()
            _opt.step()
            _total += _loss.item()
        train_losses.append(_total / len(_loader))
    return train_losses, trained_model


@app.cell
def train_result(
    COLORS, alt, generate, id_to_token, mo, pd, token_to_id, train_losses, trained_model
):
    _rows = []
    for _prompt in (
        ["what", "is", "statquest", "<EOS>"],
        ["statquest", "is", "what", "<EOS>"],
    ):
        _rows.append(
            {
                "prompt": " ".join(_prompt),
                "generated": " ".join(
                    generate(
                        trained_model, [token_to_id[t] for t in _prompt], id_to_token
                    )
                ),
            }
        )
    _chart = (
        alt.Chart(
            pd.DataFrame(
                {
                    "epoch": range(1, len(train_losses) + 1),
                    "cross-entropy loss": train_losses,
                }
            )
        )
        .mark_line(color=COLORS["sel"], point=True)
        .encode(x="epoch:Q", y="cross-entropy loss:Q")
        .properties(
            width="container",
            height=200,
            title="Training loss (mean over the two prompts)",
        )
    )
    mo.vstack([_chart, mo.ui.table(pd.DataFrame(_rows), selection=None)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For reading: the Lightning version from v33 (not executed here; `lightning` is not a dependency of this notebook).
    The `forward` method is the same; Lightning adds the optimizer and training step as methods, and `Trainer.fit` runs the loop above.

    ```python
    import lightning as L

    class DecoderOnlyTransformer(L.LightningModule):
        ...  # __init__ and forward as above

        def configure_optimizers(self):
            return Adam(self.parameters(), lr=0.1)

        def training_step(self, batch, batch_idx):
            input_tokens, labels = batch
            output = self.forward(input_tokens[0])
            loss = self.loss(output, labels[0])
            return loss

    model = DecoderOnlyTransformer(num_tokens=len(token_to_id), d_model=2, max_len=6)
    trainer = L.Trainer(max_epochs=30)
    trainer.fit(model, train_dataloaders=dataloader)
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Train with 30 epochs: both prompts answer **awesome <EOS>**, as in v33.
    2. Train with 5 epochs: the loss is still high and the answer can be wrong.
    3. Read `forward`: the mask is `torch.tril(ones) == 0`, so `True` marks the cells that get −1e9, the upper triangle from the stepper in section 2.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "Positional encoding is needed because…",
            [
                "word embeddings ignore word order",
                "it makes the vocabulary smaller",
                "it replaces attention",
            ],
            "word embeddings ignore word order",
        ),
        "q2": (
            "With 3 tokens and d_model = 2, the shape of Q Kᵀ is…",
            ["2 × 2", "3 × 3", "3 × 2"],
            "3 × 3",
        ),
        "q3": (
            "K is transposed in Q Kᵀ so that…",
            [
                "each query meets each key in a dot product",
                "the softmax is faster",
                "the values are hidden",
            ],
            "each query meets each key in a dot product",
        ),
        "q4": (
            "The mask adds −∞ to…",
            ["the diagonal", "scores of later tokens", "scores of earlier tokens"],
            "scores of later tokens",
        ),
        "q5": (
            "In encoder–decoder attention, Q comes from…",
            ["the encoder", "the decoder", "the fully connected layer"],
            "the decoder",
        ),
        "q6": (
            "A decoder-only transformer such as ChatGPT uses…",
            [
                "masked self-attention on the prompt and the output",
                "encoder–decoder attention",
                "no attention",
            ],
            "masked self-attention on the prompt and the output",
        ),
        "q7": (
            "For RAG, an encoder-only model like BERT provides…",
            [
                "context-aware embeddings to compare by cosine similarity",
                "the generated answer",
                "the positional encoding",
            ],
            "context-aware embeddings to compare by cosine similarity",
        ),
        "q8": (
            "Residual connections…",
            [
                "add the position-encoded values back after attention",
                "remove the mask",
                "scale by √d_k",
            ],
            "add the position-encoded values back after attention",
        ),
    }
    quiz = mo.ui.dictionary(
        {k: mo.ui.dropdown(o, label=q) for k, (q, o, _a) in quiz_questions.items()}
    )
    reveal = mo.ui.switch(label="reveal answers")
    mo.vstack([quiz, reveal])
    return quiz, quiz_questions, reveal


@app.cell
def quiz_score(mo, quiz, quiz_questions, reveal):
    _score = sum(quiz.value[k] == a for k, (_q, _o, a) in quiz_questions.items())
    _rows = [
        f"| {q} | {quiz.value[k] or '–'} | {'✅' if quiz.value[k] == a else '❌'} {a if reveal.value else ''} |"
        for k, (q, _o, a) in quiz_questions.items()
    ]
    mo.vstack(
        [
            mo.stat(f"{_score} / {len(quiz_questions)}", label="score", bordered=True),
            mo.md("| question | your answer | |\n|---|---|---|\n" + "\n".join(_rows))
            if reveal.value
            else mo.md("_Flip **reveal answers** to see the correct ones._"),
        ]
    )
    return


@app.cell(hide_code=True)
def recap(mo):
    mo.md(r"""
    ## Recap

    | step | matrix form | shape (n tokens, d values) | what it does |
    |---|---|---|---|
    | word embedding | one-hot × $W_E$ | (n × vocab)(vocab × d) → n × d | token → numbers |
    | positional encoding | $X = \text{emb} + PE$ | n × d | adds word order (sine / cosine squiggles) |
    | queries, keys, values | $Q = XW_q$, $K = XW_k$, $V = XW_v$ | n × d each | same weights for every token |
    | similarities | $QK^T / \sqrt{d_k}$ | n × n | dot product of every query with every key |
    | mask | $+M$ (0 or −∞) | n × n | no peeking at later tokens (decoder) |
    | attention | $\text{softmax}(\cdot)\,V$ | n × d | each token = weighted mix of value rows |
    | residual | $+X$ | n × d | keeps embedding and position information |
    | output | fully connected layer + softmax | n × vocab | next token |

    | model | attention | use |
    |---|---|---|
    | encoder–decoder | self-attention, masked self-attention, encoder–decoder attention | translation (*Let's go* → *Vamos*) |
    | decoder-only | masked self-attention | generation (ChatGPT) |
    | encoder-only | self-attention | context-aware embeddings (BERT, RAG, classification) |
    """)
    return


if __name__ == "__main__":
    app.run()
