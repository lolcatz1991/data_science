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

    return alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md(
                "# Word embeddings, seq2seq and attention: from words to numbers to translations"
            ),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/viZrOnJclY0" title="Word Embedding and Word2Vec, Clearly Explained" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on four StatQuest videos by Josh Starmer:
    [Word Embedding and Word2Vec](https://youtu.be/viZrOnJclY0),
    [Sequence-to-Sequence (seq2seq) Encoder-Decoder Neural Networks](https://youtu.be/L8HKweZIOmg),
    [Attention for Neural Networks](https://youtu.be/PSs6nxngL6k) and
    [Word Embedding in PyTorch + Lightning](https://youtu.be/Qf06XDYXCXI).

    A neural network needs numbers, not words. A small network can **learn** the numbers for each word (the embeddings).
    An **encoder-decoder** uses embeddings and unrolled LSTMs to translate one sequence into another.
    **Attention** adds a direct path from every input word to every decoding step.
    Previous notebook: `06_rnn_and_lstm.py` (the LSTMs used here). Next notebook: `08_transformers.py` (attention without LSTMs).

    **Color language used throughout:** <span style="color:#6c5b7b">**purple = movie titles (Troll 2, Gymkata)**</span> ·
    <span style="color:#2E86AB">**blue = other tokens / encoder**</span> ·
    <span style="color:#F18F01">**orange = decoder / query**</span> ·
    <span style="color:#e4572e">**red = result (prediction, attention output)**</span> ·
    <span style="color:#999">**gray = previous state**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "movie": "#6c5b7b",
        "token": "#2E86AB",
        "dec": "#F18F01",
        "result": "#e4572e",
        "ghost": "#999999",
    }
    VOCAB = ["Troll 2", "is", "great!", "Gymkata"]

    def softmax(z):
        _e = np.exp(z - np.max(z))
        return _e / _e.sum()

    def make_pairs(mode):
        """(input, target) index pairs from 'Troll 2 is great!' and 'Gymkata is great!'."""
        if mode == "next word (video)":
            # v32: great! has no next word; the video pretends it predicts Gymkata
            return [(0, 1), (1, 2), (2, 3), (3, 1)]
        _pairs = []
        for _ph in ([0, 1, 2], [3, 1, 2]):  # skip-gram, window 1
            for _k, _w in enumerate(_ph):
                for _c in (_k - 1, _k + 1):
                    if 0 <= _c < len(_ph):
                        _pairs.append((_w, _ph[_c]))
        return _pairs

    def train_word2vec(mode="next word (video)", lr=0.1, epochs=100, seed=81):
        """Tiny embedding network from v17/v32: one-hot -> 2 identity nodes -> 4 outputs -> softmax.
        Adam, one pair per step (a DataLoader with batch size 1). Returns the state after every epoch."""
        _rng = np.random.default_rng(seed)
        W_in = _rng.uniform(-0.5, 0.5, (4, 2))
        W_in[0] = [0.38, 0.42]  # the video's starting weights for Troll 2
        W_out = _rng.uniform(-0.5, 0.5, (4, 2))
        _pairs = make_pairs(mode)
        _m = [np.zeros_like(W_in), np.zeros_like(W_out)]
        _v = [np.zeros_like(W_in), np.zeros_like(W_out)]
        _b1, _b2, _t = 0.9, 0.999, 0

        def _loss():
            return float(
                np.mean([-np.log(softmax(W_out @ W_in[x])[y]) for x, y in _pairs])
            )

        states = [{"E": W_in.tolist(), "Wout": W_out.tolist(), "loss": _loss()}]
        for _ep in range(epochs):
            for _x, _y in _pairs:
                _h = W_in[_x]  # identity activation: hidden = the embedding
                _p = softmax(W_out @ _h)
                _dz = _p.copy()
                _dz[_y] -= 1  # d(cross entropy)/dz = p - one-hot
                _gin = np.zeros_like(W_in)
                _gin[_x] = W_out.T @ _dz
                _grads = [_gin, np.outer(_dz, _h)]
                _t += 1
                for _j, _P in enumerate((W_in, W_out)):
                    _m[_j] = _b1 * _m[_j] + (1 - _b1) * _grads[_j]
                    _v[_j] = _b2 * _v[_j] + (1 - _b2) * _grads[_j] ** 2
                    _P -= (
                        lr
                        * (_m[_j] / (1 - _b1**_t))
                        / (np.sqrt(_v[_j] / (1 - _b2**_t)) + 1e-8)
                    )
            states.append({"E": W_in.tolist(), "Wout": W_out.tolist(), "loss": _loss()})
        return states

    return COLORS, VOCAB, make_pairs, softmax, train_word2vec


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Why not random numbers?

    One easy way to turn words into numbers is to give each word a random number.
    "Troll 2 is great!" and "Troll 2 is awesome!" then give *great!* = 4.2 and *awesome!* = −32.1.
    The two words mean similar things, but their numbers are far apart.
    What the network learns about *great!* does not help it with *awesome!*.

    It is better if **similar words get similar numbers**.
    It also helps to give each word **more than one number**, so that one number can track the positive use of "great" and another the sarcastic use.
    A small neural network can find these numbers for us.

    ## 2. The word-embedding network

    The training data are two phrases: **"Troll 2 is great!"** and **"Gymkata is great!"** ("Troll 2" counts as one word).

    * There is one input per unique word (4 inputs). A word goes in as a **one-hot** vector, for example Troll 2 = $[1, 0, 0, 0]$.
    * Each input connects to 2 activation functions. They use the **identity** function, so they only add things up.
    * The weights from a word to the 2 activation functions are the word's **2 embedding values**. Because the input is one-hot, the hidden values *are* the weights of that word.
    * The hidden values connect to 4 outputs, then **softmax**, then **cross entropy** loss.
    * The task: predict the **next word**. Troll 2 → is, is → great!, Gymkata → is. As in the PyTorch video, great! (which has no next word) is told to predict Gymkata.

    $$\mathbf h = W_\text{in}^\top \mathbf x, \qquad \mathbf p = \text{softmax}(W_\text{out}\,\mathbf h), \qquad L = -\log p_\text{next word}$$

    The training below uses Adam with learning rate 0.1 for 100 epochs, as in the PyTorch video.
    Troll 2 starts at the video's (0.38, 0.42). The other starting weights are random (uniform between −0.5 and 0.5), and the seed was chosen so that, like in the video,
    the untrained network predicts "is" for Troll 2 *just barely* and wrongly predicts "is" for "is".
    """)
    return


@app.cell
def w2v_controls(mo):
    w2v_mode = mo.ui.dropdown(
        ["next word (video)", "skip-gram (window 1)"],
        value="next word (video)",
        label="training pairs",
    )
    w2v_lr = mo.ui.slider(0.01, 0.5, step=0.01, value=0.1, label="Adam learning rate")
    w2v_seed = mo.ui.number(0, 999, value=81, label="random seed")
    mo.hstack([w2v_mode, w2v_lr, w2v_seed], justify="start")
    return w2v_lr, w2v_mode, w2v_seed


@app.cell
def w2v_states(train_word2vec, w2v_lr, w2v_mode, w2v_seed):
    w2v_hist = train_word2vec(w2v_mode.value, w2v_lr.value, 100, int(w2v_seed.value))
    return (w2v_hist,)


@app.cell
def embed_widget_class(anywidget, traitlets):
    class EmbeddingStepper(anywidget.AnyWidget):
        """Scatter of the 2D embeddings after each epoch, with step/play controls and gray trails."""

        _esm = r"""
    function render({ model, el }) {
      const W = 520, H = 420, PAD = 44;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" });
      const cap = document.createElement("div"); cap.style.font = "14px sans-serif"; el.appendChild(cap);
      const mk = (tag, attrs, txt) => { const e = document.createElementNS(NS, tag);
        for (const k in attrs) e.setAttribute(k, attrs[k]); if (txt !== undefined) e.textContent = txt; svg.appendChild(e); return e; };
      let timer = null;
      const n = () => model.get("states").length;
      const go = (d, save = true) => { model.set("i", Math.max(0, Math.min(n() - 1, model.get("i") + d))); if (save) model.save_changes(); };
      const stopPlay = () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; model.save_changes(); } };
      for (const [t, d] of [["⏮", -1e9], ["◀ epoch", -1], ["epoch ▶", 1], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px";
        b.onclick = () => { stopPlay(); go(d); }; ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      play.onclick = () => {
        if (timer) { stopPlay(); return; }
        if (model.get("i") >= n() - 1) model.set("i", 0);
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("i") >= n() - 1) { stopPlay(); return; } go(1, false); }, 70);
      };
      function draw() {
        const S = model.get("states"), i = model.get("i"), words = model.get("words"), cols = model.get("colors");
        let lo = Infinity, hi = -Infinity;
        S.forEach(s => s.E.forEach(p => { lo = Math.min(lo, p[0], p[1]); hi = Math.max(hi, p[0], p[1]); }));
        lo -= 0.15; hi += 0.15;
        const sx = v => PAD + (v - lo) / (hi - lo) * (W - 2 * PAD);
        const sy = v => H - PAD - (v - lo) / (hi - lo) * (H - 2 * PAD);
        svg.innerHTML = "";
        mk("rect", { x: PAD, y: PAD, width: W - 2 * PAD, height: H - 2 * PAD, fill: "none", stroke: "#ccc" });
        if (lo < 0 && hi > 0) {
          mk("line", { x1: sx(lo), x2: sx(hi), y1: sy(0), y2: sy(0), stroke: "#ddd" });
          mk("line", { x1: sx(0), x2: sx(0), y1: sy(lo), y2: sy(hi), stroke: "#ddd" });
        }
        for (const v of [lo, (lo + hi) / 2, hi]) {
          mk("text", { x: sx(v), y: H - PAD + 16, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }, v.toFixed(2));
          mk("text", { x: PAD - 6, y: sy(v) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }, v.toFixed(2));
        }
        mk("text", { x: W / 2, y: H - 6, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }, "weight to top activation function (embedding 1)");
        const yl = mk("text", { x: 12, y: H / 2, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }, "weight to bottom activation function (embedding 2)");
        yl.setAttribute("transform", `rotate(-90 12 ${H / 2})`);
        words.forEach((w, k) => {
          const pts = S.slice(0, i + 1).map(s => `${sx(s.E[k][0])},${sy(s.E[k][1])}`).join(" ");
          mk("polyline", { points: pts, fill: "none", stroke: "#999", "stroke-width": 1.2, "stroke-dasharray": "3 3" });
          const s0 = S[0].E[k];
          mk("circle", { cx: sx(s0[0]), cy: sy(s0[1]), r: 4, fill: "#999", opacity: 0.6 });
        });
        words.forEach((w, k) => {
          const p = S[i].E[k];
          mk("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 8, fill: cols[k], stroke: "#fff", "stroke-width": 2 });
          mk("text", { x: sx(p[0]) + 11, y: sy(p[1]) - 9 + (k === 3 ? 22 : 0), "font-size": 14, "font-weight": "bold", fill: cols[k] }, w);
        });
        const d = Math.hypot(S[i].E[0][0] - S[i].E[3][0], S[i].E[0][1] - S[i].E[3][1]);
        cap.innerHTML = `<b>epoch ${i}/${n() - 1}</b> · loss ${S[i].loss.toFixed(3)} · distance Troll 2 ↔ Gymkata <b>${d.toFixed(2)}</b> (gray dots = starting weights, dashed = path)`;
      }
      model.on("change:i", draw); model.on("change:states", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        states = traitlets.List(traitlets.Dict()).tag(sync=True)
        words = traitlets.List(traitlets.Unicode()).tag(sync=True)
        colors = traitlets.List(traitlets.Unicode()).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)

    return (EmbeddingStepper,)


@app.cell
def embed_widget(COLORS, EmbeddingStepper, VOCAB, mo, w2v_hist):
    embed_stepper = mo.ui.anywidget(
        EmbeddingStepper(
            states=[{"E": s["E"], "loss": s["loss"]} for s in w2v_hist],
            words=VOCAB,
            colors=[COLORS["movie"], COLORS["token"], COLORS["token"], COLORS["movie"]],
            i=0,
        )
    )
    embed_stepper
    return (embed_stepper,)


@app.cell
def embed_readout(
    VOCAB, embed_stepper, make_pairs, mo, np, pd, softmax, w2v_hist, w2v_mode
):
    _i = embed_stepper.value["i"]
    _E = np.array(w2v_hist[_i]["E"])
    _Wout = np.array(w2v_hist[_i]["Wout"])
    _target = {x: y for x, y in make_pairs("next word (video)")}
    _rows = []
    for _x, _w in enumerate(VOCAB):
        _p = softmax(_Wout @ _E[_x])
        _row = {"input": _w, "embedding 1": _E[_x, 0], "embedding 2": _E[_x, 1]}
        _row.update({f"p({v})": _p[k] for k, v in enumerate(VOCAB)})
        _row["predicted"] = VOCAB[int(np.argmax(_p))]
        if w2v_mode.value == "next word (video)":
            _row["wanted"] = VOCAB[_target[_x]]
        _rows.append(_row)
    mo.vstack(
        [
            mo.md(f"**Epoch {_i}: embeddings (= input weights) and softmax outputs**"),
            pd.DataFrame(_rows).round(2),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. At epoch 0, read the table. Troll 2 predicts "is" with p = 0.30, only just above "great!" (0.28). The input "is" predicts "is", which is wrong.
    2. Press **play**. Troll 2 and Gymkata move toward each other: both must predict "is", so backpropagation pushes their weights to the same place. At epoch 100 every prediction is right with p ≈ 1.
    3. Change the **seed**. The final picture rotates and moves, but Troll 2 and Gymkata always end close together. Only the *relative* positions mean something.
    4. Switch to **skip-gram**: each word now predicts its neighbours on both sides. Troll 2 and Gymkata have exactly the same target ("is"), so they still meet. In skip-gram "great!" also predicts only "is", so it joins them.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. word2vec: more context, and negative sampling

    Predicting only the next word gives little context. **word2vec** uses two ways to add context:

    | method | input | predict | example |
    |---|---|---|---|
    | **continuous bag of words** (CBOW) | the surrounding words | the word in the middle | "Troll 2", "great!" → "is" |
    | **skip-gram** | the word in the middle | the surrounding words | "is" → "Troll 2", "great!", "Gymkata" |

    In practice there are 100 or more activation functions (embedding values per word) and the vocabulary is about 3 million words and phrases (trained on all of Wikipedia).
    The number of weights is then

    $$3\,000\,000 \times 100 \;(\text{inputs} \to \text{hidden}) \;+\; 100 \times 3\,000\,000 \;(\text{hidden} \to \text{outputs}) = 600 \text{ million}.$$

    **Negative sampling** makes one training step cheap:

    * The input is one-hot. Only the weights of the one input word are multiplied by a non-zero value, so only those weights get a gradient.
    * Of the outputs, only the wanted word (for example "a") and a few randomly selected words that we do *not* want to predict (for example "abandon", usually 2 to 20 of them) are used.

    Use the sliders to see how many weights one step changes.
    """)
    return


@app.cell
def negsamp_controls(mo):
    ns_vocab = mo.ui.slider(
        steps=[4, 1_000, 100_000, 1_000_000, 3_000_000],
        value=3_000_000,
        label="vocabulary size",
    )
    ns_dim = mo.ui.slider(2, 300, value=100, label="embedding values per word")
    ns_k = mo.ui.slider(1, 20, value=1, label="negative samples")
    mo.hstack([ns_vocab, ns_dim, ns_k], justify="start")
    return ns_dim, ns_k, ns_vocab


@app.cell
def negsamp_readout(mo, ns_dim, ns_k, ns_vocab):
    _total = 2 * ns_vocab.value * ns_dim.value
    _step = ns_dim.value + (1 + ns_k.value) * ns_dim.value
    mo.hstack(
        [
            mo.stat(f"{_total:,}", label="total weights", bordered=True),
            mo.stat(
                f"{ns_vocab.value * ns_dim.value + ns_dim.value:,}",
                label="weights per step (one-hot input only)",
                bordered=True,
            ),
            mo.stat(
                f"{_step:,}",
                label="weights per step with negative sampling",
                caption=f"{_step / _total:.2e} of all weights",
                bordered=True,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With 3 million words, 100 values and 1 negative sample ("abandon"), one step changes only **300** weights:
    100 for the input word, 100 for "a" and 100 for "abandon".

    ## 4. Sequence to sequence: translating "Let's go" into "Vamos"

    Translation is a **seq2seq** problem: the input and the output are sequences, with different lengths.
    "Let's go" (2 words) becomes "Vamos" (1 word). An **encoder-decoder** handles this with unrolled LSTMs (see `06_rnn_and_lstm.py`).

    * **Tokens.** The English vocabulary is *let's*, *to*, *go* and **&lt;EOS&gt;** (end of sentence). The Spanish vocabulary is *ir*, *vamos*, *y* and &lt;EOS&gt;. Each has its own embedding layer with 2 values per token.
    * **Encoder.** Embedding → 2 layers of LSTMs, 2 LSTM cells per layer. The LSTMs start with zeros. The encoder unrolls once per input word and **reuses the same weights and biases** at every step.
    * **Context vector.** The last long- and short-term memories (cell and hidden states) of both encoder layers.
    * **Decoder.** A separate 2 × 2 LSTM stack with its own weights. The context vector initializes its memories. The first input is &lt;EOS&gt;. The top-layer outputs go through a **fully connected layer** (2 inputs, 4 outputs) and a softmax that picks a token.
      The predicted token is the next input. Decoding stops at &lt;EOS&gt; or at a maximum length.
    * **Teacher forcing (training only).** The decoder input is the **known correct** token, not the predicted one, and decoding stops where the known phrase stops.

    The stepper shows the computation. Switch the mode to see teacher forcing with the video's wrong predictions ("y", then "ir").
    """)
    return


@app.cell
def seq2seq_class(anywidget, traitlets):
    class Seq2SeqStepper(anywidget.AnyWidget):
        """Encoder-decoder diagram. Python supplies the states; JS draws the unrolled columns."""

        _esm = r"""
    function render({ model, el }) {
      const W = 760, H = 380;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" });
      const cap = document.createElement("div"); Object.assign(cap.style, { font: "14px sans-serif", minHeight: "3em" }); el.appendChild(cap);
      const mk = (tag, attrs, txt) => { const e = document.createElementNS(NS, tag);
        for (const k in attrs) e.setAttribute(k, attrs[k]); if (txt !== undefined) e.textContent = txt; svg.appendChild(e); return e; };
      const go = d => { const n = model.get("states").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀ step", -1], ["step ▶", 1], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const BLUE = "#2E86AB", ORANGE = "#F18F01", RED = "#e4572e", GRAY = "#999";
      function box(x, y, w, h, label, color, on) {
        mk("rect", { x, y, width: w, height: h, rx: 6, fill: color, "fill-opacity": on ? 0.35 : 0.1, stroke: color, "stroke-width": on ? 3 : 1 });
        mk("text", { x: x + w / 2, y: y + h / 2 + 4, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }, label);
      }
      const arrow = (x1, y1, x2, y2, c, wd = 1.5) => { mk("line", { x1, y1, x2, y2, stroke: c, "stroke-width": wd, "marker-end": "url(#ah)" }); };
      function draw() {
        const s = model.get("states")[model.get("i")];
        svg.innerHTML = "";
        const defs = mk("defs", {}); const m = document.createElementNS(NS, "marker");
        for (const [k, v] of Object.entries({ id: "ah", markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: "auto" })) m.setAttribute(k, v);
        const pth = document.createElementNS(NS, "path"); pth.setAttribute("d", "M0,0 L8,4 L0,8 z"); pth.setAttribute("fill", GRAY); m.appendChild(pth); defs.appendChild(m);
        const CW = 110, BW = 92, X0 = 20, XD = 400;
        const Y = { out: 20, fc: 62, l2: 120, l1: 180, emb: 240, inp: 300 };
        mk("text", { x: X0, y: H - 12, "font-size": 13, "font-weight": "bold", fill: BLUE }, "ENCODER (English)");
        mk("text", { x: XD, y: H - 12, "font-size": 13, "font-weight": "bold", fill: ORANGE }, "DECODER (Spanish)");
        s.enc.forEach((tok, t) => {
          const x = X0 + t * CW, on = s.hl === "enc" + t;
          mk("text", { x: x + BW / 2, y: Y.inp + 24, "text-anchor": "middle", "font-size": 15, "font-weight": "bold", fill: BLUE }, tok);
          arrow(x + BW / 2, Y.inp + 8, x + BW / 2, Y.emb + 32, GRAY);
          box(x, Y.emb, BW, 30, "embedding", BLUE, on);
          arrow(x + BW / 2, Y.emb, x + BW / 2, Y.l1 + 32, GRAY);
          box(x, Y.l1, BW, 30, "LSTM layer 1 (2)", BLUE, on);
          arrow(x + BW / 2, Y.l1, x + BW / 2, Y.l2 + 32, GRAY);
          box(x, Y.l2, BW, 30, "LSTM layer 2 (2)", BLUE, on);
          if (t > 0) { arrow(x - CW + BW, Y.l1 + 15, x, Y.l1 + 15, BLUE); arrow(x - CW + BW, Y.l2 + 15, x, Y.l2 + 15, BLUE); }
        });
        if (s.ctx) {
          const x = X0 + (s.enc.length - 1) * CW + BW, on = s.hl === "ctx";
          mk("rect", { x: x + 18, y: Y.l2 - 6, width: 70, height: 102, rx: 8, fill: RED, "fill-opacity": on ? 0.3 : 0.08, stroke: RED, "stroke-width": on ? 3 : 1, "stroke-dasharray": "4 3" });
          mk("text", { x: x + 53, y: Y.l2 + 40, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }, "context");
          mk("text", { x: x + 53, y: Y.l2 + 56, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }, "vector");
          arrow(x, Y.l1 + 15, x + 18, Y.l1 + 15, RED); arrow(x, Y.l2 + 15, x + 18, Y.l2 + 15, RED);
          if (s.dec.length) { arrow(x + 88, Y.l1 + 15, XD, Y.l1 + 15, RED, 2.5); arrow(x + 88, Y.l2 + 15, XD, Y.l2 + 15, RED, 2.5); }
        }
        s.dec.forEach((d, t) => {
          const x = XD + t * CW, on = s.hl === "dec" + t;
          mk("text", { x: x + BW / 2, y: Y.inp + 24, "text-anchor": "middle", "font-size": 15, "font-weight": "bold", fill: d.forced ? "#2a9d8f" : ORANGE }, d.inp);
          if (d.forced) mk("text", { x: x + BW / 2, y: Y.inp + 40, "text-anchor": "middle", "font-size": 10, fill: "#2a9d8f" }, "known token");
          arrow(x + BW / 2, Y.inp + 8, x + BW / 2, Y.emb + 32, GRAY);
          box(x, Y.emb, BW, 30, "embedding", ORANGE, on);
          arrow(x + BW / 2, Y.emb, x + BW / 2, Y.l1 + 32, GRAY);
          box(x, Y.l1, BW, 30, "LSTM layer 1 (2)", ORANGE, on);
          arrow(x + BW / 2, Y.l1, x + BW / 2, Y.l2 + 32, GRAY);
          box(x, Y.l2, BW, 30, "LSTM layer 2 (2)", ORANGE, on);
          if (t > 0) { arrow(x - CW + BW, Y.l1 + 15, x, Y.l1 + 15, ORANGE); arrow(x - CW + BW, Y.l2 + 15, x, Y.l2 + 15, ORANGE); }
          arrow(x + BW / 2, Y.l2, x + BW / 2, Y.fc + 32, GRAY);
          box(x, Y.fc, BW, 30, "FC + softmax", ORANGE, on);
          if (d.out) {
            arrow(x + BW / 2, Y.fc, x + BW / 2, Y.out + 10, GRAY);
            mk("text", { x: x + BW / 2, y: Y.out + 4, "text-anchor": "middle", "font-size": 15, "font-weight": "bold", fill: d.wrong ? "#c00" : RED }, d.out + (d.wrong ? " ✗" : ""));
            if (d.feed && t + 1 < s.dec.length) {
              mk("path", { d: `M${x + BW / 2 + 30},${Y.out} C${x + CW - 4},${Y.out} ${x + CW - 4},${Y.inp + 20} ${x + CW + BW / 2 - 30},${Y.inp + 20}`,
                fill: "none", stroke: ORANGE, "stroke-dasharray": "4 3", "marker-end": "url(#ah)" });
            }
          }
        });
        cap.innerHTML = `<b>step ${model.get("i")}/${model.get("states").length - 1}</b>: ${s.caption}`;
      }
      model.on("change:i", draw); model.on("change:states", draw); draw();
    }
    export default { render };
    """
        states = traitlets.List(traitlets.Dict()).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)

    return (Seq2SeqStepper,)


@app.cell
def seq2seq_states_fn():
    def seq2seq_states(mode):
        """Steps of the 'Let's go' -> 'Vamos' encoder-decoder (v18)."""
        _enc = [
            {
                "enc": [],
                "dec": [],
                "ctx": False,
                "hl": "",
                "caption": "The encoder LSTMs start with long- and short-term memories (cell and hidden states) = 0.",
            },
            {
                "enc": ["let's"],
                "dec": [],
                "ctx": False,
                "hl": "enc0",
                "caption": "One-hot <i>let's</i> → 2 embedding values → both cells of LSTM layer 1 → both cells of layer 2.",
            },
            {
                "enc": ["let's", "go"],
                "dec": [],
                "ctx": False,
                "hl": "enc1",
                "caption": "Unroll: <i>go</i> uses the <b>same</b> embedding, LSTM weights and biases as <i>let's</i>. The memories flow to the right.",
            },
            {
                "enc": ["let's", "go"],
                "dec": [],
                "ctx": True,
                "hl": "ctx",
                "caption": "The last cell and hidden states of both layers = the <b>context vector</b>. The whole sentence is now in 8 numbers.",
            },
        ]
        if mode == "inference (use predictions)":
            _dec = [
                (
                    [{"inp": "<EOS>", "out": "vamos", "feed": True}],
                    "The context vector initializes the decoder LSTMs. The first input is <EOS>. FC layer + softmax pick <b>vamos</b>.",
                ),
                (
                    [
                        {"inp": "<EOS>", "out": "vamos", "feed": True},
                        {"inp": "vamos", "out": "<EOS>"},
                    ],
                    "The predicted token <i>vamos</i> is the next input (same decoder weights). The output is <b>&lt;EOS&gt;</b>, so decoding stops. Double bam!",
                ),
            ]
        else:
            _dec = [
                (
                    [{"inp": "<EOS>", "out": "y", "wrong": True}],
                    "Training. The untrained decoder predicts <b>y</b> ('and'). Wrong, but the loss records it.",
                ),
                (
                    [
                        {"inp": "<EOS>", "out": "y", "wrong": True},
                        {"inp": "vamos", "out": "ir", "wrong": True, "forced": True},
                    ],
                    (
                        "Teacher forcing: the input is the <b>known</b> token <i>vamos</i>, not the predicted <i>y</i>. The output <i>ir</i> is wrong too, "
                        "but the known phrase 'vamos &lt;EOS&gt;' has 2 tokens, so decoding stops here anyway."
                    ),
                ),
            ]
        _ctx_dec = []
        for _cols, _cap in _dec:
            _ctx_dec.append(
                {
                    "enc": ["let's", "go"],
                    "dec": _cols,
                    "ctx": True,
                    "hl": f"dec{len(_cols) - 1}",
                    "caption": _cap,
                }
            )
        return _enc + _ctx_dec

    return (seq2seq_states,)


@app.cell
def seq2seq_mode_ui(mo):
    s2s_mode = mo.ui.radio(
        ["inference (use predictions)", "training (teacher forcing)"],
        value="inference (use predictions)",
        label="decoder mode",
        inline=True,
    )
    s2s_mode
    return (s2s_mode,)


@app.cell
def seq2seq_widget(Seq2SeqStepper, mo, s2s_mode, seq2seq_states):
    s2s_stepper = mo.ui.anywidget(
        Seq2SeqStepper(states=seq2seq_states(s2s_mode.value), i=0)
    )
    s2s_stepper
    return


@app.cell
def param_count(mo):
    def lstm_params(n_in, n_hidden):
        """PyTorch nn.LSTM: 4 gates, each with input weights, hidden weights and 2 bias vectors."""
        return 4 * (n_hidden * n_in + n_hidden * n_hidden + 2 * n_hidden)

    _emb = 4 * 2
    _lstm = lstm_params(2, 2) + lstm_params(2, 2)
    _fc = 2 * 4 + 4
    _total = 2 * _emb + 2 * _lstm + _fc
    mo.md(f"""
    **Count the weights and biases.** Each embedding layer: 4 tokens × 2 = {_emb}.
    Each 2-layer LSTM stack: 2 × 4 gates × (2·2 + 2·2 + 2 biases·2) = {_lstm}.
    Fully connected layer: 2 × 4 + 4 = {_fc}.
    Total: 2·{_emb} + 2·{_lstm} + {_fc} = **{_total}**, the "220 weights and biases" of the video's model
    (the original manuscript had 384 million).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Step through in inference mode. Count how many numbers carry "Let's go" to the decoder: 2 layers × 2 cells × (cell + hidden) = 8.
    2. Switch to **training (teacher forcing)**. The wrong prediction *y* does not feed the next step. The decoder gets the known *vamos*.
    3. Ask: what happens to the context vector for a 30-word sentence? The same 8 numbers must hold all of it. That is the problem attention solves.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Attention

    For long input such as "Don't eat the delicious looking and smelling pizza", the first word can get lost in the context vector.
    Without "don't" the meaning flips. **Attention** adds one new path per input word from the encoder to each decoder step.

    For the first decoder step (input &lt;EOS&gt;):

    1. **Similarity scores.** Compare the encoder LSTM outputs (short-term memories) for each input word with the decoder output for &lt;EOS&gt;.
       The cosine similarity is
       $$\cos(\mathbf A, \mathbf B) = \frac{\sum_i A_i B_i}{\sqrt{\sum_i A_i^2}\,\sqrt{\sum_i B_i^2}}.$$
       The numerator alone is the **dot product**. It is more common for attention: it is easy to compute, and the number of LSTM cells is always the same, so the scaling is not needed.
    2. **Softmax** turns the scores into percentages that add up to 1.
    3. **Weighted sum.** Scale each encoder output by its percentage and add them. The result is the **attention value** for &lt;EOS&gt;.
    4. The attention values and the decoder encoding for &lt;EOS&gt; go into a fully connected layer and a softmax, which picks *vamos*.

    Video numbers: encoder output for *let's* = (−0.76, 0.75), decoder output for &lt;EOS&gt; = (0.91, 0.38).
    Cosine similarity −0.39, dot product −0.41. The dot product for *go* is 0.01. Softmax gives 40% *let's* and 60% *go*.
    The video does not state the encoder output for *go*. The widget uses the reconstructed value (0.21, −0.48), whose dot product with &lt;EOS&gt; is 0.01.

    **Drag the arrow tips.** Blue = encoder outputs (keys and values), orange = decoder output (the query), red = attention output (weighted sum).
    """)
    return


@app.cell
def attention_class(anywidget, traitlets):
    class AttentionPlane(anywidget.AnyWidget):
        """Drag 2D encoder outputs and a decoder query; dot products, softmax and the weighted sum update live in JS."""

        _esm = r"""
    function render({ model, el }) {
      const W = 460, H = 460, PAD = 20, LIM = 1.5;
      const NS = "http://www.w3.org/2000/svg";
      const wrap = document.createElement("div"); Object.assign(wrap.style, { display: "flex", gap: "16px", flexWrap: "wrap", alignItems: "flex-start" }); el.appendChild(wrap);
      const svg = document.createElementNS(NS, "svg"); wrap.appendChild(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      const panel = document.createElement("div"); Object.assign(panel.style, { font: "14px sans-serif", minWidth: "260px" }); wrap.appendChild(panel);
      const mk = (tag, attrs, txt) => { const e = document.createElementNS(NS, tag);
        for (const k in attrs) e.setAttribute(k, attrs[k]); if (txt !== undefined) e.textContent = txt; svg.appendChild(e); return e; };
      const sx = v => PAD + (v + LIM) / (2 * LIM) * (W - 2 * PAD);
      const sy = v => H - PAD - (v + LIM) / (2 * LIM) * (H - 2 * PAD);
      const inv = (px, py) => [ (px - PAD) / (W - 2 * PAD) * 2 * LIM - LIM, -((py - (H - PAD)) / (H - 2 * PAD) * 2 * LIM) - LIM ];
      const toSvg = e => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const clamp = v => Math.max(-LIM, Math.min(LIM, Math.round(v * 100) / 100));
      let drag = null;
      const BLUE = "#2E86AB", ORANGE = "#F18F01", RED = "#e4572e";
      function vec(p, color, label, handle, width = 3, dash = "") {
        mk("line", { x1: sx(0), y1: sy(0), x2: sx(p[0]), y2: sy(p[1]), stroke: color, "stroke-width": width, "stroke-dasharray": dash });
        mk("text", { x: sx(p[0]) + 10, y: sy(p[1]) - 10, "font-size": 14, "font-weight": "bold", fill: color }, label);
        if (handle) {
          const c = mk("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 10, fill: color, stroke: "#fff", "stroke-width": 2 });
          c.style.cursor = "grab";
          c.addEventListener("pointerdown", e => { drag = handle; svg.setPointerCapture(e.pointerId); });
        } else mk("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 5, fill: color });
      }
      function draw() {
        const enc = model.get("enc"), q = model.get("q"), names = model.get("names");
        const scores = enc.map(k => k[0] * q[0] + k[1] * q[1]);
        const cos = enc.map((k, j) => scores[j] / (Math.hypot(...k) * Math.hypot(...q) + 1e-12));
        const mx = Math.max(...scores), ex = scores.map(s => Math.exp(s - mx)), Z = ex.reduce((a, b) => a + b, 0);
        const wts = ex.map(e => e / Z);
        const att = [0, 1].map(d => enc.reduce((a, k, j) => a + wts[j] * k[d], 0));
        svg.innerHTML = "";
        for (let v = -1.5; v <= 1.51; v += 0.5) {
          mk("line", { x1: sx(v), x2: sx(v), y1: sy(-LIM), y2: sy(LIM), stroke: "#eee" });
          mk("line", { y1: sy(v), y2: sy(v), x1: sx(-LIM), x2: sx(LIM), stroke: "#eee" });
          if (Math.abs(v) > 0.01) mk("text", { x: sx(v), y: sy(0) + 14, "font-size": 10, "text-anchor": "middle", fill: "#999" }, v);
        }
        mk("line", { x1: sx(-LIM), x2: sx(LIM), y1: sy(0), y2: sy(0), stroke: "#bbb" });
        mk("line", { x1: sx(0), x2: sx(0), y1: sy(-LIM), y2: sy(LIM), stroke: "#bbb" });
        enc.forEach((k, j) => {
          mk("line", { x1: sx(0), y1: sy(0), x2: sx(k[0] * wts[j]), y2: sy(k[1] * wts[j]), stroke: BLUE, "stroke-width": 8, opacity: 0.25 });
        });
        enc.forEach((k, j) => vec(k, BLUE, names[j], "e" + j));
        vec(att, RED, "attention", null, 3, "6 4");
        vec(q, ORANGE, names[names.length - 1], "q");
        let h = `<b>query (${names[names.length - 1]})</b> = (${q[0].toFixed(2)}, ${q[1].toFixed(2)})<table style="border-collapse:collapse;margin-top:6px">
          <tr><th style="text-align:left">word</th><th>dot</th><th>cosine</th><th>softmax</th></tr>`;
        enc.forEach((k, j) => {
          h += `<tr><td style="color:${BLUE};font-weight:bold">${names[j]}</td><td style="padding:0 8px">${scores[j].toFixed(2)}</td><td style="padding:0 8px">${cos[j].toFixed(2)}</td>
            <td><div style="background:${RED};height:12px;width:${Math.round(wts[j] * 120)}px;display:inline-block;vertical-align:middle"></div> ${(wts[j] * 100).toFixed(0)}%</td></tr>`;
        });
        h += `</table><div style="margin-top:8px"><b style="color:${RED}">attention values</b> = ${enc.map((k, j) => wts[j].toFixed(2) + "·" + names[j]).join(" + ")}<br>= (${att[0].toFixed(2)}, ${att[1].toFixed(2)})</div>
          <div style="color:#999;margin-top:6px">Light-blue thick bars = each scaled encoder output. They add up to the red dashed arrow.</div>`;
        panel.innerHTML = h;
      }
      svg.addEventListener("pointermove", e => {
        if (!drag) return;
        const p = toSvg(e), v = inv(p.x, p.y).map(clamp);
        if (drag === "q") model.set("q", v);
        else { const a = model.get("enc").map(x => [...x]); a[+drag.slice(1)] = v; model.set("enc", a); }
        draw();
      });
      const stop = () => { if (drag) { drag = null; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:enc", draw); model.on("change:q", draw); draw();
    }
    export default { render };
    """
        enc = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        q = traitlets.List(traitlets.Float()).tag(sync=True)
        names = traitlets.List(traitlets.Unicode()).tag(sync=True)

    return (AttentionPlane,)


@app.cell
def attention_widget(AttentionPlane, mo):
    attention = mo.ui.anywidget(
        AttentionPlane(
            enc=[[-0.76, 0.75], [0.21, -0.48]],
            q=[0.91, 0.38],
            names=["let's", "go", "<EOS>"],
        )
    )
    attention
    return (attention,)


@app.cell
def attention_math(np, softmax):
    def attend(enc, q):
        """Dot-product attention for one query: scores, cosine similarities, softmax weights, weighted sum."""
        enc, q = np.asarray(enc, float), np.asarray(q, float)
        scores = enc @ q
        cos = scores / (np.linalg.norm(enc, axis=1) * np.linalg.norm(q) + 1e-12)
        weights = softmax(scores)
        return scores, cos, weights, weights @ enc

    return (attend,)


@app.cell
def attention_readout(COLORS, alt, attend, attention, mo, pd):
    _enc, _q = attention.value["enc"], attention.value["q"]
    _names = attention.value["names"][:-1]
    _s, _c, _w, _a = attend(_enc, _q)
    _df = pd.DataFrame(
        {"word": _names, "dot product": _s, "cosine": _c, "softmax weight": _w}
    )
    _bars = (
        alt.Chart(_df)
        .mark_bar(color=COLORS["result"])
        .encode(
            x=alt.X("softmax weight:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("word:N", sort=None),
            tooltip=list(_df.columns),
        )
        .properties(width="container", height=80, title="Python check: softmax weights")
    )
    mo.vstack(
        [
            _df.round(3),
            _bars,
            mo.md(
                f"Attention values for {attention.value['names'][-1]} (Python): **({_a[0]:.3f}, {_a[1]:.3f})**"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. At the start values, check the video's numbers: cosine −0.39, dot product −0.41 and 0.01, weights 40% / 60%.
    2. Drag the orange query on top of *let's*. Its score becomes the largest, and the red attention arrow moves toward *let's*.
    3. Drag both blue arrows **longer** in the same direction. The dot products grow, the cosine stays the same, and the softmax becomes sharper: with dot products, length matters.
    4. Point the query exactly between the two words. Both get 50%, and the attention value is their average.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Word embedding in PyTorch

    The PyTorch video trains the same tiny network with `nn.Linear` (4 → 2 and 2 → 4, `bias=False`), `nn.CrossEntropyLoss` (which applies the softmax itself), Adam with `lr=0.1`, and 100 epochs.
    It then loads the learned weights into `nn.Embedding.from_pretrained` (transposed, because `nn.Embedding` wants one row per token).
    The video uses Lightning. The cell below uses the equivalent plain PyTorch loop. For reading only, here is the video's Lightning version:

    ```python
    import lightning as L

    class WordEmbeddingWithLinear(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.input_to_hidden = nn.Linear(in_features=4, out_features=2, bias=False)
            self.hidden_to_output = nn.Linear(in_features=2, out_features=4, bias=False)
            self.loss = nn.CrossEntropyLoss()

        def forward(self, input):
            hidden = self.input_to_hidden(input)
            output_values = self.hidden_to_output(hidden)
            return output_values

        def configure_optimizers(self):
            return Adam(self.parameters(), lr=0.1)

        def training_step(self, batch, batch_idx):
            input_i, label_i = batch
            output_i = self.forward(input_i)
            loss = self.loss(output_i, label_i)
            return loss

    modelLinear = WordEmbeddingWithLinear()
    trainer = L.Trainer(max_epochs=100)
    trainer.fit(modelLinear, train_dataloaders=dataloader)
    ```

    Training takes a few seconds, so it runs only when you press the button.
    """)
    return


@app.cell
def torch_button(mo):
    torch_run = mo.ui.run_button(
        label="Train the PyTorch embedding network (100 epochs)"
    )
    torch_run
    return (torch_run,)


@app.cell
def torch_train(COLORS, VOCAB, alt, mo, pd, torch_run):
    mo.stop(not torch_run.value, mo.md("_Press the button to train with PyTorch._"))
    import torch
    from torch import nn
    from torch.optim import Adam
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    _inputs = torch.eye(4)  # one-hot: Troll 2, is, great!, Gymkata
    _labels = torch.tensor(
        [[0.0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0]]
    )  # is, great!, Gymkata, is
    _loader = DataLoader(TensorDataset(_inputs, _labels))

    class WordEmbeddingWithLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_to_hidden = nn.Linear(4, 2, bias=False)
            self.hidden_to_output = nn.Linear(2, 4, bias=False)

        def forward(self, x):
            return self.hidden_to_output(self.input_to_hidden(x))

    torch_model = WordEmbeddingWithLinear()
    _loss_fn = nn.CrossEntropyLoss()
    _opt = Adam(torch_model.parameters(), lr=0.1)

    def _snapshot(stage):
        _w = torch_model.input_to_hidden.weight.detach().numpy()
        return pd.DataFrame({"token": VOCAB, "w1": _w[0], "w2": _w[1], "stage": stage})

    _before = _snapshot("before training")
    for _epoch in range(100):  # plain-PyTorch version of trainer.fit
        for _x, _y in _loader:
            _opt.zero_grad()
            _loss = _loss_fn(torch_model(_x), _y)
            _loss.backward()
            _opt.step()
    _after = _snapshot("after training")

    word_embeddings = nn.Embedding.from_pretrained(
        torch_model.input_to_hidden.weight.detach().T
    )
    _vocab_idx = {w: k for k, w in enumerate(VOCAB)}
    _probs = torch.softmax(torch_model(_inputs), dim=1).detach().numpy().round(2)

    _df = pd.concat([_before, _after])
    _df["kind"] = (
        _df["token"].isin(["Troll 2", "Gymkata"]).map({True: "movie", False: "token"})
    )
    _base = alt.Chart(_df).encode(
        x=alt.X("w1:Q", title="w1 (top activation)"),
        y=alt.Y("w2:Q", title="w2 (bottom activation)"),
    )
    _chart = (
        (
            _base.mark_circle(size=140).encode(
                color=alt.Color(
                    "kind:N",
                    scale=alt.Scale(
                        domain=["movie", "token"],
                        range=[COLORS["movie"], COLORS["token"]],
                    ),
                    legend=None,
                )
            )
            + _base.mark_text(dx=10, dy=-10, align="left", fontWeight="bold").encode(
                text="token:N"
            )
        )
        .properties(width=300, height=280)
        .facet(column=alt.Column("stage:N", sort=["before training", "after training"]))
        .resolve_scale(x="independent", y="independent")
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                "**Softmax outputs after training** (rows = input, columns = predicted token)"
            ),
            pd.DataFrame(_probs, index=VOCAB, columns=VOCAB),
            mo.md(
                f"`word_embeddings(torch.tensor(vocab['Troll 2']))` = {word_embeddings(torch.tensor(_vocab_idx['Troll 2'])).numpy().round(3).tolist()}, "
                f"the same as the first column of `input_to_hidden.weight`."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 7. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "In the embedding network, the embedding values of a word are…",
            [
                "the softmax outputs",
                "the weights from its input to the activation functions",
                "random numbers that never change",
            ],
            "the weights from its input to the activation functions",
        ),
        "q2": (
            "Why do Troll 2 and Gymkata end up close?",
            [
                "they have similar spelling",
                "they appear in the same context, so they must predict the same next word",
                "the seed puts them there",
            ],
            "they appear in the same context, so they must predict the same next word",
        ),
        "q3": (
            "Skip-gram…",
            [
                "uses the middle word to predict the surrounding words",
                "uses the surrounding words to predict the middle word",
                "skips every second word",
            ],
            "uses the middle word to predict the surrounding words",
        ),
        "q4": (
            "With negative sampling (3 M words, 100 values, 1 negative word), one step updates…",
            ["600 million weights", "300 million weights", "300 weights"],
            "300 weights",
        ),
        "q5": (
            "The context vector is…",
            [
                "the last cell and hidden states of the encoder LSTMs",
                "the embedding of <EOS>",
                "the softmax output of the decoder",
            ],
            "the last cell and hidden states of the encoder LSTMs",
        ),
        "q6": (
            "Teacher forcing means the decoder input during training is…",
            ["the predicted token", "the known correct token", "always <EOS>"],
            "the known correct token",
        ),
        "q7": (
            "Dot products −0.41 (let's) and 0.01 (go). The softmax weights are about…",
            ["50% / 50%", "40% / 60%", "0% / 100%"],
            "40% / 60%",
        ),
        "q8": (
            "Why is the dot product preferred over the cosine similarity in attention?",
            [
                "it is always between −1 and 1",
                "it is simpler, and the scaling is not needed with a fixed number of LSTM cells",
                "it ignores the direction of the vectors",
            ],
            "it is simpler, and the scaling is not needed with a fixed number of LSTM cells",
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

    | idea | what it does | key formula / number |
    |---|---|---|
    | word embedding | learns numbers per word from context; similar words get similar numbers | $\mathbf h = W_\text{in}^\top \mathbf x$ (one-hot picks a row) |
    | training task | predict the next word, softmax + cross entropy | $L = -\log p_\text{next}$ |
    | CBOW / skip-gram | surrounding → middle / middle → surrounding | more context per word |
    | negative sampling | update only the input word, the wanted output and a few unwanted outputs | 300 of 600 million weights per step |
    | encoder | embedding + unrolled stacked LSTMs, same weights at each step | context vector = last cell and hidden states |
    | decoder | separate LSTMs, start with &lt;EOS&gt;, feed predictions until &lt;EOS&gt; | FC layer + softmax per step |
    | teacher forcing | in training, feed the known token, stop at the known length | |
    | attention | score each encoder output against the decoder output, softmax, weighted sum | $\text{softmax}(\mathbf k_j \cdot \mathbf q)$; −0.41, 0.01 → 40% / 60% |

    Next: `08_transformers.py` keeps the attention and drops the LSTMs.
    """)
    return


if __name__ == "__main__":
    app.run()
