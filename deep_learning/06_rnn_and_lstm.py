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
                "# Recurrent neural networks and LSTM: memories you can step through"
            ),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/AsNTP8Kwu80" title="StatQuest: Recurrent Neural Networks" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on three StatQuest videos by Josh Starmer:
    [*Recurrent Neural Networks (RNNs), Clearly Explained*](https://youtu.be/AsNTP8Kwu80),
    [*Long Short-Term Memory (LSTM), Clearly Explained*](https://youtu.be/YCzL96nL7j0) and
    [*Long Short-Term Memory with PyTorch + Lightning*](https://youtu.be/RHGiXPuo_pI).

    A recurrent neural network (RNN) reuses the same weights for every value in a sequence.
    That makes it flexible, but the same weight on the feedback loop also makes the gradient **explode** or **vanish**.
    An LSTM adds a second path, the **long-term memory**, that has no weights on it.

    Series: previous `05_convolutional_neural_networks.py`, next `07_word_embeddings_seq2seq_attention.py`.

    **Color language used throughout:** <span style="color:#2a9d8f">**green = long-term memory (cell state)**</span> ·
    <span style="color:#d6336c">**pink = short-term memory (hidden state)**</span> ·
    <span style="color:#6c5b7b">**purple = input data**</span> ·
    <span style="color:#F18F01">**orange = exploding / current step**</span> ·
    <span style="color:#2E86AB">**blue = vanishing**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "long": "#2a9d8f",
        "short": "#d6336c",
        "data": "#6c5b7b",
        "pos": "#F18F01",
        "neg": "#2E86AB",
        "ghost": "#999999",
    }

    # Weights and biases of the pre-trained LSTM in the LSTM video.
    # lr = "long-term remember %" (forget gate), pr = "potential remember %" (input gate),
    # p = potential long-term memory, o = output %.
    VIDEO_W = {
        "wlr1": 2.70,
        "wlr2": 1.63,
        "blr1": 1.62,
        "wpr1": 2.00,
        "wpr2": 1.65,
        "bpr1": 0.62,
        "wp1": 1.41,
        "wp2": 0.94,
        "bp1": -0.32,
        "wo1": 4.38,
        "wo2": -0.19,
        "bo1": 0.59,
    }
    COMPANY = {"A": [0.0, 0.5, 0.25, 1.0], "B": [1.0, 0.5, 0.25, 1.0]}
    TARGET = {"A": 0.0, "B": 1.0}

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def lstm_unit(x, long, short, w=VIDEO_W):
        """One LSTM unit, stage by stage, exactly as in the video."""
        f_in = w["wlr1"] * short + w["wlr2"] * x + w["blr1"]
        f = sigmoid(f_in)  # stage 1: % long-term to remember
        p_in = w["wp1"] * short + w["wp2"] * x + w["bp1"]
        p = np.tanh(p_in)  # stage 2: potential long-term memory
        i_in = w["wpr1"] * short + w["wpr2"] * x + w["bpr1"]
        i = sigmoid(i_in)  # stage 2: % potential memory to remember
        new_long = long * f + p * i
        ps = np.tanh(new_long)  # stage 3: potential short-term memory
        o_in = w["wo1"] * short + w["wo2"] * x + w["bo1"]
        o = sigmoid(o_in)  # stage 3: % potential short-term memory to output
        new_short = ps * o
        return {
            "x": x,
            "long": long,
            "short": short,
            "f_in": f_in,
            "f": f,
            "kept": long * f,
            "p_in": p_in,
            "p": p,
            "i_in": i_in,
            "i": i,
            "added": p * i,
            "new_long": new_long,
            "ps": ps,
            "o_in": o_in,
            "o": o,
            "new_short": new_short,
        }

    def lstm_run(xs, long=0.0, short=0.0, w=VIDEO_W):
        """Unroll the LSTM over a sequence. Returns one dict per day."""
        out = []
        for x in xs:
            d = lstm_unit(float(x), long, short, w)
            out.append(d)
            long, short = d["new_long"], d["new_short"]
        return out

    return COLORS, COMPANY, TARGET, VIDEO_W, lstm_run, lstm_unit, sigmoid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A recurrent neural network unrolls one small network

    In StatLand the stock price is scaled to **low = 0**, **medium = 0.5**, **high = 1**.
    The RNN must predict tomorrow from **any number** of earlier days. Other networks in this series take a fixed number of inputs.

    The RNN has a **feedback loop**. The output of the activation function, $y_1$, is multiplied by $w_2$ and added to the next input times $w_1$:

    $$\text{sum}_t = w_1 \cdot \text{input}_t + w_2 \cdot y_{t-1} + b_1$$

    To see it clearly, **unroll** the loop: make one copy of the network per day, from the oldest day to the newest.
    The last output is the prediction for tomorrow. All copies **share** $w_1$, $w_2$ and $b_1$, so more days do not add parameters.

    ### The exploding / vanishing gradient problem

    Ignore the other weights and look only at $w_2$. The first input passes through $w_2$ once per unroll.
    After $n$ unrolls it is multiplied by $w_2^{\,n}$, and that factor finds its way into the gradients.

    * $w_2 = 2$, 4 unrolls: $2^4 = 16$. With 50 days: $2^{50} \approx 1.1 \times 10^{15}$. The gradient **explodes**, the steps are huge, and gradient descent bounces around.
    * $w_2 = 0.5$, 50 days: $0.5^{50} \approx 8.9 \times 10^{-16}$. The gradient **vanishes**, the steps are tiny, and training hits the maximum number of steps first.
    """)
    return


@app.cell
def unroll_class(anywidget, traitlets):
    class UnrollGradient(anywidget.AnyWidget):
        """Unrolled RNN: every copy multiplies the signal from input 1 by w2."""

        _esm = r"""
    function render({ model, el }) {
      const NS = "http://www.w3.org/2000/svg", W = 700, H = 330;
      const ctl = document.createElement("div");
      ctl.style.cssText = "display:flex;gap:18px;align-items:center;font:14px sans-serif;flex-wrap:wrap";
      el.appendChild(ctl);
      const mkRange = (label, min, max, step, key) => {
        const wrap = document.createElement("label");
        const inp = document.createElement("input");
        Object.assign(inp, { type: "range", min, max, step, value: model.get(key) });
        const out = document.createElement("b");
        wrap.append(label + " ", inp, " ", out); ctl.appendChild(wrap);
        inp.addEventListener("input", () => { model.set(key, +inp.value); draw(); });
        inp.addEventListener("change", () => model.save_changes());
        return [inp, out];
      };
      const [w2In, w2Out] = mkRange("w₂", 0.1, 2.5, 0.05, "w2");
      const [nIn, nOut] = mkRange("unrolls n", 1, 50, 1, "n");
      const presets = [["explode: w₂=2, n=50", 2, 50], ["vanish: w₂=0.5, n=50", 0.5, 50], ["video: w₂=2, n=4", 2, 4], ["w₂=1", 1, 50]];
      for (const [t, w, n] of presets) {
        const b = document.createElement("button"); b.textContent = t;
        b.onclick = () => { model.set("w2", w); model.set("n", n); model.save_changes(); draw(); };
        ctl.appendChild(b);
      }
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" });
      el.appendChild(svg);
      const cap = document.createElement("div"); cap.style.font = "14px sans-serif"; el.appendChild(cap);
      const mk = (tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; };
      function draw() {
        const w2 = model.get("w2"), n = model.get("n");
        w2In.value = w2; nIn.value = n; w2Out.textContent = w2.toFixed(2); nOut.textContent = n;
        svg.innerHTML = "";
        // unrolled chain: one box per copy, the arrow between copies is w2
        const shown = Math.min(n, 12), bw = 40, gap = (W - 80 - shown * bw) / Math.max(shown, 1);
        for (let k = 0; k < shown; k++) {
          const x = 40 + k * (bw + gap);
          mk("rect", { x, y: 20, width: bw, height: 34, rx: 6, fill: "rgba(108,91,123,0.15)", stroke: "#6c5b7b" });
          const lab = (shown < n && k === shown - 1) ? "n" : String(k + 1);
          mk("text", { x: x + bw / 2, y: 42, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }).textContent = "copy " + lab;
          if (k < shown - 1) {
            mk("line", { x1: x + bw, x2: x + bw + gap, y1: 37, y2: 37, stroke: w2 > 1 ? "#F18F01" : (w2 < 1 ? "#2E86AB" : "#888"), "stroke-width": 2 });
            mk("text", { x: x + bw + gap / 2, y: 32, "text-anchor": "middle", "font-size": 10, fill: "currentColor" }).textContent = (shown < n && k === shown - 2) ? "…" : "×w₂";
          }
        }
        // bar chart, log10 scale of |w2|^k for k = 1..n
        const TOP = 80, BOT = 300, L = 60, R = W - 20, LMAX = 16;
        const sy = v => TOP + (LMAX - Math.max(-LMAX, Math.min(LMAX, v))) / (2 * LMAX) * (BOT - TOP);
        for (let e = -16; e <= 16; e += 4) {
          mk("line", { x1: L, x2: R, y1: sy(e), y2: sy(e), stroke: e === 0 ? "#888" : "rgba(128,128,128,0.2)" });
          mk("text", { x: L - 6, y: sy(e) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = "1e" + e;
        }
        const bwid = (R - L) / n;
        for (let k = 1; k <= n; k++) {
          const lg = k * Math.log10(w2), y0 = sy(0), y1 = sy(lg);
          mk("rect", { x: L + (k - 1) * bwid + 1, y: Math.min(y0, y1), width: Math.max(bwid - 2, 1), height: Math.max(Math.abs(y1 - y0), 1),
                       fill: lg > 0 ? "#F18F01" : (lg < 0 ? "#2E86AB" : "#888"), opacity: 0.85 });
        }
        mk("text", { x: (L + R) / 2, y: H - 8, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = "number of unrolls k the first input has passed (bar = w₂ᵏ, log scale)";
        const v = Math.pow(w2, n);
        cap.innerHTML = `factor on input₁ after ${n} unrolls: w₂<sup>${n}</sup> = <b style="color:${v > 1 ? "#F18F01" : (v < 1 ? "#2E86AB" : "inherit")}">${v.toExponential(2)}</b>`;
      }
      model.on("change:w2", draw); model.on("change:n", draw); draw();
    }
    export default { render };
    """
        w2 = traitlets.Float(2.0).tag(sync=True)
        n = traitlets.Int(4).tag(sync=True)

    return (UnrollGradient,)


@app.cell
def unroll_widget(UnrollGradient, mo):
    unroll_widget = mo.ui.anywidget(UnrollGradient(w2=2.0, n=4))
    unroll_widget
    return (unroll_widget,)


@app.cell
def unroll_readout(mo, unroll_widget):
    _w2, _n = unroll_widget.value["w2"], unroll_widget.value["n"]
    _g = _w2**_n
    _lr = 0.01
    if _g > 1e3:
        _verdict = "the gradient **explodes**: steps are far too large."
    elif _g < 1e-3:
        _verdict = "the gradient **vanishes**: steps are far too small."
    else:
        _verdict = "the factor is still moderate for this length."
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_g:.3g}", label=f"w₂^{_n}", bordered=True),
                    mo.stat(f"{_w2**50:.3g}", label="w₂^50 (50 days)", bordered=True),
                    mo.stat(
                        f"{_lr * _g:.3g}",
                        label=f"step size = {_lr} × gradient factor",
                        bordered=True,
                    ),
                ],
                justify="start",
            ),
            mo.md(f"With $w_2 = {_w2:.2f}$ and {_n} unrolls, {_verdict}"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Press **video: w₂=2, n=4**. The factor is **16**, as in the video.
    2. Press **explode** and then **vanish**. The bars grow to $10^{15}$ or shrink to $10^{-15}$. Only $w_2 = 1$ is safe, and a trained weight rarely stays exactly 1.
    3. Keep $w_2 = 1.1$ and drag **n** from 5 to 50. A weight only a little above 1 still explodes on a long sequence.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Sigmoid and tanh

    An LSTM uses two activation functions.

    * **sigmoid** $\sigma(x) = \dfrac{e^x}{1 + e^x}$ gives a number between 0 and 1. The LSTM uses it as a **percentage**: how much to keep.
    * **tanh** $\tanh(x) = \dfrac{e^x - e^{-x}}{e^x + e^{-x}}$ gives a number between −1 and 1. The LSTM uses it for a **potential memory**.

    Video checks: $\sigma(10) = 0.99995$, $\sigma(-5) \approx 0.01$, $\tanh(2) = 0.96$, $\tanh(-5) \approx -1$.
    """)
    return


@app.cell
def act_slider(mo):
    act_x = mo.ui.slider(-10, 10, step=0.1, value=2.0, label="x", show_value=True)
    act_x
    return (act_x,)


@app.cell
def act_chart(COLORS, act_x, alt, mo, np, pd, sigmoid):
    _xs = np.linspace(-10, 10, 201)
    _df = pd.concat(
        [
            pd.DataFrame({"x": _xs, "y": sigmoid(_xs), "function": "sigmoid"}),
            pd.DataFrame({"x": _xs, "y": np.tanh(_xs), "function": "tanh"}),
        ]
    )
    _pts = pd.DataFrame(
        {
            "x": [act_x.value] * 2,
            "y": [float(sigmoid(act_x.value)), float(np.tanh(act_x.value))],
            "function": ["sigmoid", "tanh"],
        }
    )
    _color = alt.Color(
        "function:N",
        scale=alt.Scale(
            domain=["sigmoid", "tanh"], range=[COLORS["pos"], COLORS["data"]]
        ),
    )
    _chart = (
        alt.Chart(_df).mark_line().encode(x="x:Q", y="y:Q", color=_color)
        + alt.Chart(_pts)
        .mark_point(size=120, filled=True)
        .encode(x="x:Q", y="y:Q", color=_color)
    ).properties(width="container", height=220)
    mo.vstack(
        [
            _chart,
            mo.md(
                f"σ({act_x.value:.1f}) = **{sigmoid(act_x.value):.5f}** · tanh({act_x.value:.1f}) = **{np.tanh(act_x.value):.4f}**"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. One LSTM unit, gate by gate

    The **green** line on top is the **long-term memory** (cell state). No weights or biases touch it directly: it is only multiplied and added to.
    That is why it can flow through many unrolled units without exploding or vanishing.
    The **pink** line is the **short-term memory** (hidden state). It goes through weights.

    With $s$ = short-term memory, $x$ = input and $L$ = long-term memory, one unit does three stages (the video's names for the weights):

    | stage | name in the video | usual name | formula |
    |---|---|---|---|
    | 1 | % long-term to remember | forget gate | $f = \sigma(w_{lr1} s + w_{lr2} x + b_{lr1})$ |
    | 2 | potential long-term memory | (candidate) | $p = \tanh(w_{p1} s + w_{p2} x + b_{p1})$ |
    | 2 | % potential memory to remember | input gate | $i = \sigma(w_{pr1} s + w_{pr2} x + b_{pr1})$ |
    | | new long-term memory | | $L' = L \cdot f + p \cdot i$ |
    | 3 | % potential short-term to output | output gate | $o = \sigma(w_{o1} s + w_{o2} x + b_{o1})$ |
    | | new short-term memory = output | | $s' = \tanh(L') \cdot o$ |

    The weights are the ones in the video:
    $w_{lr1}=2.70,\ w_{lr2}=1.63,\ b_{lr1}=1.62$ ·
    $w_{pr1}=2.00,\ w_{pr2}=1.65,\ b_{pr1}=0.62$ ·
    $w_{p1}=1.41,\ w_{p2}=0.94,\ b_{p1}=-0.32$ ·
    $w_{o1}=4.38,\ w_{o2}=-0.19,\ b_{o1}=0.59$.

    **Predict first:** the video starts with $L = 2$, $s = 1$, $x = 1$. Stage 1 gives $\sigma(2.70 + 1.63 + 1.62) = \sigma(5.95)$.
    Will the long-term memory shrink a lot or a little? Choose **Video example** below and step through it.
    The video's numbers are 5.95 → 0.997 → 1.99, then 2.03 → 0.97, 4.27 → 1.0, new long-term **2.96**, then 0.99 × 0.99 = **0.98**.
    The video rounds each intermediate value (for example 0.986 → 1.0), so the unrounded values here are 2.95 and 0.986.
    """)
    return


@app.cell
def lstm_inputs(mo):
    lstm_preset = mo.ui.dropdown(
        ["Video example (L=2, s=1, x=1)", "Company A", "Company B", "Custom"],
        value="Company A",
        label="sequence",
    )
    lstm_custom = mo.ui.text(
        value="1, 0.5, 0.25, 1, 0.5, 0.25",
        label="custom inputs (comma separated)",
        full_width=True,
    )
    lstm_L0 = mo.ui.number(-5, 5, step=0.1, value=0.0, label="custom start L")
    lstm_s0 = mo.ui.number(-1, 1, step=0.1, value=0.0, label="custom start s")
    mo.vstack(
        [
            mo.hstack([lstm_preset, lstm_L0, lstm_s0], justify="start"),
            lstm_custom,
        ]
    )
    return lstm_L0, lstm_custom, lstm_preset, lstm_s0


@app.cell
def lstm_sequence(COMPANY, lstm_L0, lstm_custom, lstm_preset, lstm_s0, mo):
    if lstm_preset.value.startswith("Video"):
        lstm_xs, lstm_start = [1.0], (2.0, 1.0)
    elif lstm_preset.value == "Company A":
        lstm_xs, lstm_start = COMPANY["A"], (0.0, 0.0)
    elif lstm_preset.value == "Company B":
        lstm_xs, lstm_start = COMPANY["B"], (0.0, 0.0)
    else:
        try:
            lstm_xs = [
                float(_v)
                for _v in lstm_custom.value.replace(";", ",").split(",")
                if _v.strip()
            ][:12]
        except ValueError:
            lstm_xs = []
        lstm_start = (float(lstm_L0.value), float(lstm_s0.value))
    mo.stop(
        not lstm_xs,
        mo.callout(
            mo.md("Enter at least one number, for example `0, 0.5, 0.25, 1`."),
            kind="warn",
        ),
    )
    return lstm_start, lstm_xs


@app.cell
def stepper_class(anywidget, traitlets):
    class LSTMStepper(anywidget.AnyWidget):
        """Walk through an unrolled LSTM, one stage of one unit per click."""

        _esm = r"""
    function render({ model, el }) {
      const NS = "http://www.w3.org/2000/svg", W = 720, H = 360;
      const G = "#2a9d8f", P = "#d6336c", X = "#6c5b7b", HL = "#F18F01";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" });
      el.appendChild(svg);
      const cap = document.createElement("div"); cap.style.cssText = "font:14px sans-serif;margin-top:4px;min-height:2.6em"; el.appendChild(cap);
      const mk = (tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; };
      const txt = (x, y, s, a = {}) => { const t = mk("text", Object.assign({ x, y, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }, a)); t.textContent = s; return t; };
      let timer = null;
      const go = d => { const n = model.get("states").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀ day", -7], ["◀ stage", -1], ["stage ▶", 1], ["day ▶", 7], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      play.onclick = () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; }
        if (model.get("i") >= model.get("states").length - 1) { model.set("i", 0); model.save_changes(); }
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("i") >= model.get("states").length - 1) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; } go(1); }, 700); };
      const f2 = v => (v >= 0 ? "" : "−") + Math.abs(v).toFixed(2);
      function box(x, y, w, h, title, val, on, color, act) {
        mk("rect", { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 8,
          fill: act ? "rgba(241,143,1,0.25)" : "rgba(128,128,128,0.08)", stroke: act ? HL : color, "stroke-width": act ? 3 : 1.5 });
        txt(x, y - 4, title, { "font-size": 11 });
        txt(x, y + 13, on ? val : "?", { "font-weight": "bold", fill: on ? color : "#999" });
      }
      function op(x, y, s, act) {
        mk("circle", { cx: x, cy: y, r: 13, fill: act ? "rgba(241,143,1,0.3)" : "rgba(128,128,128,0.1)", stroke: act ? HL : "#888" });
        txt(x, y + 5, s, { "font-size": 15 });
      }
      function draw() {
        const S = model.get("states"), i = model.get("i"), s = S[i], k = s.stage;
        svg.innerHTML = "";
        // day strip
        const days = model.get("xs"), dw = Math.min(70, (W - 40) / days.length);
        days.forEach((v, j) => {
          const x = 20 + j * dw;
          mk("rect", { x, y: 4, width: dw - 4, height: 28, rx: 5, fill: j === s.day ? "rgba(241,143,1,0.3)" : "rgba(108,91,123,0.12)", stroke: j === s.day ? HL : X });
          txt(x + (dw - 4) / 2, 15, "day " + (j + 1), { "font-size": 9 });
          txt(x + (dw - 4) / 2, 28, String(+v.toFixed(3)), { "font-size": 11, fill: X, "font-weight": "bold" });
        });
        const YL = 70, YS = 300;
        // long-term line
        mk("line", { x1: 30, x2: 690, y1: YL, y2: YL, stroke: G, "stroke-width": 5, opacity: 0.8 });
        txt(36, YL - 12, "L = " + f2(s.long), { "text-anchor": "start", fill: G, "font-weight": "bold" });
        txt(684, YL - 12, k >= 4 ? "L' = " + f2(s.new_long) : "L' = ?", { "text-anchor": "end", fill: G, "font-weight": "bold" });
        // short-term + input lines into the gates
        mk("line", { x1: 30, x2: 520, y1: YS, y2: YS, stroke: P, "stroke-width": 4, opacity: 0.8 });
        txt(36, YS + 20, "s = " + f2(s.short), { "text-anchor": "start", fill: P, "font-weight": "bold" });
        mk("line", { x1: 30, x2: 520, y1: YS + 30, y2: YS + 30, stroke: X, "stroke-width": 2, "stroke-dasharray": "4 3" });
        txt(36, YS + 48, "x = " + f2(s.x), { "text-anchor": "start", fill: X, "font-weight": "bold" });
        for (const gx of [160, 300, 420, 540]) mk("line", { x1: gx, x2: gx, y1: 235, y2: YS + 30, stroke: "#888", "stroke-dasharray": "2 3" });
        // stage 1: forget gate
        box(160, 200, 120, 46, "% long to remember σ", f2(s.f_in) + " → " + s.f.toFixed(3), k >= 1, P, k === 1);
        mk("line", { x1: 160, x2: 160, y1: 177, y2: YL + 13, stroke: "#888" });
        op(160, YL, "×", k === 1);
        txt(160, YL + 32, k >= 1 ? "= " + f2(s.kept) : "", { fill: G });
        // stage 2: potential memory and its percentage
        box(300, 200, 120, 46, "% potential σ", f2(s.i_in) + " → " + s.i.toFixed(3), k >= 3, P, k === 3);
        box(420, 200, 110, 46, "potential tanh", f2(s.p_in) + " → " + f2(s.p), k >= 2, G, k === 2);
        op(360, 140, "×", k === 3);
        mk("line", { x1: 300, x2: 347, y1: 177, y2: 140, stroke: "#888" });
        mk("line", { x1: 420, x2: 373, y1: 177, y2: 140, stroke: "#888" });
        mk("line", { x1: 360, x2: 360, y1: 127, y2: YL + 13, stroke: "#888" });
        op(360, YL, "+", k === 4);
        txt(395, 135, k >= 3 ? "= " + f2(s.added) : "", { fill: G, "text-anchor": "start" });
        // stage 3: output
        box(600, 140, 110, 46, "tanh(L')", k >= 5 ? f2(s.ps) : "", k >= 5, G, k === 5);
        mk("line", { x1: 600, x2: 600, y1: YL, y2: 117, stroke: "#888" });
        box(540, 230, 110, 46, "% to output σ", f2(s.o_in) + " → " + s.o.toFixed(3), k >= 6, P, k === 6);
        op(640, 230, "×", k === 6);
        mk("line", { x1: 620, x2: 636, y1: 163, y2: 217, stroke: "#888" });
        mk("line", { x1: 653, x2: 690, y1: 230, y2: YS, stroke: P, "stroke-width": 4 });
        txt(686, YS + 20, k >= 6 ? "s' = " + f2(s.new_short) : "s' = ?", { "text-anchor": "end", fill: P, "font-weight": "bold" });
        cap.innerHTML = `<b>day ${s.day + 1}, stage ${k}/6</b> · ${s.caption}`;
      }
      model.on("change:i", draw); model.on("change:states", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        states = traitlets.List(traitlets.Dict()).tag(sync=True)
        xs = traitlets.List(traitlets.Float()).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)

    return (LSTMStepper,)


@app.cell
def lstm_states(lstm_run, lstm_start, lstm_xs):
    lstm_days = lstm_run(lstm_xs, *lstm_start)

    def _captions(d):
        return [
            f"inputs: long-term L = {d['long']:.3f}, short-term s = {d['short']:.3f}, input x = {d['x']:.3f}.",
            f"<b>Forget gate.</b> 2.70·s + 1.63·x + 1.62 = {d['f_in']:.2f}; σ = <b>{d['f']:.3f}</b>. Keep L × {d['f']:.3f} = {d['kept']:.3f}.",
            f"<b>Potential long-term memory.</b> 1.41·s + 0.94·x − 0.32 = {d['p_in']:.2f}; tanh = <b>{d['p']:.3f}</b>.",
            f"<b>Input gate.</b> 2.00·s + 1.65·x + 0.62 = {d['i_in']:.2f}; σ = <b>{d['i']:.3f}</b>. Add {d['p']:.3f} × {d['i']:.3f} = {d['added']:.3f}.",
            f"<b>New long-term memory.</b> L' = {d['kept']:.3f} + {d['added']:.3f} = <b>{d['new_long']:.3f}</b>.",
            f"<b>Potential short-term memory.</b> tanh(L') = tanh({d['new_long']:.3f}) = <b>{d['ps']:.3f}</b>.",
            f"<b>Output gate.</b> 4.38·s − 0.19·x + 0.59 = {d['o_in']:.2f}; σ = {d['o']:.3f}. New short-term memory s' = {d['ps']:.3f} × {d['o']:.3f} = <b>{d['new_short']:.3f}</b>.",
        ]

    lstm_step_states = [
        {
            **{_k: float(_v) for _k, _v in _d.items()},
            "day": _j,
            "stage": _k2,
            "caption": _c,
        }
        for _j, _d in enumerate(lstm_days)
        for _k2, _c in enumerate(_captions(_d))
    ]
    return lstm_days, lstm_step_states


@app.cell
def lstm_stepper(LSTMStepper, lstm_step_states, lstm_xs, mo):
    lstm_stepper = mo.ui.anywidget(
        LSTMStepper(states=lstm_step_states, xs=[float(_v) for _v in lstm_xs], i=0)
    )
    lstm_stepper
    return (lstm_stepper,)


@app.cell
def lstm_trace(COLORS, alt, lstm_days, lstm_start, lstm_stepper, mo, pd):
    _i = lstm_stepper.value["i"]
    _day = _i // 7
    _rows = [{"day": 0, "memory": "long-term L", "value": lstm_start[0]}]
    _rows += [{"day": 0, "memory": "short-term s", "value": lstm_start[1]}]
    for _j, _d in enumerate(lstm_days):
        _rows.append({"day": _j + 1, "memory": "long-term L", "value": _d["new_long"]})
        _rows.append(
            {"day": _j + 1, "memory": "short-term s", "value": _d["new_short"]}
        )
    _df = pd.DataFrame(_rows)
    _chart = (
        alt.Chart(_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("day:O", title="after day (0 = start)"),
            y="value:Q",
            color=alt.Color(
                "memory:N",
                scale=alt.Scale(
                    domain=["long-term L", "short-term s"],
                    range=[COLORS["long"], COLORS["short"]],
                ),
            ),
        )
        + alt.Chart(pd.DataFrame({"day": [_day + 1]}))
        .mark_rule(color=COLORS["pos"], strokeDash=[4, 3])
        .encode(x="day:O")
    ).properties(width="container", height=200)
    _table = pd.DataFrame(
        {
            "day": range(1, len(lstm_days) + 1),
            "input x": [_d["x"] for _d in lstm_days],
            "forget %": [_d["f"] for _d in lstm_days],
            "potential p": [_d["p"] for _d in lstm_days],
            "input %": [_d["i"] for _d in lstm_days],
            "new L": [_d["new_long"] for _d in lstm_days],
            "output %": [_d["o"] for _d in lstm_days],
            "new s (output)": [_d["new_short"] for _d in lstm_days],
        }
    ).round(3)
    mo.vstack(
        [
            _chart,
            mo.ui.table(_table, selection=None),
            mo.md(
                f"Final output (prediction for the next day): **{lstm_days[-1]['new_short']:.3f}**"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Choose **Video example** and click **stage ▶** six times. Check 5.95 → 0.997, the new long-term memory **2.95** (2.96 in the video, after rounding) and the output **0.99**.
    2. Choose **Company A** (0, 0.5, 0.25, 1). After day 1, L = **−0.20** and s = **−0.13**. The final output is **0.0**: the correct day-5 value.
    3. Choose **Company B** (1, 0.5, 0.25, 1). After day 1, L = **0.50** and s = **0.28**. The final output is **1.0**. Days 2 to 4 are identical, so the difference must survive in the memories.
    4. Choose **Custom** and enter a long sequence such as `1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5`. Watch L and s settle.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. How much does day 1 matter?

    Companies A and B differ only on **day 1** (0 vs 1) and on day 5, the value to predict.
    So the LSTM must carry the day-1 value through days 2–4. Drag the day-1 value and watch the prediction.
    The other days stay 0.5, 0.25, 1.
    """)
    return


@app.cell
def day1_slider(mo):
    day1 = mo.ui.slider(
        0, 1, step=0.05, value=0.0, label="day-1 value", show_value=True
    )
    day1
    return (day1,)


@app.cell
def day1_chart(COLORS, alt, day1, lstm_run, mo, np, pd):
    _grid = np.round(np.linspace(0, 1, 41), 3)
    _df = pd.DataFrame(
        {
            "day-1 value": _grid,
            "prediction": [
                lstm_run([_v, 0.5, 0.25, 1.0])[-1]["new_short"] for _v in _grid
            ],
        }
    )
    _now = lstm_run([day1.value, 0.5, 0.25, 1.0])
    _pt = pd.DataFrame(
        {"day-1 value": [day1.value], "prediction": [_now[-1]["new_short"]]}
    )
    _chart = (
        alt.Chart(_df)
        .mark_line(color=COLORS["short"])
        .encode(x="day-1 value:Q", y=alt.Y("prediction:Q", title="output after day 4"))
        + alt.Chart(_pt)
        .mark_point(size=150, filled=True, color=COLORS["pos"])
        .encode(x="day-1 value:Q", y="prediction:Q")
    ).properties(width="container", height=220)
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Prediction for day 5: **{_now[-1]['new_short']:.3f}** · long-term memory after day 1: **{_now[0]['new_long']:.3f}**"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why the long-term path does not explode or vanish

    In the RNN, the signal from day 1 is multiplied by the **same weight** $w_2$ at each step.
    In the LSTM, the long-term memory from one day to the next is only multiplied by the forget percentage $f_t$:
    $\partial L_t / \partial L_{t-1} = f_t$ (along the direct green path). $f_t$ is between 0 and 1, it changes with the input,
    and the network can learn to keep it near 1 when a memory must survive. There is no fixed weight raised to the power $n$.
    The table compares the product of the forget percentages along the green path with $w_2^{\,n}$ of the RNN.
    """)
    return


@app.cell
def forget_product(COMPANY, lstm_run, mo, np, pd):
    _rows = []
    for _name, _xs in COMPANY.items():
        _f = [_d["f"] for _d in lstm_run(_xs)]
        _rows.append(
            {
                "sequence": f"Company {_name}",
                "forget % per day": ", ".join(f"{_v:.3f}" for _v in _f),
                "product along the green path": float(np.prod(_f[1:])),
            }
        )
    _rows.append(
        {
            "sequence": "RNN, w₂ = 2, 3 steps",
            "forget % per day": "2, 2, 2",
            "product along the green path": 8.0,
        }
    )
    mo.ui.table(pd.DataFrame(_rows).round(3), selection=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The LSTM in PyTorch (video 3)

    The third video codes the same LSTM in PyTorch twice:

    1. **`LSTMbyHand`**: 12 parameters. Weights start from a normal distribution with mean 0 and standard deviation 1; biases start at 0.
       `lstm_unit()` does the three stages, `forward()` unrolls it over the 4 days and returns the last short-term memory.
       Loss = sum of the squared residuals. Optimizer: **Adam** (default learning rate 0.001). The video trains 2000, then 3000, then **5000** epochs.
    2. **`nn.LSTM(input_size=1, hidden_size=1)`**, with Adam at learning rate **0.1** and only **300** epochs.

    Training data: inputs `[[0, 0.5, 0.25, 1], [1, 0.5, 0.25, 1]]`, labels `[0, 1]`. Each epoch has two steps (one per company, batch size 1).
    The video uses Lightning for training. Lightning is not installed here, so the cells below use a plain PyTorch loop that does the same steps.
    The random initial values differ from the video, so the numbers during training differ; the end result (A ≈ 0, B ≈ 1) is the same.

    The Lightning version from the video, for reading only:

    ```python
    import lightning as L

    class LSTMbyHand(L.LightningModule):
        # __init__, lstm_unit and forward as in the cell below
        def configure_optimizers(self):
            return Adam(self.parameters())

        def training_step(self, batch, batch_idx):
            input_i, label_i = batch
            output_i = self.forward(input_i[0])
            loss = (output_i - label_i) ** 2
            self.log("train_loss", loss)
            if label_i == 0:
                self.log("out_0", output_i)
            else:
                self.log("out_1", output_i)
            return loss

    inputs = torch.tensor([[0.0, 0.5, 0.25, 1.0], [1.0, 0.5, 0.25, 1.0]])
    labels = torch.tensor([0.0, 1.0])
    dataloader = DataLoader(TensorDataset(inputs, labels))
    model = LSTMbyHand()
    trainer = L.Trainer(max_epochs=2000)
    trainer.fit(model, train_dataloaders=dataloader)

    # add more epochs, starting from the last checkpoint
    path_to_best_checkpoint = trainer.checkpoint_callback.best_model_path
    trainer = L.Trainer(max_epochs=3000)
    trainer.fit(model, train_dataloaders=dataloader, ckpt_path=path_to_best_checkpoint)

    class LightningLSTM(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=1)

        def forward(self, input):
            input_trans = input.view(len(input), 1)
            lstm_out, temp = self.lstm(input_trans)
            prediction = lstm_out[-1]
            return prediction

        def configure_optimizers(self):
            return Adam(self.parameters(), lr=0.1)
        # training_step as above

    trainer = L.Trainer(max_epochs=300, log_every_n_steps=2)
    ```
    """)
    return


@app.cell
def torch_models():
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.optim import Adam

    class LSTMbyHand(nn.Module):
        def __init__(self):
            super().__init__()
            mean, std = torch.tensor(0.0), torch.tensor(1.0)

            def _w():
                return nn.Parameter(torch.normal(mean=mean, std=std))

            def _b():
                return nn.Parameter(torch.tensor(0.0))

            self.wlr1, self.wlr2, self.blr1 = _w(), _w(), _b()
            self.wpr1, self.wpr2, self.bpr1 = _w(), _w(), _b()
            self.wp1, self.wp2, self.bp1 = _w(), _w(), _b()
            self.wo1, self.wo2, self.bo1 = _w(), _w(), _b()

        def lstm_unit(self, input_value, long_memory, short_memory):
            long_remember_percent = F.sigmoid(
                short_memory * self.wlr1 + input_value * self.wlr2 + self.blr1
            )
            potential_remember_percent = F.sigmoid(
                short_memory * self.wpr1 + input_value * self.wpr2 + self.bpr1
            )
            potential_memory = torch.tanh(
                short_memory * self.wp1 + input_value * self.wp2 + self.bp1
            )
            updated_long_memory = (long_memory * long_remember_percent) + (
                potential_remember_percent * potential_memory
            )
            output_percent = F.sigmoid(
                short_memory * self.wo1 + input_value * self.wo2 + self.bo1
            )
            updated_short_memory = torch.tanh(updated_long_memory) * output_percent
            return updated_long_memory, updated_short_memory

        def forward(self, input):
            long_memory, short_memory = torch.tensor(0.0), torch.tensor(0.0)
            for day in input:
                long_memory, short_memory = self.lstm_unit(
                    day, long_memory, short_memory
                )
            return short_memory

    class TorchLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=1)

        def forward(self, input):
            input_trans = input.view(len(input), 1)
            lstm_out, _temp = self.lstm(input_trans)
            return lstm_out[-1][0]

    def train(model, inputs, labels, epochs, lr):
        """Plain PyTorch version of Lightning's fit: batch size 1, SSR loss, Adam."""
        opt = Adam(model.parameters(), lr=lr)
        history = []
        for epoch in range(epochs):
            for x, y in zip(inputs, labels):
                opt.zero_grad()
                loss = (model(x) - y) ** 2
                loss.backward()
                opt.step()
            if epoch % max(epochs // 100, 1) == 0 or epoch == epochs - 1:
                with torch.no_grad():
                    history.append(
                        {
                            "epoch": epoch + 1,
                            "Company A": float(model(inputs[0])),
                            "Company B": float(model(inputs[1])),
                        }
                    )
        return history

    torch_inputs = torch.tensor([[0.0, 0.5, 0.25, 1.0], [1.0, 0.5, 0.25, 1.0]])
    torch_labels = torch.tensor([0.0, 1.0])
    return LSTMbyHand, TorchLSTM, torch, torch_inputs, torch_labels, train


@app.cell
def torch_controls(mo):
    hand_epochs = mo.ui.slider(
        steps=[500, 1000, 2000, 3000, 5000],
        value=5000,
        label="LSTMbyHand epochs (lr 0.001)",
        show_value=True,
    )
    hand_seed = mo.ui.number(0, 999, value=42, label="random seed")
    hand_run = mo.ui.run_button(label="Train LSTMbyHand")
    nn_run = mo.ui.run_button(label="Train nn.LSTM (300 epochs, lr 0.1)")
    mo.vstack(
        [
            mo.hstack([hand_epochs, hand_seed, hand_run], justify="start"),
            nn_run,
            mo.md("_LSTMbyHand with 5000 epochs takes roughly 10–30 s on a laptop._"),
        ]
    )
    return hand_epochs, hand_run, hand_seed, nn_run


@app.cell
def history_chart(COLORS, TARGET, alt, pd):
    def history_chart(history, title):
        _df = pd.DataFrame(history).melt(
            "epoch", var_name="company", value_name="prediction"
        )
        _color = alt.Color(
            "company:N",
            scale=alt.Scale(
                domain=["Company A", "Company B"],
                range=[COLORS["neg"], COLORS["pos"]],
            ),
        )
        _targets = pd.DataFrame(
            {
                "company": ["Company A", "Company B"],
                "prediction": [TARGET["A"], TARGET["B"]],
            }
        )
        return (
            alt.Chart(_df)
            .mark_line()
            .encode(x="epoch:Q", y="prediction:Q", color=_color)
            + alt.Chart(_targets)
            .mark_rule(strokeDash=[4, 3])
            .encode(y="prediction:Q", color=_color)
        ).properties(width="container", height=220, title=title)

    def result_table(model, inputs, labels, torch):
        with torch.no_grad():
            return pd.DataFrame(
                {
                    "company": ["A", "B"],
                    "target (day 5)": labels.tolist(),
                    "prediction": [round(float(model(x)), 3) for x in inputs],
                }
            )

    return history_chart, result_table


@app.cell
def hand_train(
    LSTMbyHand,
    hand_epochs,
    hand_run,
    hand_seed,
    history_chart,
    mo,
    result_table,
    torch,
    torch_inputs,
    torch_labels,
    train,
):
    mo.stop(
        not hand_run.value,
        mo.md("_Press **Train LSTMbyHand** to train the hand-written LSTM._"),
    )
    torch.manual_seed(int(hand_seed.value))
    hand_model = LSTMbyHand()
    _before = result_table(hand_model, torch_inputs, torch_labels, torch)
    _hist = train(hand_model, torch_inputs, torch_labels, hand_epochs.value, 0.001)
    _after = result_table(hand_model, torch_inputs, torch_labels, torch)
    _params = {
        _n: round(float(_p.detach()), 2) for _n, _p in hand_model.named_parameters()
    }
    mo.vstack(
        [
            history_chart(_hist, "LSTMbyHand: predictions during training"),
            mo.hstack(
                [
                    mo.vstack([mo.md("**before training**"), _before]),
                    mo.vstack([mo.md("**after training**"), _after]),
                ],
                justify="start",
            ),
            mo.md(
                "Trained parameters: "
                + ", ".join(f"`{k}`={v}" for k, v in _params.items())
            ),
        ]
    )
    return (hand_model,)


@app.cell
def nn_train(
    TorchLSTM,
    history_chart,
    mo,
    nn_run,
    result_table,
    torch,
    torch_inputs,
    torch_labels,
    train,
):
    mo.stop(
        not nn_run.value,
        mo.md("_Press **Train nn.LSTM** to train PyTorch's LSTM._"),
    )
    torch.manual_seed(42)
    nn_model = TorchLSTM()
    _before = result_table(nn_model, torch_inputs, torch_labels, torch)
    _hist = train(nn_model, torch_inputs, torch_labels, 300, 0.1)
    _after = result_table(nn_model, torch_inputs, torch_labels, torch)
    mo.vstack(
        [
            history_chart(_hist, "nn.LSTM: predictions during training"),
            mo.hstack(
                [
                    mo.vstack([mo.md("**before training**"), _before]),
                    mo.vstack([mo.md("**after training**"), _after]),
                ],
                justify="start",
            ),
        ]
    )
    return (nn_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Train **LSTMbyHand** with 2000 epochs, then with 5000. As in the video, 2000 epochs are often not enough; the curves are still moving.
    2. Train **nn.LSTM**. With learning rate 0.1, 300 epochs bring A close to 0 and B close to 1.
    3. Change the **seed**. Some starting weights train fast, others are slow: a reason to plot the predictions during training.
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
            "Why does an RNN not get more weights when it is unrolled more times?",
            [
                "the weights and biases are shared by every copy",
                "it drops old inputs",
                "it uses fewer layers",
            ],
            "the weights and biases are shared by every copy",
        ),
        "q2": (
            "w₂ = 2 and 4 unrolls: input₁ is amplified by…",
            ["8", "16", "2"],
            "16",
        ),
        "q3": (
            "w₂ = 0.5 and 50 days give a gradient that…",
            ["explodes", "vanishes", "stays the same"],
            "vanishes",
        ),
        "q4": (
            "Which line in the LSTM has no weights or biases on it?",
            ["the short-term memory", "the long-term memory", "the input"],
            "the long-term memory",
        ),
        "q5": (
            "The 'forget gate' calculates…",
            [
                "the % of the long-term memory to remember",
                "the new short-term memory",
                "the potential memory",
            ],
            "the % of the long-term memory to remember",
        ),
        "q6": (
            "Which activation gives the potential long-term memory?",
            ["sigmoid", "tanh", "ReLU"],
            "tanh",
        ),
        "q7": (
            "L = 2, the forget % is 0.997 and 0.97 × 1.0 is added. The new long-term memory is…",
            ["1.99", "2.96", "0.98"],
            "2.96",
        ),
        "q8": (
            "Companies A and B differ on days 1–4 only on…",
            ["day 1", "day 4", "every day"],
            "day 1",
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

    | idea | what it means | number from the videos |
    |---|---|---|
    | RNN feedback loop | $\text{sum}_t = w_1 x_t + w_2 y_{t-1} + b_1$; unroll one copy per input | weights shared by all copies |
    | exploding gradient | $w_2 > 1$: input₁ is scaled by $w_2^{\,n}$ | $2^4 = 16$, $2^{50} \approx 10^{15}$ |
    | vanishing gradient | $w_2 < 1$ | $0.5^{50} \approx 10^{-15}$ |
    | long-term memory (cell state) | $L' = L f + p\, i$, no weights on the path | $2 \to 2.96$ |
    | forget gate | $f = \sigma(w_{lr1} s + w_{lr2} x + b_{lr1})$ | $\sigma(5.95) = 0.997$ |
    | input gate + potential memory | $i = \sigma(\dots)$, $p = \tanh(\dots)$ | $p = 0.97$, $i = 1.0$ |
    | output gate, short-term memory | $s' = \tanh(L')\, o$ | $0.99 \times 0.99 = 0.98$ |
    | unrolled LSTM | same 12 parameters each day | A → 0.0, B → 1.0 |
    | PyTorch | `LSTMbyHand` (Adam, lr 0.001, 5000 epochs) or `nn.LSTM(1, 1)` (lr 0.1, 300 epochs) | A ≈ 0, B ≈ 1 |
    """)
    return


if __name__ == "__main__":
    app.run()
