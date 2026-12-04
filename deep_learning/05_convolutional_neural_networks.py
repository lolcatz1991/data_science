# /// script
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "traitlets",
# ]
# requires-python = ">=3.12"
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
            mo.md("# Convolutional neural networks: O or X? An explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/HGwBXDKFk9I" title="StatQuest Neural Networks Part 8: Image Classification with CNNs" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on **StatQuest: Neural Networks Part 8: Image Classification with Convolutional Neural Networks (CNNs)** by Josh Starmer
    ([youtu.be/HGwBXDKFk9I](https://youtu.be/HGwBXDKFk9I)).

    StatSquatch plays tic-tac-toe, and the computer must decide if StatSquatch drew an **O** or an **X**.
    Each drawing is a 6 × 6 image of pixels: 0 = white, 1 = black.
    A CNN does three things: **filter** (convolution) → **ReLU** → **max pooling**, and then sends a few numbers into a normal neural network.

    Series: previous `04_softmax_and_cross_entropy.py` (softmax turns the final scores into probabilities), next `06_rnn_and_lstm.py`.

    **Color language used throughout:** <span style="color:#222">**black = pixel 1**</span> ·
    <span style="color:#e4572e">**red = the current 3 × 3 window / the key value**</span> ·
    <span style="color:#F18F01">**orange = positive value**</span> ·
    <span style="color:#2E86AB">**blue = negative value**</span> ·
    <span style="color:#6c5b7b">**purple = letter O**</span> ·
    <span style="color:#2a9d8f">**green = letter X**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "red": "#e4572e",
        "pos": "#F18F01",
        "neg": "#2E86AB",
        "O": "#6c5b7b",
        "X": "#2a9d8f",
    }

    IMG_O = np.array(
        [
            [0, 0, 1, 1, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [1, 0, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 1],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 1, 0, 0],
        ]
    )
    IMG_X = np.array(
        [
            [1, 0, 0, 0, 0, 1],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [1, 0, 0, 0, 0, 1],
        ]
    )
    IMG_X_SHIFT = np.zeros_like(IMG_X)
    IMG_X_SHIFT[:, 1:] = IMG_X[:, :-1]  # every pixel one step to the right

    # Reconstructed parameters (see the note in section 4).
    FILTER = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=float)
    FILTER_BIAS = -2.0
    W_HIDDEN = np.array([0.39, 0.05, 0.05, -0.048])  # pooled values -> hidden node
    B_HIDDEN = 0.0
    W_OUT = np.array([4.17, -4.17])  # hidden node -> (O, X)
    B_OUT = np.array([-0.42, 1.42])

    def convolve(img, filt, bias, stride=1):
        """Dot product of the filter with each window, plus the bias -> feature map."""
        k = filt.shape[0]
        n = (img.shape[0] - k) // stride + 1
        return np.array(
            [
                [
                    float(
                        (
                            img[
                                i * stride : i * stride + k, j * stride : j * stride + k
                            ]
                            * filt
                        ).sum()
                        + bias
                    )
                    for j in range(n)
                ]
                for i in range(n)
            ]
        )

    def relu(x):
        return np.maximum(x, 0)

    def pool(fm, size=2, mode="max"):
        """Non-overlapping pooling (stride = size)."""
        n = fm.shape[0] // size
        _blocks = fm[: n * size, : n * size].reshape(n, size, n, size)
        return _blocks.max(axis=(1, 3)) if mode == "max" else _blocks.mean(axis=(1, 3))

    def cnn_forward(img, filt=FILTER, bias=FILTER_BIAS, mode="max"):
        fm = convolve(img, filt, bias)
        act = relu(fm)
        pooled = pool(act, 2, mode)
        x_in = pooled.ravel()
        z = float(x_in @ W_HIDDEN + B_HIDDEN)
        h = max(z, 0.0)
        out = h * W_OUT + B_OUT
        return {"fm": fm, "relu": act, "pooled": pooled, "z": z, "h": h, "out": out}

    return (
        COLORS,
        FILTER,
        FILTER_BIAS,
        IMG_O,
        IMG_X,
        IMG_X_SHIFT,
        cnn_forward,
        convolve,
        pool,
        relu,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Why not a normal neural network?

    A 6 × 6 image can go into a normal neural network: put the 36 pixels into one column of 36 input nodes.
    Each hidden node then needs **36 weights**, and each extra hidden node needs 36 more.
    For a 100 × 100 image, each hidden node needs **10 000 weights**. The method does not scale.

    Two more problems:

    * It is not clear that the network still works when the image **shifts by one pixel**.
    * Neighbouring pixels are **correlated** (a brown pixel is usually near other brown pixels). A column of inputs ignores who is next to whom.

    A CNN (1) reduces the number of input nodes, (2) tolerates small shifts, and (3) uses the correlation between neighbouring pixels.
    Move the slider to see how fast the number of weights grows.
    """)
    return


@app.cell
def size_slider(mo):
    img_side = mo.ui.slider(6, 200, value=100, step=2, label="image side (pixels)")
    hidden_nodes = mo.ui.slider(1, 64, value=8, label="hidden nodes")
    mo.hstack([img_side, hidden_nodes])
    return hidden_nodes, img_side


@app.cell
def size_readout(hidden_nodes, img_side, mo):
    _n = img_side.value**2
    mo.hstack(
        [
            mo.stat(f"{_n:,}", label="input nodes", bordered=True),
            mo.stat(
                f"{_n * hidden_nodes.value:,}",
                label="weights into the first hidden layer",
                bordered=True,
            ),
            mo.stat(
                "9 + 1",
                label="weights in one 3 × 3 filter (+ bias), any image size",
                bordered=True,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Draw the letter

    Click (or click and drag) to toggle pixels. The presets give the video's **O**, **X** and the **X shifted one pixel to the right**.
    Everything below in this notebook uses this image.
    """)
    return


@app.cell
def painter_class(anywidget, traitlets):
    class PixelPainter(anywidget.AnyWidget):
        """6 x 6 black/white image. Click or drag to toggle pixels."""

        _esm = r"""
    const PRESETS = {
      "O": [0,0,1,1,0,0, 0,1,0,0,1,0, 1,0,0,0,0,1, 1,0,0,0,0,1, 0,1,0,0,1,0, 0,0,1,1,0,0],
      "X": [1,0,0,0,0,1, 0,1,0,0,1,0, 0,0,1,1,0,0, 0,0,1,1,0,0, 0,1,0,0,1,0, 1,0,0,0,0,1],
      "shifted X": [0,1,0,0,0,0, 0,0,1,0,0,1, 0,0,0,1,1,0, 0,0,0,1,1,0, 0,0,1,0,0,1, 0,1,0,0,0,0],
      "clear": new Array(36).fill(0),
    };
    function render({ model, el }) {
      const N = 6, C = 44, NS = "http://www.w3.org/2000/svg";
      const bar = document.createElement("div");
      bar.style.marginBottom = "6px";
      el.appendChild(bar);
      Object.keys(PRESETS).forEach(name => {
        const b = document.createElement("button");
        b.textContent = name;
        b.style.marginRight = "6px";
        b.onclick = () => { model.set("pixels", [...PRESETS[name]]); model.save_changes(); };
        bar.appendChild(b);
      });
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${N * C + 2} ${N * C + 2}`);
      Object.assign(svg.style, { width: "100%", maxWidth: (N * C + 2) + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      let painting = false, paintVal = 1;
      function draw() {
        const px = model.get("pixels");
        svg.innerHTML = "";
        for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
          const i = r * N + c;
          const rect = document.createElementNS(NS, "rect");
          const at = { x: 1 + c * C, y: 1 + r * C, width: C - 2, height: C - 2, rx: 3,
            fill: px[i] ? "#222" : "rgba(128,128,128,0.12)", stroke: "#888", "stroke-width": 1 };
          for (const k in at) rect.setAttribute(k, at[k]);
          rect.style.cursor = "pointer";
          rect.addEventListener("pointerdown", e => {
            painting = true; paintVal = px[i] ? 0 : 1;
            const a = [...model.get("pixels")]; a[i] = paintVal; model.set("pixels", a);
          });
          rect.addEventListener("pointerenter", () => {
            if (!painting) return;
            const a = [...model.get("pixels")]; a[i] = paintVal; model.set("pixels", a);
          });
          svg.appendChild(rect);
        }
      }
      const stop = () => { if (painting) { painting = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop);
      svg.addEventListener("pointerleave", stop);
      model.on("change:pixels", draw);
      draw();
    }
    export default { render };
    """
        pixels = traitlets.List(traitlets.Int()).tag(sync=True)

    return (PixelPainter,)


@app.cell
def painter(IMG_O, PixelPainter, mo):
    painter = mo.ui.anywidget(PixelPainter(pixels=[int(v) for v in IMG_O.ravel()]))
    painter
    return (painter,)


@app.cell
def image_state(np, painter):
    image = np.array(painter.value["pixels"], dtype=float).reshape(6, 6)
    return (image,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The filter and the feature map

    A **filter** (also called a **kernel**) is a small square, commonly 3 × 3 pixels.
    Back propagation sets its values; training starts from random values.

    To apply the filter, put it on the image, multiply each pair of overlapping pixels, and add the products.
    This sum of products is a **dot product**. We say the filter is **convolved** with the input. Then add a **bias** $b$:

    $$\text{feature map}_{i,j} = \sum_{u=0}^{2}\sum_{v=0}^{2} \text{image}_{i+u,\,j+v}\cdot \text{filter}_{u,v} + b$$

    The filter moves one pixel at a time (stride 1), so a 6 × 6 image gives a 4 × 4 feature map.
    Each cell of the feature map comes from a group of neighbouring pixels. This is how the CNN uses the correlation between neighbouring pixels.

    In the video, the first dot product for the letter O is **3**: the upper-left corner of the O matches the filter exactly.
    The filter is a diagonal line from bottom-left to top-right, and the bias is $-2$ (reconstructed, see section 4).
    Edit the filter weights and the bias here. The stepper below uses them.
    """)
    return


@app.cell
def filter_editor(FILTER, FILTER_BIAS, mo):
    filter_cells = mo.ui.array(
        [
            mo.ui.number(-3, 3, step=0.5, value=float(FILTER.ravel()[_k]))
            for _k in range(9)
        ]
    )
    filter_bias = mo.ui.slider(-4, 2, step=0.5, value=FILTER_BIAS, label="bias b")
    mo.vstack(
        [
            mo.md("**Filter weights** (row by row)"),
            mo.hstack(list(filter_cells.elements[0:3]), justify="start"),
            mo.hstack(list(filter_cells.elements[3:6]), justify="start"),
            mo.hstack(list(filter_cells.elements[6:9]), justify="start"),
            filter_bias,
        ]
    )
    return filter_bias, filter_cells


@app.cell
def filter_state(filter_bias, filter_cells, np):
    filt = np.array(filter_cells.value, dtype=float).reshape(3, 3)
    bias = float(filter_bias.value)
    return bias, filt


@app.cell
def stepper_class(anywidget, traitlets):
    class ConvStepper(anywidget.AnyWidget):
        """Slide the 3x3 filter over the image and fill the feature map one cell at a time."""

        _esm = r"""
    function render({ model, el }) {
      const NS = "http://www.w3.org/2000/svg";
      const C = 36, N = 6, K = 3, M = 4;
      const ctl = document.createElement("div"); ctl.style.marginBottom = "6px"; el.appendChild(ctl);
      const mkBtn = (t, f) => { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "6px"; b.onclick = f; ctl.appendChild(b); return b; };
      let timer = null;
      const setStep = s => { model.set("step", Math.max(0, Math.min(M * M, s))); model.save_changes(); };
      mkBtn("⟲ reset", () => { stop(); setStep(0); });
      mkBtn("◀ back", () => { stop(); setStep(model.get("step") - 1); });
      mkBtn("step ▶", () => { stop(); setStep(model.get("step") + 1); });
      const play = mkBtn("▶ play", () => {
        if (timer) { stop(); return; }
        if (model.get("step") >= M * M) setStep(0);
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("step") >= M * M) { stop(); return; } setStep(model.get("step") + 1); }, 600);
      });
      mkBtn("fill all", () => { stop(); setStep(M * M); });
      function stop() { if (timer) clearInterval(timer); timer = null; play.textContent = "▶ play"; }
      const W = N * C + 40 + K * C + 40 + M * C + 10, H = N * C + 30;
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" });
      el.appendChild(svg);
      const cap = document.createElement("div"); cap.style.font = "14px monospace"; cap.style.marginTop = "6px"; el.appendChild(cap);
      const mk = (tag, at) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); svg.appendChild(e); return e; };
      const txt = (x, y, s, at = {}) => { const t = mk("text", Object.assign({ x, y, "text-anchor": "middle", "font-size": 13, fill: "currentColor" }, at)); t.textContent = s; return t; };
      const fmt = v => (Math.round(v * 100) / 100).toString();
      const col = v => v > 0 ? `rgba(241,143,1,${Math.min(1, 0.2 + Math.abs(v) / 4)})` : v < 0 ? `rgba(46,134,171,${Math.min(1, 0.2 + Math.abs(v) / 4)})` : "rgba(128,128,128,0.12)";
      function draw() {
        const img = model.get("image"), f = model.get("filt"), b = model.get("bias"), s = model.get("step");
        svg.innerHTML = "";
        const fm = [];
        for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) {
          let d = 0; for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) d += img[(i + u) * N + j + v] * f[u * K + v];
          fm.push({ d, val: d + b });
        }
        const cur = Math.min(s, M * M) - 1, ci = Math.floor(Math.max(cur, 0) / M), cj = Math.max(cur, 0) % M;
        const y0 = 20;
        txt(N * C / 2, 14, "input image");
        for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
          const on = img[r * N + c];
          mk("rect", { x: c * C + 1, y: y0 + r * C + 1, width: C - 2, height: C - 2, rx: 3, fill: on ? "#222" : "rgba(128,128,128,0.12)" });
          if (cur >= 0 && r >= ci && r < ci + K && c >= cj && c < cj + K) {
            const fw = f[(r - ci) * K + (c - cj)];
            txt(c * C + C / 2, y0 + r * C + C / 2 + 5, fmt(on * fw), { fill: on ? "#fff" : "#888", "font-size": 11 });
          }
        }
        if (cur >= 0) mk("rect", { x: cj * C, y: y0 + ci * C, width: K * C, height: K * C, fill: "none", stroke: "#e4572e", "stroke-width": 4 });
        const fx = N * C + 40;
        txt(fx + K * C / 2, 14, "filter");
        for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) {
          const w = f[u * K + v];
          mk("rect", { x: fx + v * C + 1, y: y0 + u * C + 1, width: C - 2, height: C - 2, rx: 3, fill: col(w) });
          txt(fx + v * C + C / 2, y0 + u * C + C / 2 + 5, fmt(w));
        }
        txt(fx + K * C / 2, y0 + K * C + 22, "bias b = " + fmt(b));
        const mx = fx + K * C + 40;
        txt(mx + M * C / 2, 14, "feature map");
        for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) {
          const k = i * M + j, done = k < s;
          mk("rect", { x: mx + j * C + 1, y: y0 + i * C + 1, width: C - 2, height: C - 2, rx: 3,
            fill: done ? col(fm[k].val) : "rgba(128,128,128,0.06)", stroke: k === cur ? "#e4572e" : "#888", "stroke-width": k === cur ? 3 : 1 });
          if (done) txt(mx + j * C + C / 2, y0 + i * C + C / 2 + 5, fmt(fm[k].val));
        }
        if (cur >= 0) {
          const parts = [];
          for (let u = 0; u < K; u++) for (let v = 0; v < K; v++) { const p = img[(ci + u) * N + cj + v] * f[u * K + v]; if (p !== 0) parts.push(fmt(p)); }
          cap.textContent = `window (row ${ci + 1}, col ${cj + 1}): dot product = ${parts.length ? parts.join(" + ") : "0"} = ${fmt(fm[cur].d)};  + bias ${fmt(b)}  →  ${fmt(fm[cur].val)}`;
        } else cap.textContent = "Press step ▶ or play to slide the filter over the image.";
      }
      ["image", "filt", "bias", "step"].forEach(t => model.on("change:" + t, draw));
      draw();
      return () => stop();
    }
    export default { render };
    """
        image = traitlets.List(traitlets.Float()).tag(sync=True)
        filt = traitlets.List(traitlets.Float()).tag(sync=True)
        bias = traitlets.Float(0.0).tag(sync=True)
        step = traitlets.Int(0).tag(sync=True)

    return (ConvStepper,)


@app.cell
def stepper(ConvStepper, bias, filt, image, mo):
    stepper = mo.ui.anywidget(
        ConvStepper(
            image=[float(v) for v in image.ravel()],
            filt=[float(v) for v in filt.ravel()],
            bias=bias,
            step=1,
        )
    )
    stepper
    return (stepper,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. With the **O**, step once. The window in the upper-left corner matches the filter on all three pixels: dot product 3, plus bias −2 gives **1**, the highest value possible.
    2. Press **fill all**. Only two cells are positive: the upper-left and the lower-right corner of the O, where its edge runs in the same diagonal direction as the filter.
    3. Change the bias to 0. Many more cells become positive, and the feature map no longer picks out only the exact matches.
    4. Mirror the filter (put the 1s on the other diagonal). Which corners of the O light up now?
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. ReLU, max pooling, and the small neural network

    * **ReLU** sets every negative value to 0 and keeps every positive value: $\text{ReLU}(x) = \max(0, x)$.
    * **Max pooling** applies another filter, here 2 × 2, that **selects the maximum value** in its region. It moves so that it does not overlap itself (stride 2). The 4 × 4 map becomes 2 × 2.
      Max pooling keeps the spot where the filter did the **best job matching the input image**. With **average (mean) pooling**, the filter takes the mean of the region instead.
    * **Flatten**: the 2 × 2 pooled layer becomes a column of **4 input nodes**. The 36 pixels are compressed to 4 inputs.
    * The inputs go into a normal neural network: one hidden node with ReLU, and two outputs, one for O and one for X.

    $$h = \text{ReLU}\Big(\sum_{k=1}^{4} w_k\, x_k + b_h\Big), \qquad \text{output}_O = w_O\, h + b_O, \qquad \text{output}_X = w_X\, h + b_X$$

    **Reconstructed values.** The video shows the filter and the weights only on screen. The transcript gives: first dot product 3 for the O, two nonzero cells after ReLU for the O,
    hidden-node input **0.34** for the O, outputs (O, X) = **(1, 0)** for the O and **(0, 1)** for the X, and **(−0.2, 1.23)** for the shifted X.
    The filter (diagonal of 1s, bias −2) reproduces the first three facts exactly.
    The weights $w = (0.39, 0.05, 0.05, -0.048)$, $b_h = 0$, $w_O = 4.17$, $b_O = -0.42$, $w_X = -4.17$, $b_X = 1.42$ give all output values except one:
    the shifted X gives 1.20 instead of 1.23. With one hidden node, the outputs for O and X are both straight lines in $h$, and no straight lines go through all six rounded values of the video.
    """)
    return


@app.cell
def pool_mode(mo):
    pool_choice = mo.ui.radio(
        ["max", "average"], value="max", label="pooling", inline=True
    )
    pool_choice
    return (pool_choice,)


@app.cell
def pipeline(bias, cnn_forward, filt, image, pool_choice):
    result = cnn_forward(image, filt, bias, mode=pool_choice.value)
    return (result,)


@app.cell
def pipeline_chart(COLORS, alt, image, pd, result):
    def _grid(arr, title, scheme_pos=True):
        _n = arr.shape[0]
        _df = pd.DataFrame(
            [
                {"row": i, "col": j, "v": float(arr[i, j])}
                for i in range(_n)
                for j in range(_n)
            ]
        )
        _base = alt.Chart(_df, title=title).encode(
            x=alt.X("col:O", axis=None), y=alt.Y("row:O", axis=None)
        )
        _scale = (
            alt.Scale(domain=[0, 1], range=["#f3f3f3", "#222"])
            if not scheme_pos
            else alt.Scale(
                domain=[-3, 0, 3], range=[COLORS["neg"], "#f3f3f3", COLORS["pos"]]
            )
        )
        _rect = _base.mark_rect(stroke="#999").encode(
            color=alt.Color("v:Q", scale=_scale, legend=None)
        )
        _txt = _base.mark_text(fontSize=13).encode(text=alt.Text("v:Q", format=".2~f"))
        return (_rect + _txt).properties(width=24 * _n + 40, height=24 * _n + 40)

    alt.hconcat(
        _grid(image, "image", scheme_pos=False),
        _grid(result["fm"], "feature map"),
        _grid(result["relu"], "after ReLU"),
        _grid(result["pooled"], "after pooling"),
    )
    return


@app.cell
def network_view(COLORS, mo, result):
    _x = result["pooled"].ravel()
    _o, _xs = result["out"]
    _win = "O" if _o > _xs else "X"
    mo.vstack(
        [
            mo.md(
                f"**Input nodes** $x$ = ({', '.join(f'{v:.2f}' for v in _x)}) → "
                f"hidden-node input (x-axis coordinate) $= {result['z']:.2f}$ → "
                f"ReLU → $h = {result['h']:.2f}$"
            ),
            mo.hstack(
                [
                    mo.stat(f"{_o:.2f}", label="output for O", bordered=True),
                    mo.stat(f"{_xs:.2f}", label="output for X", bordered=True),
                    mo.md(
                        f"<span style='font-size:1.6em;color:{COLORS[_win]}'>CNN says: **{_win}**</span>"
                    ),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Load **O**: the input nodes are (1, 0, 0, 1), the hidden-node input is 0.34, and the outputs are 1 for O and 0 for X.
    2. Load **X**: the input nodes are (0, 1, 1, 0) and the outputs flip to 0 and 1.
    3. Switch to **average** pooling. The values get smaller, because the zeros in each region pull the mean down.
    4. Draw a half O or an O with one missing pixel. How much damage does the CNN tolerate?
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Shift the X by one pixel: predict, then reveal

    The filter, the pooling and the network stay the same. Only the image moves one pixel to the right.
    Before you look: what does the CNN output for the shifted X?
    """)
    return


@app.cell
def shift_guess(mo):
    shift_guess = mo.ui.dropdown(
        [
            "O wins: the shift breaks the network",
            "X still wins",
            "a tie: both outputs about 0.5",
        ],
        label="your prediction",
    )
    shift_guess
    return (shift_guess,)


@app.cell
def shift_reveal(
    IMG_X,
    IMG_X_SHIFT,
    cnn_forward,
    mo,
    pd,
    shift_guess,
):
    if shift_guess.value is None:
        _out = mo.md("_Choose a prediction to see the answer._")
    else:
        _rows = []
        for _name, _img in [("X", IMG_X), ("X shifted right", IMG_X_SHIFT)]:
            _r = cnn_forward(_img)
            _rows.append(
                {
                    "image": _name,
                    "input nodes": str(_r["pooled"].ravel().round(2).tolist()),
                    "hidden input": round(_r["z"], 3),
                    "output O": round(float(_r["out"][0]), 2),
                    "output X": round(float(_r["out"][1]), 2),
                }
            )
        _ok = shift_guess.value == "X still wins"
        _out = mo.vstack(
            [
                mo.md(
                    ("✅ Correct. " if _ok else "❌ Not quite. ")
                    + "The output for X (video: 1.23; here 1.20) is much closer to 1 than the output for O (−0.2). "
                    "The shifted X still has diagonal strokes. The filter still finds them, and max pooling only asks "
                    "*if* a match is in a 2 × 2 region, not exactly *where*. Three of the four input nodes stay the same."
                ),
                mo.ui.table(pd.DataFrame(_rows), selection=None),
            ]
        )
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To read the outputs more easily, run them through **softmax** (see `04_softmax_and_cross_entropy.py`) or **argmax**.
    For the shifted X, softmax gives:
    """)
    return


@app.cell
def softmax_view(IMG_X_SHIFT, cnn_forward, mo, np):
    _out = cnn_forward(IMG_X_SHIFT)["out"]
    _p = np.exp(_out) / np.exp(_out).sum()
    mo.hstack(
        [
            mo.stat(f"{_p[0]:.2f}", label="softmax p(O)", bordered=True),
            mo.stat(f"{_p[1]:.2f}", label="softmax p(X)", bordered=True),
        ],
        justify="start",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Extra: train a tiny CNN from scratch

    The video starts from finished values. Here, back propagation finds them.
    The training images are O and X letters, shifted at random by −1, 0 or +1 pixel in each direction, with some pixels flipped as noise.

    The model is the video's design with two small changes: **two** 3 × 3 filters (each with a bias), ReLU, 2 × 2 max pooling → 8 input nodes → 2 outputs with softmax and cross-entropy.
    During back propagation, max pooling sends the gradient only to the cell that had the maximum value.
    All math is numpy, about 25 lines.
    """)
    return


@app.cell
def train_controls(mo):
    noise = mo.ui.slider(
        0.0, 0.15, step=0.01, value=0.05, label="noise: chance to flip a pixel"
    )
    epochs = mo.ui.slider(50, 600, step=50, value=300, label="training steps")
    train_btn = mo.ui.run_button(label="train the CNN")
    mo.hstack([noise, epochs, train_btn], justify="start")
    return epochs, noise, train_btn


@app.cell
def trainer(IMG_O, IMG_X, np):
    def make_data(n, noise, rng):
        _imgs, _y = [], []
        for _ in range(n):
            _lab = rng.integers(2)
            _base = (IMG_O, IMG_X)[_lab]
            _pad = np.pad(_base, 1)
            _di, _dj = rng.integers(0, 3, size=2)
            _img = _pad[_di : _di + 6, _dj : _dj + 6].astype(float)
            _flip = rng.random((6, 6)) < noise
            _img[_flip] = 1 - _img[_flip]
            _imgs.append(_img)
            _y.append(_lab)
        return np.array(_imgs), np.array(_y)

    def windows(imgs):
        """(n, 6, 6) -> (n, 16, 9): every 3x3 window as a row."""
        return np.stack(
            [
                imgs[:, i : i + 3, j : j + 3].reshape(len(imgs), 9)
                for i in range(4)
                for j in range(4)
            ],
            axis=1,
        )

    def forward(params, imgs):
        _w = windows(imgs)  # (n,16,9)
        fm = _w @ params["F"].T + params["bF"]  # (n,16,K)
        act = np.maximum(fm, 0)
        _k = act.shape[2]
        _blk = (
            act.reshape(-1, 2, 2, 2, 2, _k)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(-1, 4, 4, _k)
        )
        pooled = _blk.max(axis=2)  # (n,4 regions,K)
        arg = _blk.argmax(axis=2)
        x = pooled.reshape(len(imgs), -1)
        z = x @ params["W"] + params["b"]
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return {"w": _w, "fm": fm, "arg": arg, "x": x, "p": p}

    def train(n_steps, noise, seed=0, lr=0.5):
        rng = np.random.default_rng(seed)
        X_tr, y_tr = make_data(400, noise, rng)
        X_te, y_te = make_data(400, noise, rng)
        _K = 2
        params = {
            "F": rng.normal(0, 0.5, (_K, 9)),
            "bF": np.zeros(_K),
            "W": rng.normal(0, 0.5, (4 * _K, 2)),
            "b": np.zeros(2),
        }
        _Y = np.eye(2)[y_tr]
        hist = []
        _n = len(X_tr)
        for _s in range(n_steps):
            c = forward(params, X_tr)
            _loss = -np.log(c["p"][np.arange(_n), y_tr] + 1e-12).mean()
            dz = (c["p"] - _Y) / _n  # softmax + cross-entropy
            dW, db = c["x"].T @ dz, dz.sum(0)
            dx = (dz @ params["W"].T).reshape(_n, 4, _K)
            # max pooling: route the gradient to the arg-max cell of each 2x2 region
            dblk = np.zeros((_n, 4, 4, _K))
            np.put_along_axis(dblk, c["arg"][:, :, None, :], dx[:, :, None, :], axis=2)
            dact = (
                dblk.reshape(_n, 2, 2, 2, 2, _K)
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(_n, 16, _K)
            )
            dfm = dact * (c["fm"] > 0)  # ReLU
            dF = np.einsum("nqk,nqd->kd", dfm, c["w"])
            dbF = dfm.sum((0, 1))
            for _key, _g in (("F", dF), ("bF", dbF), ("W", dW), ("b", db)):
                params[_key] -= lr * _g
            if _s % 10 == 0 or _s == n_steps - 1:
                _acc_te = (forward(params, X_te)["p"].argmax(1) == y_te).mean()
                hist.append(
                    {"step": _s, "loss": float(_loss), "test accuracy": float(_acc_te)}
                )
        return params, hist

    return forward, train


@app.cell
def train_run(epochs, mo, noise, train, train_btn):
    mo.stop(
        not train_btn.value,
        mo.md("_Press **train the CNN** (takes about one second)._"),
    )
    trained_params, train_hist = train(epochs.value, noise.value)
    return train_hist, trained_params


@app.cell
def train_view(COLORS, alt, forward, image, mo, np, pd, train_hist, trained_params):
    _h = pd.DataFrame(train_hist)
    _loss = (
        alt.Chart(_h)
        .mark_line(color=COLORS["red"])
        .encode(x="step:Q", y="loss:Q")
        .properties(width=280, height=180, title="cross-entropy loss")
    )
    _acc = (
        alt.Chart(_h)
        .mark_line(color=COLORS["X"])
        .encode(x="step:Q", y=alt.Y("test accuracy:Q", scale=alt.Scale(domain=[0, 1])))
        .properties(
            width=280, height=180, title="accuracy on new shifted, noisy images"
        )
    )
    _fdf = pd.DataFrame(
        [
            {
                "filter": f"filter {k + 1}",
                "row": r,
                "col": c,
                "w": float(trained_params["F"][k, r * 3 + c]),
            }
            for k in range(trained_params["F"].shape[0])
            for r in range(3)
            for c in range(3)
        ]
    )
    _m = float(np.abs(_fdf["w"]).max())
    _fchart = (
        alt.Chart(_fdf)
        .mark_rect(stroke="#999")
        .encode(
            x=alt.X("col:O", axis=None),
            y=alt.Y("row:O", axis=None),
            color=alt.Color(
                "w:Q",
                scale=alt.Scale(
                    domain=[-_m, 0, _m], range=[COLORS["neg"], "#f3f3f3", COLORS["pos"]]
                ),
                legend=None,
            ),
            column=alt.Column("filter:N", title=None),
        )
        .properties(width=90, height=90)
    )
    _p = forward(trained_params, image[None])["p"][0]
    mo.vstack(
        [
            alt.hconcat(_loss, _acc),
            mo.md(
                "**Learned filters** (orange = positive weight, blue = negative weight)"
            ),
            _fchart,
            mo.md(
                f"Your painted image → trained CNN: p(O) = **{_p[0]:.2f}**, p(X) = **{_p[1]:.2f}**. "
                f"Final test accuracy: **{train_hist[-1]['test accuracy']:.0%}**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Train with the default settings, then look at the learned filters. Do they look like diagonal strokes, like the video's filter?
    2. Paint different images in section 2: the trained CNN's probabilities update.
    3. Set the noise to 0.15 and train again. The accuracy drops, but the CNN still beats a coin flip by far.
    """),
        kind="info",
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
            "A 3 × 3 filter on a 6 × 6 image with stride 1 gives a feature map of size…",
            ["6 × 6", "4 × 4", "3 × 3"],
            "4 × 4",
        ),
        "q2": (
            "Window values (1,0,1 / 0,1,0 / 0,0,0), diagonal filter (0,0,1 / 0,1,0 / 1,0,0), bias −2. Feature map value?",
            ["0", "−1", "3"],
            "0",
        ),
        "q3": (
            "Who sets the filter values?",
            ["the programmer, by hand", "back propagation", "max pooling"],
            "back propagation",
        ),
        "q4": (
            "ReLU on the feature map…",
            [
                "sets negative values to 0",
                "keeps only the maximum",
                "normalizes the values to sum to 1",
            ],
            "sets negative values to 0",
        ),
        "q5": (
            "Max pooling selects…",
            [
                "the spot where the filter matched the image best",
                "the mean of the region",
                "a random cell",
            ],
            "the spot where the filter matched the image best",
        ),
        "q6": (
            "In the video, the 6 × 6 image goes into the neural network as how many input nodes?",
            ["36", "16", "4"],
            "4",
        ),
        "q7": (
            "Which part of the CNN uses the correlation between neighbouring pixels?",
            ["the filter", "the output layer", "softmax"],
            "the filter",
        ),
        "q8": (
            "Why does the shifted X still give 'X'?",
            [
                "max pooling only needs a match somewhere in each region",
                "the network was retrained",
                "the filter is shifted too",
            ],
            "max pooling only needs a match somewhere in each region",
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

    | step | what it does | shape (video) | O example |
    |---|---|---|---|
    | input | pixels, 0 = white, 1 = black | 6 × 6 | letter O |
    | filter (convolution) | dot product of a 3 × 3 window and the filter, + bias; stride 1 | 4 × 4 feature map | first value 3 − 2 = 1 |
    | ReLU | negative → 0 | 4 × 4 | two cells stay 1 |
    | max pooling | maximum of each 2 × 2 region, no overlap | 2 × 2 | (1, 0, 0, 1) |
    | flatten | pooled layer → column of input nodes | 4 inputs | |
    | neural network | 1 hidden ReLU node, outputs for O and X | 2 outputs | hidden input 0.34 → (1, 0) |
    | softmax / argmax | optional, easier to read | probabilities | |

    | problem of a normal network | CNN answer |
    |---|---|
    | too many weights (10 000 per node for 100 × 100) | one small filter, few input nodes |
    | a shift of one pixel can break it | max pooling tolerates small shifts |
    | ignores neighbouring pixels | the filter looks at a region of pixels |
    """)
    return


if __name__ == "__main__":
    app.run()
