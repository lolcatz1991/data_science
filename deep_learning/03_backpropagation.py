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
            mo.md("# Backpropagation, one derivative at a time: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/IN2XmBhILt4" title="Neural Networks Pt. 2: Backpropagation Main Ideas" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on five StatQuest videos by Josh Starmer:
    [Neural Networks Pt. 2: Backpropagation Main Ideas](https://youtu.be/IN2XmBhILt4),
    [Backpropagation Details Pt. 1](https://youtu.be/iyn2zdALii8),
    [Backpropagation Details Pt. 2](https://youtu.be/GKZoOHXGcLo),
    [The StatQuest Introduction to PyTorch](https://youtu.be/FHdlXe1bSe4) and
    [Introduction to Coding Neural Networks with PyTorch and Lightning](https://youtu.be/khMzi6xPbuM).

    Backpropagation has two main ideas. **One:** use the chain rule to get the derivative of the sum of the squared residuals (SSR) with respect to a parameter.
    **Two:** plug the derivative into gradient descent. This notebook first does that for one parameter ($b_3$), then for three, then for all seven, and lastly lets PyTorch do it.
    Previous notebook: `02_chain_rule_and_gradient_descent.py`. Next: `04_softmax_and_cross_entropy.py`.

    **Color language used throughout:** <span style="color:#888">**gray = observed data**</span> ·
    <span style="color:#2E86AB">**blue = top hidden node curve**</span> ·
    <span style="color:#F18F01">**orange = bottom hidden node curve**</span> ·
    <span style="color:#3BA55C">**green = the squiggle (prediction)**</span> ·
    <span style="color:#d6338a">**pink = SSR curve**</span> ·
    <span style="color:#e4572e">**red = current value / residuals**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "data": "#888888",
        "blue": "#2E86AB",
        "orange": "#F18F01",
        "green": "#3BA55C",
        "pink": "#d6338a",
        "red": "#e4572e",
    }
    PARAMS = ["w1", "b1", "w2", "b2", "w3", "w4", "b3"]
    # The fitted network from the videos (b3 = 2.61 is the optimum found in v05).
    FITTED = np.array([3.34, -1.43, -3.53, 0.57, -1.22, -2.30, 2.61])
    dose = np.array([0.0, 0.5, 1.0])
    observed = np.array([0.0, 1.0, 0.0])
    grid = np.linspace(0, 1, 51)

    def softplus(x):
        return np.logaddexp(0, x)

    def forward(p, x):
        """Returns x1, x2, y1, y2 and predicted for the softplus dosage network."""
        w1, b1, w2, b2, w3, w4, b3 = p
        x1, x2 = w1 * x + b1, w2 * x + b2
        y1, y2 = softplus(x1), softplus(x2)
        return x1, x2, y1, y2, w3 * y1 + w4 * y2 + b3

    def ssr(p):
        return float(np.sum((observed - forward(p, dose)[4]) ** 2))

    def chain_terms(p):
        """Every chain-rule factor, per observation i, for every parameter."""
        w3, w4 = p[4], p[5]
        x1, x2, y1, y2, pred = forward(p, dose)
        d_pred = -2 * (observed - pred)  # dSSR/dPredicted_i
        s1 = np.exp(x1) / (1 + np.exp(x1))  # dy1/dx1 (softplus derivative)
        s2 = np.exp(x2) / (1 + np.exp(x2))
        one, zero = np.ones(3), None
        # (name, dPredicted/dy, dy/dx, dx/dparam or dPredicted/dparam)
        rows = {
            "w1": (np.full(3, w3), s1, dose),
            "b1": (np.full(3, w3), s1, one),
            "w2": (np.full(3, w4), s2, dose),
            "b2": (np.full(3, w4), s2, one),
            "w3": (zero, zero, y1),
            "w4": (zero, zero, y2),
            "b3": (zero, zero, one),
        }
        out = {}
        for k, (a, b, c) in rows.items():
            prod = (
                d_pred * c * (a if a is not None else 1) * (b if b is not None else 1)
            )
            out[k] = {
                "d_pred": d_pred,
                "dpred_dy": a,
                "dy_dx": b,
                "last": c,
                "grad": float(prod.sum()),
            }
        return out

    def gradient(p):
        _t = chain_terms(p)
        return np.array([_t[k]["grad"] for k in PARAMS])

    return (
        COLORS,
        FITTED,
        PARAMS,
        chain_terms,
        dose,
        forward,
        gradient,
        grid,
        observed,
        softplus,
        ssr,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The dosage network and its last bias $b_3$ (Main Ideas)

    Three dosages, scaled from 0 (low) to 1 (high). Only the medium dosage is effective: observed = 0, 1, 0.
    The network has two hidden nodes with the **softplus** activation $f(x) = \log(1 + e^x)$:

    $$\text{Predicted}_i = w_3 \, f(w_1 \cdot \text{Input}_i + b_1) + w_4 \, f(w_2 \cdot \text{Input}_i + b_2) + b_3$$

    with $w_1 = 3.34$, $b_1 = -1.43$, $w_2 = -3.53$, $b_2 = 0.57$, $w_3 = -1.22$, $w_4 = -2.30$.
    Backpropagation conceptually starts at the **back**, so assume all of these are already optimal and only $b_3$ is unknown. Start with $b_3 = 0$.

    The chain rule links the SSR to $b_3$ through the predicted values:

    $$\frac{d\,\text{SSR}}{d b_3} = \sum_{i=1}^{n} \underbrace{-2(\text{Observed}_i - \text{Predicted}_i)}_{d\text{SSR}/d\text{Predicted}} \times \underbrace{1}_{d\text{Predicted}/d b_3}$$

    Gradient descent then uses $\text{step size} = \text{slope} \times \text{learning rate}$ and $\text{new } b_3 = \text{old } b_3 - \text{step size}$.
    """)
    return


@app.cell
def b3_guess_ui(mo):
    b3_guess = mo.ui.slider(
        -1,
        4,
        step=0.05,
        value=0.0,
        label="Your guess for the optimal b3",
        show_value=True,
    )
    b3_lock = mo.ui.run_button(label="Lock in guess")
    mo.vstack(
        [
            mo.md(
                "**Predict first.** At $b_3 = 0$ the green squiggle sits around −2. How far up must it move?"
            ),
            mo.hstack([b3_guess, b3_lock], justify="start"),
        ]
    )
    return b3_guess, b3_lock


@app.cell
def b3_guess_reveal(FITTED, b3_guess, b3_lock, mo):
    mo.stop(
        not b3_lock.value,
        mo.md("_Lock in a guess to compare with the gradient-descent answer._"),
    )
    _err = abs(b3_guess.value - FITTED[6])
    mo.md(
        f"Gradient descent finds **b3 = 2.61**. Your guess {b3_guess.value:.2f} is off by {_err:.2f} {'🎯' if _err < 0.25 else ''}"
    )
    return


@app.cell
def b3_widget_class(anywidget, traitlets):
    class B3Explorer(anywidget.AnyWidget):
        """Left: the network fit. Right: SSR versus b3. Step through gradient descent or drag b3 on the pink curve."""

        _esm = r"""
    function render({ model, el }) {
      const W = 720, H = 300, PW = 340, PAD = 34, TOP = 22, PH = H - TOP - 34;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      const cap = document.createElement("div"); cap.style.font = "14px sans-serif"; el.appendChild(cap);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = evt => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const YLO = -4, YHI = 3, BLO = -1, BHI = 4;
      const fx = v => PAD + v * (PW - PAD - 10);
      const fy = v => TOP + (YHI - Math.max(YLO, Math.min(YHI, v))) / (YHI - YLO) * PH;
      const X0 = PW + 30, bx = v => X0 + PAD + (v - BLO) / (BHI - BLO) * (W - X0 - PAD - 10);
      const ibx = px => BLO + (px - X0 - PAD) / (W - X0 - PAD - 10) * (BHI - BLO);
      const base = () => model.get("base_obs"), obs = () => model.get("obs_y");
      const SSR = b => base().reduce((s, p, i) => s + (obs()[i] - p - b) ** 2, 0);
      const slope = b => base().reduce((s, p, i) => s - 2 * (obs()[i] - p - b), 0);
      const SMAX = 24, sy = v => TOP + (1 - Math.min(v, SMAX) / SMAX) * PH;
      let timer = null, drag = false;
      const go = d => { const n = model.get("states").length; const i = Math.max(0, Math.min(n - 1, model.get("i") + d));
        model.set("i", i); model.set("b3", model.get("states")[i]); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀ step", -1], ["step ▶", 1], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      play.onclick = () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; }
        if (model.get("i") >= model.get("states").length - 1) go(-1e9);
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("i") >= model.get("states").length - 1) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; } go(1); }, 500); };
      function draw() {
        const b3 = model.get("b3"), xs = model.get("grid"), lr = model.get("lr");
        svg.innerHTML = "";
        // left panel: the fit
        mk("line", { x1: fx(0), x2: fx(1), y1: fy(0), y2: fy(0), stroke: "rgba(128,128,128,0.4)" });
        for (const v of [-4, -2, 0, 2]) mk("text", { x: PAD - 6, y: fy(v) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = v;
        for (const v of [0, 0.5, 1]) mk("text", { x: fx(v), y: H - 18, "text-anchor": "middle", "font-size": 10, fill: "currentColor" }).textContent = v;
        mk("text", { x: fx(0.5), y: H - 4, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = "dosage";
        const line = (ys, col, w, dash) => mk("polyline", { points: xs.map((x, k) => `${fx(x)},${fy(ys[k])}`).join(" "), fill: "none", stroke: col, "stroke-width": w, "stroke-dasharray": dash || "" });
        line(model.get("blue"), "#2E86AB", 1.5, "4 3"); line(model.get("orange"), "#F18F01", 1.5, "4 3");
        line(model.get("base").map(v => v + b3), "#3BA55C", 3);
        model.get("obs_x").forEach((x, i) => {
          const p = base()[i] + b3;
          mk("line", { x1: fx(x), x2: fx(x), y1: fy(obs()[i]), y2: fy(p), stroke: "#e4572e", "stroke-width": 2, "stroke-dasharray": "3 2" });
          mk("circle", { cx: fx(x), cy: fy(obs()[i]), r: 7, fill: "#888" });
        });
        // right panel: SSR vs b3
        const N = 101, bs = Array.from({ length: N }, (_, k) => BLO + k * (BHI - BLO) / (N - 1));
        mk("polyline", { points: bs.map(b => `${bx(b)},${sy(SSR(b))}`).join(" "), fill: "none", stroke: "#d6338a", "stroke-width": 3 });
        for (const v of [-1, 0, 1, 2, 3, 4]) mk("text", { x: bx(v), y: H - 18, "text-anchor": "middle", "font-size": 10, fill: "currentColor" }).textContent = v;
        for (const v of [0, 10, 20]) mk("text", { x: X0 + PAD - 6, y: sy(v) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = v;
        mk("text", { x: bx(1.5), y: H - 4, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = "b3  (drag the red dot)";
        const st = model.get("states").slice(0, model.get("i") + 1);
        st.forEach((b, k) => { if (k < st.length - 1) mk("circle", { cx: bx(b), cy: sy(SSR(b)), r: 4, fill: "#999", opacity: 0.6 }); });
        const s = slope(b3), dx = 0.6;
        mk("line", { x1: bx(b3 - dx), x2: bx(b3 + dx), y1: sy(SSR(b3) - s * dx), y2: sy(SSR(b3) + s * dx), stroke: "#e4572e", "stroke-width": 1.5 });
        const dot = mk("circle", { cx: bx(b3), cy: sy(SSR(b3)), r: 8, fill: "#e4572e", stroke: "white", "stroke-width": 2 });
        dot.style.cursor = "ew-resize";
        dot.addEventListener("pointerdown", e => { drag = true; svg.setPointerCapture(e.pointerId); });
        cap.innerHTML = `b3 = <b>${b3.toFixed(2)}</b> · SSR = <b>${SSR(b3).toFixed(2)}</b> · slope dSSR/db3 = <b>${s.toFixed(2)}</b> · step size = slope × ${lr} = <b>${(s * lr).toFixed(2)}</b> · new b3 = <b>${(b3 - s * lr).toFixed(2)}</b>`;
      }
      svg.addEventListener("pointermove", e => { if (!drag) return;
        model.set("b3", Math.round(Math.max(BLO, Math.min(BHI, ibx(toSvg(e).x))) * 100) / 100); draw(); });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:i", draw); model.on("change:b3", draw); model.on("change:states", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        grid = traitlets.List(traitlets.Float()).tag(sync=True)
        base = traitlets.List(traitlets.Float()).tag(sync=True)
        blue = traitlets.List(traitlets.Float()).tag(sync=True)
        orange = traitlets.List(traitlets.Float()).tag(sync=True)
        obs_x = traitlets.List(traitlets.Float()).tag(sync=True)
        obs_y = traitlets.List(traitlets.Float()).tag(sync=True)
        base_obs = traitlets.List(traitlets.Float()).tag(sync=True)
        states = traitlets.List(traitlets.Float()).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)
        b3 = traitlets.Float(0.0).tag(sync=True)
        lr = traitlets.Float(0.1).tag(sync=True)

    return (B3Explorer,)


@app.cell
def b3_lr_ui(mo):
    b3_lr = mo.ui.slider(
        steps=[0.01, 0.05, 0.1, 0.2, 0.3, 0.33, 0.4],
        value=0.1,
        label="learning rate",
        show_value=True,
    )
    b3_lr
    return (b3_lr,)


@app.cell
def b3_run(FITTED, b3_lr, dose, forward, observed):
    _p = FITTED.copy()
    _p[6] = 0.0
    b3_base_obs = forward(_p, dose)[4]  # green squiggle at the data, without b3
    b3_steps = [0.0]
    for _ in range(40):
        _slope = float(-2 * (observed - b3_base_obs - b3_steps[-1]).sum())
        b3_steps.append(b3_steps[-1] - b3_lr.value * _slope)
    return b3_base_obs, b3_steps


@app.cell
def b3_explorer(
    B3Explorer,
    FITTED,
    b3_base_obs,
    b3_lr,
    b3_steps,
    dose,
    forward,
    grid,
    mo,
    observed,
):
    _p = FITTED.copy()
    _p[6] = 0.0
    _x1, _x2, _y1, _y2, _pred = forward(_p, grid)
    b3_explorer = mo.ui.anywidget(
        B3Explorer(
            grid=grid.tolist(),
            base=_pred.tolist(),
            blue=(_p[4] * _y1).tolist(),
            orange=(_p[5] * _y2).tolist(),
            obs_x=dose.tolist(),
            obs_y=observed.tolist(),
            base_obs=b3_base_obs.tolist(),
            states=[float(v) for v in b3_steps],
            lr=b3_lr.value,
        )
    )
    b3_explorer
    return (b3_explorer,)


@app.cell
def b3_table(b3_base_obs, b3_explorer, b3_lr, b3_steps, mo, np, observed, pd):
    _i = b3_explorer.value["i"]
    _rows = []
    for _k, _b in enumerate(b3_steps[: max(_i, 1) + 1]):
        _res = observed - b3_base_obs - _b
        _slope = float(-2 * _res.sum())
        _rows.append(
            {
                "step": _k,
                "b3": round(_b, 3),
                "residuals": ", ".join(f"{v:.2f}" for v in _res),
                "SSR": round(float(np.sum(_res**2)), 3),
                "slope": round(_slope, 3),
                "step size": round(_slope * b3_lr.value, 3),
                "new b3": round(_b - _slope * b3_lr.value, 3),
            }
        )
    mo.vstack(
        [
            mo.md(f"**Gradient-descent steps up to step {_i}** (Python, numpy)"),
            mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=10),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Drag the red dot to b3 = 0, 1, 2 and 3. The SSR values are the video's **20.4, 7.8, 1.11** and **0.46**.
    2. Press **step ▶** twice. At b3 = 0 the slope is **−15.7**, the step size **−1.57**, and b3 goes to **1.57**, then **2.19**. Keep going until b3 settles at **2.61**.
    3. Set the learning rate to **0.33**: one step lands almost exactly on the minimum. With **0.4** the steps overshoot and b3 bounces from side to side.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Fancy notation and three parameters at once (Details Pt. 1)

    Now $w_3$, $w_4$ and $b_3$ are all unknown. $w_3$ and $w_4$ start at random values from a standard normal distribution (the video draws **0.36** and **0.63**); $b_3$ starts at 0.

    The fancy notation: for input $i$, the top node gets the x-axis coordinate $x_{1,i} = w_1 \cdot \text{Input}_i + b_1$ and returns $y_{1,i} = \log(1 + e^{x_{1,i}})$.
    The bottom node gives $x_{2,i}$ and $y_{2,i}$ in the same way. So $\text{Predicted}_i = w_3\, y_{1,i} + w_4\, y_{2,i} + b_3$ and

    $$\frac{d\,\text{SSR}}{d w_3} = \sum_i -2(\text{Observed}_i - \text{Predicted}_i)\cdot y_{1,i}, \qquad
    \frac{d\,\text{SSR}}{d w_4} = \sum_i -2(\text{Observed}_i - \text{Predicted}_i)\cdot y_{2,i}$$

    The derivative for $b_3$ does **not change** when more parameters are optimized at the same time.
    The video's numbers for the start: Predicted₁ = **0.72**, SSR = **1.4**, $d\text{SSR}/dw_3$ = **2.58**, and for dosage 1: $x_{1,3}$ = **1.91**, $x_{2,3}$ = **−2.96**.

    ## 3. Going bonkers with the chain rule: all 7 parameters (Details Pt. 2)

    For $w_1$ the SSR is linked through three steps: the predicted values, then $y_{1,i}$, then $x_{1,i}$:

    $$\frac{d\,\text{SSR}}{d w_1} = \sum_i \underbrace{-2(\text{Obs}_i - \text{Pred}_i)}_{d\text{SSR}/d\text{Pred}} \cdot \underbrace{w_3}_{d\text{Pred}/dy_1} \cdot \underbrace{\frac{e^{x_{1,i}}}{1 + e^{x_{1,i}}}}_{dy_1/dx_1} \cdot \underbrace{\text{Input}_i}_{dx_1/dw_1}$$

    For $b_1$ only the last factor changes: $dx_1/db_1 = 1$. $w_2$ and $b_2$ use the bottom node ($w_4$, $x_{2,i}$) in the same way.
    The video starts all four weights from a standard normal distribution and all biases at 0. Its random draws are not given, so here a seed chooses them.
    Seed 17 gives a squiggle that starts far from the data, like the video's, and ends near the video's fitted values.
    """)
    return


@app.cell
def train_ui(mo):
    train_mode = mo.ui.radio(
        options={
            "Pt. 1: only w3, w4, b3 (start 0.36, 0.63, 0)": "three",
            "Pt. 2: all 7 parameters from random weights": "all",
        },
        value="Pt. 2: all 7 parameters from random weights",
        label="what to optimize",
    )
    train_seed = mo.ui.slider(
        0, 40, step=1, value=17, label="random seed (Pt. 2)", show_value=True
    )
    train_lr = mo.ui.slider(
        steps=[0.01, 0.03, 0.1, 0.2], value=0.1, label="learning rate", show_value=True
    )
    mo.vstack([train_mode, mo.hstack([train_seed, train_lr], justify="start")])
    return train_lr, train_mode, train_seed


@app.cell
def train_run(FITTED, gradient, np, ssr, train_lr, train_mode, train_seed):
    if train_mode.value == "three":
        train_start = FITTED.copy()
        train_start[4:] = [0.36, 0.63, 0.0]
        train_mask = np.array([0, 0, 0, 0, 1, 1, 1.0])
    else:
        _w = np.random.default_rng(train_seed.value).standard_normal(4)
        train_start = np.array([_w[0], 0.0, _w[1], 0.0, _w[2], _w[3], 0.0])
        train_mask = np.ones(7)
    TRAIN_STEPS, TRAIN_EVERY = 2000, 10
    _p = train_start.copy()
    train_history = [_p.copy()]
    for _k in range(1, TRAIN_STEPS + 1):
        _p = _p - train_lr.value * gradient(_p) * train_mask
        if _k % TRAIN_EVERY == 0:
            train_history.append(_p.copy())
    train_ssr = [ssr(_q) for _q in train_history]
    return TRAIN_EVERY, train_history, train_mask, train_ssr, train_start


@app.cell
def anim_widget_class(anywidget, traitlets):
    class TrainAnimator(anywidget.AnyWidget):
        """Plays the gradient-descent frames. Left: blue, orange and green curves with the data. Right: SSR per step (log scale)."""

        _esm = r"""
    function render({ model, el }) {
      const W = 720, H = 300, PW = 380, PAD = 36, TOP = 20, PH = H - TOP - 36;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" });
      const cap = document.createElement("div"); cap.style.font = "14px sans-serif"; el.appendChild(cap);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const btn = (t, fn) => { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = fn; ctl.appendChild(b); return b; };
      const YLO = -3, YHI = 3;
      const fx = v => PAD + v * (PW - PAD - 10);
      const fy = v => TOP + (YHI - Math.max(YLO, Math.min(YHI, v))) / (YHI - YLO) * PH;
      const X0 = PW + 20;
      let timer = null, cur = model.get("i");
      const n = () => model.get("frames").length;
      const sync = () => { model.set("i", cur); model.save_changes(); };
      const slider = document.createElement("input"); slider.type = "range"; slider.min = 0; slider.style.width = "260px";
      const play = btn("▶ play", () => { if (timer) { stopPlay(); return; }
        if (cur >= n() - 1) cur = 0;
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (cur >= n() - 1) { stopPlay(); return; } cur++; draw(); }, 40); });
      const stopPlay = () => { clearInterval(timer); timer = null; play.textContent = "▶ play"; sync(); };
      btn("step ▶", () => { cur = Math.min(n() - 1, cur + 1); draw(); sync(); });
      btn("↺ reset", () => { if (timer) clearInterval(timer); timer = null; play.textContent = "▶ play"; cur = 0; draw(); sync(); });
      ctl.appendChild(slider);
      slider.oninput = () => { cur = +slider.value; draw(); };
      slider.onchange = () => sync();
      function draw() {
        const F = model.get("frames"), f = F[cur], xs = model.get("grid"), ev = model.get("every");
        slider.max = n() - 1; slider.value = cur;
        svg.innerHTML = "";
        mk("line", { x1: fx(0), x2: fx(1), y1: fy(0), y2: fy(0), stroke: "rgba(128,128,128,0.4)" });
        for (const v of [-3, -2, -1, 0, 1, 2, 3]) mk("text", { x: PAD - 6, y: fy(v) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = v;
        for (const v of [0, 0.5, 1]) mk("text", { x: fx(v), y: H - 20, "text-anchor": "middle", "font-size": 10, fill: "currentColor" }).textContent = v;
        mk("text", { x: fx(0.5), y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = "dosage";
        const line = (ys, col, w, dash) => mk("polyline", { points: xs.map((x, k) => `${fx(x)},${fy(ys[k])}`).join(" "), fill: "none", stroke: col, "stroke-width": w, "stroke-dasharray": dash || "" });
        line(f.blue, "#2E86AB", 2, "5 3"); line(f.orange, "#F18F01", 2, "5 3"); line(f.green, "#3BA55C", 3.5);
        model.get("obs_x").forEach((x, i) => mk("circle", { cx: fx(x), cy: fy(model.get("obs_y")[i]), r: 7, fill: "#888" }));
        // SSR curve, log scale
        const ss = F.map(g => Math.max(g.ssr, 1e-4)), LO = -4, HI = Math.max(1.5, Math.log10(Math.max(...ss)) + 0.2);
        const sx = k => X0 + PAD + k / (n() - 1) * (W - X0 - PAD - 10);
        const sy = v => TOP + (HI - Math.log10(v)) / (HI - LO) * PH;
        mk("polyline", { points: ss.map((v, k) => `${sx(k)},${sy(v)}`).join(" "), fill: "none", stroke: "#d6338a", "stroke-width": 2, opacity: 0.35 });
        mk("polyline", { points: ss.slice(0, cur + 1).map((v, k) => `${sx(k)},${sy(v)}`).join(" "), fill: "none", stroke: "#d6338a", "stroke-width": 3 });
        mk("circle", { cx: sx(cur), cy: sy(ss[cur]), r: 6, fill: "#e4572e" });
        for (let e = Math.ceil(LO); e <= Math.floor(HI); e++) mk("text", { x: X0 + PAD - 6, y: sy(10 ** e) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = "1e" + e;
        mk("text", { x: (X0 + W) / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = "gradient-descent step  (SSR, log scale)";
        const names = ["w1", "b1", "w2", "b2", "w3", "w4", "b3"];
        cap.innerHTML = `<b>step ${cur * ev}</b> · SSR = <b>${f.ssr.toFixed(4)}</b> · ` + names.map((nm, k) => `${nm} = ${f.p[k].toFixed(2)}`).join(", ");
      }
      model.on("change:frames", () => { cur = Math.min(cur, n() - 1); draw(); });
      model.on("change:i", () => { if (!timer) { cur = model.get("i"); draw(); } });
      draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        frames = traitlets.List(traitlets.Dict()).tag(sync=True)
        grid = traitlets.List(traitlets.Float()).tag(sync=True)
        obs_x = traitlets.List(traitlets.Float()).tag(sync=True)
        obs_y = traitlets.List(traitlets.Float()).tag(sync=True)
        every = traitlets.Int(10).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)

    return (TrainAnimator,)


@app.cell
def train_anim(
    TRAIN_EVERY,
    TrainAnimator,
    dose,
    forward,
    grid,
    mo,
    observed,
    train_history,
    train_ssr,
):
    def _frame(p, s):
        _x1, _x2, _y1, _y2, _pred = forward(p, grid)
        return {
            "p": [float(v) for v in p],
            "ssr": s,
            "blue": (p[4] * _y1).round(4).tolist(),
            "orange": (p[5] * _y2).round(4).tolist(),
            "green": _pred.round(4).tolist(),
        }

    train_anim = mo.ui.anywidget(
        TrainAnimator(
            frames=[_frame(p, s) for p, s in zip(train_history, train_ssr)],
            grid=grid.tolist(),
            obs_x=dose.tolist(),
            obs_y=observed.tolist(),
            every=TRAIN_EVERY,
        )
    )
    train_anim
    return (train_anim,)


@app.cell
def deriv_table(
    PARAMS,
    TRAIN_EVERY,
    chain_terms,
    mo,
    pd,
    train_anim,
    train_history,
    train_lr,
    train_mask,
):
    deriv_params = train_history[min(train_anim.value["i"], len(train_history) - 1)]
    _t = chain_terms(deriv_params)

    def _vec(v):
        return "—" if v is None else ", ".join(f"{x:.3f}" for x in v)

    _chain = {
        "w1": "dSSR/dPred · dPred/dy₁ · dy₁/dx₁ · dx₁/dw₁",
        "b1": "dSSR/dPred · dPred/dy₁ · dy₁/dx₁ · dx₁/db₁",
        "w2": "dSSR/dPred · dPred/dy₂ · dy₂/dx₂ · dx₂/dw₂",
        "b2": "dSSR/dPred · dPred/dy₂ · dy₂/dx₂ · dx₂/db₂",
        "w3": "dSSR/dPred · dPred/dw₃ (= y₁)",
        "w4": "dSSR/dPred · dPred/dw₄ (= y₂)",
        "b3": "dSSR/dPred · dPred/db₃ (= 1)",
    }
    _rows = []
    for _k, _name in enumerate(PARAMS):
        _r = _t[_name]
        _on = bool(train_mask[_k])
        _rows.append(
            {
                "parameter": _name,
                "value": round(float(deriv_params[_k]), 4),
                "chain rule": _chain[_name],
                "dSSR/dPred_i": _vec(_r["d_pred"]),
                "dPred/dy": _vec(_r["dpred_dy"]),
                "dy/dx": _vec(_r["dy_dx"]),
                "last factor_i": _vec(_r["last"]),
                "dSSR/dparam = Σ": round(_r["grad"], 4),
                "step size": round(_r["grad"] * train_lr.value, 4) if _on else "fixed",
                "new value": round(
                    float(deriv_params[_k]) - _r["grad"] * train_lr.value, 4
                )
                if _on
                else "fixed",
            }
        )
    mo.vstack(
        [
            mo.md(
                f"**Live derivative table at step {train_anim.value['i'] * TRAIN_EVERY}** (pause or scrub the animation to update). "
                "Each vector holds the factor for i = 1, 2, 3 (dosage 0, 0.5, 1); the product is summed over i."
            ),
            mo.ui.table(pd.DataFrame(_rows), selection=None),
        ]
    )
    return (deriv_params,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Select **Pt. 1** and press **↺ reset**. The table shows dSSR/dw₃ = **2.58** and dSSR/dPred₁ = −2(0 − 0.72) = **1.44**. Press play: three parameters fit the data well because w₁, b₁, w₂, b₂ are already optimal.
    2. Select **Pt. 2** (seed 17). The squiggle starts far from the data. In the table, notice that the rows for w₁ and b₁ share the first three factors; only the last factor (Input_i or 1) differs.
    3. Try other seeds, for example 0 or 16. Some starts get stuck with a flat squiggle (SSR ≈ 0.67, the mean 1/3 for every dosage): gradient descent finds a local minimum, not the best fit.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The same ideas in PyTorch (Intro to PyTorch, PyTorch + Lightning)

    The PyTorch videos use the **ReLU** version of the dosage network from *Neural Networks Pt. 3*:
    $w_{00} = 1.70$, $b_{00} = -0.85$, $w_{01} = -40.8$, $w_{10} = 12.6$, $b_{10} = 0.0$, $w_{11} = 2.70$ and $b_\text{final} = -16$, with a ReLU also on the output.
    The video sets `final_bias` to 0 with `requires_grad=True`. The network then predicts **17** at dosage 0.5. SGD with learning rate 0.1 trains it back; the video gets **−16.0019** after **34** epochs.

    Two details from the video:

    - `loss.backward()` **adds** the new derivative to the stored one. So the loop over the three points accumulates the full SSR gradient, and `optimizer.zero_grad()` must clear it after each `optimizer.step()`.
    - The **Lightning** version moves the loop into the framework. The model gets `configure_optimizers()` and `training_step()`, and a `Trainer` calls `zero_grad`, `backward` and `step`. Lightning's learning-rate finder (`tuner.lr_find`) tries 100 learning rates from 0.001 to 1.

    Lightning is not installed here. Its code from the video, for reading only:

    ```python
    import lightning as L
    from torch.utils.data import TensorDataset, DataLoader

    class BasicLightningTrain(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.w00 = nn.Parameter(torch.tensor(1.7), requires_grad=False)
            # ... the other weights and biases, as in BasicNN ...
            self.final_bias = nn.Parameter(torch.tensor(0.0), requires_grad=True)
            self.learning_rate = 0.01  # placeholder, set by lr_find

        def forward(self, input): ...  # same as BasicNN

        def configure_optimizers(self):
            return SGD(self.parameters(), lr=self.learning_rate)

        def training_step(self, batch, batch_idx):
            input_i, label_i = batch
            output_i = self.forward(input_i)
            return (output_i - label_i) ** 2

    dataloader = DataLoader(TensorDataset(inputs, labels))
    model = BasicLightningTrain()
    trainer = L.Trainer(max_epochs=34, accelerator="auto", devices="auto")
    lr_find_results = L.pytorch.tuner.Tuner(trainer).lr_find(
        model, train_dataloaders=dataloader, min_lr=0.001, max_lr=1.0, early_stop_threshold=None
    )
    model.learning_rate = lr_find_results.suggestion()
    trainer.fit(model, train_dataloaders=dataloader)
    ```

    The cells below do the same in **plain PyTorch**. Importing torch takes a few seconds, so the section waits for the button.
    """)
    return


@app.cell
def torch_btn_ui(mo):
    torch_btn = mo.ui.run_button(label="▶ Run the PyTorch section")
    torch_btn
    return (torch_btn,)


@app.cell
def torch_model(mo, torch_btn):
    mo.stop(not torch_btn.value, mo.md("_Press the button to import torch and train._"))
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.optim import SGD

    class BasicNN_train(nn.Module):
        def __init__(self):
            super().__init__()
            self.w00 = nn.Parameter(torch.tensor(1.7), requires_grad=False)
            self.b00 = nn.Parameter(torch.tensor(-0.85), requires_grad=False)
            self.w01 = nn.Parameter(torch.tensor(-40.8), requires_grad=False)
            self.w10 = nn.Parameter(torch.tensor(12.6), requires_grad=False)
            self.b10 = nn.Parameter(torch.tensor(0.0), requires_grad=False)
            self.w11 = nn.Parameter(torch.tensor(2.7), requires_grad=False)
            self.final_bias = nn.Parameter(torch.tensor(0.0), requires_grad=True)

        def forward(self, input):
            input_to_top_relu = input * self.w00 + self.b00
            scaled_top_relu_output = F.relu(input_to_top_relu) * self.w01
            input_to_bottom_relu = input * self.w10 + self.b10
            scaled_bottom_relu_output = F.relu(input_to_bottom_relu) * self.w11
            return F.relu(
                scaled_top_relu_output + scaled_bottom_relu_output + self.final_bias
            )

    torch_inputs = torch.tensor([0.0, 0.5, 1.0])
    torch_labels = torch.tensor([0.0, 1.0, 0.0])
    return BasicNN_train, SGD, torch, torch_inputs, torch_labels


@app.cell
def torch_train(BasicNN_train, SGD, alt, mo, pd, torch, torch_inputs, torch_labels):
    torch_model_fit = BasicNN_train()
    _before = float(torch_model_fit(torch.tensor(0.5)))
    _optimizer = SGD(torch_model_fit.parameters(), lr=0.1)
    _log = [
        {
            "epoch": 0,
            "final_bias": float(torch_model_fit.final_bias),
            "total loss": None,
        }
    ]
    _stopped = None
    for _epoch in range(100):
        _total_loss = 0.0
        for _i in range(len(torch_inputs)):
            _out = torch_model_fit(torch_inputs[_i])
            _loss = (_out - torch_labels[_i]) ** 2
            _loss.backward()  # accumulates the derivative
            _total_loss += float(_loss)
        if _total_loss < 0.0001:
            _stopped = _epoch
            break
        _optimizer.step()
        _optimizer.zero_grad()
        _log.append(
            {
                "epoch": _epoch + 1,
                "final_bias": float(torch_model_fit.final_bias),
                "total loss": _total_loss,
            }
        )
    torch_final_bias = float(torch_model_fit.final_bias)
    _doses = torch.linspace(0, 1, 101)
    with torch.no_grad():
        _curve = pd.DataFrame(
            {"dose": _doses.numpy(), "effectiveness": torch_model_fit(_doses).numpy()}
        )
    _fit = alt.Chart(_curve).mark_line(color="#3BA55C", strokeWidth=3).encode(
        x="dose:Q", y="effectiveness:Q"
    ) + alt.Chart(
        pd.DataFrame({"dose": [0, 0.5, 1], "effectiveness": [0, 1, 0]})
    ).mark_circle(size=120, color="#888", opacity=1).encode(
        x="dose:Q", y="effectiveness:Q"
    )
    _path = (
        alt.Chart(pd.DataFrame(_log))
        .mark_line(point=True, color="#e4572e")
        .encode(x="epoch:Q", y="final_bias:Q")
    )
    mo.vstack(
        [
            mo.md(
                f"Before training: output at dose 0.5 = **{_before:.2f}** (video: 17). "
                f"Training stopped after **{_stopped} epochs** with final_bias = **{torch_final_bias:.4f}** "
                f"(video: 34 epochs, −16.0019). Close to −16: **{abs(torch_final_bias + 16) < 0.05}**."
            ),
            mo.hstack(
                [
                    _path.properties(
                        width=300, height=220, title="final_bias per epoch"
                    ),
                    _fit.properties(
                        width=300, height=220, title="trained ReLU network"
                    ),
                ]
            ),
        ]
    )
    return (torch_final_bias,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does autograd agree with the chain rule?

    The next cell rebuilds the **softplus** network from sections 1–3 in torch, with the parameters at the current step of the animation above.
    It calls `ssr.backward()` and compares each `.grad` with the hand-derived chain-rule derivative from numpy.
    """)
    return


@app.cell
def torch_autograd(
    PARAMS, chain_terms, deriv_params, dose, mo, np, observed, pd, torch
):
    _p = {
        k: torch.tensor(float(v), dtype=torch.float64, requires_grad=True)
        for k, v in zip(PARAMS, deriv_params)
    }
    _x = torch.tensor(dose, dtype=torch.float64)
    _pred = (
        _p["w3"] * torch.nn.functional.softplus(_p["w1"] * _x + _p["b1"])
        + _p["w4"] * torch.nn.functional.softplus(_p["w2"] * _x + _p["b2"])
        + _p["b3"]
    )
    _ssr = torch.sum((torch.tensor(observed, dtype=torch.float64) - _pred) ** 2)
    _ssr.backward()
    _np = chain_terms(deriv_params)
    torch_grad_check = pd.DataFrame(
        {
            "parameter": PARAMS,
            "numpy chain rule": [_np[k]["grad"] for k in PARAMS],
            "torch autograd": [float(_p[k].grad) for k in PARAMS],
        }
    )
    torch_grad_check["difference"] = (
        torch_grad_check["numpy chain rule"] - torch_grad_check["torch autograd"]
    )
    torch_grads_equal = bool(
        np.allclose(
            torch_grad_check["numpy chain rule"],
            torch_grad_check["torch autograd"],
            atol=1e-10,
        )
    )
    mo.vstack(
        [
            mo.ui.table(torch_grad_check.round(12), selection=None),
            mo.md(f"All gradients equal: **{torch_grads_equal}**"),
        ]
    )
    return (torch_grads_equal,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A learning-rate finder in plain PyTorch

    Lightning's `lr_find` is a **learning-rate range test**: it takes one training step per candidate learning rate, increasing the rate exponentially from `min_lr` to `max_lr`, and records the loss.
    The suggestion is the rate where the loss falls **fastest** (the steepest negative slope of the loss curve).
    The sketch below does this with the full SSR per step. Lightning uses mini-batches and smoothing, so the number differs from the video's **0.00214**.
    """)
    return


@app.cell
def torch_lr_find(
    BasicNN_train, SGD, alt, mo, np, pd, torch, torch_inputs, torch_labels
):
    _model = BasicNN_train()
    _lrs = np.geomspace(0.001, 1.0, 100)
    _opt = SGD(_model.parameters(), lr=_lrs[0])
    _losses = []
    for _lr in _lrs:
        for _g in _opt.param_groups:
            _g["lr"] = float(_lr)
        _loss = torch.sum((_model(torch_inputs) - torch_labels) ** 2)
        _opt.zero_grad()
        _loss.backward()
        _opt.step()
        _losses.append(float(_loss))
    _slope = np.gradient(np.array(_losses), np.log10(_lrs))
    torch_suggested_lr = float(_lrs[10:][np.argmin(_slope[10:])])

    _model = BasicNN_train()
    _opt = SGD(_model.parameters(), lr=torch_suggested_lr)
    for _epoch in range(1, 1001):
        _loss = torch.sum((_model(torch_inputs) - torch_labels) ** 2)
        if float(_loss) < 0.0001:
            break
        _opt.zero_grad()
        _loss.backward()
        _opt.step()
    _chart = (
        alt.Chart(pd.DataFrame({"learning rate": _lrs, "loss": _losses}))
        .mark_line(color="#d6338a", strokeWidth=3)
        .encode(x=alt.X("learning rate:Q", scale=alt.Scale(type="log")), y="loss:Q")
        + alt.Chart(pd.DataFrame({"learning rate": [torch_suggested_lr]}))
        .mark_rule(color="#e4572e")
        .encode(x="learning rate:Q")
    ).properties(
        width="container",
        height=220,
        title="Loss during the range test (red = suggestion)",
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Suggested learning rate: **{torch_suggested_lr:.4f}**. Training from final_bias = 0 with it: "
                f"final_bias = **{float(_model.final_bias):.4f}** after **{_epoch}** epochs."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Compare the epoch log with the video: final_bias falls fast first (big residual at dosage 0.5) and then slowly. Dosages 0 and 1 add nothing, because the output ReLU is flat there (its derivative is 0).
    2. Scrub the animation in section 3 to another step, then look at the autograd table again: the numpy and torch columns change together and stay equal.
    3. Remove `optimizer.zero_grad()` mentally: the stored derivative would keep growing every epoch, so the steps would get bigger and bigger.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "Backpropagation conceptually starts with…",
            ["the first weight w1", "the last parameter, b3", "a random parameter"],
            "the last parameter, b3",
        ),
        "q2": ("dPredicted/db3 equals…", ["0", "1", "y1,i"], "1"),
        "q3": (
            "At b3 = 0 the slope is −15.7 and the learning rate is 0.1. The new b3 is…",
            ["−1.57", "1.57", "15.7"],
            "1.57",
        ),
        "q4": (
            "When w3, w4 and b3 are optimized together, dSSR/db3…",
            ["changes completely", "stays the same as before", "becomes zero"],
            "stays the same as before",
        ),
        "q5": ("dPredicted/dw3 equals…", ["w3", "y1,i", "x1,i"], "y1,i"),
        "q6": (
            "The derivative of softplus log(1 + eˣ) is…",
            ["1 / (1 + eˣ)", "eˣ / (1 + eˣ)", "log(eˣ)"],
            "eˣ / (1 + eˣ)",
        ),
        "q7": (
            "dSSR/dw1 and dSSR/db1 differ only in…",
            ["the last factor: Input_i versus 1", "the first factor", "nothing"],
            "the last factor: Input_i versus 1",
        ),
        "q8": (
            "In PyTorch, why call optimizer.zero_grad() after optimizer.step()?",
            [
                "loss.backward() adds to the stored derivatives",
                "it resets the weights",
                "it lowers the learning rate",
            ],
            "loss.backward() adds to the stored derivatives",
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

    | parameter | chain rule for dSSR/dparameter (summed over i) | video's start value |
    |---|---|---|
    | $b_3$ | $-2(\text{Obs}_i - \text{Pred}_i) \cdot 1$ | 0 → slope −15.7 → 1.57 → 2.19 → … → 2.61 |
    | $w_3$ | $-2(\text{Obs}_i - \text{Pred}_i) \cdot y_{1,i}$ | 0.36 → slope 2.58 |
    | $w_4$ | $-2(\text{Obs}_i - \text{Pred}_i) \cdot y_{2,i}$ | 0.63 |
    | $w_1$ | $-2(\text{Obs}_i - \text{Pred}_i) \cdot w_3 \cdot \frac{e^{x_{1,i}}}{1+e^{x_{1,i}}} \cdot \text{Input}_i$ | standard normal |
    | $b_1$ | $-2(\text{Obs}_i - \text{Pred}_i) \cdot w_3 \cdot \frac{e^{x_{1,i}}}{1+e^{x_{1,i}}} \cdot 1$ | 0 |
    | $w_2$, $b_2$ | same as $w_1$, $b_1$ with $w_4$ and $x_{2,i}$ | standard normal, 0 |

    | step | by hand (numpy) | PyTorch |
    |---|---|---|
    | forward pass | `forward(p, dose)` | `model(inputs)` / `forward()` |
    | derivatives | chain rule, factor by factor | `loss.backward()` (accumulates) |
    | update | `p -= lr * gradient` | `optimizer.step()`, then `optimizer.zero_grad()` |
    | learning rate | chosen by hand | chosen by hand, or `lr_find` in Lightning |
    """)
    return


if __name__ == "__main__":
    app.run()
