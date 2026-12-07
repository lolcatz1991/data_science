import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import functools

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    return (
        LogisticRegression,
        PCA,
        alt,
        anywidget,
        functools,
        load_digits,
        mo,
        np,
        pd,
        traitlets,
        train_test_split,
    )


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md(r"""
    # Contrastive learning and SimCLR: learning without labels
    *An interactive companion to Deepia's **"Contrastive Learning with SimCLR | Deep Learning Animated"**.*

    *"Do we really need these labels?"* Contrastive learning says no. Teach a network that **two views of the same thing
    must land close together** in its representation space, and **different things far apart**. The loss function
    *pulls* positives together and *pushes* negatives apart. In this notebook you play the role of the optimizer: drag
    embeddings, feel the forces, and then train a real (tiny) SimCLR on handwritten digits, with no labels.
    """),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/UqJauYELn6c" title="Contrastive Learning with SimCLR" frameborder="0" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>'
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def colors(mo):
    mo.md(r"""
    ### Colour language
    | colour | meaning |
    |---|---|
    | <span style="color:#6c5b7b">**purple**</span> | the **anchor** (the image under consideration) |
    | <span style="color:#2ca02c">**green**</span> | a **positive**: the same object (another view of the same dog) |
    | <span style="color:#d62728">**red**</span> | a **negative**: a different object (the cat) |
    | <span style="color:#ff7f0e">**orange**</span> | the **margin m**, or the safety zone |
    | arrows | the force on each embedding = −gradient of the loss |
    """)
    return


@app.cell(hide_code=True)
def s1_intro(mo):
    mo.md(r"""
    ## 1 · Self-supervised learning: a pretext task made from the data itself

    | | what it needs | example |
    |---|---|---|
    | **supervised** | images **and** labels ("dog") | classifier trained on ImageNet labels |
    | **unsupervised** | images only, find patterns | K-means, t-SNE |
    | **self-supervised** | images only, but a **pretext task** with free "labels" | *"are these two crops from the same photo?"* |

    Labelling millions of images is expensive. Self-supervised learning also aims at **general-purpose representations**
    that are useful for many downstream tasks, and quick to fine-tune.

    **Contrastive learning** is a family of self-supervised methods with one intuitive rule:

    > *Two images of the same dog should be close together, even if they're taken from different angles or under different
    > lighting. The image of the cat should be farther away.*

    The next sections show three losses that enforce this rule: **contrastive loss → triplet loss → InfoNCE**.
    """)
    return


@app.cell
def embed_widget(anywidget, traitlets):
    class EmbedCanvas(anywidget.AnyWidget):
        """Draggable embeddings in a 2-D latent space. Modes: 'pair', 'triplet', 'infonce'."""

        _esm = r"""
    const NS = "http://www.w3.org/2000/svg";
    const COL = { a: "#6c5b7b", p: "#2ca02c", n: "#d62728", m: "#ff7f0e" };
    function render({ model, el }) {
      const mode = model.get("mode");
      const W = 520, H = 440, R = mode === "infonce" ? 1.35 : 3;
      const bar = document.createElement("div");
      bar.style.cssText = "display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:4px 0;font:13px system-ui,sans-serif";
      el.appendChild(bar);
      const btn = (t, fn) => { const b = document.createElement("button"); b.textContent = t; b.onclick = fn;
        b.style.cssText = "padding:3px 10px;border-radius:6px;border:1px solid #8888;background:transparent;color:inherit;cursor:pointer"; bar.appendChild(b); return b; };
      const info = document.createElement("div"); info.style.cssText = "font:14px system-ui,sans-serif;margin:4px 0;min-height:20px";
      const svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.append(info, svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const S = H / (2 * R), cx = W / 2, cy = H / 2;
      const sx = v => cx + v * S, sy = v => cy - v * S, ix = p => (p - cx) / S, iy = p => (cy - p) / S;
      const toSvg = e => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const sub = (u, v) => [u[0] - v[0], u[1] - v[1]], nrm = u => Math.hypot(u[0], u[1]), sc = (u, k) => [u[0] * k, u[1] * k];

      // Loss and per-point forces (= minus the gradient), mirrors the Python formulas.
      function physics(P) {
        const m = model.get("margin");
        if (mode === "pair") {
          const d = sub(P[0], P[1]), D = Math.max(nrm(d), 1e-9);
          if (model.get("positive")) return { L: 0.5 * D * D, F: [sc(d, -1), sc(d, 1)], txt: `positive pair · D = ${D.toFixed(2)} · L = ½D² = ${(0.5 * D * D).toFixed(3)}` };
          const h = Math.max(0, m - D);
          return { L: 0.5 * h * h, F: [sc(d, h / D), sc(d, -h / D)],
            txt: `negative pair · D = ${D.toFixed(2)} · L = ½·max(0, m − D)² = ${(0.5 * h * h).toFixed(3)}` + (h === 0 ? " → beyond the margin, no signal" : "") };
        }
        if (mode === "triplet") {
          const [a, p, n] = P, dap = sub(a, p), dan = sub(a, n);
          const dap2 = dap[0] ** 2 + dap[1] ** 2, dan2 = dan[0] ** 2 + dan[1] ** 2, L = Math.max(0, dap2 - dan2 + m);
          const zone = dan2 > dap2 + m ? "easy (L = 0, nothing to learn)" : dan2 > dap2 ? "semi-hard" : "hard (negative closer than positive!)";
          const F = L > 0 ? [sc(sub(p, n), 2), sc(dap, 2), sc(sub(n, a), 2)] : [[0, 0], [0, 0], [0, 0]];
          return { L, F, txt: `‖a−p‖² = ${dap2.toFixed(2)} · ‖a−n‖² = ${dan2.toFixed(2)} · L = ${L.toFixed(3)} · ${zone}` };
        }
        // infonce: points on the unit circle; s_k = cos similarity, softmax over positive + negatives
        const tau = model.get("tau"), a = P[0];
        const s = P.slice(1).map(q => (a[0] * q[0] + a[1] * q[1]) / tau), mx = Math.max(...s);
        const e = s.map(v => Math.exp(v - mx)), Z = e.reduce((x, y) => x + y, 0), pr = e.map(v => v / Z);
        const L = -Math.log(pr[0]);
        const th = P.map(q => Math.atan2(q[1], q[0])), g = pr.map((v, k) => (v - (k === 0 ? 1 : 0)) / tau);
        const dth = th.map(() => 0);
        g.forEach((gk, k) => { const d = Math.sin(th[0] - th[k + 1]); dth[k + 1] += gk * d; dth[0] -= gk * d; });
        const F = P.map((q, i) => sc([-q[1], q[0]], -dth[i]));
        return { L, F, pr, txt: `τ = ${tau} · p(positive) = ${pr[0].toFixed(3)} · L = −log p = ${L.toFixed(3)} · chance level = log(${pr.length}) = ${Math.log(pr.length).toFixed(2)}` };
      }
      const color = i => i === 0 ? COL.a : mode === "pair" ? (model.get("positive") ? COL.p : COL.n) : i === 1 ? COL.p : COL.n;
      const label = i => mode === "pair" ? ["x₁", "x₂"][i] : i === 0 ? "anchor" : i === 1 ? "positive" : (mode === "triplet" ? "negative" : "n" + (i - 1));
      function arrow(p, f, c) {
        const k = mode === "infonce" ? 0.12 : 0.25, q = [p[0] + f[0] * k, p[1] + f[1] * k];
        if (nrm(f) * k * S < 3) return;
        mk("line", { x1: sx(p[0]), y1: sy(p[1]), x2: sx(q[0]), y2: sy(q[1]), stroke: c, "stroke-width": 2.5, "marker-end": `url(#ah${c.slice(1)})` });
      }
      function draw() {
        svg.innerHTML = "";
        const defs = mk("defs", {});
        for (const c of Object.values(COL)) { const mrk = document.createElementNS(NS, "marker");
          for (const [k, v] of Object.entries({ id: "ah" + c.slice(1), viewBox: "0 0 10 10", refX: 5, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" })) mrk.setAttribute(k, v);
          const pa = document.createElementNS(NS, "path"); pa.setAttribute("d", "M0,0L10,5L0,10z"); pa.setAttribute("fill", c); mrk.appendChild(pa); defs.appendChild(mrk); }
        mk("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent", stroke: "#8884" });
        for (let v = -Math.floor(R); v <= R; v++) { mk("line", { x1: sx(v), x2: sx(v), y1: 0, y2: H, stroke: "#8881" }); mk("line", { x1: 0, x2: W, y1: sy(v), y2: sy(v), stroke: "#8881" }); }
        const P = model.get("points"), ph = physics(P), m = model.get("margin");
        if (mode === "pair" && !model.get("positive")) mk("circle", { cx: sx(P[0][0]), cy: sy(P[0][1]), r: m * S, fill: COL.m, "fill-opacity": 0.12, stroke: COL.m, "stroke-dasharray": "6 4" });
        if (mode === "triplet") {
          const dap2 = (P[0][0] - P[1][0]) ** 2 + (P[0][1] - P[1][1]) ** 2;
          mk("circle", { cx: sx(P[0][0]), cy: sy(P[0][1]), r: Math.sqrt(dap2 + m) * S, fill: COL.m, "fill-opacity": 0.12, stroke: COL.m, "stroke-dasharray": "6 4" });
          mk("circle", { cx: sx(P[0][0]), cy: sy(P[0][1]), r: Math.sqrt(dap2) * S, fill: COL.n, "fill-opacity": 0.08, stroke: COL.p, "stroke-dasharray": "2 3" });
        }
        if (mode === "infonce") mk("circle", { cx: sx(0), cy: sy(0), r: S, fill: "none", stroke: "#8888", "stroke-width": 1.5 });
        if (mode !== "infonce") P.slice(1).forEach(q => mk("line", { x1: sx(P[0][0]), y1: sy(P[0][1]), x2: sx(q[0]), y2: sy(q[1]), stroke: "#8886", "stroke-dasharray": "3 3" }));
        P.forEach((q, i) => {
          arrow(q, ph.F[i], color(i));
          const c = mk("circle", { cx: sx(q[0]), cy: sy(q[1]), r: i === 0 ? 11 : 9, fill: color(i), stroke: "#fff", "stroke-width": 2 });
          c.style.cursor = "grab"; c.dataset.i = i;
          let t = label(i);
          if (mode === "infonce" && i > 0) t += ` ${(100 * ph.pr[i - 1]).toFixed(0)}%`;
          const tx = mk("text", { x: sx(q[0]) + 13, y: sy(q[1]) - 9, "font-size": 12, fill: "currentColor" }); tx.textContent = t;
        });
        info.innerHTML = ph.txt;
      }
      let drag = -1, timer = null;
      const place = (i, x, y) => { const P = model.get("points").map(q => [...q]);
        if (mode === "infonce") { const r = Math.hypot(x, y) || 1; P[i] = [x / r, y / r]; } else P[i] = [Math.max(-R, Math.min(R, x)), Math.max(-R, Math.min(R, y))];
        model.set("points", P); };
      svg.addEventListener("pointerdown", e => { const i = e.target.dataset ? +e.target.dataset.i : NaN; if (Number.isNaN(i)) return; drag = i; svg.setPointerCapture(e.pointerId); });
      svg.addEventListener("pointermove", e => { if (drag < 0) return; const p = toSvg(e); place(drag, ix(p.x), iy(p.y)); });
      const stop = () => { if (drag >= 0) { drag = -1; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      // Gradient descent on the embeddings themselves: watch the loss move the points.
      function step() {
        const P = model.get("points"), ph = physics(P), lr = mode === "infonce" ? 0.08 : 0.06;
        let Q = P.map((q, i) => [q[0] + lr * ph.F[i][0], q[1] + lr * ph.F[i][1]]);
        if (mode === "infonce") Q = Q.map(q => { const r = Math.hypot(q[0], q[1]) || 1; return [q[0] / r, q[1] / r]; });
        model.set("points", Q);
      }
      const play = btn("▶ let the loss move the points", () => {
        if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ let the loss move the points"; model.save_changes(); return; }
        let n = 0; play.textContent = "⏸ stop";
        timer = setInterval(() => { step(); if (++n >= 120) { clearInterval(timer); timer = null; play.textContent = "▶ let the loss move the points"; model.save_changes(); } }, 30);
      });
      btn("one step", () => { step(); model.save_changes(); });
      btn("↺ reset", () => { model.set("points", model.get("start")); model.save_changes(); });
      if (mode === "pair") { const l = document.createElement("label"); const c = document.createElement("input"); c.type = "checkbox";
        c.checked = model.get("positive"); c.onchange = () => { model.set("positive", c.checked); model.save_changes(); }; l.append(c, " positive pair (y = 0)"); bar.appendChild(l); }
      const range = (lab, key, min, max, step) => { const w = document.createElement("label"); w.style.cssText = "display:flex;gap:4px;align-items:center";
        const r = document.createElement("input"); Object.assign(r, { type: "range", min, max, step }); r.value = model.get(key);
        const o = document.createElement("b"); o.textContent = model.get(key);
        r.oninput = () => { model.set(key, parseFloat(r.value)); o.textContent = r.value; }; r.onchange = () => model.save_changes();
        w.append(lab, r, o); bar.appendChild(w); };
      if (mode === "infonce") range("temperature τ", "tau", 0.05, 2, 0.05); else range("margin m", "margin", 0.1, mode === "pair" ? 3 : 4, 0.1);
      for (const k of ["points", "margin", "positive", "tau"]) model.on("change:" + k, draw);
      draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        mode = traitlets.Unicode("pair").tag(sync=True)
        points = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        start = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        margin = traitlets.Float(1.5).tag(sync=True)
        positive = traitlets.Bool(False).tag(sync=True)
        tau = traitlets.Float(0.5).tag(sync=True)

    return (EmbedCanvas,)


@app.cell
def losses(np):
    # Python versions of the three losses (the widgets mirror these in JS).
    def contrastive_loss(D, y, m):
        """Hadsell et al.: y = 0 positive pair, y = 1 negative pair."""
        return (1 - y) * 0.5 * D**2 + y * 0.5 * np.maximum(0, m - D) ** 2

    def triplet_loss(d_ap2, d_an2, m):
        """FaceNet: max(0, ‖a−p‖² − ‖a−n‖² + m)."""
        return np.maximum(0, d_ap2 - d_an2 + m)

    def info_nce(sims, tau):
        """sims[0] = similarity to the positive, sims[1:] = negatives. Returns (loss, softmax probabilities)."""
        z = np.asarray(sims, float) / tau
        p = np.exp(z - z.max())
        p /= p.sum()
        return -np.log(p[0]), p

    return contrastive_loss, info_nce, triplet_loss


@app.cell(hide_code=True)
def s2_intro(mo):
    mo.md(r"""
    ## 2 · "The" contrastive loss: pairs and a margin

    The loss takes a **pair** $(x_1, x_2)$, their distance $D = \lVert f(x_1) - f(x_2)\rVert$, a label $y$ and a **margin m**:

    $$
    \mathcal{L}(D, y) = (1-y)\,\tfrac12 D^2 \;+\; y\,\tfrac12 \max(0,\, m - D)^2
    $$

    * **positive pair** (y = 0): minimize the squared distance. *Pull together.*
    * **negative pair** (y = 1): *push apart*, but only until the distance reaches m. Beyond the margin the loss is
      **zero**: the points are "far enough apart".

    **Drag** the two embeddings. Tick or untick *positive pair*. Then press ▶ and let gradient descent move them.
    """)
    return


@app.cell
def s2_canvas(EmbedCanvas, mo):
    pair = mo.ui.anywidget(
        EmbedCanvas(
            mode="pair",
            points=[[-0.6, 0.2], [0.5, -0.3]],
            start=[[-0.6, 0.2], [0.5, -0.3]],
            margin=1.8,
        )
    )
    pair
    return (pair,)


@app.cell
def s2_readout(alt, contrastive_loss, mo, np, pair, pd):
    _P = np.array(pair.value["points"])
    _D = float(np.linalg.norm(_P[0] - _P[1]))
    _m = pair.value["margin"]
    _y = 0 if pair.value["positive"] else 1
    _d = np.linspace(0, 3.5, 200)
    _df = pd.concat(
        [
            pd.DataFrame(
                {"D": _d, "loss": contrastive_loss(_d, 0, _m), "pair": "positive (y=0)"}
            ),
            pd.DataFrame(
                {"D": _d, "loss": contrastive_loss(_d, 1, _m), "pair": "negative (y=1)"}
            ),
        ]
    )
    _curves = (
        alt.Chart(_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("D:Q", title="distance D"),
            y=alt.Y("loss:Q", scale=alt.Scale(domain=[0, 3], clamp=True)),
            color=alt.Color("pair:N", scale=alt.Scale(range=["#d62728", "#2ca02c"])),
        )
    )
    _now = (
        alt.Chart(
            pd.DataFrame({"D": [_D], "loss": [float(contrastive_loss(_D, _y, _m))]})
        )
        .mark_point(size=180, filled=True, color="#6c5b7b")
        .encode(x="D:Q", y="loss:Q")
    )
    _margin = (
        alt.Chart(pd.DataFrame({"D": [_m]}))
        .mark_rule(color="#ff7f0e", strokeDash=[6, 4])
        .encode(x="D:Q")
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_D:.2f}", label="distance D"),
                    mo.stat(f"{float(contrastive_loss(_D, _y, _m)):.3f}", label="loss"),
                    mo.stat(
                        "yes" if contrastive_loss(_D, _y, _m) > 1e-9 else "no",
                        label="learning signal?",
                    ),
                ]
            ),
            (_curves + _margin + _now).properties(
                width="container",
                height=200,
                title="loss as a function of distance (purple dot = your pair)",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def s2_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. With a *negative* pair, drag x₂ outside the orange circle. The loss goes to 0 and the arrows disappear.
       *"The model doesn't learn anything new from this pair."*
    2. With a *positive* pair, press ▶. The pull gets weaker as the points get closer, because the gradient of ½D² is D.
    3. Make the margin very small. Now almost every negative pair is "far enough", and the network stops learning.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s3_intro(mo):
    mo.md(r"""
    ## 3 · Triplet loss: anchor, positive, negative (FaceNet)

    Instead of pairs, use **triplets**. The negative must be farther from the anchor than the positive, **plus a safety margin**:

    $$
    \lVert f(a)-f(n)\rVert^2 \;\ge\; \lVert f(a)-f(p)\rVert^2 + m
    \quad\Rightarrow\quad
    \mathcal{L}(a,p,n) = \max\big(0,\; \lVert f(a)-f(p)\rVert^2 - \lVert f(a)-f(n)\rVert^2 + m\big)
    $$

    The **orange ring** is the safety boundary. If the negative is outside it, the loss is 0. The faint inner circle has
    radius ‖a−p‖. A negative inside it is **hard**: *"the negative is actually closer to the anchor than the positive."*
    FaceNet used this loss to cut the face-recognition error by about 30 %.
    """)
    return


@app.cell
def s3_canvas(EmbedCanvas, mo):
    _start = [[0.0, 0.0], [1.2, 0.6], [-0.4, -0.9]]
    triplet = mo.ui.anywidget(
        EmbedCanvas(mode="triplet", points=_start, start=_start, margin=1.0)
    )
    triplet
    return (triplet,)


@app.cell
def s3_readout(alt, mo, np, pd, triplet, triplet_loss):
    _a, _p, _n = np.array(triplet.value["points"])
    _m = triplet.value["margin"]
    _dap2, _dan2 = float(np.sum((_a - _p) ** 2)), float(np.sum((_a - _n) ** 2))
    _L = float(triplet_loss(_dap2, _dan2, _m))
    _zone = "easy" if _dan2 > _dap2 + _m else ("semi-hard" if _dan2 > _dap2 else "hard")
    _x = np.linspace(0, max(8, _dap2 + _m + 2), 200)
    _curve = (
        alt.Chart(pd.DataFrame({"dan2": _x, "loss": triplet_loss(_dap2, _x, _m)}))
        .mark_line(color="#d62728", strokeWidth=2.5)
        .encode(
            x=alt.X("dan2:Q", title="‖a − n‖²  (where the negative is)"),
            y=alt.Y("loss:Q", title="triplet loss"),
        )
    )
    _zones = (
        alt.Chart(
            pd.DataFrame(
                {
                    "x0": [0, _dap2, _dap2 + _m],
                    "x1": [_dap2, _dap2 + _m, _x.max()],
                    "zone": ["hard", "semi-hard", "easy"],
                }
            )
        )
        .mark_rect(opacity=0.15)
        .encode(
            x="x0:Q",
            x2="x1:Q",
            color=alt.Color(
                "zone:N",
                scale=alt.Scale(
                    domain=["hard", "semi-hard", "easy"],
                    range=["#d62728", "#ff7f0e", "#2ca02c"],
                ),
            ),
        )
    )
    _now = (
        alt.Chart(pd.DataFrame({"dan2": [_dan2], "loss": [_L]}))
        .mark_point(size=180, filled=True, color="#d62728")
        .encode(x="dan2:Q", y="loss:Q")
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_L:.3f}", label="triplet loss"),
                    mo.stat(_zone, label="this negative is"),
                    mo.stat(f"{_dap2 + _m:.2f}", label="‖a−n‖² needed for L = 0"),
                ]
            ),
            (_zones + _curve + _now).properties(
                width="container",
                height=190,
                title="loss vs position of the negative, for the current anchor and positive",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def s3_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. Drag the red negative just *outside* the orange ring. The loss is 0: *"not very useful to train the network"*.
    2. Drag it inside the faint inner circle (hard). The anchor and the positive move toward each other, and the negative is pushed away.
    3. Press ▶ from a hard configuration. When the negative crosses the ring, everything stops. The loss is
       satisfied, not minimized to "as far as possible".
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s4_intro(mo):
    mo.md(r"""
    ## 4 · Hard example mining: most negatives teach nothing

    Once a network is half-trained, most random negatives are already "easy". Their loss and gradient are **zero**.
    Here an anchor **dog** (purple) and its positive views (green) are in a 2-D latent space with 300 **cat** negatives.
    The slider makes the cats look *more like dogs* (closer in latent space).
    *"We can actually choose some cat images that resemble dogs."*
    """)
    return


@app.cell
def s4_controls(mo):
    s4_overlap = mo.ui.slider(
        0, 3, step=0.1, value=1.0, label="how dog-like are the cats?", show_value=True
    )
    s4_margin = mo.ui.slider(
        0.1, 4, step=0.1, value=1.0, label="margin m", show_value=True
    )
    mo.hstack([s4_overlap, s4_margin], justify="start")
    return s4_margin, s4_overlap


@app.cell
def s4_mining(alt, mo, np, pd, s4_margin, s4_overlap, triplet_loss):
    _rng = np.random.default_rng(3)
    _pos = _rng.normal(0, 0.35, (12, 2))
    _neg = _rng.normal(0, 0.8, (300, 2)) + np.array([4.0 - s4_overlap.value, 0.0])
    _dap2 = float(np.mean(np.sum(_pos**2, 1)))
    _dan2 = np.sum(_neg**2, 1)
    _L = triplet_loss(_dap2, _dan2, s4_margin.value)
    _zone = np.where(
        _dan2 > _dap2 + s4_margin.value,
        "easy",
        np.where(_dan2 > _dap2, "semi-hard", "hard"),
    )
    _df = pd.concat(
        [
            pd.DataFrame(
                {
                    "x": _neg[:, 0],
                    "y": _neg[:, 1],
                    "kind": [f"cat · {_z}" for _z in _zone],
                    "loss": _L,
                }
            ),
            pd.DataFrame(
                {
                    "x": _pos[:, 0],
                    "y": _pos[:, 1],
                    "kind": "dog · positive",
                    "loss": 0.0,
                }
            ),
            pd.DataFrame({"x": [0.0], "y": [0.0], "kind": "dog · anchor", "loss": 0.0}),
        ]
    )
    _dom = [
        "dog · anchor",
        "dog · positive",
        "cat · hard",
        "cat · semi-hard",
        "cat · easy",
    ]
    _chart = (
        alt.Chart(_df)
        .mark_circle(size=60, opacity=0.8)
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-2.5, 7])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-3, 3])),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=_dom,
                    range=["#6c5b7b", "#2ca02c", "#d62728", "#ff7f0e", "#bbbbbb"],
                ),
            ),
            tooltip=["kind", alt.Tooltip("loss:Q", format=".2f")],
        )
    )
    _ring = (
        alt.Chart(
            pd.DataFrame({"t": np.linspace(0, 2 * np.pi, 100)}).assign(
                x=lambda d: np.sqrt(_dap2 + s4_margin.value) * np.cos(d.t),
                y=lambda d: np.sqrt(_dap2 + s4_margin.value) * np.sin(d.t),
            )
        )
        .mark_line(color="#ff7f0e", strokeDash=[6, 4])
        .encode(x="x:Q", y="y:Q", order="t:Q")
    )
    _k = 16
    _random_signal = float(np.mean(_L))
    _hard_signal = float(np.mean(np.sort(_L)[-_k:]))
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        f"{100 * np.mean(_L > 0):.0f} %",
                        label="negatives that give any signal",
                    ),
                    mo.stat(
                        f"{_random_signal:.3f}",
                        label=f"mean loss · {_k} random negatives (expected)",
                    ),
                    mo.stat(
                        f"{_hard_signal:.3f}",
                        label=f"mean loss · {_k} hardest negatives",
                    ),
                ]
            ),
            (_chart + _ring).properties(
                width="container",
                height=300,
                title="latent space: grey cats are 'easy' and give zero gradient",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def s4_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. Set "dog-like" to 0. Almost every cat is easy, and a random batch of negatives teaches the network nearly nothing.
    2. Raise it to 2.5. Now hard negatives appear, and picking the hardest ones gives a much stronger signal than random ones.
       This is *hard example mining*.
    3. The catch: mining needs a search over many candidates at every step. InfoNCE (next) solves this differently.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s5_intro(mo):
    mo.md(r"""
    ## 5 · InfoNCE: one positive, many negatives, a softmax

    SimCLR uses **InfoNCE** (also called NT-Xent). It is written with **probabilities** instead of distances. With cosine
    similarity $s(u,v) = \frac{u\cdot v}{\lVert u\rVert\lVert v\rVert}$ and temperature τ:

    $$
    \mathcal{L} = -\log \frac{\exp\big(s(z_a, z_p)/\tau\big)}{\exp\big(s(z_a, z_p)/\tau\big) + \sum_{k} \exp\big(s(z_a, z_{n_k})/\tau\big)}
    $$

    This is a **classification problem**: *"which of these K candidates is my other view?"* The embeddings live on a
    **unit circle** (a sphere, in high dimensions), so only angles matter. Each label shows the softmax probability
    of that candidate.

    Many negatives *"lessen the need for hard example mining: we simply take a lot of negatives and hopefully some of
    them will provide some signal"*. The softmax also gives the most weight to the **closest** negatives.
    """)
    return


@app.cell
def s5_controls(mo):
    s5_nneg = mo.ui.slider(
        1, 12, step=1, value=6, label="number of negatives", show_value=True
    )
    s5_nneg
    return (s5_nneg,)


@app.cell
def s5_canvas(EmbedCanvas, mo, np, s5_nneg):
    _ang = np.r_[0.0, 0.9, np.linspace(1.8, 2 * np.pi - 0.5, s5_nneg.value)]
    _pts = [[float(np.cos(_t)), float(np.sin(_t))] for _t in _ang]
    infonce = mo.ui.anywidget(
        EmbedCanvas(mode="infonce", points=_pts, start=_pts, tau=0.5)
    )
    infonce
    return (infonce,)


@app.cell
def s5_readout(alt, info_nce, infonce, mo, np, pd):
    _P = np.array(infonce.value["points"])
    _sims = _P[1:] @ _P[0]
    _tau = infonce.value["tau"]
    _L, _p = info_nce(_sims, _tau)
    _bars = pd.DataFrame(
        {
            "candidate": ["positive"] + [f"n{_i}" for _i in range(1, len(_sims))],
            "similarity": _sims,
            "probability": _p,
            "kind": ["positive"] + ["negative"] * (len(_sims) - 1),
        }
    )
    _bar = (
        alt.Chart(_bars)
        .mark_bar()
        .encode(
            x=alt.X("candidate:N", sort=None),
            y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=["positive", "negative"], range=["#2ca02c", "#d62728"]
                ),
                legend=None,
            ),
            tooltip=[
                "candidate",
                alt.Tooltip("similarity:Q", format=".2f"),
                alt.Tooltip("probability:Q", format=".3f"),
            ],
        )
        .properties(
            width=300, height=200, title="softmax: 'which one is my other view?'"
        )
    )
    _taus = np.geomspace(0.05, 2, 80)
    _tl = pd.DataFrame({"tau": _taus, "loss": [info_nce(_sims, _t)[0] for _t in _taus]})
    _tchart = (
        alt.Chart(_tl)
        .mark_line(color="#6c5b7b", strokeWidth=2.5)
        .encode(
            x=alt.X("tau:Q", scale=alt.Scale(type="log"), title="temperature τ"),
            y="loss:Q",
        )
        + alt.Chart(pd.DataFrame({"y": [np.log(len(_sims))]}))
        .mark_rule(strokeDash=[4, 4], color="#999")
        .encode(y="y:Q")
        + alt.Chart(pd.DataFrame({"tau": [_tau], "loss": [_L]}))
        .mark_point(filled=True, size=150, color="#6c5b7b")
        .encode(x="tau:Q", y="loss:Q")
    ).properties(
        width=300, height=200, title="loss vs τ for this configuration (dashed: chance)"
    )
    _neg_w = _p[1:] / max(_p[1:].sum(), 1e-12)
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_L:.3f}", label="InfoNCE loss"),
                    mo.stat(f"{np.log(len(_sims)):.2f}", label="chance level log(K)"),
                    mo.stat(
                        f"{100 * _neg_w.max():.0f} %" if len(_neg_w) else "–",
                        label="share of the push that goes to the hardest negative",
                    ),
                ]
            ),
            alt.hconcat(_bar, _tchart),
        ]
    )
    return


@app.cell(hide_code=True)
def s5_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. Drag one negative right next to the anchor. Its bar grows and it gets the biggest push. This is built-in
       *soft* hard-example mining.
    2. Lower τ to 0.1. The softmax gets sharp and nearly all the force goes to the hardest negative. Raise τ to 2 and all
       negatives are pushed about equally.
    3. Add negatives with the slider. The chance-level loss log(K) rises. More negatives = a harder classification
       task = more signal. This is why SimCLR wants **huge batches**.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s6_intro(mo):
    mo.md(r"""
    ## 6 · SimCLR: positives from data augmentation, negatives from the batch

    SimCLR (*A Simple Framework for Contrastive Learning*, Chen, Kornblith, Norouzi & **Hinton**, 2020):

    1. Take a batch of N images. Make **two random augmentations** of each (random crop + colour distortion). The two
       views of the same image are the **positive pair**.
    2. The other 2N − 2 views in the batch are the **negatives**. No labels are needed anywhere.
    3. Encoder f(·) → representation **h**, projection head g(·) → **z**, then InfoNCE on z (NT-Xent). After training,
       keep **h** for downstream tasks.

    Below, the same recipe is applied to 8×8 handwritten digits, with a small numpy network. "Crop" becomes a random
    1-pixel shift, and "colour distortion" becomes random contrast, noise and pixel dropout.
    """)
    return


@app.cell
def s6_data(load_digits, np, train_test_split):
    _X, _y = load_digits(return_X_y=True)
    digits_X_tr, digits_X_te, digits_y_tr, digits_y_te = train_test_split(
        _X / 16.0, _y, test_size=0.3, random_state=0, stratify=_y
    )

    def augment(B, rng):
        """SimCLR-style augmentation for 8×8 digits: random 'crop' (shift), contrast, noise, pixel dropout."""
        _imgs = B.reshape(-1, 8, 8)
        _pad = np.pad(_imgs, ((0, 0), (1, 1), (1, 1)))
        _out = np.empty_like(_imgs)
        for _i in range(len(_imgs)):
            _dx, _dy = rng.integers(0, 3, 2)
            _out[_i] = _pad[_i, _dy : _dy + 8, _dx : _dx + 8]
        _out = _out * rng.uniform(0.6, 1.4, (len(_imgs), 1, 1))
        _out = _out + rng.normal(0, 0.1, _out.shape)
        _out = _out * (rng.random(_out.shape) > 0.1)
        return _out.reshape(len(B), 64)

    def digit_svg(v, size=56):
        """Render one 8×8 image as a small inline SVG."""
        _c = size / 8
        _cells = "".join(
            f'<rect x="{_j * _c}" y="{_i * _c}" width="{_c}" height="{_c}" fill="rgba(108,91,123,{min(max(v[_i * 8 + _j], 0), 1):.2f})"/>'
            for _i in range(8)
            for _j in range(8)
        )
        return f'<svg width="{size}" height="{size}" style="border:1px solid #8885;border-radius:4px">{_cells}</svg>'

    return augment, digit_svg, digits_X_te, digits_X_tr, digits_y_te, digits_y_tr


@app.cell
def s6_reroll(mo):
    s6_reroll = mo.ui.button(
        value=0, on_click=lambda v: v + 1, label="🎲 new augmentations"
    )
    s6_reroll
    return (s6_reroll,)


@app.cell
def s6_gallery(augment, digit_svg, digits_X_tr, mo, np, s6_reroll):
    _rng = np.random.default_rng(s6_reroll.value)
    _B = digits_X_tr[_rng.choice(len(digits_X_tr), 5, replace=False)]
    _v1, _v2 = augment(_B, _rng), augment(_B, _rng)
    _rows = "".join(
        f"<tr><td>{digit_svg(_B[_i])}</td><td style='padding-left:18px'>{digit_svg(_v1[_i])}</td><td>{digit_svg(_v2[_i])}</td></tr>"
        for _i in range(5)
    )
    mo.Html(
        "<table style='border-collapse:separate;border-spacing:6px'><tr><th>original</th><th style='padding-left:18px'>view 1</th><th>view 2</th></tr>"
        + _rows
        + "</table><p style='font-size:13px'>Each row = one <b style='color:#2ca02c'>positive pair</b> (view 1, view 2). "
        "Any view from a <i>different</i> row is a <b style='color:#d62728'>negative</b>.</p>"
    )
    return


@app.cell
def simclr_core(augment, digits_X_tr, functools, np):
    # A tiny SimCLR in numpy: encoder f (64 → 128, ReLU) = representation h, projection head g (128 → 32) = z.
    def simclr_init(rng, hid=128, out=32):
        return {
            "W1": rng.normal(0, np.sqrt(2 / 64), (64, hid)),
            "b1": np.zeros(hid),
            "W2": rng.normal(0, np.sqrt(1 / hid), (hid, out)),
        }

    def simclr_forward(p, X):
        _a = X @ p["W1"] + p["b1"]
        _h = np.maximum(_a, 0)
        _u = _h @ p["W2"]
        _n = np.linalg.norm(_u, axis=1, keepdims=True)
        return _a, _h, _u, _n, _u / _n

    def nt_xent(p, V, tau):
        """InfoNCE over 2N views: view i's positive is view i ± N. Returns the loss and analytic gradients."""
        _a, _h, _u, _n, _z = simclr_forward(p, V)
        _M = len(V)
        _S = _z @ _z.T / tau
        np.fill_diagonal(_S, -np.inf)
        _pos = np.r_[np.arange(_M // 2, _M), np.arange(_M // 2)]
        _E = np.exp(_S - _S.max(1, keepdims=True))
        _P = _E / _E.sum(1, keepdims=True)
        _loss = float(np.mean(-np.log(_P[np.arange(_M), _pos])))
        _G = _P.copy()
        _G[np.arange(_M), _pos] -= 1
        _G /= _M
        _dz = (_G + _G.T) @ _z / tau
        _du = (_dz - _z * (_z * _dz).sum(1, keepdims=True)) / _n
        _dh = _du @ p["W2"].T
        _da = _dh * (_a > 0)
        return _loss, {"W2": _h.T @ _du, "W1": V.T @ _da, "b1": _da.sum(0)}

    @functools.lru_cache(maxsize=16)
    def train_simclr(batch, steps, tau, seed=0, lr=3e-3):
        """Adam on NT-Xent. Uses only the images, never the labels."""
        _rng = np.random.default_rng(seed)
        _p = simclr_init(_rng)
        _m = {_k: np.zeros_like(_v) for _k, _v in _p.items()}
        _s = {_k: np.zeros_like(_v) for _k, _v in _p.items()}
        _hist = []
        for _t in range(1, steps + 1):
            _B = digits_X_tr[_rng.choice(len(digits_X_tr), batch, replace=False)]
            _loss, _g = nt_xent(
                _p, np.vstack([augment(_B, _rng), augment(_B, _rng)]), tau
            )
            _hist.append(_loss)
            for _k in _p:
                _m[_k] = 0.9 * _m[_k] + 0.1 * _g[_k]
                _s[_k] = 0.999 * _s[_k] + 0.001 * _g[_k] ** 2
                _p[_k] = _p[_k] - lr * (_m[_k] / (1 - 0.9**_t)) / (
                    np.sqrt(_s[_k] / (1 - 0.999**_t)) + 1e-8
                )
        return _p, np.array(_hist)

    return nt_xent, simclr_forward, simclr_init, train_simclr


@app.cell(hide_code=True)
def s6_train_intro(mo):
    mo.md(r"""
    ### Train it

    Choose a batch size, a number of steps and τ, then press **Train**. Defaults train in about 2 seconds. The labels are
    used **only afterwards** for evaluation:

    * **pretext accuracy**: for 300 test images, is the nearest neighbour of view 1 its own view 2? (the task the network trained on)
    * **linear probe**: logistic regression on **h** with only **5 % of the labels**, tested on clean *and* on augmented
      test images. The baselines are raw pixels and the *same* network with random weights.
    """)
    return


@app.cell
def s6_form(mo):
    s6_form = mo.ui.dictionary(
        {
            "batch": mo.ui.dropdown(
                ["16", "64", "256"], value="64", label="batch size N"
            ),
            "steps": mo.ui.slider(
                100, 2000, step=100, value=800, label="steps", show_value=True
            ),
            "tau": mo.ui.dropdown(
                ["0.1", "0.2", "0.5", "1.0"], value="0.2", label="temperature τ"
            ),
        }
    ).form(submit_button_label="🏋️ Train SimCLR")
    s6_form
    return (s6_form,)


@app.cell
def s6_train(
    LogisticRegression,
    augment,
    digits_X_te,
    digits_X_tr,
    digits_y_te,
    digits_y_tr,
    mo,
    np,
    s6_form,
    simclr_forward,
    simclr_init,
    train_simclr,
):
    s6_cfg = s6_form.value or {"batch": "64", "steps": 800, "tau": "0.2"}
    with mo.status.spinner(title="training SimCLR (no labels)…"):
        s6_params, s6_hist = train_simclr(
            int(s6_cfg["batch"]), int(s6_cfg["steps"]), float(s6_cfg["tau"])
        )
    s6_random = simclr_init(np.random.default_rng(0))

    _rng = np.random.default_rng(5)
    _X_te_aug = augment(digits_X_te, _rng)
    _idx = np.random.default_rng(0).choice(
        len(digits_X_tr), int(0.05 * len(digits_X_tr)), replace=False
    )

    def _probe(feat):
        _clf = LogisticRegression(max_iter=3000).fit(
            feat(digits_X_tr[_idx]), digits_y_tr[_idx]
        )
        return _clf.score(feat(digits_X_te), digits_y_te), _clf.score(
            feat(_X_te_aug), digits_y_te
        )

    def _pretext(p):
        _r = np.random.default_rng(9)
        _B = digits_X_te[:300]
        _z1, _z2 = (
            simclr_forward(p, augment(_B, _r))[4],
            simclr_forward(p, augment(_B, _r))[4],
        )
        return float(np.mean(np.argmax(_z1 @ _z2.T, 1) == np.arange(len(_B))))

    s6_results = {
        "raw pixels": (*_probe(lambda X: X), float("nan")),
        "random encoder": (
            *_probe(lambda X: simclr_forward(s6_random, X)[1]),
            _pretext(s6_random),
        ),
        "SimCLR encoder": (
            *_probe(lambda X: simclr_forward(s6_params, X)[1]),
            _pretext(s6_params),
        ),
    }
    return s6_cfg, s6_hist, s6_params, s6_random, s6_results


@app.cell
def s6_report(
    PCA,
    alt,
    digits_X_te,
    digits_y_te,
    mo,
    np,
    pd,
    s6_cfg,
    s6_hist,
    s6_params,
    s6_random,
    s6_results,
    simclr_forward,
):
    _N = int(s6_cfg["batch"])
    _loss = pd.DataFrame(
        {
            "step": np.arange(1, len(s6_hist) + 1),
            "loss": pd.Series(s6_hist).rolling(20, min_periods=1).mean(),
        }
    )
    _lchart = (
        alt.Chart(_loss)
        .mark_line(color="#6c5b7b")
        .encode(x="step:Q", y=alt.Y("loss:Q", title="NT-Xent loss (smoothed)"))
        + alt.Chart(pd.DataFrame({"y": [np.log(2 * _N - 1)]}))
        .mark_rule(strokeDash=[4, 4], color="#999")
        .encode(y="y:Q")
    ).properties(
        width="container",
        height=170,
        title=f"training loss · dashed = chance level log(2N−1) = {np.log(2 * _N - 1):.2f}",
    )
    _table = pd.DataFrame(
        [
            (
                k,
                f"{100 * v[0]:.1f} %",
                f"{100 * v[1]:.1f} %",
                "–" if np.isnan(v[2]) else f"{100 * v[2]:.1f} %",
            )
            for k, v in s6_results.items()
        ],
        columns=[
            "features",
            "probe · clean test",
            "probe · augmented test",
            "pretext accuracy",
        ],
    )

    def _pca(p, name):
        _xy = PCA(2, random_state=0).fit_transform(simclr_forward(p, digits_X_te)[1])
        return (
            alt.Chart(
                pd.DataFrame(
                    {
                        "pc1": _xy[:, 0],
                        "pc2": _xy[:, 1],
                        "digit": digits_y_te.astype(str),
                    }
                )
            )
            .mark_text(fontSize=11, fontWeight="bold")
            .encode(
                x="pc1:Q",
                y="pc2:Q",
                text="digit:N",
                color=alt.Color(
                    "digit:N", scale=alt.Scale(scheme="category10"), legend=None
                ),
            )
            .properties(width=300, height=260, title=name)
        )

    mo.vstack(
        [
            _lchart,
            mo.ui.table(_table, selection=None, show_column_summaries=False),
            alt.hconcat(
                _pca(s6_random, "random encoder: h, PCA"),
                _pca(s6_params, "SimCLR encoder: h, PCA"),
            ),
            mo.md(
                "_The digits colour the PCA plots only for display. Training never saw a label._"
            ),
        ]
    )
    return


@app.cell
def s6_simmat(alt, augment, digits_X_te, mo, np, pd, s6_params, simclr_forward):
    _r = np.random.default_rng(2)
    _B = digits_X_te[:8]
    _Z = simclr_forward(s6_params, np.vstack([augment(_B, _r), augment(_B, _r)]))[4]
    _S = _Z @ _Z.T
    _names = [f"{_i % 8}{'ab'[_i // 8]}" for _i in range(16)]
    _df = pd.DataFrame(
        [
            (_names[_i], _names[_j], _S[_i, _j], (_j - _i) % 16 == 8, _i == _j)
            for _i in range(16)
            for _j in range(16)
        ],
        columns=["view i", "view j", "cosine similarity", "positive", "self"],
    )
    _df.loc[_df["self"], "cosine similarity"] = np.nan
    _heat = (
        alt.Chart(_df)
        .mark_rect()
        .encode(
            x=alt.X("view j:N", sort=_names),
            y=alt.Y("view i:N", sort=_names),
            color=alt.Color(
                "cosine similarity:Q",
                scale=alt.Scale(scheme="redyellowgreen", domain=[-1, 1]),
            ),
            tooltip=[
                "view i",
                "view j",
                alt.Tooltip("cosine similarity:Q", format=".2f"),
            ],
        )
    )
    _pos = (
        alt.Chart(_df[_df["positive"]])
        .mark_rect(fill=None, stroke="#2ca02c", strokeWidth=3)
        .encode(x=alt.X("view j:N", sort=_names), y=alt.Y("view i:N", sort=_names))
    )
    mo.vstack(
        [
            mo.md(
                "### The batch as SimCLR sees it\nBatch of N = 8 images → 16 views (`3a`, `3b` = two views of image 3). Each row is one InfoNCE problem: "
                "**one positive (green box), 14 negatives**. A trained model makes the boxes the greenest cells in their row."
            ),
            (_heat + _pos).properties(width=380, height=380),
        ]
    )
    return


@app.cell(hide_code=True)
def s6_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. Compare *augmented test* accuracy. Raw pixels collapse when an image moves by one pixel. SimCLR's **h** has learned
       to ignore the augmentations, because that is exactly what the loss asked for.
    2. Train with N = 16, then N = 256 (slower, roughly 15–30 s for 800 steps). The chance-level loss log(2N−1) rises with N.
       In the paper, going from 256 to 2048 gave about +3 % ImageNet top-1. On a dataset this small, expect a much smaller effect.
    3. Try τ = 1.0 vs τ = 0.1. In the SimCLR paper the temperature matters a lot.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s6_paper(mo):
    mo.md(r"""
    ### What SimCLR achieved (from the video)
    | | result |
    |---|---|
    | ImageNet linear evaluation, **no labels** in pre-training | **76 %** top-1, close to a supervised ResNet-50 |
    | Fine-tuned on **1 % of the labels** | **86 %** top-5, better than AlexNet trained with 100× more labels |
    | Batch size 2048 vs 256 | about **+3 %** top-1, and faster convergence |
    | Catch | batches of 4096–8192 are needed, so scaling is hard. BYOL removes the negatives altogether. |
    """)
    return


@app.cell(hide_code=True)
def quiz_intro(mo):
    mo.md(r"""
    ## 📝 Quiz
    """)
    return


@app.cell
def quiz(mo):
    QUIZ = [
        (
            "In the contrastive loss, a negative pair already farther apart than m contributes …",
            [
                "a large push",
                "zero loss and zero gradient",
                "a pull together",
                "a loss of m",
            ],
            "zero loss and zero gradient",
        ),
        (
            "In the triplet loss, a 'hard' negative is one where …",
            [
                "‖a−n‖ > ‖a−p‖ + m",
                "the negative is closer to the anchor than the positive",
                "the positive is identical to the anchor",
                "the margin is 0",
            ],
            "the negative is closer to the anchor than the positive",
        ),
        (
            "Where does SimCLR get its positive pairs?",
            [
                "from human labels",
                "two random augmentations of the same image",
                "nearest neighbours in pixel space",
                "images with the same class",
            ],
            "two random augmentations of the same image",
        ),
        (
            "Why does SimCLR need very large batches?",
            [
                "to fit on more GPUs",
                "the negatives come from the batch, so more batch = more negatives",
                "batch norm needs it",
                "to reduce the learning rate",
            ],
            "the negatives come from the batch, so more batch = more negatives",
        ),
        (
            "Lowering the temperature τ in InfoNCE makes the push …",
            [
                "spread evenly over all negatives",
                "focus on the hardest negatives",
                "disappear",
                "act on the positive only",
            ],
            "focus on the hardest negatives",
        ),
    ]
    quiz_answers = mo.ui.dictionary(
        {
            str(_i): mo.ui.dropdown(_o, label=f"**Q{_i + 1}.** {_q}")
            for _i, (_q, _o, _a) in enumerate(QUIZ)
        }
    )
    quiz_reveal = mo.ui.switch(label="check my answers")
    mo.vstack([*[quiz_answers[str(_i)] for _i in range(len(QUIZ))], quiz_reveal])
    return QUIZ, quiz_answers, quiz_reveal


@app.cell
def quiz_check(QUIZ, mo, quiz_answers, quiz_reveal):
    mo.stop(not quiz_reveal.value)
    _lines, _score = [], 0
    for _i, (_q, _o, _a) in enumerate(QUIZ):
        _ok = quiz_answers.value[str(_i)] == _a
        _score += _ok
        _lines.append(f"- Q{_i + 1}: {'✅' if _ok else '❌ answer: *' + _a + '*'}")
    mo.md(f"### Score: {_score} / {len(QUIZ)}\n" + "\n".join(_lines))
    return


@app.cell(hide_code=True)
def recap(mo):
    mo.md(r"""
    ## Recap

    | idea | in one line | where you touched it |
    |---|---|---|
    | Self-supervised learning | a pretext task made from the data itself gives free labels | §1 |
    | Contrastive loss | pull positive pairs together (½D²); push negatives apart until the margin m | §2 canvas |
    | Triplet loss | ‖a−n‖² must beat ‖a−p‖² by m; zero loss once it does | §3 canvas |
    | Hard example mining | most negatives are easy and give zero gradient; seek the hard ones | §4 |
    | InfoNCE / NT-Xent | softmax over 1 positive + many negatives; τ controls focus on hard negatives | §5 circle |
    | SimCLR | augmentations make the positives, the batch makes the negatives; keep h, discard the head | §6 training |
    | The catch | needs very large batches → BYOL (next video) drops the negatives | §6 |
    """)
    return


if __name__ == "__main__":
    app.run()
