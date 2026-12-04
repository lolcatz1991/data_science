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
            mo.md(
                "# Reinforcement learning and RLHF: guess, get a reward, fix the derivative"
            ),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/9hbQieQh7-o" title="StatQuest: Reinforcement Learning with Neural Networks" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on three StatQuest videos by Josh Starmer:
    *Reinforcement Learning with Neural Networks: Essential Concepts* (https://youtu.be/9hbQieQh7-o),
    *Reinforcement Learning with Neural Networks: Mathematical Details* (https://youtu.be/DVGmsnxB2UQ) and
    *Reinforcement Learning with Human Feedback (RLHF), Clearly Explained!!!* (https://youtu.be/qPN_XZcJf_s).

    This is the last notebook of the series. Previous: `08_transformers.py` (the decoder-only transformer that RLHF aligns).

    StatSquatch is hungry. It can go to **Squatch's Fry Shack** or to **Norm's Fry Hut**. A tiny neural network takes the **hunger** (0 to 1)
    and outputs **P Norm**, the probability to go to Norm's. Nobody knows the correct answer in advance, so standard backpropagation cannot train it.
    **Policy gradients** can: guess that the chosen place was correct, compute the derivative, then multiply it by a **reward**.

    **Color language used throughout:** <span style="color:#2E86AB">**blue = Squatch's**</span> ·
    <span style="color:#F18F01">**orange = Norm's**</span> ·
    <span style="color:#e4572e">**red = current policy / model**</span> ·
    <span style="color:#999">**gray = previous state**</span> ·
    <span style="color:#3a9d5d">**green = positive reward**</span> ·
    <span style="color:#b5179e">**magenta = negative reward**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "squatch": "#2E86AB",
        "norm": "#F18F01",
        "model": "#e4572e",
        "ghost": "#999999",
        "good": "#3a9d5d",
        "bad": "#b5179e",
        "data": "#6c5b7b",
    }
    W_FIXED = 20.0  # reconstructed: the videos train only the bias

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def p_norm(hunger, b, w=W_FIXED):
        """Output of the network: P Norm = sigmoid(w * hunger + b)."""
        return sigmoid(w * np.asarray(hunger, float) + b)

    def dce_db(p, place):
        """Derivative of the cross entropy for the visited place with respect to the bias.

        CE Squatch = -log(1 - P Norm)  ->  dCE/db = P Norm
        CE Norm    = -log(P Norm)      ->  dCE/db = P Norm - 1
        """
        return p if place == "squatch" else p - 1.0

    def fries(hunger, place, rng, p_norm_large=0.9, p_squatch_eats=0.9):
        """Environment: Norm usually serves a large order; Squatch usually eats some fries.
        A large order is good when hungry (hunger >= 0.5), a small one when not hungry."""
        large = (
            rng.random() < p_norm_large
            if place == "norm"
            else rng.random() > p_squatch_eats
        )
        return large, (1.0 if large == (hunger >= 0.5) else -1.0)

    def train_policy(
        n, rng, lr=1.0, b0=0.0, w0=W_FIXED, train_w=False, reward_mode="normal"
    ):
        """Ordinary policy gradients, one random hunger per round. Returns the bias / weight path."""
        b, w = b0, w0
        bs, ws, rs = [b], [w], []
        for _ in range(n):
            h = rng.random()
            p = float(p_norm(h, b, w))
            place = "norm" if rng.random() < p else "squatch"
            _large, r = fries(h, place, rng)
            rs.append(r)
            if reward_mode == "flipped":
                r = -r
            elif reward_mode == "always +1":
                r = 1.0
            elif reward_mode == "×2":
                r = 2 * r
            d = dce_db(p, place)
            b -= lr * d * r
            if train_w:
                w -= lr * d * h * r
            bs.append(b)
            ws.append(w)
        return np.array(bs), np.array(ws), np.array(rs)

    return COLORS, W_FIXED, dce_db, fries, p_norm, sigmoid, train_policy


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The network and the problem

    The network has one input, one weight $w$, one bias $b$ and a sigmoid activation:

    $$x = \text{hunger} \times w + b, \qquad P_{\text{Norm}} = \frac{1}{1 + e^{-x}}, \qquad P_{\text{Squatch}} = 1 - P_{\text{Norm}}$$

    The video trains only $b$ and does not show $w$. Here $w = 20$ (reconstructed): with $b = -10$, the final bias in the video,
    $P_{\text{Norm}} = 0$ at hunger 0 and $1$ at hunger 1, as the video says.

    To choose a place, draw a random number $u$ between 0 and 1. The segment $[0, P_{\text{Squatch}})$ means Squatch's, the rest means Norm's.

    Standard backpropagation needs the ideal output for every input. Here nobody knows in advance if an order of fries is large or small.
    **The trick:** guess that the place you went to was the correct one, compute the derivative from that guess, then let a **reward** say if the guess was right.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The single step, with the video's numbers (Mathematical Details)

    Cross entropy is $-\log$ of the probability of the place you visited. The chain rule gives

    $$\frac{d\,\text{CE}}{db} = \frac{d\,\text{CE}}{dP_{\text{Norm}}} \cdot \frac{dP_{\text{Norm}}}{dx} \cdot \frac{dx}{db}$$

    with $\frac{dP_{\text{Norm}}}{dx} = \sigma(x)(1-\sigma(x)) = P_{\text{Norm}}(1 - P_{\text{Norm}})$ and $\frac{dx}{db} = 1$. So

    | went to | cross entropy | $d\,\text{CE}/dP_{\text{Norm}}$ | $d\,\text{CE}/db$ |
    |---|---|---|---|
    | Squatch's | $-\log(1 - P_{\text{Norm}})$ | $\frac{1}{1 - P_{\text{Norm}}}$ | $P_{\text{Norm}}$ |
    | Norm's | $-\log(P_{\text{Norm}})$ | $-\frac{1}{P_{\text{Norm}}}$ | $P_{\text{Norm}} - 1$ |

    Then: **updated derivative** = derivative × reward, **step size** = learning rate × updated derivative, **new bias** = old bias − step size.
    The video rounds every probability to one decimal. Switch rounding on to reproduce its numbers exactly.
    """)
    return


@app.cell
def calc_controls(mo):
    calc_b = mo.ui.number(-15.0, 15.0, step=0.1, value=0.0, label="old bias b")
    calc_h = mo.ui.slider(
        0.0, 1.0, step=0.05, value=0.0, label="hunger", show_value=True
    )
    calc_place = mo.ui.radio(
        options={"Squatch's": "squatch", "Norm's": "norm"},
        value="Squatch's",
        label="went to (= the guess)",
        inline=True,
    )
    calc_r = mo.ui.slider(
        steps=[-2.0, -1.0, 1.0, 2.0], value=1.0, label="reward", show_value=True
    )
    calc_lr = mo.ui.slider(
        steps=[0.1, 0.5, 1.0], value=1.0, label="learning rate", show_value=True
    )
    calc_round = mo.ui.switch(value=True, label="round P Norm to 1 decimal (video)")
    mo.vstack(
        [
            mo.hstack([calc_b, calc_h, calc_place], justify="start"),
            mo.hstack([calc_r, calc_lr, calc_round], justify="start"),
        ]
    )
    return calc_b, calc_h, calc_lr, calc_place, calc_r, calc_round


@app.cell
def calc_readout(
    W_FIXED,
    calc_b,
    calc_h,
    calc_lr,
    calc_place,
    calc_r,
    calc_round,
    dce_db,
    mo,
    np,
    p_norm,
):
    def one_step(b, h, place, r, lr, rounded):
        _p = float(p_norm(h, b))
        if rounded:
            _p = round(_p, 1)
        _d = dce_db(_p, place)
        _step = lr * _d * r
        _new_b = b - _step
        _new_p = float(p_norm(h, _new_b))
        return {
            "p": _p,
            "d": _d,
            "upd": _d * r,
            "step": _step,
            "new_b": _new_b,
            "new_p": round(_new_p, 1) if rounded else _new_p,
        }

    calc = one_step(
        calc_b.value,
        calc_h.value,
        calc_place.value,
        calc_r.value,
        calc_lr.value,
        calc_round.value,
    )
    # numeric check of the analytic derivative with exact (unrounded) values
    _ce = lambda b: (
        -np.log(
            p_norm(calc_h.value, b)
            if calc_place.value == "norm"
            else 1 - p_norm(calc_h.value, b)
        )
    )
    _num = float((_ce(calc_b.value + 1e-5) - _ce(calc_b.value - 1e-5)) / 2e-5)
    _exact = dce_db(float(p_norm(calc_h.value, calc_b.value)), calc_place.value)
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{calc['p']:.3g}", label="P Norm", bordered=True),
                    mo.stat(f"{calc['d']:+.3g}", label="dCE/db", bordered=True),
                    mo.stat(
                        f"{calc['upd']:+.3g}",
                        label="updated derivative",
                        bordered=True,
                    ),
                    mo.stat(f"{calc['step']:+.3g}", label="step size", bordered=True),
                    mo.stat(f"{calc['new_b']:.3g}", label="new bias", bordered=True),
                    mo.stat(f"{calc['new_p']:.3g}", label="new P Norm", bordered=True),
                ],
                widths="equal",
            ),
            mo.md(
                f"x = {calc_h.value:g} × {W_FIXED:g} + {calc_b.value:g} · "
                f"direction: the bias moves **{'left (P Norm goes down)' if calc['step'] > 0 else 'right (P Norm goes up)' if calc['step'] < 0 else 'nowhere'}** · "
                f"check without rounding: analytic dCE/db = {_exact:+.4f}, finite difference = {_num:+.4f}"
            ),
        ]
    )
    return (one_step,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Defaults = the video's first step: hunger 0, b = 0, went to Squatch's, small order, reward +1. P Norm = **0.5**, derivative **0.5**, step **0.5**, new bias **−0.5**, new P Norm **0.4**.
    2. Second step: set b = **−0.5**, went to **Norm's**, reward **−1** (a huge pile, but not hungry). Derivative **−0.6**, updated derivative **+0.6**, new bias **−1.1**, new P Norm **0.2**.
    3. Keep step 1 but set reward **−1** (Squatch gave a large order): the same derivative now moves the bias right. Set reward **2**: same direction, twice the step.
    4. Switch rounding off: the exact values are 0.378, −0.622 and −1.122. The video's story does not change.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Train the StatSquatch policy

    Each round: draw a hunger level, compute $P_{\text{Norm}}$, draw $u$ to choose a place, order fries, get a reward, and update the bias.
    The environment (reconstructed): Norm serves a **large** order 90% of the time; Squatch eats some of your fries 90% of the time, so his order is usually **small**.
    A large order is correct when hunger ≥ 0.5, a small order when hunger < 0.5.

    **Replay video** starts at b = 0 and replays the video's first two rounds (hunger 0, u = 0.2 and u = 0.9), then continues with random rounds.
    """)
    return


@app.cell
def trainer_class(anywidget, traitlets):
    class PolicyTrainer(anywidget.AnyWidget):
        """Animated policy-gradient training for P Norm = sigmoid(w * hunger + b)."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, H = 330, L = 50, R = 20, T = 20, PH = 200, BAR = 268;
      const NS = "http://www.w3.org/2000/svg";
      const C = { sq: "#2E86AB", no: "#F18F01", mo: "#e4572e", gh: "#999", good: "#3a9d5d", bad: "#b5179e" };
      const ctl = document.createElement("div"); ctl.style.marginBottom = "4px"; el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" }); el.appendChild(svg);
      const panel = document.createElement("div"); panel.style.font = "13px monospace"; panel.style.whiteSpace = "pre-wrap"; el.appendChild(panel);
      const mk = (tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; };
      const btn = (t, f) => { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = f; ctl.appendChild(b); return b; };
      const sel = (opts, label) => { const s = document.createElement("select"); s.style.marginRight = "6px";
        opts.forEach(o => { const op = document.createElement("option"); op.textContent = o; s.appendChild(op); });
        const lab = document.createElement("label"); lab.textContent = label + " "; lab.style.fontSize = "13px"; lab.appendChild(s); ctl.appendChild(lab); return s; };
      const sig = x => 1 / (1 + Math.exp(-x));
      const sx = h => L + h * (W - L - R), sy = p => T + (1 - p) * PH;
      let st, timer = null, ghost = null, last = null, script = [];
      function reset(video) {
        const trainW = model.get("train_w");
        st = { b: 0, w: trainW ? 0 : 20, n: 0, bs: [0], ws: [trainW ? 0 : 20], rs: [] };
        ghost = null; last = null;
        script = video ? [{ h: 0, u: 0.2, large: false }, { h: 0, u: 0.9, large: true }] : [];
        sync(); draw();
      }
      function sync() {
        model.set("b", st.b); model.set("w", st.w); model.set("steps", st.n);
        model.set("history", st.bs.slice(-4000)); model.set("w_history", st.ws.slice(-4000)); model.set("rewards", st.rs.slice(-4000));
        model.save_changes();
      }
      function step() {
        if (st.n % 50 === 0) ghost = { b: st.b, w: st.w };
        const s = script.shift();
        const mode = hsel.value;
        const h = s ? s.h : mode === "always 0.0" ? 0 : mode === "always 1.0" ? 1 : Math.random();
        const lr = parseFloat(lrsel.value);
        const p = sig(st.w * h + st.b);
        const u = s ? s.u : Math.random();
        const place = u < 1 - p ? "squatch" : "norm";
        const large = s ? s.large : place === "norm" ? Math.random() < 0.9 : Math.random() > 0.9;
        const r = large === (h >= 0.5) ? 1 : -1;
        const d = place === "squatch" ? p : p - 1;
        const upd = d * r, stepb = lr * upd, oldb = st.b;
        st.b -= stepb;
        if (model.get("train_w")) st.w -= lr * d * h * r;
        st.n++; st.bs.push(st.b); st.ws.push(st.w); st.rs.push(r);
        last = { h, p, u, place, large, r, d, upd, stepb, oldb };
        draw();
        if (st.n % 20 === 0 || !timer) sync();
      }
      function curve(b, w, color, width, dash) {
        const pts = []; for (let k = 0; k <= 60; k++) { const h = k / 60; pts.push(`${sx(h)},${sy(sig(w * h + b))}`); }
        mk("polyline", { points: pts.join(" "), fill: "none", stroke: color, "stroke-width": width, "stroke-dasharray": dash || "" });
      }
      function draw() {
        svg.innerHTML = "";
        mk("rect", { x: L, y: T, width: W - L - R, height: PH, fill: "rgba(128,128,128,0.06)" });
        for (let k = 0; k <= 4; k++) {
          const v = k / 4;
          mk("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), stroke: "rgba(128,128,128,0.2)" });
          mk("text", { x: L - 6, y: sy(v) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }).textContent = v;
          mk("text", { x: sx(v), y: T + PH + 15, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        }
        mk("text", { x: W - R, y: T + PH + 30, "text-anchor": "end", "font-size": 12, fill: "currentColor" }).textContent = "hunger →";
        mk("text", { x: L + 4, y: T + 12, "font-size": 12, fill: "currentColor" }).textContent = "P Norm";
        if (ghost) curve(ghost.b, ghost.w, C.gh, 2, "5 4");
        curve(st.b, st.w, C.mo, 3);
        if (last) {
          mk("line", { x1: sx(last.h), x2: sx(last.h), y1: T, y2: T + PH, stroke: last.r > 0 ? C.good : C.bad, "stroke-dasharray": "3 3" });
          mk("circle", { cx: sx(last.h), cy: sy(last.p), r: 7, fill: last.place === "norm" ? C.no : C.sq, stroke: last.r > 0 ? C.good : C.bad, "stroke-width": 3 });
          const ps = 1 - last.p, x0 = L, x1 = W - R, xm = x0 + ps * (x1 - x0);
          mk("rect", { x: x0, y: BAR, width: xm - x0, height: 18, fill: C.sq, opacity: 0.8 });
          mk("rect", { x: xm, y: BAR, width: x1 - xm, height: 18, fill: C.no, opacity: 0.8 });
          mk("text", { x: x0 + 4, y: BAR + 13, "font-size": 11, fill: "#fff" }).textContent = `P Squatch ${ps.toFixed(2)}`;
          mk("text", { x: x1 - 4, y: BAR + 13, "text-anchor": "end", "font-size": 11, fill: "#fff" }).textContent = `P Norm ${last.p.toFixed(2)}`;
          const xu = x0 + last.u * (x1 - x0);
          mk("polygon", { points: `${xu},${BAR - 2} ${xu - 6},${BAR - 12} ${xu + 6},${BAR - 12}`, fill: "currentColor" });
          mk("text", { x: xu, y: BAR + 34, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = `u = ${last.u.toFixed(2)}`;
        }
        const f = v => (v >= 0 ? "+" : "") + v.toFixed(3);
        panel.innerHTML = last ? `round ${st.n}: hunger ${last.h.toFixed(2)} → P Norm ${last.p.toFixed(3)} → went to <b style="color:${last.place === "norm" ? C.no : C.sq}">${last.place === "norm" ? "Norm's" : "Squatch's"}</b> (guess: correct)
    order: ${last.large ? "LARGE" : "small"} while ${last.h >= 0.5 ? "hungry" : "not hungry"} → reward <b style="color:${last.r > 0 ? C.good : C.bad}">${f(last.r)}</b>
    dCE/db = ${f(last.d)}   × reward = updated derivative ${f(last.upd)}   step = ${f(last.stepb)}
    bias: ${last.oldb.toFixed(3)} → <b>${st.b.toFixed(3)}</b>   weight: ${st.w.toFixed(2)}`
          : `bias ${st.b.toFixed(3)}, weight ${st.w.toFixed(2)}. Press step or play.`;
      }
      const play = btn("▶ play", () => {
        if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; sync(); return; }
        play.textContent = "⏸ pause"; timer = setInterval(step, 1000 / parseFloat(spsel.value));
      });
      btn("step", step);
      btn("↺ replay video", () => reset(true));
      btn("↺ reset (random)", () => reset(false));
      const hsel = sel(["random", "always 0.0", "always 1.0"], "hunger");
      const lrsel = sel(["1.0", "0.3", "0.1"], "learning rate");
      const spsel = sel(["5", "20", "100", "400"], "rounds/s");
      spsel.onchange = () => { if (timer) { clearInterval(timer); timer = setInterval(step, 1000 / parseFloat(spsel.value)); } };
      model.on("change:train_w", () => reset(false));
      reset(true);
      return () => clearInterval(timer);
    }
    export default { render };
    """
        b = traitlets.Float(0.0).tag(sync=True)
        w = traitlets.Float(20.0).tag(sync=True)
        steps = traitlets.Int(0).tag(sync=True)
        train_w = traitlets.Bool(False).tag(sync=True)
        history = traitlets.List(traitlets.Float()).tag(sync=True)
        w_history = traitlets.List(traitlets.Float()).tag(sync=True)
        rewards = traitlets.List(traitlets.Float()).tag(sync=True)

    return (PolicyTrainer,)


@app.cell
def trainer_w_switch(mo):
    trainer_w_switch = mo.ui.switch(
        value=False, label="also train the weight (starts at w = 0)"
    )
    trainer_w_switch
    return (trainer_w_switch,)


@app.cell
def trainer(PolicyTrainer, mo, trainer_w_switch):
    trainer = mo.ui.anywidget(PolicyTrainer(train_w=trainer_w_switch.value))
    trainer
    return (trainer,)


@app.cell
def trainer_readout(COLORS, alt, mo, np, pd, trainer):
    _bs = np.array(trainer.value["history"], float)
    _rs = np.array(trainer.value["rewards"], float)
    if len(_rs) < 2:
        _out = mo.md(
            "_Press **play**. The charts below update every 20 rounds and on pause._"
        )
    else:
        _k = min(50, len(_rs))
        _df = pd.DataFrame(
            {
                "round": np.arange(len(_bs)),
                "bias": _bs,
                "average reward (last 50)": np.r_[
                    np.nan, np.convolve(_rs, np.ones(_k) / _k, mode="full")[: len(_rs)]
                ],
            }
        )
        _b = (
            alt.Chart(_df)
            .mark_line(color=COLORS["model"])
            .encode(x="round:Q", y="bias:Q")
            + alt.Chart(pd.DataFrame({"y": [-10]}))
            .mark_rule(color=COLORS["ghost"], strokeDash=[4, 4])
            .encode(y="y:Q")
        ).properties(width=300, height=200, title="bias (gray: −10, the video's end)")
        _r = (
            alt.Chart(_df)
            .mark_line(color=COLORS["good"])
            .encode(
                x="round:Q",
                y=alt.Y("average reward (last 50):Q", scale=alt.Scale(domain=[-1, 1])),
            )
            .properties(width=300, height=200, title="running average reward")
        )
        _out = mo.hstack([_b, _r], justify="start")
    mo.vstack(
        [
            mo.md(
                f"Rounds: **{trainer.value['steps']}** · bias **{trainer.value['b']:.2f}** · weight **{trainer.value['w']:.2f}**"
            ),
            _out,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Press **step** twice after **replay video**: the panel shows 0.5 → bias −0.5, then dCE/db = −0.622, reward −1, bias −1.122 (the video's −1.1 with rounding).
    2. Press **play** at 400 rounds/s. The red curve becomes a steep S around hunger 0.5 and the bias hovers around **−10**. It never stops moving, because single rounds still give noisy rewards.
    3. Set hunger to **always 0.0**: the bias only goes down. The network learns "not hungry → Squatch's", but learns nothing about hunger 1.
    4. Switch on **also train the weight** and use learning rate **0.3**: the weight grows from 0, because the derivative for the weight is dCE/db × hunger. With learning rate 1 the policy can lock into one place before the weight grows.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Experiment: what does the reward sign do?

    The reward is the only thing that tells the update which way to go. Predict first, then run 3000 rounds with a changed reward rule. Both the weight (from 0) and the bias are trained, with learning rate 0.3 and the same random seed. (With learning rate 1, some seeds lock into one place early and never recover.)
    """)
    return


@app.cell
def sign_controls(mo):
    sign_mode = mo.ui.dropdown(
        ["normal", "flipped", "always +1", "×2"],
        value="flipped",
        label="reward rule",
    )
    sign_guess = mo.ui.radio(
        options=[
            "Norm's when hungry (correct)",
            "Norm's when NOT hungry (backwards)",
            "nearly always the same place",
        ],
        label="Prediction: after training, the policy goes to…",
    )
    sign_lock = mo.ui.run_button(label="lock in and run")
    mo.vstack([sign_mode, sign_guess, sign_lock])
    return sign_guess, sign_lock, sign_mode


@app.cell
def sign_result(
    COLORS,
    alt,
    mo,
    np,
    p_norm,
    pd,
    sign_guess,
    sign_lock,
    sign_mode,
    train_policy,
):
    mo.stop(
        not sign_lock.value,
        mo.md(
            "_Choose a reward rule and a prediction, then press **lock in and run**._"
        ),
    )
    _rows, _curves = [], []
    for _mode in ["normal", sign_mode.value]:
        _bs, _ws, _rs = train_policy(
            3000,
            np.random.default_rng(7),
            lr=0.3,
            train_w=True,
            w0=0.0,
            reward_mode=_mode,
        )
        _h = np.linspace(0, 1, 51)
        _curves.append(
            pd.DataFrame(
                {"hunger": _h, "P Norm": p_norm(_h, _bs[-1], _ws[-1]), "rule": _mode}
            )
        )
        _rows.append(
            {
                "rule": _mode,
                "final bias": round(float(_bs[-1]), 2),
                "final weight": round(float(_ws[-1]), 2),
                "average true reward (last 500)": round(float(_rs[-500:].mean()), 2),
            }
        )
    _p0, _p1 = float(_curves[1]["P Norm"].iloc[0]), float(_curves[1]["P Norm"].iloc[-1])
    if _p0 < 0.5 < _p1:
        _truth = "Norm's when hungry (correct)"
    elif _p0 > 0.5 > _p1:
        _truth = "Norm's when NOT hungry (backwards)"
    else:
        _truth = "nearly always the same place"
    _chart = (
        alt.Chart(pd.concat(_curves))
        .mark_line(strokeWidth=3)
        .encode(
            x="hunger:Q",
            y=alt.Y("P Norm:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "rule:N",
                scale=alt.Scale(range=[COLORS["ghost"], COLORS["model"]]),
            ),
        )
        .properties(
            width="container",
            height=230,
            title="P Norm after training (weight and bias)",
        )
    )
    mo.vstack(
        [
            _chart,
            mo.ui.table(pd.DataFrame(_rows), selection=None),
            mo.md(
                f"Result for **{sign_mode.value}**: {_truth}. Your prediction: {sign_guess.value or '–'} "
                f"{'✅' if sign_guess.value == _truth else '❌'}"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. **flipped**: every update points the wrong way, so the policy learns the opposite and the true reward drops to about −0.65.
    2. **always +1**: the reward carries no information. Each update makes the place you just chose more likely, so the policy drifts to one place ("rich get richer").
    3. **×2**: the same direction with double steps. Larger rewards act like a larger learning rate.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. RLHF: the same idea for a large language model

    A model is **pre-trained** to predict the next token (for example, on all of Wikipedia). It is not yet **aligned** with how people use it. Alignment has two steps:

    1. **Supervised fine-tuning (SFT):** human-written prompt/response pairs, normal backpropagation. Expensive, so the data set is small and the model overfits.
    2. **Reinforcement learning with human feedback (RLHF):** sample several responses (softmax probabilities instead of always the top token), ask people **which of two responses they prefer**, train a **reward model** on these preferences, then use the reward model as the reward in reinforcement learning.

    The reward model is a copy of the SFT model with the unembedding layer replaced by **one output**. The InstructGPT loss (OpenAI, 2022) for one comparison is

    $$\text{loss} = -\log\Big(\sigma\big(\text{reward}_{\text{better}} - \text{reward}_{\text{worse}}\big)\Big)$$

    Nobody sets target rewards. The loss is small when the better response gets a clearly larger reward. This is the **Bradley–Terry** model:
    $P(\text{A preferred to B}) = \sigma(r_A - r_B)$.

    Below, a toy version from scratch: one prompt, six sampled responses, and a reward model that is **linear in four hand-made features** (a real reward model uses the transformer instead).
    Prompt: *"What is a good YouTube channel for learning about AI?"*
    """)
    return


@app.cell
def rlhf_data(np, pd):
    FEATURES = ["names a channel", "polite", "enthusiastic", "gibberish"]
    responses = pd.DataFrame(
        [
            ("StatQuest is a good channel to learn AI.", 1, 1, 0.0, 0),
            ("StatQuest is a great channel for learning AI.", 1, 1, 0.5, 0),
            ("StatQuest is an awesome channel for learning AI.", 1, 1, 1.0, 0),
            ("YouTube is special.", 0, 0, 0.5, 0),
            ("blah blah blah blah blah", 0, 0, 0.0, 1),
            ("Figure it out yourself.", 0, -1, 0.0, 0),
        ],
        columns=["response", *FEATURES],
    )
    PHI = responses[FEATURES].to_numpy(float)
    # hidden taste of the simulated human annotator (unknown to the reward model)
    TRUE_TASTE = np.array([2.0, 1.0, 0.6, -1.5])
    true_utility = PHI @ TRUE_TASTE

    def simulate_prefs(n, rng):
        prefs = []
        for _ in range(n):
            _a, _b = rng.choice(len(PHI), 2, replace=False)
            _pa = 1 / (1 + np.exp(-(true_utility[_a] - true_utility[_b])))
            prefs.append(
                [int(_a), int(_b)] if rng.random() < _pa else [int(_b), int(_a)]
            )
        return prefs

    return FEATURES, PHI, responses, simulate_prefs, true_utility


@app.cell
def pref_class(anywidget, traitlets):
    class PreferenceCollector(anywidget.AnyWidget):
        """Show two responses; click the one you prefer. Stores [better, worse] index pairs."""

        _esm = r"""
    function render({ model, el }) {
      const box = document.createElement("div"); box.style.font = "14px sans-serif"; el.appendChild(box);
      const q = document.createElement("div"); q.style.margin = "4px 0 8px 0"; box.appendChild(q);
      const cards = document.createElement("div"); cards.style.display = "flex"; cards.style.gap = "10px"; box.appendChild(cards);
      const ctl = document.createElement("div"); ctl.style.marginTop = "8px"; box.appendChild(ctl);
      const info = document.createElement("div"); info.style.marginTop = "6px"; info.style.fontSize = "13px"; box.appendChild(info);
      let pair = null, pending = [];
      const btn = (t, f) => { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "6px"; b.onclick = f; ctl.appendChild(b); };
      function newPair() {
        const n = model.get("texts").length; let a = Math.floor(Math.random() * n), b;
        do { b = Math.floor(Math.random() * n); } while (b === a);
        pair = [a, b]; draw();
      }
      function choose(k) {
        const prefs = [...model.get("prefs"), k === 0 ? [pair[0], pair[1]] : [pair[1], pair[0]]];
        model.set("prefs", prefs); model.save_changes(); newPair();
      }
      function draw() {
        const t = model.get("texts"), prefs = model.get("prefs");
        q.innerHTML = "<b>Prompt:</b> " + model.get("prompt") + " — <i>which response do you prefer?</i>";
        cards.innerHTML = "";
        pair.forEach((idx, k) => {
          const c = document.createElement("button");
          Object.assign(c.style, { flex: "1", padding: "14px", borderRadius: "8px", border: "2px solid #6c5b7b",
            background: "rgba(108,91,123,0.08)", color: "inherit", cursor: "pointer", fontSize: "14px", textAlign: "left" });
          c.textContent = `R${idx + 1}: ${t[idx]}`; c.onclick = () => choose(k); cards.appendChild(c);
        });
        const wins = t.map(() => 0), seen = t.map(() => 0);
        prefs.forEach(([w, l]) => { wins[w]++; seen[w]++; seen[l]++; });
        info.innerHTML = `<b>${prefs.length}</b> comparisons · wins/seen: ` + t.map((_, i) => `R${i + 1} ${wins[i]}/${seen[i]}`).join(" · ");
      }
      btn("skip pair", newPair);
      btn("clear all", () => { model.set("prefs", []); model.save_changes(); draw(); });
      model.on("change:prefs", draw);
      newPair();
    }
    export default { render };
    """
        texts = traitlets.List(traitlets.Unicode()).tag(sync=True)
        prompt = traitlets.Unicode("").tag(sync=True)
        prefs = traitlets.List(traitlets.List(traitlets.Int())).tag(sync=True)

    return (PreferenceCollector,)


@app.cell
def pref_widget(PreferenceCollector, mo, np, responses, simulate_prefs):
    pref_widget = mo.ui.anywidget(
        PreferenceCollector(
            texts=responses["response"].tolist(),
            prompt="What is a good YouTube channel for learning about AI?",
            prefs=simulate_prefs(30, np.random.default_rng(3)),
        )
    )
    mo.vstack(
        [
            mo.md(
                "The list starts with **30 comparisons from a simulated annotator**. Click to add your own, or **clear all** and give only your own preferences."
            ),
            pref_widget,
        ]
    )
    return (pref_widget,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Train the reward model (gradient descent on the Bradley–Terry loss)

    $r(\text{response}) = \theta \cdot \phi(\text{response})$. For one comparison with $z = r_{\text{better}} - r_{\text{worse}}$:

    $$\text{loss} = -\log \sigma(z), \qquad \frac{\partial\,\text{loss}}{\partial \theta} = -\big(1 - \sigma(z)\big)\big(\phi_{\text{better}} - \phi_{\text{worse}}\big)$$

    A small L2 penalty keeps $\theta$ finite when the preferences have no contradictions.
    """)
    return


@app.cell
def rm_controls(mo):
    rm_iters = mo.ui.slider(
        0, 500, step=10, value=300, label="gradient descent steps", show_value=True
    )
    rm_lr = mo.ui.slider(
        steps=[0.05, 0.2, 0.5, 1.0], value=0.5, label="learning rate", show_value=True
    )
    mo.hstack([rm_iters, rm_lr], justify="start")
    return rm_iters, rm_lr


@app.cell
def reward_model(
    COLORS,
    FEATURES,
    PHI,
    alt,
    mo,
    np,
    pd,
    pref_widget,
    responses,
    rm_iters,
    rm_lr,
    sigmoid,
    true_utility,
):
    def train_reward_model(prefs, iters, lr, l2=0.01):
        theta = np.zeros(PHI.shape[1])
        losses = []
        if len(prefs) == 0:
            return theta, losses
        _p = np.asarray(prefs)
        _dphi = PHI[_p[:, 0]] - PHI[_p[:, 1]]
        for _ in range(iters):
            _z = _dphi @ theta
            losses.append(float(np.mean(-np.log(sigmoid(_z)))))
            _grad = -((1 - sigmoid(_z))[:, None] * _dphi).mean(0) + l2 * theta
            theta = theta - lr * _grad
        return theta, losses

    rm_theta, _losses = train_reward_model(
        pref_widget.value["prefs"], rm_iters.value, rm_lr.value
    )
    rm_reward = PHI @ rm_theta
    _tab = pd.DataFrame(
        {
            "response": [f"R{i + 1}: {t}" for i, t in enumerate(responses["response"])],
            "reward": rm_reward.round(2),
            "hidden human utility": true_utility.round(2),
        }
    )
    _bars = (
        alt.Chart(_tab)
        .mark_bar()
        .encode(
            x=alt.X("reward:Q"),
            y=alt.Y("response:N", sort=None, title=None),
            color=alt.condition(
                "datum.reward >= 0",
                alt.value(COLORS["good"]),
                alt.value(COLORS["bad"]),
            ),
        )
        .properties(width=330, height=200, title="reward model output")
    )
    _loss = (
        alt.Chart(pd.DataFrame({"step": np.arange(len(_losses)), "loss": _losses}))
        .mark_line(color=COLORS["model"])
        .encode(x="step:Q", y="loss:Q")
        .properties(width=220, height=200, title="mean −log σ(r_better − r_worse)")
    )
    _new = {
        "Serrano Academy is a great YouTube channel for AI. (new)": [1, 1, 0.5, 0],
        "YouTube is special. (new prompt)": [0, 0, 0.5, 0],
    }
    mo.vstack(
        [
            mo.hstack([_bars, _loss], justify="start")
            if _losses
            else mo.md("_No comparisons yet: click some preferences above._"),
            mo.md(
                "θ = "
                + ", ".join(f"{f}: **{v:+.2f}**" for f, v in zip(FEATURES, rm_theta))
                + "  \nScores for responses the humans never compared: "
                + " · ".join(
                    f"*{k}* → **{float(np.dot(v, rm_theta)):+.2f}**"
                    for k, v in _new.items()
                )
            ),
        ]
    )
    return (rm_reward,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. With the simulated comparisons, the reward ranking matches the hidden utility: R3 > R2 > R1 > R4 > R6, R5. The StatQuest responses get positive rewards and gibberish and rudeness negative ones, without any target values.
    2. **Clear all**, then always prefer *"blah blah blah"*. After about 10 clicks the reward model rewards gibberish: it learns the taste of whoever labels.
    3. The reward model also scores the new *"Serrano Academy…"* response, which no human compared. Because it learns features, it generalizes, which is the point of RLHF.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Use the reward model to train the "LLM"

    The toy policy is a softmax over the six responses with logits $\ell$, initialized from an SFT model that often says "YouTube is special."
    Each RL step samples a response, gets the reward from the reward model and applies the same policy-gradient update as for StatSquatch:

    $$\ell \leftarrow \ell - \text{lr} \cdot \underbrace{(\pi - \text{onehot}(a))}_{d\,\text{CE}/d\ell} \cdot (\text{reward} - \text{baseline})$$

    The baseline (running mean reward) only reduces noise. Optional: a KL penalty $\beta \cdot \log(\pi(a) / \pi_{\text{SFT}}(a))$ is subtracted from the reward, as in InstructGPT, so the policy does not move too far from the SFT model.
    """)
    return


@app.cell
def pol_controls(mo):
    pol_steps = mo.ui.slider(
        0, 1000, step=25, value=300, label="RL steps", show_value=True
    )
    pol_lr = mo.ui.slider(
        steps=[0.01, 0.05, 0.1, 0.3], value=0.1, label="learning rate", show_value=True
    )
    pol_beta = mo.ui.slider(
        steps=[0.0, 0.1, 0.5, 1.0, 3.0],
        value=0.0,
        label="KL penalty β",
        show_value=True,
    )
    mo.hstack([pol_steps, pol_lr, pol_beta], justify="start")
    return pol_beta, pol_lr, pol_steps


@app.cell
def policy_rl(
    COLORS,
    alt,
    mo,
    np,
    pd,
    pol_beta,
    pol_lr,
    pol_steps,
    responses,
    rm_reward,
):
    SFT_PROBS = np.array([0.20, 0.08, 0.04, 0.38, 0.15, 0.15])

    def softmax(v):
        _e = np.exp(v - v.max())
        return _e / _e.sum()

    def rlhf_policy(reward, steps, lr, beta, rng):
        logits = np.log(SFT_PROBS)
        base, path = 0.0, []
        for _t in range(steps):
            _pi = softmax(logits)
            _a = rng.choice(len(_pi), p=_pi)
            _r = reward[_a] - beta * (np.log(_pi[_a]) - np.log(SFT_PROBS[_a]))
            _onehot = np.eye(len(_pi))[_a]
            logits = logits - lr * (_pi - _onehot) * (_r - base)
            base = 0.9 * base + 0.1 * _r
            path.append(float(softmax(logits) @ reward))
        return softmax(logits), path

    rl_probs, _path = rlhf_policy(
        rm_reward,
        pol_steps.value,
        pol_lr.value,
        pol_beta.value,
        np.random.default_rng(0),
    )
    _labels = [f"R{i + 1}: {t}" for i, t in enumerate(responses["response"])]
    _df = pd.concat(
        [
            pd.DataFrame(
                {"response": _labels, "probability": SFT_PROBS, "model": "SFT"}
            ),
            pd.DataFrame(
                {"response": _labels, "probability": rl_probs, "model": "after RLHF"}
            ),
        ]
    )
    _bars = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            y=alt.Y("response:N", sort=None, title=None),
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1])),
            yOffset="model:N",
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=["SFT", "after RLHF"],
                    range=[COLORS["ghost"], COLORS["model"]],
                ),
            ),
        )
        .properties(width=330, height=240, title="probability of each response")
    )
    _line = (
        alt.Chart(
            pd.DataFrame({"step": np.arange(1, len(_path) + 1), "E[reward]": _path})
        )
        .mark_line(color=COLORS["good"])
        .encode(x="step:Q", y="E[reward]:Q")
        .properties(width=220, height=240, title="expected reward under the policy")
    )
    mo.vstack(
        [
            mo.hstack([_bars, _line], justify="start") if _path else _bars,
            mo.md(
                f"Expected reward: SFT **{float(SFT_PROBS @ rm_reward):+.2f}** → after RLHF **{float(rl_probs @ rm_reward):+.2f}**"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Move **RL steps** from 0 to 1000: probability flows from "YouTube is special." to the StatQuest responses with the highest reward.
    2. Set **β = 3**: the KL penalty keeps the policy close to the SFT model, so the shift is smaller.
    3. Train the reward model on "blah blah" preferences (above), then come back: the policy faithfully learns to say "blah blah blah". RLHF optimizes the reward model, not the truth.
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
            "Why can standard backpropagation not train the StatSquatch network?",
            [
                "the sigmoid has no derivative",
                "the ideal output values are not known in advance",
                "there is only one bias",
            ],
            "the ideal output values are not known in advance",
        ),
        "q2": (
            "Which guess does policy gradients make?",
            [
                "the place you went to was the correct one",
                "Norm's is always correct",
                "the probability is 0.5",
            ],
            "the place you went to was the correct one",
        ),
        "q3": (
            "Went to Squatch's with P Norm = 0.5. dCE/db = ?",
            ["−0.5", "0.5", "1.0"],
            "0.5",
        ),
        "q4": (
            "Went to Norm's with P Norm = 0.4, reward −1, learning rate 1, old bias −0.5. New bias?",
            ["−1.1", "0.1", "−0.9"],
            "−1.1",
        ),
        "q5": (
            "What does a negative reward do to the derivative?",
            [
                "sets it to zero",
                "flips its direction",
                "makes it smaller in the same direction",
            ],
            "flips its direction",
        ),
        "q6": (
            "In RLHF, what do humans provide?",
            [
                "target reward values",
                "which of two responses they prefer",
                "the full ideal response for every prompt",
            ],
            "which of two responses they prefer",
        ),
        "q7": (
            "The reward model loss is…",
            [
                "−log σ(reward_better − reward_worse)",
                "(reward_better − 1)²",
                "σ(reward_worse)",
            ],
            "−log σ(reward_better − reward_worse)",
        ),
        "q8": (
            "Why not just make a much larger SFT data set?",
            [
                "SFT cannot use backpropagation",
                "human-written responses are expensive; preferences are cheap",
                "SFT makes the model rude",
            ],
            "human-written responses are expensive; preferences are cheap",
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

    | step | StatSquatch (policy gradients) | RLHF for an LLM |
    |---|---|---|
    | policy | $P_{\text{Norm}} = \sigma(w \cdot \text{hunger} + b)$ | softmax over next tokens / responses |
    | action | random $u$ chooses Squatch's or Norm's | sample a response |
    | guess | the chosen place was correct | the sampled response was correct |
    | derivative | $d\,\text{CE}/db = P_{\text{Norm}}$ (Squatch) or $P_{\text{Norm}} - 1$ (Norm) | $d\,\text{CE}/d\ell = \pi - \text{onehot}$ |
    | reward | +1 / −1 from the size of the order | output of the reward model |
    | update | $b \leftarrow b - \text{lr} \cdot \text{derivative} \cdot \text{reward}$ | same, plus optional KL penalty to SFT |
    | where rewards come from | the environment | a model trained on human pairwise preferences: $-\log\sigma(r_{\text{better}} - r_{\text{worse}})$ |

    **Pipeline for an LLM:** pre-training (next token) → supervised fine-tuning (small, human-written) → reward model (human preferences) → reinforcement learning with the reward model.
    """)
    return


if __name__ == "__main__":
    app.run()
