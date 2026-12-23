// Replay recorded TorchEBM states. One-step generators have no intermediate states.
(function () {
  const assets = new URL("../assets/generation/", document.currentScript.src);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const intro = 550, duration = 4000, end = intro + duration;

  async function load(name, signal) {
    const response = await fetch(new URL(name + ".bin", assets), { signal });
    if (!response.ok) throw new Error("Missing recording");
    const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
    const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    const newline = bytes.indexOf(10);
    const data = JSON.parse(new TextDecoder().decode(bytes.subarray(0, newline)));
    const xy = new Int16Array(bytes.buffer.slice(newline + 1));
    if (name === "targets") return { names: data, xy };
    const stride = data.count * 2;
    let offset = stride;
    for (const method of Object.values(data.methods)) {
      method.start = offset;
      offset += stride * method.calls;
    }
    if (offset !== xy.length) throw new Error("Incomplete recording");
    for (let i = stride; i < xy.length; i++) xy[i] += xy[i - stride];
    return { ...data, xy, stride, steps: Math.max(...Object.values(data.methods).map(m => m.calls)) };
  }

  function panel(card, data) {
    const canvas = card.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    const tag = card.querySelector(".generation-tag");
    const { xy, stride } = data;
    const { start: offset, calls, target } = data.methods[card.dataset.method];
    const size = canvas.width, mid = size / 2;
    const dot = document.createElement("canvas");
    dot.width = dot.height = 6;
    const brush = dot.getContext("2d");
    brush.arc(3, 3, 2.6, 0, Math.PI * 2);
    brush.fillStyle = getComputedStyle(canvas).color;
    brush.fill();
    const unit = mid / (2.55 * data.scale);
    const face = target === "logo" ? data.faceSize : 0;
    let lastStep;

    function frame(n) {
      return n ? offset + (n - 1) * stride : 0;
    }

    return function draw(step, targets) {
      const current = calls === 1 ? Math.floor(Math.min(1, step)) : Math.min(calls, step);
      const key = targets ? -1 : current;
      if (key === lastStep) return;
      lastStep = key;
      const n = Math.floor(current), mix = current - n;
      const label = (n === calls ? "" : n + " / ") + calls + " NFE";
      const text = targets ? "Target" : label;
      if (tag.textContent !== text) tag.textContent = text;
      const points = targets ? targets.xy : xy;
      const start = targets ? targets.names.indexOf(target) * stride : frame(n);
      const next = !targets && mix ? frame(n + 1) : start;
      const contrast = targets ? 1 : Math.min(1, current / calls * 2);
      ctx.clearRect(0, 0, size, size);
      ctx.globalAlpha = face ? .62 : .75;
      for (let i = 0; i < stride; i += 2) {
        if (face && i === 2 * face) ctx.globalAlpha = .62 + .38 * contrast;
        if (face && i === 4 * face) ctx.globalAlpha = .62 - .33 * contrast;
        if (face && i === 6 * face) ctx.globalAlpha = .85;
        const radius = face && i >= 6 * face ? 2.5 : 3;
        const x = points[start + i] * (1 - mix) + points[next + i] * mix;
        const y = points[start + i + 1] * (1 - mix) + points[next + i + 1] * mix;
        ctx.drawImage(dot, mid + unit * x - radius, mid - unit * y - radius, radius * 2, radius * 2);
      }
    };
  }

  function mount(root) {
    const controls = root.querySelector(".generation-controls");
    const slider = root.querySelector("input");
    const toggle = root.querySelector("[data-toggle]");
    const reveal = root.querySelector("[data-target]");
    const status = root.querySelector('[role="status"]');
    const request = new AbortController();
    const { signal } = request;
    let panels, steps, targets, animation, lastTime;
    let playing = !reduced.matches, visible = false, elapsed = 0, showingTarget = false;

    function draw() {
      const progress = Math.min(1, Math.max(0, (elapsed - intro) / duration));
      const step = progress * steps;
      slider.valueAsNumber = step;
      slider.style.setProperty("--progress", progress * 100 + "%");
      slider.setAttribute("aria-valuetext", Math.floor(step) + " of " + steps + " function evaluations");
      for (const render of panels) render(step, showingTarget && targets);
    }

    function tick(time) {
      elapsed += Math.min(80, time - (lastTime ?? time));
      lastTime = time;
      draw();
      if (elapsed >= end) play(false);
      else animation = requestAnimationFrame(tick);
    }

    function play(value) {
      playing = value;
      toggle.setAttribute("aria-label", value && !showingTarget ? "Pause" : "Play");
      cancelAnimationFrame(animation);
      lastTime = null;
      if (playing && visible && panels && !showingTarget) {
        animation = requestAnimationFrame(tick);
      }
    }

    function showTarget(value) {
      showingTarget = value;
      reveal.setAttribute("aria-pressed", String(value));
      reveal.textContent = value ? "Show model" : "Show target";
      draw();
      play(playing);
    }

    async function changeTarget() {
      if (!targets) {
        reveal.disabled = true;
        status.textContent = "";
        try {
          targets = await load("targets", signal);
          if (signal.aborted) return;
        } catch {
          if (!signal.aborted) status.textContent = "Couldn’t load the target samples. Try again.";
          return;
        } finally {
          reveal.disabled = false;
        }
      }
      showTarget(!showingTarget);
    }

    async function start() {
      try {
        const data = await load("showcase", signal);
        if (signal.aborted) return;
        steps = data.steps;
        slider.max = steps;
        panels = Array.from(root.querySelectorAll(".generation-card"), card => panel(card, data));
        elapsed = playing ? 0 : end;
        draw();
        root.classList.add("is-ready");
        controls.hidden = false;
        play(playing);
      } catch {
        if (!signal.aborted) status.textContent = "Couldn’t load the animation. Try again later.";
      }
    }

    function replay() {
      elapsed = 0;
      playing = true;
      showTarget(false);
    }
    toggle.onclick = () => {
      if (showingTarget) return replay();
      if (!playing && elapsed >= end) elapsed = 0;
      play(!playing);
    };
    root.querySelector("[data-replay]").onclick = replay;
    function seek(step) {
      play(false);
      elapsed = intro + duration * Math.max(0, Math.min(step, steps)) / steps;
      if (showingTarget) showTarget(false);
      else draw();
    }
    slider.oninput = () => seek(slider.valueAsNumber);
    slider.onkeydown = event => {
      const step = slider.valueAsNumber;
      if (event.key === "ArrowRight" || event.key === "ArrowUp") seek(Math.floor(step) + 1);
      else if (event.key === "ArrowLeft" || event.key === "ArrowDown") seek(Math.ceil(step) - 1);
      else return;
      event.preventDefault();
    };
    reveal.onclick = changeTarget;

    function motion() {
      if (panels && reduced.matches) {
        play(false);
        elapsed = end;
        draw();
      }
    }
    reduced.addEventListener("change", motion);
    let started = false;
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible && !started) {
        started = true;
        start();
      }
      play(playing);
    });
    observer.observe(root.querySelector(".generation-grid"));
    return () => {
      observer.disconnect();
      request.abort();
      cancelAnimationFrame(animation);
      reduced.removeEventListener("change", motion);
    };
  }

  let current, dispose;
  function init() {
    const root = document.querySelector("[data-generation]");
    if (root === current) return;
    dispose?.();
    current = root;
    dispose = root && window.DecompressionStream ? mount(root) : null;
  }
  if (window.document$) document$.subscribe(init);
  else init();
})();
