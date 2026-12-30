/* The architecture diagram and execution events come from the selected local GGUF. */
(() => {
  const colors = {
    attention: ["#76baff", "Attention"],
    "linear attention": ["#65ded1", "Linear attention"],
    "gated delta product": ["#65ded1", "DeltaProduct"],
    "state-space": ["#78dfab", "State space"],
    "MoE MLP": ["#ffc170", "Experts"],
    MLP: ["#b5a0ff", "Dense MLP"],
    "n-gram memory": ["#f494d6", "N-gram memory"],
    convolution: ["#e1d182", "Convolution"],
    rwkv: ["#78dfab", "RWKV"],
    other: ["#a6b6c7", "Other"],
  };
  const labeledKinds = layer => layer.kinds.filter(k => Object.hasOwn(colors, k));
  const visible = value => String(value).replace(/\n/g, "↵").replace(/ /g, "·");
  const percent = p => (100 * p).toFixed(2) + "%";
  const escapeLabel = s => esc(String(s));

  function diagram(overview) {
    const layers = overview.layers;
    const columns = 8, width = 1000, pitch = 119, startX = 30, startY = 158;
    const rows = Math.max(1, Math.ceil(layers.length / columns));
    const height = startY + rows * 85 + 32;
    const grid = layers.map((layer, i) => {
      const row = Math.floor(i / columns), col = i % columns;
      const slot = row % 2 ? columns - 1 - col : col;
      return { layer, x: startX + slot * pitch, y: startY + row * 85 };
    });
    const stroke = "#526a85";
    const route = grid.map(({ x, y }, i) => `${i === 0 ? "M" : "L"}${x + 53} ${y + 27}`).join(" ");
    const node = ({ layer, x, y }) => {
      const kinds = labeledKinds(layer);
      const label = kinds.map(k => colors[k][1]).join(" · ") || "Stored tensors";
      const short = kinds.map(k => colors[k][1].replace("Linear attention", "Linear").replace("Dense MLP", "MLP"));
      const accents = kinds.length ? kinds : ["other"];
      const note = layer.notes.find(n => n.startsWith("draft-token"));
      return `<g class="arch-node${note ? " arch-draft" : ""}" data-layer="${layer.index}" tabindex="0" role="button"
        aria-label="Layer ${layer.index}, ${escapeLabel(label)}, ${layer.tensors.length} tensors">
        <title>Layer ${layer.index} · ${escapeLabel(label)} · ${layer.tensors.length} stored tensors</title>
        <rect x="${x}" y="${y}" width="106" height="54" rx="8" fill="#192738" stroke="#3b516a"/>
        <text x="${x + 9}" y="${y + 20}" fill="#e8f1fc" font-size="13" font-weight="700">Layer ${layer.index}</text>
        <text x="${x + 9}" y="${y + 38}" fill="#bed1e6" font-size="10">${escapeLabel(note ? "Draft weights" : short.slice(0, 2).join(" + ").slice(0, 19))}</text>
        ${accents.map((k, q) => `<rect x="${x + 9 + q * 25}" y="${y + 46}" width="19" height="3" rx="1.5" fill="${colors[k][0]}"/>`).join("")}
      </g>`;
    };
    const ribbon = [
      ["text", "Input text", "UTF-8"],
      ["tokenizer", "Tokenizer", overview.tokenizer.model || "Vocabulary metadata"],
      ["embedding", "Token embedding", `${fmtInt(overview.hidden)} values per token`],
      ["stack", "Layer stack", `${layers.length} stored blocks`],
      ["output", "Output head", `${fmtInt(overview.vocab)} token scores`],
    ];
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}"
        role="group" aria-label="${escapeLabel(overview.name)} architecture">
      <defs><marker id="arch-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 8 4 0 8Z" fill="${stroke}"/></marker></defs>
      <rect width="${width}" height="${height}" rx="14" fill="#101923"/>
      <g font-family="system-ui, sans-serif">
        <text x="31" y="32" fill="#e8f1fc" font-size="16" font-weight="700">${escapeLabel(overview.architecture)}</text>
        <text x="969" y="32" text-anchor="end" fill="#95adc8" font-size="12">${fmtParams(overview.params)} weights · ${fmtBytes(overview.file_bytes)} on disk</text>
        ${ribbon.map(([key, title, sub], i) => {
          const x = 30 + 191 * i;
          return `<g class="arch-phase" data-phase="${key}"><rect x="${x}" y="52" width="173" height="61" rx="9" fill="#182637" stroke="#394f68"/>
            <text x="${x + 12}" y="76" fill="#e8f1fc" font-size="14" font-weight="600">${title}</text>
            <text x="${x + 12}" y="97" fill="#a3bdd7" font-size="11">${escapeLabel(sub)}</text></g>
            ${i < ribbon.length - 1 ? `<path d="M${x + 174} 82h15" stroke="${stroke}" marker-end="url(#arch-arrow)"/>` : ""}`;
        }).join("")}
        <text x="31" y="141" fill="#95adc8" font-size="12">STORED LAYERS</text>
        <path d="${route}" fill="none" stroke="${stroke}" stroke-width="1.4" stroke-dasharray="3 4"/>
        ${grid.map(node).join("")}
        ${grid.length ? "" : '<text x="31" y="198" fill="#95adc8">This file exposes shared tensors with no numbered language-model blocks.</text>'}
        <circle id="arch-token-marker" r="4.5" fill="#7effe8" stroke="#103e4b" stroke-width="2" visibility="hidden"/>
      </g>
    </svg>`;
  }

  STUDY_TABS.splice(2, 0, { id: "architecture", label: "Architecture", show(box) {
    const o = ST.o, p = ST.p, path = o.path;
    const visits = p.visits ?? [];
    const layers = new Map(o.layers.map(layer => [layer.index, layer]));
    const types = new Map(p.types.flatMap(type => type.layers.map(layer => [layer, type])));
    const seenKinds = [...new Set(o.layers.flatMap(labeledKinds))];
    const repeats = visits.length - new Set(visits.map(v => v.layer)).size;
    const trace = new Map();
    let position = 0, selected = o.layers[0]?.index, pinned = false, followToken = true, shownVisit = 1;
    let tokens = [], active = null, lastCompleted = null, activeNode = null, phaseNode = null, batch = null, completed = 0;
    let job = null, running = false, drain = null, request = 0, paint = null, detailAt = 0;
    let source = null, probe = null;
    const predictions = new Map();
    const queue = [];
    const defaultLimit = o.file_bytes > 10e9 ? 8 : 32;
    box.innerHTML = `<div class="arch-toolbar card">
      <form class="row" id="arch-form">
        <label class="grow">Input prompt<input required maxlength="300" aria-label="Input prompt" value="${escapeLabel(ST.tokText)}"></label>
        ${o.engine.supported ? `<label>Prompt mode<select id="arch-mode">
          ${o.tokenizer.has_chat_template ? '<option value="chat">Chat</option>' : ''}
          <option value="completion">Continue text</option></select></label>` : ""}
        <label>Reply tokens<select id="arch-count">${[1, 2, 4, 8, 16, 32, 64].map(n => `<option${n === defaultLimit ? " selected" : ""}>${n}</option>`).join("")}</select></label>
        <button type="submit" class="primary">${o.engine.supported ? "Run live" : "Preview route"}</button>
        <button type="button" id="arch-stop" disabled>Stop</button>
      </form>
      <p id="arch-status" class="small muted" role="status">${o.engine.supported
        ? "Chat uses the model’s conversation template. Continue text extends the prompt directly."
        : escapeLabel(o.engine.reason) + " Preview follows the file-derived layer map."}</p>
      <div class="row film-tokens" id="arch-tokens" aria-label="Choose a processed token"></div>
      <p id="arch-reply" class="mono arch-reply" hidden></p></div>
      <div class="card arch-map">
        <div class="row"><h2 class="grow">Layer topology</h2><span class="small muted">${fmtInt(visits.length)} layer visits${repeats > 0 ? ` · ${repeats} repeated` : ""}</span>
        <button class="sm" id="arch-save">Download SVG</button></div>
        <div id="arch-progress" class="arch-progress" hidden><span id="arch-progress-text" class="small"></span>
          <progress id="arch-progress-bar" value="0" max="1" aria-label="Layer visits in this pass"></progress></div>
        <div class="arch-svg" id="arch-svg">${diagram(o)}</div>
        <div class="st-legend">${seenKinds.map(k => `<span><i style="background:${colors[k][0]}"></i>${colors[k][1]}</span>`).join("")}</div>
      </div>
      <div class="card" id="arch-detail"></div>`;
    const q = s => box.querySelector(s);
    const svg = q("svg"), status = q("#arch-status"), form = q("form");
    const liveNodes = new Map([...svg.querySelectorAll("[data-layer]")].map(node => [Number(node.dataset.layer), node]));
    const phases = new Map([...svg.querySelectorAll("[data-phase]")].map(node => [node.dataset.phase, node]));
    const marker = q("#arch-token-marker");
    q("#arch-count").disabled = !o.engine.supported;

    function phase(next) {
      phaseNode?.classList.remove("arch-active");
      phaseNode = phases.get(next);
      phaseNode?.classList.add("arch-active");
    }

    function tokenControls() {
      const strip = q("#arch-tokens");
      strip.innerHTML = tokens.map((token, i) => `<button type="button" class="sm mono${token.control ? " arch-control-token" : ""}" data-position="${i}"
        aria-pressed="${position === i}" title="Position ${i + 1}, token ID ${token.id}${token.pending ? " · predicted" : ""}">${escapeLabel(visible(token.text) || "∅")} <small>${token.id}</small></button>`).join("");
      strip.querySelectorAll("button").forEach(b => b.onclick = () => {
        position = Number(b.dataset.position);
        followToken = false;
        strip.querySelectorAll("button").forEach(other => other.setAttribute("aria-pressed", other === b));
        detail();
      });
    }

    function detail() {
      detailAt = performance.now();
      const el = q("#arch-detail"), layer = layers.get(selected);
      const operations = types.get(selected)?.ops ?? [];
      const measured = trace.get(`${selected}:${shownVisit}`)?.get(position);
      const count = visits.filter(v => v.layer === selected).length;
      const cache = layer?.state?.map(s => `<li><strong>${escapeLabel(s.what)}</strong> · ${escapeLabel(s.formula)}</li>`).join("");
      const formatReads = (items, label, fn) => items?.length
        ? `<div><b>${label}</b><div class="row film-tokens">${items.map(fn).join("")}</div></div>` : "";
      const experts = formatReads(measured?.experts, "Routed experts", ([i, w]) =>
        `<span class="badge">Expert ${i} × ${Number(w).toPrecision(4)}</span>`);
      const attention = formatReads(measured?.attention, "Strongest attention targets averaged across heads", ([i, w]) =>
        `<span class="badge">Token ${i + 1} · ${escapeLabel(visible(tokens[i]?.text ?? ""))} · ${percent(w)}</span>`);
      const formatToken = t =>
        `<span class="badge">${escapeLabel(visible(t.text) || "∅")} · ID ${t.id} · ${escapeLabel(t.kind)} · ${percent(t.p)}</span>`;
      const scores = formatReads(predictions.get(position), "Final output head after the selected token", formatToken);
      el.innerHTML = layer ? `<div class="row"><h2 class="grow">Layer ${selected}</h2>
        ${count > 1 ? `<label class="row">Pass <select id="arch-pass">${Array.from({ length: count }, (_, i) => `<option value="${i + 1}"${shownVisit === i + 1 ? " selected" : ""}>${i + 1}</option>`).join("")}</select></label>` : ""}
        ${pinned || !followToken ? '<button class="sm" id="arch-follow">Follow live</button>' : ""}
        <button class="sm" id="arch-weights">See all ${layer.tensors.length} tensors</button></div>
        <p class="small muted">${escapeLabel(layer.kinds.join(" · "))} · ${fmtParams(layer.params)} weights · ${fmtBytes(layer.bytes)}${layer.notes.length ? " · " + escapeLabel(layer.notes.join(" · ")) : ""}</p>
        ${operations.length ? `<div class="arch-ops">${operations.map(op => `<span>${escapeLabel(op.title)}</span>`).join("")}</div>` : ""}
        ${cache ? `<ul class="small arch-cache">${cache}</ul>` : ""}
        ${experts}${attention}${scores}
        ${probe && measured ? '<button class="sm" id="arch-probe">Predict using this layer’s state</button><div id="arch-probed"></div>' : ""}
        ` : `<h2>Model tensors</h2>${scores}<button id="arch-weights">Open tensors</button>`;
      q("#arch-weights").onclick = () => { ST.layer = selected ?? 0; stTab("layers"); };
      if (q("#arch-probe")) q("#arch-probe").onclick = async e => {
        const button = e.target, output = q("#arch-probed");
        button.disabled = true;
        try {
          const r = await runTask("Reading the saved layer state…", "/api/study/path/probe",
            { path, probe, position, layer: selected, visit: shownVisit });
          if (output.isConnected) output.innerHTML =
            `<p class="small muted">Output-head projection of the recorded state after layer ${r.layer}, pass ${r.visit}, for input token ${r.position + 1}. This is an intermediate estimate.</p>
            ${formatReads(r.candidates, "Layer prediction probe", formatToken)}`;
        } catch (error) { if (output.isConnected) output.textContent = error.message; }
        finally { button.disabled = false; }
      };
      if (q("#arch-pass")) q("#arch-pass").onchange = e => { pinned = true; shownVisit = Number(e.target.value); detail(); };
      if (q("#arch-follow")) q("#arch-follow").onclick = () => {
        pinned = false;
        followToken = true;
        if (batch) position = batch.start + batch.count - 1;
        if (active) { selected = active.layer; shownVisit = active.pass; }
        tokenControls();
        detail();
      };
      for (const [i, node] of liveNodes) node.classList.toggle("arch-selected", i === selected);
    }

    function showProgress(text) {
      q("#arch-progress").hidden = false;
      q("#arch-progress-text").textContent = text;
      q("#arch-progress-bar").max = batch?.visits || visits.length || 1;
      q("#arch-progress-bar").value = completed;
    }

    function highlight(event) {
      active = event;
      activeNode?.classList.remove("arch-active");
      activeNode = liveNodes.get(event.layer);
      if (activeNode) {
        activeNode.classList.add("arch-active");
        const rect = activeNode.querySelector("rect");
        marker.setAttribute("cx", Number(rect.getAttribute("x")) + 96);
        marker.setAttribute("cy", Number(rect.getAttribute("y")) + 12);
        marker.setAttribute("visibility", "visible");
      }
      if (!pinned) { selected = event.layer; shownVisit = event.pass; }
      const step = batch?.step ? `Reply token ${batch.step + 1}` : "Prompt";
      const kind = source === "preview" ? "Diagram preview" : step;
      showProgress(`${kind} · layer ${event.layer}${repeats ? ` · pass ${event.pass}` : ""}`);
      if (performance.now() - detailAt > 100) detail();
    }

    function process(event) {
      if (!box.isConnected) return;
      if (event.event === "prompt") {
        tokens = event.tokens;
        position = tokens.length - 1;
        tokenControls();
      } else if (event.event === "loading") {
        phase("embedding");
        showProgress("Opening model weights…");
      } else if (event.event === "forward") {
        batch = event;
        completed = 0;
        svg.querySelectorAll(".arch-node.arch-complete").forEach(n => n.classList.remove("arch-complete"));
        phase("stack");
        if (followToken) position = event.start + event.count - 1;
        if (event.step > 0) {
          if (tokens[event.start]) tokens[event.start].pending = false;
          tokenControls();
        }
        showProgress(event.step ? `Preparing reply token ${event.step + 1}…` : "Reading the prompt…");
      } else if (event.event === "layer_start") {
        highlight(event);
      } else if (event.event === "layer") {
        lastCompleted = event;
        if (event.points?.length) {
          const key = `${event.layer}:${event.pass}`;
          if (!trace.has(key)) trace.set(key, new Map());
          const observations = trace.get(key);
          event.points.forEach(point => observations.set(point.position, point));
        }
        completed++;
        liveNodes.get(event.layer)?.classList.add("arch-complete");
        if (source === "preview") highlight(event);
        else q("#arch-progress-bar").value = completed;
      } else if (event.event === "output") {
        phase("output");
        marker.setAttribute("visibility", "hidden");
        showProgress("Output head · scoring the next token…");
      } else if (event.event === "prediction") {
        phase("output");
        predictions.set(event.position, event.candidates);
        if (event.stop === false && event.candidates.length) {
          tokens[event.next_position] = { ...event.candidates[0], pending: true };
          tokenControls();
        }
        const reply = q("#arch-reply");
        reply.hidden = false;
        reply.textContent = event.reply || (event.stop ? "End of sequence" : "…");
        detail();
      } else if (event.event === "end") {
        probe = event.probe ?? null;
        marker.setAttribute("visibility", "hidden");
        activeNode?.classList.remove("arch-active");
        active = lastCompleted;
        if (active && !pinned) { selected = active.layer; shownVisit = active.pass; }
        detail();
        status.textContent = event.message;
        showProgress(event.stopped ? "Stopped" : event.error ? "Run failed" : "Run complete");
        form.querySelector("[type=submit]").disabled = false;
        q("#arch-stop").disabled = true;
      }
    }

    function enqueuePreview(events) {
      queue.push(...events);
      if (drain !== null || !queue.length) return;
      const next = () => {
        if (!box.isConnected || !queue.length) { drain = null; return; }
        const e = queue.shift();
        process(e);
        drain = setTimeout(next, 110);
      };
      drain = setTimeout(next, 0);
    }

    function enqueueLive(events) {
      queue.push(...events);
      if (paint !== null || queue.length === 0) return;
      paint = requestAnimationFrame(() => {
        paint = null;
        if (!box.isConnected) { queue.length = 0; return; }
        for (const event of queue.splice(0)) process(event);
      });
    }

    liveNodes.forEach((node, layer) => {
      const select = () => { pinned = true; selected = layer; shownVisit = active?.layer === layer ? active.pass : 1; detail(); };
      node.onclick = select;
      node.onkeydown = e => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); select(); } };
    });

    async function run(text, nonce) {
      const started = await api("POST", "/api/study/path", { path, text, mode: q("#arch-mode").value,
        tokens: +q("#arch-count").value });
      job = started.job;
      q("#arch-stop").disabled = false;
      const decoder = new TextDecoder();
      let pending = "", stream;
      try {
        const response = await fetch(`/api/jobs/${job}/events`);
        if (!response.ok) throw new Error("The live connection could not be opened.");
        stream = response.body.getReader();
        while (true) {
          const { value, done } = await stream.read();
          if (done) throw new Error("The live connection closed before the run ended.");
          pending += decoder.decode(value, { stream: true });
          const lines = pending.split("\n");
          pending = lines.pop();
          for (const line of lines) {
            const packet = JSON.parse(line);
            if (box.isConnected && request === nonce) {
              if (packet.log.length) status.textContent = packet.log.at(-1);
              enqueueLive(packet.stream);
            }
            if (packet.status !== "running") {
              if (packet.status === "error") return { message: packet.error, error: true };
              const r = packet.result, stopped = r.stop_reason === "cancelled";
              const suffix = r.stop_reason === "limit" ? " · reply token limit reached" : "";
              const message = stopped
                ? `Stopped after generating ${r.generated_tokens} reply tokens in ${r.seconds}s.`
                : `Measured ${r.prompt_tokens} input tokens and generated ${r.generated_tokens} reply tokens in ${r.seconds}s${suffix}.`;
              return { message,
                probe: r.probe, stopped };
            }
          }
        }
      } finally {
        job = null;
        if (stream) stream.cancel().catch(() => {});
      }
    }

    form.onsubmit = async e => {
      e.preventDefault();
      const text = form.querySelector("input").value.trim();
      if (!text || running) return;
      const nonce = ++request;
      trace.clear(); predictions.clear(); tokens = []; batch = null; completed = 0;
      active = null; lastCompleted = null; pinned = false; probe = null; followToken = true;
      tokenControls(); detail(); phase("tokenizer");
      svg.querySelectorAll(".arch-node").forEach(n => n.classList.remove("arch-active", "arch-complete"));
      marker.setAttribute("visibility", "hidden");
      q("#arch-reply").hidden = true;
      form.querySelector("[type=submit]").disabled = true;
      q("#arch-stop").disabled = o.engine.supported;
      running = true;
      source = o.engine.supported ? "measured" : "preview";
      status.textContent = "Reading the prompt…";
      showProgress("Tokenizing…");
      try {
        if (o.engine.supported) {
          const result = await run(text, nonce);
          if (nonce === request) enqueueLive([{ event: "end", ...result }]);
        } else {
          const input = await stPost("/api/study/film/input", { path, text });
          if (nonce !== request) return;
          enqueuePreview([{ event: "prompt", tokens: input.tokens }, { event: "forward", step: 0, start: 0, count: input.tokens.length },
            ...visits.map(v => ({ event: "layer", ...v })), { event: "end", message: "Diagram preview complete." }]);
        }
      } catch (e) {
        if (nonce === request) enqueueLive([{ event: "end", message: e.message, error: true }]);
      } finally { running = false; }
    };
    q("#arch-stop").onclick = async () => {
      q("#arch-stop").disabled = true;
      if (job) {
        status.textContent = "Stopping after the current operation…";
        try { await api("POST", `/api/jobs/${job}/cancel`); } catch (e) { status.textContent = e.message; }
      } else if (source === "preview") {
        request++;
        queue.length = 0;
        enqueuePreview([{ event: "end", message: "Preview stopped.", stopped: true }]);
      }
    };
    q("#arch-save").onclick = () => {
      const svgCopy = svg.cloneNode(true);
      svgCopy.querySelectorAll("[tabindex]").forEach(el => el.removeAttribute("tabindex"));
      const url = URL.createObjectURL(new Blob([svgCopy.outerHTML], { type: "image/svg+xml" }));
      const link = document.createElement("a"); link.href = url; link.download = `${o.architecture}-architecture.svg`; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    };
    detail();
  } });
})();
