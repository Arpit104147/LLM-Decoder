/* Study view: everything about one GGUF model file, read straight from the file (nothing is extracted).
   Other files add their own tabs with STUDY_TABS.push({id, label, show(box), when(overview)}). */
const ST = { path: null, o: null, p: null, tab: "overview", layer: 0, models: null, seq: 0, tokText: "The capital of France is Paris.", code: null, arch: null };
const STUDY_TABS = [];

const stPost = (url, extra) => api("POST", url, { path: ST.path, ...extra });
const stDims = s => s.length ? s.map(n => Number(n).toLocaleString()).join(" × ") : "1";
const stPct = (a, b) => (100 * a / b < 0.1 ? "<0.1" : (100 * a / b).toFixed(1)) + "%";

function showStudyView() {
  $("#home").classList.add("hidden"); $("#ws").classList.add("hidden"); $("#study").classList.remove("hidden");
  S.ws = null; document.querySelectorAll(".wsitem").forEach(e => e.classList.remove("active"));
}

async function openStudy(path, tab) {
  if (!leaveOK()) return;
  showStudyView();
  if (path && path === ST.path && ST.o) { history.replaceState(null, "", "#study:" + encodeURIComponent(path)); return stTab(tab || ST.tab); }
  if (!path) { ST.path = null; ST.o = null; history.replaceState(null, "", "#study"); return stPicker(); }
  const mine = ++ST.seq;
  $("#study").innerHTML = `<p class="muted">Reading the model file…</p>`;
  try {
    const r = await api("POST", "/api/study/open", { path });
    if (mine !== ST.seq) return;
    Object.assign(ST, { path: r.overview.path, o: r.overview, p: r.pipeline, layer: 0, code: null, arch: null });
    history.replaceState(null, "", "#study:" + encodeURIComponent(ST.path));
    stFrame(tab || "overview");
  } catch (e) {
    if (mine !== ST.seq) return;
    toast(e.message, true); ST.path = null; ST.o = null; await stPicker(e.message);
  }
}

async function stPicker(problem) {
  const mine = ++ST.seq;
  $("#study").innerHTML = `<div class="home-head"><h1>Study a model</h1>
    <p>Reads a <code>.gguf</code> file without extracting it: tokenizer, what every layer stores, the maths each layer does, and a program written from it.</p></div>
    ${problem ? `<div class="note bad" style="max-width:860px;margin-bottom:12px">${esc(problem)}</div>` : ""}
    <div class="card st-pick"><label class="f" for="stPath">GGUF file</label>
      <div class="pathbox" style="margin-top:3px"><input id="stPath" placeholder="/path/to/model.gguf" spellcheck="false" autocomplete="off">
      <button id="stBrowse">Browse…</button><button class="primary" id="stGo">Study</button></div></div>
    <div class="st-pick" style="margin-top:16px" id="stList"><p class="muted small">Looking for models on this computer…</p></div>`;
  const go = () => { const v = $("#stPath").value.trim(); if (v) openStudy(v); };
  $("#stGo").onclick = go;
  $("#stPath").onkeydown = e => { if (e.key === "Enter") go(); };
  $("#stBrowse").onclick = async () => { try { const p = (await api("POST", "/api/browse")).path; if (p) openStudy(p); } catch (e) { toast(e.message, true); } };
  try { ST.models = await api("GET", "/api/study/models"); } catch (e) { toast(e.message, true); return; }
  if (mine !== ST.seq) return;
  $("#stList").innerHTML = ST.models.length ? `<h2>Models on this computer</h2><table class="t" style="margin-top:4px"><thead><tr><th>Model</th><th style="text-align:right">Size</th></tr></thead><tbody>
    ${ST.models.map((m, i) => `<tr data-i="${i}" tabindex="0"><td>${esc(m.name)}${m.parts > 1 ? ` <span class="badge">${m.parts} parts</span>` : ""}<div class="small muted mono">${esc(m.path)}</div></td>
      <td class="a mono">${fmtBytes(m.bytes)}</td></tr>`).join("")}</tbody></table>` : `<p class="muted small">No model files found in LM Studio's folder. Choose a file above.</p>`;
  document.querySelectorAll("#stList [data-i]").forEach(tr => {
    tr.onclick = () => openStudy(ST.models[+tr.dataset.i].path);
    tr.onkeydown = e => { if (e.key === "Enter") tr.click(); };
  });
}

function stFrame(tab) {
  const o = ST.o;
  const tabs = STUDY_TABS.filter(t => !t.when || t.when(o));
  $("#study").innerHTML = `<div class="st-head"><div class="grow"><h1>${esc(o.name)}</h1>
      <div class="muted small mono">${esc(o.architecture)} · ${fmtParams(o.params)} weights · ${fmtBytes(o.file_bytes)}${o.parts.length > 1 ? ` · ${o.parts.length} files` : ""}</div></div>
      <button id="stExport">Export original files</button>
      <button id="stOther">Study another model</button></div>
    <div class="tabs" role="tablist">${tabs.map(t => `<button class="tab" role="tab" data-st="${t.id}">${esc(t.label)}</button>`).join("")}</div>
    <div id="stBox"></div>`;
  $("#stOther").onclick = () => openStudy(null);
  $("#stExport").onclick = () => {
    const dialog = modal(`<h2>Export original GGUF files</h2>
      <p class="desc">Copy the ${o.parts.length === 1 ? "model file" : o.parts.length + " model shards"} into a new local exports folder. The language-model files use ${fmtBytes(o.file_bytes)}.</p>
      <label class="row"><input id="stProjectors" type="checkbox" checked> Include companion vision or audio projectors in the same folder</label>
      <div class="row" style="margin-top:14px"><button data-close>Cancel</button><button class="primary" id="stExportConfirm">Copy GGUF files</button></div>
      <div id="stExportLocation" class="small mono" role="status"></div>`);
    dialog.q("#stExportConfirm").onclick = async e => {
      const button = e.target;
      button.disabled = true;
      const result = dialog.q("#stExportLocation");
      try {
        const r = await runTask("Copying original GGUF files…", "/api/study/export-original",
                                { path: o.path, projectors: dialog.q("#stProjectors").checked });
        result.textContent = `Saved ${r.files.length} file(s) in ${r.path}`;
      } catch (error) {
        result.textContent = error.message;
        button.disabled = false;
      }
    };
  };
  document.querySelectorAll("[data-st]").forEach(b => b.onclick = () => stTab(b.dataset.st));
  stTab(tabs.some(t => t.id === tab) ? tab : "overview");
}

function stTab(id) {
  const t = STUDY_TABS.find(x => x.id === id) || STUDY_TABS[0];
  if (!$("#stBox")) return stFrame(id);
  ST.tab = t.id;
  document.querySelectorAll("[data-st]").forEach(b => b.classList.toggle("active", b.dataset.st === t.id));
  const box = document.createElement("div"); box.id = "stBox";          // a fresh box: late answers for the old tab go nowhere
  $("#stBox").replaceWith(box);
  t.show(box);
}

/* ---------------------------------------------------------------- overview */
STUDY_TABS.push({ id: "overview", label: "Overview", show(box) {
  const o = ST.o, mem = o.memory, max = o.storage.by_group[0].bytes, tot = o.storage.by_group.reduce((a, g) => a + g.bytes, 0);
  const tile = (v, l) => `<div class="st-tile"><b>${v}</b><span>${l}</span></div>`;
  box.innerHTML = `<div class="st-tiles">${tile(fmtParams(o.params), "weights")}${tile(fmtBytes(o.file_bytes), "on disk")}${tile(o.n_layers, "layers")}
      ${tile(fmtInt(o.hidden), "numbers per token")}${tile(fmtInt(o.vocab), "tokens in the vocabulary")}${tile(fmtInt(o.context), "context length")}</div>
    <div class="card"><h2>What is special about it</h2>
      ${o.features.length ? `<ul class="st-feats">${o.features.map(f => `<li><b>${esc(f.name)}.</b> ${esc(f.what)}</li>`).join("")}</ul>` : `<p class="desc">A plain transformer: attention and an MLP in every layer.</p>`}
      <p class="small muted" style="margin:10px 0 0">Chat &amp; trace in this app: ${o.engine.supported ? "supported" : "not yet. " + esc(o.engine.reason)}</p></div>
    <div class="card"><h2>Where the data is stored</h2><p class="desc">Bytes in the file, by the part of the model they belong to.</p>
      <div class="st-bars">${o.storage.by_group.map(g => `<div class="name">${esc(g.label)}<small>${esc(g.what)}</small></div>
        <div class="st-bar" title="${esc(g.label)}: ${fmtBytes(g.bytes)}, ${g.tensors} tensors, ${fmtParams(g.params)} weights"><i style="width:${100 * g.bytes / max}%"></i></div>
        <div class="num">${fmtBytes(g.bytes)} · ${stPct(g.bytes, tot)}</div>`).join("")}</div></div>
    <div class="card"><h2>Number formats</h2><div class="st-scroll"><table class="t"><thead><tr><th>Format</th><th>Bits per weight</th><th>Size</th><th>Tensors</th><th>How a number is stored</th></tr></thead>
      <tbody>${o.storage.by_type.map(t => `<tr><td class="mono">${esc(t.type)}</td><td class="mono">${t.bits ?? "—"}</td><td class="mono">${fmtBytes(t.bytes)}</td><td class="mono">${t.tensors}</td><td>${esc(t.how)}</td></tr>`).join("")}</tbody></table></div></div>
    <div class="card"><h2>Memory to run it</h2><table class="t"><tbody>
      <tr><td>Weights as stored</td><td class="mono">${fmtBytes(mem.file_bytes)}${mem.ram_bytes ? ` of ${fmtBytes(mem.ram_bytes)} RAM here: ${mem.fits ? "fits" : "does not fit comfortably"}` : ""}</td></tr>
      <tr><td>Kept per token written (attention cache, 16-bit)</td><td class="mono">${fmtBytes(mem.kv_per_token)}</td></tr>
      <tr><td>Fixed memory of recurrent layers</td><td class="mono">${mem.fixed_state ? fmtBytes(mem.fixed_state) : "none"}</td></tr>
      <tr><td>Cache and memory at 4,096 tokens</td><td class="mono">${fmtBytes(mem.kv_at_4096)}</td></tr>
      <tr><td>All weights unpacked to 32-bit (not needed to run it)</td><td class="mono">${fmtBytes(mem.full_precision)}</td></tr></tbody></table></div>`;
} });

/* ---------------------------------------------------------------- tokenizer */
STUDY_TABS.push({ id: "tokenizer", label: "Tokenizer", show(box) {
  const t = ST.o.tokenizer;
  box.innerHTML = `<div class="card"><h2>How it cuts text into tokens</h2><p class="desc">${esc(t.how)}</p>
      <table class="t"><tbody><tr><td class="k">Type</td><td class="v">${esc(t.model)}${t.pre ? ` · splitting rule “${esc(t.pre)}”` : ""}</td></tr>
      <tr><td class="k">Vocabulary</td><td class="v">${fmtInt(t.vocab)} tokens${t.merges ? ` · ${fmtInt(t.merges)} merge rules` : ""}</td></tr>
      <tr><td class="k">Special tokens</td><td class="v">${fmtInt(t.n_special)}: ${t.special.map(s => `<span class="st-ten">${esc(s.text)} = ${s.id}</span>`).join("")}</td></tr>
      <tr><td class="k">Start / end token</td><td class="v">${t.bos ?? "—"}${t.adds_bos ? " (added to every prompt)" : ""} / ${t.eos ?? "—"}</td></tr></tbody></table>
      ${t.pattern ? `<details class="adv"><summary>Splitting pattern</summary>${t.pattern.map(p => `<div class="st-math">${esc(p)}</div>`).join("")}</details>` : ""}</div>
    <div class="card"><h2>Try it</h2><textarea id="stText" rows="3" style="width:100%;margin-top:6px" aria-label="Text to tokenize">${esc(ST.tokText)}</textarea>
      <div id="stToks"></div></div>`;
  const out = box.querySelector("#stToks"), ta = box.querySelector("#stText");
  let timer, seq = 0;
  const run = async () => {
    const mine = ++seq; ST.tokText = ta.value;
    try {
      const r = await stPost("/api/study/tokenize", { text: ta.value });
      if (mine !== seq) return;
      const vis = s => s.replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/ /g, "·");
      out.innerHTML = `<p class="small muted" style="margin:8px 0 0">${r.ids.length} tokens from ${[...ta.value].length} characters</p>
        <div class="st-chips">${r.tokens.map(k => `<span class="st-tok${k.special ? " special" : ""}">${esc(vis(k.text))}<small>${k.id}</small></span>`).join("")}</div>
        ${r.pieces.length ? `<h3 style="margin-top:14px">Step by step</h3><p class="desc">The pattern cuts the text into pieces; each piece starts as single symbols (bytes) and the best-ranked neighbouring pair is merged until no rule applies.</p>
        ${r.pieces.map((p, i) => `<details class="adv"${i === 0 ? " open" : ""}><summary><code>${esc(vis(p.text))}</code> → ${p.ids.map(x => `<code>${x}</code>`).join(" ")}${p.whole ? " (whole piece is already a token)" : p.special ? " (special token)" : ` (${p.steps.length} merge${p.steps.length === 1 ? "" : "s"})`}</summary>
          <div class="st-merge">start: ${p.symbols.map(esc).join(" · ")}</div>
          ${p.steps.map((s, n) => `<div class="st-merge">${n + 1}. rank ${s.rank}: <b>${esc(s.left)}</b> + <b>${esc(s.right)}</b> → ${s.after.map(esc).join(" · ")}</div>`).join("")}</details>`).join("")}
        <p class="small muted">Ġ stands for a space and Ċ for a new line: the tokenizer works on bytes written as visible symbols.</p>` : ""}`;
    } catch (e) { if (mine === seq) out.innerHTML = `<div class="note bad" style="margin-top:8px">${esc(e.message)}</div>`; }
  };
  ta.oninput = () => { clearTimeout(timer); timer = setTimeout(run, 300); };
  run();
} });

/* ---------------------------------------------------------------- the n-gram table */
STUDY_TABS.push({ id: "ngram", label: "N-gram table", when: o => o.has_ngram && o.architecture === "qwen4exp", show(box) {
  box.innerHTML = `<div class="card"><h2>What the last words call to mind</h2>
      <p class="desc">This model keeps a very large table of small vectors. For every token, the token and the one or two before it are hashed into row numbers; those rows are read and added to the token's vector in one early layer.</p>
      <textarea id="stNg" rows="2" style="width:100%" aria-label="Text to look up">${esc(ST.tokText)}</textarea><div id="stNgOut"></div></div>
    <div class="card" id="stNgTok"></div>`;
  const out = box.querySelector("#stNgOut"), one = box.querySelector("#stNgTok"), ta = box.querySelector("#stNg");
  const vis = s => s.replace(/\n/g, "↵").replace(/ /g, "·");
  let timer, seq = 0, r = null, at = 0;
  const show = i => {
    at = i;
    const t = r.tokens[i], h = r.settings, per = h.per_gram;
    out.querySelectorAll("[data-i]").forEach(b => b.classList.toggle("on", +b.dataset.i === i));
    const max = Math.max(...t.values.flat().map(Math.abs)) || 1;
    const cell = x => `<td style="background:color-mix(in srgb, ${x < 0 ? "var(--t-linear)" : "var(--t-attn)"} ${Math.round(60 * Math.abs(x) / max)}%, transparent)">${x}</td>`;
    one.innerHTML = `<h2>Token “${esc(vis(t.text))}” (id ${t.id})</h2>
      ${t.groups.map((g, k) => `<h3 style="margin-top:12px">${g.length} tokens: ${g.words.map(w => `<code>${esc(vis(w))}</code>`).join(" ")}</h3>
        ${g.cut ? `<p class="small muted">The text starts (or ends a turn) inside this window, so the missing tokens count as the end token.</p>` : ""}
        <div class="st-math">mixed = (${g.tokens.slice().reverse().map((x, j) => `${x}×m${j}`).join(") xor (")})   (64-bit) = 0x${g.hash}
row_h = mixed mod size_h + offset_h        for h = ${k * per} … ${(k + 1) * per - 1}</div>
        <div class="st-scroll"><table class="st-values"><tr><td class="muted">table row</td><td class="muted">length</td><td class="muted" colspan="16">first 16 of ${r.table.dim} numbers</td></tr>
          ${g.rows.map((row, j) => `<tr><td>${fmtInt(row)}</td><td>${t.norms[k * per + j]}</td>${t.values[k * per + j].map(cell).join("")}</tr>`).join("")}</table></div>`).join("")}
      ${t.key ? `<h3 style="margin-top:14px">Into the model (layer ${r.layer})</h3><div class="st-math">e = the ${r.rows_per_token} rows joined end to end     (${r.rows_per_token} × ${r.table.dim} = ${fmtInt(r.rows_per_token * r.table.dim)} numbers)
k = e · W_key        ${fmtInt(t.key.size)} numbers, length ${t.key.norm}
v = e · W_value      ${fmtInt(t.value.size)} numbers, length ${t.value.norm}
s = (norm(k) · norm(x)) / √n                     x = the token's current vector, one score per residual stream
gate = sigmoid(sign(s) · √|s|)
x ← x + gate·v + silu(conv(norm(gate·v)))</div>
        <p class="small muted">The rows and these projections come from the file. The gate needs the token's current vector, which only running the model gives.</p>` : ""}`;
  };
  const run = async () => {
    const mine = ++seq; ST.tokText = ta.value;
    try {
      const got = await stPost("/api/study/ngram", { text: ta.value });
      if (mine !== seq) return;
      r = got;
      const h = r.settings;
      out.innerHTML = `<p class="small muted" style="margin:8px 0 0">Table: ${fmtInt(r.table.rows)} rows × ${r.table.dim} numbers, ${fmtBytes(r.table.bytes)} (${esc(r.table.type)}${r.table.paired ? ", two rows per stored row" : ""}) ·
          ${r.rows_per_token} rows per token: ${h.per_gram} for each word group of up to ${h.n} tokens · only those rows are read from disk</p>
        <div class="st-chips">${r.tokens.map((t, i) => `<button class="st-tok" data-i="${i}">${esc(vis(t.text))}<small>${t.id}</small></button>`).join("")}</div>
        <details class="adv"><summary>Hash constants in this file</summary><div class="st-math">multipliers m = ${h.multipliers.join(", ")}
sizes  = ${h.sizes.join(", ")}
offsets = ${h.offsets.join(", ")}
end token = ${h.eos}</div></details>`;
      out.querySelectorAll("[data-i]").forEach(b => b.onclick = () => show(+b.dataset.i));
      if (r.tokens.length) show(Math.min(at, r.tokens.length - 1)); else one.innerHTML = "";
    } catch (e) { if (mine === seq) { out.innerHTML = `<div class="note bad" style="margin-top:8px">${esc(e.message)}</div>`; one.innerHTML = ""; } }
  };
  ta.oninput = () => { clearTimeout(timer); timer = setTimeout(run, 400); };
  run();
} });

/* ---------------------------------------------------------------- layers and their data */
const ST_KINDS = [["attention", "var(--t-attn)", "Attention"], ["linear attention", "var(--t-linear)", "Linear attention"],
  ["state-space", "var(--t-ssm)", "State-space memory"], ["convolution", "var(--t-other)", "Convolution / RWKV"],
  ["MLP", "var(--t-mlp)", "Dense MLP"], ["MoE MLP", "var(--t-moe)", "Experts"], ["n-gram memory", "var(--t-ngram)", "N-gram memory"]];
const stColor = k => (ST_KINDS.find(x => x[0] === (k === "rwkv" ? "convolution" : k)) || [, "var(--line2)"])[1];

function stStrip(layers, on) {
  const used = new Set(layers.flatMap(l => l.kinds.map(k => k === "rwkv" ? "convolution" : k)));
  return `<div class="st-legend">${ST_KINDS.filter(k => used.has(k[0])).map(k => `<span><i style="background:${k[1]}"></i>${k[2]}</span>`).join("")}</div>
    <div class="st-strip">${layers.map(l => `<button class="st-cell${l.index === on ? " on" : ""}" data-l="${l.index}" title="Layer ${l.index}: ${esc(l.kinds.join(" + "))}${l.notes.length ? " (" + esc(l.notes.join(", ")) + ")" : ""}">
      ${l.index}${l.kinds.filter(k => k !== "looped").map(k => `<i style="background:${stColor(k)}"></i>`).join("")}</button>`).join("")}</div>`;
}

STUDY_TABS.push({ id: "layers", label: "Layers & data", show(box) {
  const o = ST.o;
  const indexedCount = o.layers.reduce((n, layer) => n + layer.tensors.length, 0);
  const sharedCount = o.storage.globals.length;
  let request = 0;
  const rows = ts => ts.map(t => `<tr><td><button class="sm mono" data-t="${esc(t.name)}">${esc(t.name)}</button></td>
    <td><b>${esc(t.role)}</b><div class="small muted">${esc(t.explain)}</div></td>
    <td class="mono">${stDims(t.shape)}</td><td class="mono">${esc(t.type)}</td><td class="a mono">${fmtBytes(t.bytes)}</td></tr>`).join("");
  const table = ts => `<div class="st-scroll"><table class="t"><thead><tr><th>Tensor</th><th>What it stores</th><th>Shape</th><th>Format</th><th style="text-align:right">Size</th></tr></thead><tbody>${rows(ts)}</tbody></table></div>`;
  box.innerHTML = `<div class="card"><h2>Tensors by layer</h2>
      <p class="desc">${fmtInt(indexedCount + sharedCount)} of ${fmtInt(o.n_tensors)} GGUF tensors listed. ${fmtInt(indexedCount)} belong to numbered layers and ${fmtInt(sharedCount)} are listed under other stored tensors.</p>
      <div id="stStripBox"></div></div>
    <div class="card" id="stLayer"${o.layers.length ? "" : " hidden"}></div>
    <div class="card" id="stPeek"><h2>Tensor values</h2><p class="desc">Choose a tensor to browse its slices, rows and columns.</p></div>
    <div class="card"><h2>Other stored tensors</h2>${table(o.storage.globals)}</div>`;
  const el = box.querySelector("#stPeek");
  const field = (key, label, value, max) =>
    `<label>${label}<input type="number" min="0" max="${max}" value="${value}" name="${key}" required></label>`;
  async function peek(name, row = 0, column = 0, indices, reveal = false) {
    const current = ++request;
    try {
      const r = await stPost("/api/study/tensor", { path: o.path, name, row, column, indices });
      if (!box.isConnected || current !== request) return;
      const axes = r.slice.map((v, i) => field("axis" + i, i === 0 && /_exps\./.test(r.name) ? "Expert index" : `Axis ${i + 1} index`, v, r.shape[i] - 1));
      const values = r.values.map((v, i) =>
        `<tr><th scope="row">${fmtInt(r.row + i)}</th>${v.map(x => `<td>${esc(typeof x === "number" ? f32(x) : x)}</td>`).join("")}</tr>`).join("");
      const headers = r.values[0].map((_, i) => `<th scope="col">${fmtInt(r.column + i)}</th>`).join("");
      const endRow = r.row + r.values.length, endColumn = r.column + r.values[0].length;
      el.innerHTML = `<h2 class="mono">${esc(r.name)}</h2><p class="desc"><b>${esc(r.role)}.</b> ${esc(r.explain)}<br>
        ${esc(r.type)} · ${stDims(r.shape)} · ${fmtInt(r.n)} numbers · ${fmtBytes(r.bytes)}<br>
        <span class="mono">${esc(r.shard)} · byte ${fmtInt(r.offset)}</span></p>
        <form class="row st-tile-fields" aria-label="Choose a tensor window">
          ${axes.join("")}${field("row", "First row", r.row, r.n_rows - 1)}${field("column", "First column", r.column, r.n_cols - 1)}
          <button class="sm" type="submit">Read values</button></form>
        <div class="st-scroll"><table class="st-values"><thead><tr><th>Row / column</th>${headers}</tr></thead><tbody>${values}</tbody></table></div>
        <div class="row st-tile-fields"><button class="sm" data-move="prevRows"${r.row === 0 ? " disabled" : ""}>Previous rows</button>
          <button class="sm" data-move="nextRows"${endRow >= r.n_rows ? " disabled" : ""}>Next rows</button>
          <button class="sm" data-move="prevCols"${r.column === 0 ? " disabled" : ""}>Previous columns</button>
          <button class="sm" data-move="nextCols"${endColumn >= r.n_cols ? " disabled" : ""}>Next columns</button></div>
        <p class="small muted">Showing ${r.stats.of} values. Rows ${fmtInt(r.row)}–${fmtInt(endRow - 1)} of ${fmtInt(r.n_rows)} · columns ${fmtInt(r.column)}–${fmtInt(endColumn - 1)} of ${fmtInt(r.n_cols)}. Indices start at zero.</p>`;
      el.querySelector("form").onsubmit = e => {
        e.preventDefault();
        const values = new FormData(e.target);
        peek(name, Number(values.get("row")), Number(values.get("column")), r.slice.map((_, i) => Number(values.get("axis" + i))));
      };
      const moves = { prevRows: [Math.max(0, r.row - 8), r.column], nextRows: [endRow, r.column],
        prevCols: [r.row, Math.max(0, r.column - 10)], nextCols: [r.row, endColumn] };
      el.querySelectorAll("[data-move]").forEach(b => b.onclick = () => peek(name, ...moves[b.dataset.move], r.slice));
      if (reveal) el.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    } catch (e) {
      if (box.isConnected && current === request) el.innerHTML = `<div class="note bad">${esc(e.message)}</div>`;
    }
  }
  const bind = area => area.querySelectorAll("[data-t]").forEach(button => {
    button.onclick = () => peek(button.dataset.t, 0, 0, undefined, true);
  });
  function showLayer(i) {
    const l = o.layers.find(x => x.index === i) ?? o.layers[0];
    if (!l) return;
    ST.layer = l.index;
    box.querySelector("#stStripBox").innerHTML = stStrip(o.layers, l.index);
    box.querySelectorAll("[data-l]").forEach(button => button.onclick = () => showLayer(Number(button.dataset.l)));
    const panel = box.querySelector("#stLayer");
    panel.innerHTML = `<div class="row"><h2 class="grow">Layer ${l.index} · ${esc(l.kinds.join(" + "))}</h2>
      <label><input class="st-find" type="search" placeholder="Filter tensors" aria-label="Filter this layer’s tensors"></label></div>
      <p class="desc">${fmtInt(l.tensors.length)} tensors · ${fmtParams(l.params)} weights · ${fmtBytes(l.bytes)}${l.notes.length ? " · " + esc(l.notes.join(" · ")) : ""}</p>
      ${l.state.map(s => `<p class="small"><b>${esc(s.what)}</b> · ${esc(s.formula)}</p>`).join("")}
      <div class="st-layer-table">${table(l.tensors)}</div>`;
    const area = panel.querySelector(".st-layer-table");
    panel.querySelector("input").oninput = e => {
      const query = e.target.value.trim().toLowerCase();
      const matches = l.tensors.filter(t => t.name.toLowerCase().includes(query) || t.role.toLowerCase().includes(query));
      area.innerHTML = matches.length ? table(matches) : '<p class="muted">No matching tensors in this layer.</p>';
      bind(area);
    };
    bind(area);
  }
  bind(box);
  showLayer(ST.layer);
} });

/* ---------------------------------------------------------------- the maths */
function stOps(ops, from) {
  return ops.map((op, i) => `<div class="st-op"><b>${from + i}</b><div><h3>${esc(op.title)}${op.status !== "checked" ? ` <span class="badge warn" title="Not run and compared here">${op.status === "source" ? "from llama.cpp source" : "read from tensor names"}</span>` : ""}</h3>
    <div class="muted">${esc(op.say)}</div>${op.math.length ? `<div class="st-math">${op.math.map(esc).join("\n")}</div>` : ""}
    ${op.tensors.map(t => `<span class="st-ten">${esc(t.part)}: ${esc(t.name)} [${stDims(t.shape)}] ${esc(t.type)}</span>`).join("")}</div></div>`).join("");
}
const stRanges = a => a.reduce((r, n) => { const l = r[r.length - 1]; if (l && n === l[1] + 1) l[1] = n; else r.push([n, n]); return r; }, []).map(([x, y]) => x === y ? x : x + "–" + y).join(", ");

STUDY_TABS.push({ id: "maths", label: "How it works", show(box) {
  const p = ST.p;
  let n = 1;
  const block = (title, sub, ops) => { const h = `<div class="card"><h2>${esc(title)}</h2>${sub ? `<p class="desc">${esc(sub)}</p>` : ""}${stOps(ops, n)}</div>`; n += ops.length; return h; };
  box.innerHTML = `<div class="note ${ST.o.engine.supported ? "ok" : "warn"}" style="margin-bottom:12px">${esc(p.status_note)}</div>
    ${block("Before the layers", "", p.pre)}
    ${p.types.map(t => block(t.label, `Layers ${stRanges(t.layers)} (${t.layers.length} of ${p.n_layers}). Tensor names are shown for layer ${t.layers[0]}.`, t.ops)).join("")}
    ${block("After the last layer", "", p.post)}`;
} });

/* ---------------------------------------------------------------- settings */
STUDY_TABS.push({ id: "settings", label: "Settings", show(box) {
  box.innerHTML = `<div class="card"><h2>Settings stored in the file</h2><p class="desc">The numbers a program needs to run these weights.</p>
    <div class="st-scroll"><table class="t"><thead><tr><th>Setting</th><th>Value</th><th>Meaning</th><th>Name in the file</th></tr></thead><tbody>
    ${ST.o.settings.map(s => `<tr><td>${esc(s.label)}</td><td class="mono">${esc(s.value)}</td><td class="muted">${esc(s.explain)}</td><td class="mono muted">${esc(s.key)}</td></tr>`).join("")}</tbody></table></div></div>`;
} });

/* ---------------------------------------------------------------- the generated program */
function stScore(r) {
  if (!r) return "";
  const p = v => v == null ? "—" : (100 * v).toFixed(2) + "%";
  const sci = v => v == null ? "—" : Number(v).toExponential(2);
  const difference = r.difference == null ? "unavailable" : (100 * r.difference).toFixed(3) + " percentage points";
  const checked = r.probability_positions ?? r.positions;
  const isPt = r.mode === "pytorch";
  const refName = r.reference_backend || "llama.cpp";
  const ptChecks = isPt ? `<p class="desc mono" style="margin:6px 0">
      FP32 max logit diff vs trace_core: <b>${sci(r.fp32_max_logit_diff)}</b> ·
      KV-cache diff: <b>${sci(r.kv_cache_max_diff)}</b> ·
      SDPA vs eager: <b>${sci(r.sdpa_vs_eager_max_diff)}</b> ·
      Batch padding: <b>${sci(r.batch_padding_max_diff)}</b> ·
      Autograd + checkpointing: <span class="badge ${r.autograd_ok ? "ok" : "warn"}">${r.autograd_ok ? "PASS" : "FAIL"}</span></p>` : "";
  return `<div class="card st-score"><h2>${isPt ? `Native PyTorch verification (vs ${esc(refName)})` : "NumPy score against llama.cpp"}</h2>
    <p><b>${r.agreement}%</b> next-token agreement · ${r.matches ?? Math.round(r.positions * r.agreement / 100)} / ${r.positions}
      <span class="badge ${r.passed ? "ok" : "warn"}">${r.passed ? "Target met on this run" : "Benchmark criteria unmet"}</span></p>
    ${ptChecks}
    <p class="desc">Token IDs matched on ${r.tokenizer} prompts. Mean probability gap ${difference} across ${checked}/${r.positions} positions with aligned reference probabilities.
      Both programs advance one token at a time along the same continuation. The target requires 95% agreement, identical tokenization and a mean gap of at most two points on at least 95% of the positions.</p>
    <div class="st-scroll"><table class="t"><thead><tr><th>Prompt / step</th><th>${esc(refName)}</th><th>Probability</th><th>This program</th><th>Probability</th></tr></thead><tbody>
    ${r.rows.map(x => `<tr><td class="muted">${esc(x.text)} · ${x.step}</td><td class="mono" title="Token ID ${x.llama_id}">${esc(JSON.stringify(x.llama))}</td><td class="mono">${p(x.p_llama)}</td>
      <td class="mono" title="Token ID ${x.ours_id}">${esc(JSON.stringify(x.ours))} ${x.same ? "" : `<span class="badge warn">differs</span>`}</td><td class="mono">${p(x.p_ours)}</td></tr>`).join("")}</tbody></table></div></div>`;
}

STUDY_TABS.push({ id: "code", label: "Code", show(box) {
  const c = ST.o.code;
  const pt = c.pytorch || { supported: false, reason: "" };
  const desc = pt.supported
    ? "Generate a dedicated, Hugging Face–compatible Native PyTorch nn.Module (model_pytorch.py or multi-file .zip package) with split-half RoPE un-permutation, SDPA/eager attention, batching, streaming, autograd & gradient checkpointing — or a lightweight NumPy / llama.cpp runner."
    : (c.supported
        ? "The standalone NumPy implementation needs the original GGUF. " + (pt.reason ? esc(pt.reason) : "")
        : esc(c.reason) + " You can generate a runner and tensor inventory for an installed llama.cpp backend that supports this architecture.");
  box.innerHTML = `<div class="card"><h2>Program from this file</h2>
      <p class="desc">${desc}</p>
      <div class="row" style="flex-wrap:wrap;gap:8px">
        ${pt.supported ? '<button class="primary" id="stGenPt">Generate PyTorch (model_pytorch.py)</button><button id="stZipPt">Download HF package (.zip)</button><button id="stRunPt">Verify &amp; Score PyTorch</button>' : ""}
        ${c.supported ? `<button ${pt.supported ? "" : 'class="primary" '}id="stGen">Generate NumPy (model.py)</button><button id="stRun">Score NumPy vs llama.cpp</button>` : ""}
        <button id="stGenNative">Generate local llama.cpp runner</button></div></div>
    <div id="stScorePtBox">${stScore(ST.o.score_pytorch)}</div>
    <div id="stScoreBox">${stScore(ST.o.score)}</div><div id="stCodeBox"></div>`;
  const show = r => {
    const el = box.querySelector("#stCodeBox");
    const file = r.file.split(/[\\/]/).at(-1);
    el.innerHTML = `<div class="card"><div class="row"><h2 class="grow">${esc(file)} · ${fmtInt(r.lines)} lines</h2><button class="sm" id="stCopy">Copy</button><button class="sm" id="stSave">Download</button></div>
      <p class="small muted mono" style="margin:2px 0 0">saved as ${esc(r.file)}</p><pre class="st-code" tabindex="0"></pre></div>`;
    el.querySelector("pre").textContent = r.code;
    el.querySelector("#stCopy").onclick = () => navigator.clipboard.writeText(r.code).then(() => toast("Copied"), () => toast("Copying is blocked here", true));
    el.querySelector("#stSave").onclick = () => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([r.code], { type: "text/x-python" })); a.download = file; a.click(); URL.revokeObjectURL(a.href); };
  };
  if (ST.code) show(ST.code);
  const generate = async mode => {
    const path = ST.path;
    try {
      const r = await stPost("/api/study/code", { path, mode });
      if (box.isConnected && ST.path === path) { ST.code = r; show(r); }
    } catch (e) { toast(e.message, true); }
  };
  box.querySelector("#stGenNative").onclick = () => generate("native");
  if (pt.supported) {
    box.querySelector("#stGenPt").onclick = () => generate("pytorch");
    box.querySelector("#stZipPt").onclick = async () => {
      try {
        const res = await fetch("/api/study/code/package", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: ST.path }),
        });
        if (!res.ok) {
          const j = await res.json().catch(() => ({}));
          throw new Error(j.error || `HTTP ${res.status}`);
        }
        const blob = await res.blob();
        const cd = res.headers.get("Content-Disposition") || "";
        const m = cd.match(/filename="([^"]+)"/);
        const fname = m ? m[1] : "model_pytorch_package.zip";
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = fname;
        a.click();
        URL.revokeObjectURL(a.href);
      } catch (e) { toast(e.message, true); }
    };
    box.querySelector("#stRunPt").onclick = async () => {
      const path = ST.path;
      try {
        const r = await runTask("Verifying & scoring Native PyTorch program…", "/api/study/code/score", { path, mode: "pytorch" });
        if (ST.path !== path) return;
        ST.o.score_pytorch = r;
        const el = box.querySelector("#stScorePtBox");
        if (el) el.innerHTML = stScore(r);
      } catch (e) { toast(e.message, true); }
    };
  }
  if (!c.supported) return;
  box.querySelector("#stGen").onclick = () => generate("numpy");
  box.querySelector("#stRun").onclick = async () => {
    const path = ST.path;
    try {
      const r = await runTask("Scoring the generated NumPy program against llama.cpp…", "/api/study/code/score", { path, mode: "numpy" });
      if (ST.path !== path) return;
      ST.o.score = r; const el = box.querySelector("#stScoreBox"); if (el) el.innerHTML = stScore(r);
    } catch (e) { toast(e.message, true); }
  };
} });

/* opened at a Study address (reload, or a saved link), once the other Study scripts have added their tabs */
addEventListener("DOMContentLoaded", () => { const h = decodeURIComponent(location.hash.slice(1)); if (isStudyHash(h)) openStudy(h.slice(6) || null); });
