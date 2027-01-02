/* Surgery & Adapters tab: universal HF/local multi-dataset mixer, weight-aware recommender,
   ultra-low-resource LoRA adapter training, surgical weight editing, and simple dual export. */
(() => {
  const COLORS = ["#005fb8", "#1a7f37", "#d97706", "#7c3aed", "#c62828", "#0d9488", "#be185d", "#475569"];
  const ALL_MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

  const SG = {
    ws: null,
    sources: [],           // active mixture items
    totalSamples: 200,
    valRatio: 0.15,
    preset: "balanced",
    probeN: 16,
    hfQuery: "",
    hfToken: "",
    hfResults: [],
    pendingInspect: null,  // currently inspected HF dataset before "Add to Mixture"
    recommendation: null,
    mode: "lora",          // "lora" | "surgical"
    lora: {
      name: "my_adapter",
      engine: "auto",
      rank: 8,
      lora_alpha: 16,
      learning_rate: 1.5e-4,
      target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
      target_layers: "all",
      epochs: 2,
      grad_accum_steps: 8,
      max_seq_len: 384,
      cache_budget_mb: 0,
      export_dtype: "F16",
      protect_normal: true,
      natural_knowledge: true,
      use_rslora: true,
      lora_plus_ratio: 4.0,
      neftune_alpha: 5.0,
      use_dora: false,
      kl_weight: 0.12,
      adaptive_kl: true,
      kl_target: 0.05,
      kl_max_weight: 0.75,
      z_loss_weight: 0.0001,
      early_stop_loss: 0.15,
      early_stop_patience: 2,
      prefix_cache_mb: 192,
      init_mode: "standard",
      use_lora_pro: false,
      rho1_keep_ratio: 0.55,
      rho1_floor: 0.25,
      use_alpha_edit_nullspace: false,
      use_less_coreset: false,
      less_keep_ratio: 0.5,
      qat_ste_ratio: 0.0,
      pack_sequences: true,
      kl_every: 2,
    },
    fullFt: { name: "fft_1", mode: "apollo_mini", epochs: 1, learning_rate: 5e-5, rank: 8 },
    align: { name: "align_1", method: "orpo", epochs: 1, learning_rate: 5e-5, dataJson: '[{"prompt":"Hi","chosen":"Hello! How can I help?","rejected":"no"}]' },
    mm: { name: "mm_tuned", steps: 8, lr: 5e-3, train_vision: false, info: null },
    mem: { mode: "auto", limit_gb: null, no_repack: "auto", total_gb: 0, avail_gb: 0, effective_budget_gb: 0 },
    mergePrecision: "smart",
    verifyReport: null,
    surg: {
      name: "my_fix",
      mode: "general",
      part: "mlp",
      layer: "",
      rank: 4,
      strength: 0.5,
      margin: 1.0,
      max_fixes: 48,
      max_protect: 48,
    },
    runningJid: null,
    logs: [],
    history: [],           // live train_step points
    lastSurgical: null,
    adapters: [],
    edits: [],
    enginePlan: null,
    esftProfile: null,
    hwPlan: null,
    shards: [],
    diagReport: null,
    composeSelected: [],
    composeMethod: "dare_ties",
    composeDensity: 0.5,
    composeDrop: 0.0,
    composeOut: "composed_adapter",
    shardName: "corpus_shard",
    shardPaths: "",
    shardKeep: 5000,
    shardSeqLen: 512,
  };

  function el(id) { return document.getElementById(id); }

  function nextSourceId() {
    let i = SG.sources.length + 1;
    while (SG.sources.some(s => s.source_id === "ds_" + i)) i++;
    return "ds_" + i;
  }

  function sumPct() {
    return SG.sources.reduce((a, s) => a + Math.max(0, Number(s.mix_pct) || 0), 0);
  }

  function computePreviewQuotas() {
    const tot = Math.max(1, Number(SG.totalSamples) || 1);
    const s = sumPct() || 1;
    return SG.sources.map(src => {
      const pct = Math.max(0, Number(src.mix_pct) || 0) / s * 100;
      return { pct, quota: Math.round(tot * pct / 100) };
    });
  }

  function normalizeTo100() {
    const s = sumPct();
    if (!SG.sources.length || s <= 0) return;
    let acc = 0;
    SG.sources.forEach((src, i) => {
      if (i === SG.sources.length - 1) {
        src.mix_pct = Math.max(0, +(100 - acc).toFixed(2));
      } else {
        src.mix_pct = +(Math.max(0, Number(src.mix_pct) || 0) / s * 100).toFixed(2);
        acc += src.mix_pct;
      }
    });
    render();
  }

  function equalSplit() {
    const n = SG.sources.length;
    if (!n) return;
    let acc = 0;
    SG.sources.forEach((src, i) => {
      if (i === n - 1) src.mix_pct = +(100 - acc).toFixed(2);
      else { src.mix_pct = +(100 / n).toFixed(2); acc += src.mix_pct; }
    });
    render();
  }

  async function refreshSaved() {
    if (!S.ws) return;
    try { SG.adapters = await api("GET", wsUrl("/surgery/lora")); } catch { SG.adapters = []; }
    try { SG.edits = await api("GET", wsUrl("/fix")); } catch { SG.edits = []; }
    try { SG.enginePlan = await api("GET", wsUrl(`/surgery/engine-plan?engine=${encodeURIComponent(SG.lora.engine || "auto")}`)); } catch { SG.enginePlan = null; }
    try { SG.hwPlan = await api("GET", wsUrl(`/surgery/hardware-plan?dataset_rows=${encodeURIComponent(SG.totalSamples || 0)}`)); } catch { SG.hwPlan = null; }
    try { SG.shards = await api("GET", wsUrl("/surgery/shards")); } catch { SG.shards = []; }
  }

  async function streamJob(url, payload, onEvent) {
    SG.logs = [];
    const started = await api("POST", url, payload);
    const jid = started.job;
    SG.runningJid = jid;
    renderRunStatus();
    try {
      const resp = await fetch(`/api/jobs/${jid}/events`);
      if (!resp.ok || !resp.body) throw new Error("Could not stream job progress.");
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const pkt = JSON.parse(line);
          for (const l of (pkt.log || [])) SG.logs.push(l);
          for (const ev of (pkt.stream || [])) onEvent && onEvent(ev);
          renderRunStatus();
          if (pkt.status !== "running") {
            SG.runningJid = null;
            if (pkt.status === "error") throw new Error(pkt.error || "Task failed");
            return pkt.result;
          }
        }
      }
    } finally {
      SG.runningJid = null;
    }
  }

  function buildLossSVG() {
    const pts = SG.history.filter(p => p.train_loss != null || p.val_loss != null);
    if (!pts.length) {
      return `<svg class="sg-chart" viewBox="0 0 600 150"><text x="300" y="80" text-anchor="middle" fill="var(--faint)" font-size="12">Loss curve will appear here once training starts</text></svg>`;
    }
    const W = 600, H = 150, pad = 28;
    const vals = [];
    pts.forEach(p => { if (p.train_loss != null) vals.push(p.train_loss); if (p.val_loss != null) vals.push(p.val_loss); });
    const minV = Math.min(...vals) * 0.92;
    const maxV = Math.max(...vals, minV + 0.1) * 1.05;
    const maxStep = Math.max(1, pts[pts.length - 1].total_steps || pts[pts.length - 1].step || 1);
    const xOf = st => pad + (st / maxStep) * (W - 2 * pad);
    const yOf = v => H - pad - ((v - minV) / Math.max(1e-6, maxV - minV)) * (H - 2 * pad);

    const tLine = pts.filter(p => p.train_loss != null).map(p => `${xOf(p.step).toFixed(1)},${yOf(p.train_loss).toFixed(1)}`).join(" ");
    const vPts = pts.filter(p => p.val_loss != null);
    const vLine = vPts.map(p => `${xOf(p.step).toFixed(1)},${yOf(p.val_loss).toFixed(1)}`).join(" ");

    return `<svg class="sg-chart" viewBox="0 0 ${W} ${H}">
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="var(--line2)" />
      <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="var(--line2)" />
      <text x="6" y="${pad + 4}" font-size="10" fill="var(--muted)">${maxV.toFixed(2)}</text>
      <text x="6" y="${H - pad}" font-size="10" fill="var(--muted)">${minV.toFixed(2)}</text>
      <text x="${W - pad}" y="${H - 8}" text-anchor="end" font-size="10" fill="var(--muted)">step ${maxStep}</text>
      ${tLine ? `<polyline fill="none" stroke="var(--accent)" stroke-width="2" points="${tLine}" />` : ""}
      ${vLine ? `<polyline fill="none" stroke="var(--ok)" stroke-width="2" stroke-dasharray="4 3" points="${vLine}" />` : ""}
      ${vPts.map(p => `<circle cx="${xOf(p.step).toFixed(1)}" cy="${yOf(p.val_loss).toFixed(1)}" r="3" fill="var(--ok)" />`).join("")}
      <text x="${W - 140}" y="18" font-size="10.5" fill="var(--accent)">— train loss</text>
      <text x="${W - 65}" y="18" font-size="10.5" fill="var(--ok)">-- val loss</text>
    </svg>`;
  }

  function renderRunStatus() {
    const mon = el("sgMonitor");
    if (!mon) return;
    const last = SG.history[SG.history.length - 1];
    mon.innerHTML = `
      ${SG.history.length ? `
      <div class="sg-metrics">
        <div class="sg-metric"><span>Step</span><b>${last.step || 0} / ${last.total_steps || "?"}</b></div>
        <div class="sg-metric"><span>Train loss</span><b>${last.train_loss != null ? last.train_loss.toFixed(3) : "—"}</b></div>
        <div class="sg-metric"><span>Val loss</span><b>${last.val_loss != null ? last.val_loss.toFixed(3) : "—"}</b></div>
        <div class="sg-metric"><span>Speed</span><b>${last.tok_per_s != null ? last.tok_per_s.toFixed(0) + " tok/s" : "—"}</b></div>
        <div class="sg-metric"><span>Memory</span><b>${last.rss_mb != null ? last.rss_mb.toFixed(0) + " MB" : "—"}</b></div>
        <div class="sg-metric"><span>ETA</span><b>${last.eta_s != null ? Math.round(last.eta_s) + " s" : "—"}</b></div>
      </div>` : ""}
      ${SG.mode === "lora" ? buildLossSVG() : ""}
      ${last && last.val_by_category && Object.keys(last.val_by_category).length ? `
        <div class="sg-pills">${Object.entries(last.val_by_category).map(([k, v]) =>
          `<span class="sg-pill">${esc(k)}: val ${Number(v).toFixed(3)}</span>`).join("")}</div>` : ""}
      ${SG.logs.length ? `<div class="sg-log" id="sgLogBox">${esc(SG.logs.slice(-120).join("\n"))}</div>` : ""}`;
    const lb = el("sgLogBox");
    if (lb) lb.scrollTop = lb.scrollHeight;
    const stopBtn = el("sgStopBtn");
    const runBtn = el("sgRunBtn");
    if (stopBtn) stopBtn.classList.toggle("hidden", !SG.runningJid);
    if (runBtn) runBtn.disabled = !!SG.runningJid;
  }

  function render() {
    const root = el("tab-surgery");
    if (!root) return;
    const qInfo = computePreviewQuotas();
    const totalPct = sumPct();
    const pi = SG.pendingInspect;
    const rec = SG.recommendation;

    root.innerHTML = `
      <!-- APP RAM BUDGET BAR -->
      <div class="card" style="padding:10px 14px;margin-bottom:10px">
        <div class="sg-row" style="justify-content:space-between;flex-wrap:wrap;gap:8px">
          <div class="small">
            <b>App RAM Budget</b> ·
            <span class="muted">${SG.mem.total_gb ? `Free ${SG.mem.avail_gb} / ${SG.mem.total_gb} GB · Active limit: <b>${SG.mem.mode === "auto" ? `Auto (${SG.mem.effective_budget_gb} GB)` : `${SG.mem.limit_gb} GB`}</b>` : "Loading…"}</span>
          </div>
          <div class="sg-row" style="gap:8px">
            <label class="small">RAM Limit
              <select id="sgMemPreset">
                <option value="auto" ${SG.mem.mode === "auto" ? "selected" : ""}>Auto (Chrome-safe)</option>
                ${[8, 12, 16, 20, 24].map(g => `<option value="${g}" ${SG.mem.mode === "manual" && Math.round(SG.mem.limit_gb || 0) === g ? "selected" : ""}>${g} GB</option>`).join("")}
                <option value="custom" ${SG.mem.mode === "manual" && ![8, 12, 16, 20, 24].includes(Math.round(SG.mem.limit_gb || 0)) ? "selected" : ""}>Custom…</option>
              </select>
            </label>
            <input id="sgMemCustom" type="number" min="2" max="512" step="0.5" value="${SG.mem.limit_gb || 16}" class="${SG.mem.mode === "manual" && ![8, 12, 16, 20, 24].includes(Math.round(SG.mem.limit_gb || 0)) ? "" : "hidden"}" style="width:66px" placeholder="GB">
            <label class="small">Big-Model Low-RAM (--no-repack)
              <select id="sgNoRepack">
                <option value="auto" ${SG.mem.no_repack === "auto" ? "selected" : ""}>Auto</option>
                <option value="on" ${SG.mem.no_repack === "on" ? "selected" : ""}>Always On</option>
                <option value="off" ${SG.mem.no_repack === "off" ? "selected" : ""}>Off</option>
              </select>
            </label>
            <button class="sm" id="sgMemSaveBtn">Save RAM</button>
          </div>
        </div>
      </div>

      <!-- STEP 1: DATASETS -->
      <div class="card">
        <div class="sg-head">
          <h2><span class="sg-step">1</span>Choose datasets &amp; mix ratios</h2>
          <div class="sg-row">
            <button class="sm" id="sgUploadBtn">Upload local file…</button>
            <input type="file" id="sgFileIn" accept=".jsonl,.ndjson,.json,.csv,.tsv,.txt" class="hidden">
          </div>
        </div>
        <p class="desc" style="margin-top:0">
          Add <b>any Hugging Face dataset</b> (search by name or paste its URL/ID) or upload local <code>.jsonl</code>, <code>.json</code>, <code>.csv</code>, <code>.tsv</code>, or <code>.txt</code> files.
          Pick how much of each dataset to use and what <b>% share</b> each category gets (e.g. 25%, 25%, 25%, 12.5%, 12.5%).
        </p>

        <div class="sg-row">
          <input id="sgHfInput" value="${esc(SG.hfQuery)}" placeholder="Search or paste HF dataset (e.g. openai/gsm8k, tatsu-lab/alpaca)" style="flex:1;min-width:240px">
          <button class="sm" id="sgHfSearch">Search HF</button>
          <button class="sm primary" id="sgHfInspect">Inspect dataset</button>
          <input id="sgHfToken" type="password" value="${esc(SG.hfToken)}" placeholder="Optional HF token (gated)" style="width:175px" title="Only needed for private or gated Hugging Face datasets">
        </div>

        ${SG.hfResults.length ? `
          <div class="sg-results">
            ${SG.hfResults.map(r => `<button class="sg-hit" data-pick-hf="${esc(r.repo_id)}" title="${esc(r.description)}">
              <b>${esc(r.repo_id)}</b> ${r.gated ? "🔒" : ""} <span class="muted">(${fmtInt(r.downloads)} dl)</span>
            </button>`).join("")}
          </div>` : ""}

        ${pi ? `
          <div class="sg-preview">
            <div class="sg-row" style="justify-content:space-between">
              <div><b>${esc(pi.repo_id)}</b> · <span class="sg-pill ok">${esc(pi.detected_mapping.kind)} format</span>
                <span class="small muted">${fmtInt(pi.total_rows)} rows · columns: ${esc(pi.columns.slice(0, 8).join(", "))}</span></div>
              <button class="sm" id="sgCancelInspect">Close</button>
            </div>
            ${pi.note ? `<p class="sg-help">${esc(pi.note)}</p>` : ""}
            <div class="sg-row" style="margin-top:8px">
              <label class="small">Config <select id="sgPiCfg">${Object.keys(pi.configs).map(c => `<option ${c === pi.selected_config ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>
              <label class="small">Split <select id="sgPiSplit">${(pi.configs[pi.selected_config] || []).map(s => `<option ${s === pi.selected_split ? "selected" : ""}>${esc(s)}</option>`).join("")}</select></label>
              <label class="small">Category label <input id="sgPiCat" value="${esc(pi.repo_id.split("/").pop())}" style="width:140px"></label>
              <label class="small">Use <input type="number" id="sgPiTake" value="10" min="0.1" step="0.5" style="width:65px">
                <select id="sgPiMode"><option value="percent">% of dataset</option><option value="count">rows</option></select></label>
              <button class="sm primary" id="sgPiAdd">Add to mixture</button>
            </div>
            <details class="sg-adv">
              <summary>Preview sample rows &amp; override columns (optional)</summary>
              <div class="sg-grid">
                <div class="sg-field"><label>Format</label><select id="sgMapKind">
                  ${["auto", "chat", "qa", "text"].map(k => `<option ${k === pi.detected_mapping.kind ? "selected" : ""}>${k}</option>`).join("")}</select></div>
                <div class="sg-field"><label>Question / Prompt col</label><input id="sgMapQ" value="${esc(pi.detected_mapping.question_col || "")}"></div>
                <div class="sg-field"><label>Answer / Output col</label><input id="sgMapA" value="${esc(pi.detected_mapping.answer_col || "")}"></div>
                <div class="sg-field"><label>Messages / Chat col</label><input id="sgMapM" value="${esc(pi.detected_mapping.messages_col || "")}"></div>
                <div class="sg-field"><label>Plain text col</label><input id="sgMapT" value="${esc(pi.detected_mapping.text_col || "")}"></div>
              </div>
              <pre class="sg-log">${esc(JSON.stringify(pi.preview_rows.slice(0, 2), null, 2).slice(0, 1200))}</pre>
            </details>
          </div>` : ""}

        ${SG.sources.length ? `
          <div class="sg-bar">
            ${qInfo.map((q, i) => `<div class="sg-bar-seg" style="width:${q.pct}%;background:${COLORS[i % COLORS.length]}" title="${esc(SG.sources[i].category)}: ${q.pct.toFixed(1)}%"></div>`).join("")}
          </div>
          <div class="sg-legend">
            ${qInfo.map((q, i) => `<span><i class="sg-dot" style="background:${COLORS[i % COLORS.length]}"></i>${esc(SG.sources[i].category)} <b>${q.pct.toFixed(1)}%</b> (${q.quota} rows)</span>`).join("")}
          </div>
          <div style="overflow-x:auto">
            <table class="t">
              <thead><tr><th>Category</th><th>Source</th><th>Take from dataset</th><th>Mix share %</th><th title="Keep this dataset as a floor to reduce forgetting">Anchor</th><th>Rows</th><th></th></tr></thead>
              <tbody>
                ${SG.sources.map((src, i) => `<tr>
                  <td><i class="sg-dot" style="background:${COLORS[i % COLORS.length]}"></i>
                    <input data-si="${i}" data-k="category" value="${esc(src.category)}" style="width:120px"></td>
                  <td class="small mono">${esc(src.origin === "huggingface" ? `${src.repo_id} (${src.split})` : src.filename || "local")}<br>
                    <span class="muted">${src.total_rows ? fmtInt(src.total_rows) + " rows" : ""} · ${esc(src.mapping?.kind || "auto")}</span></td>
                  <td class="small">
                    <div class="sg-row" style="gap:4px">
                      <input type="number" min="0.1" step="0.5" data-si="${i}" data-k="take_value" value="${src.take_value}" style="width:60px">
                      <select data-si="${i}" data-k="take_mode" style="width:70px">
                        <option value="percent" ${src.take_mode === "percent" ? "selected" : ""}>%</option>
                        <option value="count" ${src.take_mode === "count" ? "selected" : ""}>rows</option>
                      </select>
                      <select data-si="${i}" data-k="sampling" style="width:78px">
                        <option value="strided" ${src.sampling === "strided" ? "selected" : ""}>spread</option>
                        <option value="random" ${src.sampling === "random" ? "selected" : ""}>random</option>
                        <option value="first" ${src.sampling === "first" ? "selected" : ""}>first</option>
                      </select>
                    </div>
                  </td>
                  <td>
                    <div class="sg-row" style="gap:4px">
                      <input type="range" min="0" max="100" step="0.5" data-si="${i}" data-k="mix_pct" value="${src.mix_pct}" style="width:75px">
                      <input type="number" min="0" max="100" step="0.5" data-si="${i}" data-k="mix_pct" value="${src.mix_pct}" style="width:58px">
                    </div>
                  </td>
                  <td style="text-align:center"><input type="checkbox" data-si="${i}" data-k="is_anchor" ${src.is_anchor ? "checked" : ""}></td>
                  <td class="mono small">${qInfo[i].quota}</td>
                  <td><button class="sm" data-rm="${i}">×</button></td>
                </tr>`).join("")}
              </tbody>
            </table>
          </div>
          <div class="sg-row" style="margin-top:10px">
            <label class="small">Total examples <input type="number" id="sgTotal" min="4" max="20000" value="${SG.totalSamples}" style="width:78px"></label>
            <label class="small">Hold out for checking <input type="number" id="sgValPct" min="0" max="40" value="${Math.round(SG.valRatio * 100)}" style="width:58px">%</label>
            <span class="small ${Math.abs(totalPct - 100) > 0.5 ? "bad" : "muted"}">Sum: ${totalPct.toFixed(1)}%</span>
            <button class="sm" id="sgNormBtn">Auto-balance to 100%</button>
            <button class="sm" id="sgEqBtn">Equal split</button>
          </div>` : `<p class="sg-help" style="margin-top:10px">No datasets added yet. Search or inspect a Hugging Face dataset above, or upload a local file.</p>`}
      </div>

      <!-- STEP 2: AUTO-RECOMMEND -->
      <div class="card">
        <div class="sg-head">
          <h2><span class="sg-step">2</span>Auto-recommend best mix &amp; settings</h2>
          <div class="sg-row">
            <label class="small">Speed / depth
              <select id="sgPreset">
                <option value="fast" ${SG.preset === "fast" ? "selected" : ""}>Fast (minimal CPU/RAM)</option>
                <option value="balanced" ${SG.preset === "balanced" ? "selected" : ""}>Balanced (recommended)</option>
                <option value="thorough" ${SG.preset === "thorough" ? "selected" : ""}>Thorough (best quality)</option>
              </select>
            </label>
            <button class="sm" id="sgFreeRamBtn" ${SG.runningJid ? "disabled" : ""} title="Unload the cached base model and free RAM">Free RAM</button>
            <button class="primary" id="sgRecBtn" ${!SG.sources.length || SG.runningJid ? "disabled" : ""}>Recommend Optimal Mix</button>
          </div>
        </div>
        <p class="desc" style="margin-top:0">
          Inspects this model's <b>actual weights &amp; bit-width</b> plus a small sample of each dataset to recommend the best mode,
          how much of each dataset to use, exact mix %, and safe training settings.
        </p>

        ${rec ? `
          <div class="sg-preview">
            <div class="sg-pills">
              <span class="sg-pill ok">Best mode: <b>${rec.recommended_mode === "lora" ? "LoRA Adapter" : "Surgical Weight Fix"}</b></span>
              <span class="sg-pill">Recommended total: <b>${rec.total_samples}</b> rows</span>
              <span class="sg-pill">Model: <b>${esc(rec.weight_profile.dominant_layer_quant || rec.weight_profile.quant_class)}</b> (${rec.weight_profile.layer_bits_per_weight || rec.weight_profile.bits_per_weight} bits/wt)</span>
              <span class="sg-pill">Rank <b>${rec.lora_hyperparams.rank}</b> · LR <b>${rec.lora_hyperparams.learning_rate}</b> · Epochs <b>${rec.lora_hyperparams.epochs}</b></span>
            </div>
            <p class="small">${esc(rec.mode_reason)}</p>
            ${(rec.weight_notes || []).map(n => `<div class="sg-pill" style="display:block;border-radius:var(--radius);margin:4px 0">${esc(n)}</div>`).join("")}
            ${(rec.conflicts || []).map(c => `<div class="sg-pill warn" style="display:block;border-radius:var(--radius);margin:4px 0">${esc(c.warning)}</div>`).join("")}
            <table class="t" style="margin-top:8px">
              <thead><tr><th>Category</th><th>Model loss</th><th>Missed tokens</th><th>Use from dataset</th><th>Mix share</th><th>Why</th></tr></thead>
              <tbody>
                ${rec.sources.map(s => `<tr>
                  <td><b>${esc(s.category)}</b> ${s.is_anchor ? `<span class="sg-pill">anchor</span>` : ""}</td>
                  <td class="mono">${s.mean_loss.toFixed(2)}${s.bits_per_token != null ? ` <span class="small muted">(${s.bits_per_token.toFixed(1)} b/tok)</span>` : ""}</td>
                  <td class="mono">${Math.round(s.top1_miss_rate * 100)}%</td>
                  <td class="mono">${s.recommended_take_pct.toFixed(2)}%</td>
                  <td class="mono"><b>${s.recommended_mix_pct.toFixed(1)}%</b> (${s.recommended_samples})</td>
                  <td class="small muted">${esc(s.rationale)}</td>
                </tr>`).join("")}
              </tbody>
            </table>
            <div class="sg-row" style="margin-top:10px;justify-content:flex-end">
              <button class="primary" id="sgApplyRec">Apply recommended mix &amp; settings</button>
            </div>
          </div>` : ""}
      </div>

      <!-- STEP 3: RUN -->
      <div class="card">
        <div class="sg-head">
          <h2><span class="sg-step">3</span>Run update</h2>
          <div class="seg" style="flex-wrap:wrap">
            <button id="sgModeLora" class="${SG.mode === "lora" ? "on" : ""}">LoRA / MoE / ZO</button>
            <button id="sgModeFft" class="${SG.mode === "full_ft" ? "on" : ""}">Full-Param FT (APOLLO-Mini)</button>
            <button id="sgModeAlign" class="${SG.mode === "align" ? "on" : ""}">Align / RL (ORPO / Dr. GRPO)</button>
            <button id="sgModeMm" class="${SG.mode === "mm" ? "on" : ""}">Multimodal (mmproj)</button>
            <button id="sgModeSurg" class="${SG.mode === "surgical" ? "on" : ""}">Surgical Fix</button>
          </div>
        </div>

        ${SG.mode === "lora" ? `
          <div class="sg-row">
            <label class="small">Adapter name <input id="sgLoraName" value="${esc(SG.lora.name)}" style="width:150px"></label>
            <label class="small">Engine
              <select id="sgLoraEngine">
                <option value="auto" ${SG.lora.engine === "auto" ? "selected" : ""}>Auto (${SG.enginePlan ? esc(SG.enginePlan.engine) : "recommended"})</option>
                <option value="lora" ${SG.lora.engine === "lora" ? "selected" : ""}>Tier-1 Dense LoRA</option>
                <option value="lisa" ${SG.lora.engine === "lisa" ? "selected" : ""}>LISA Block-Coordinate</option>
                <option value="moe_lora" ${SG.lora.engine === "moe_lora" ? "selected" : ""}>Tier-2 MoE Sparse LoRA</option>
                <option value="basis_lozo" ${SG.lora.engine === "basis_lozo" ? "selected" : ""}>Tier-3 Basis-LoZO (llama-server)</option>
                <option value="mezo" ${SG.lora.engine === "mezo" ? "selected" : ""}>MeZO Forward-Only</option>
              </select>
            </label>
            <label class="small">Strength / capacity (rank)
              <select id="sgLoraRank">
                ${[4, 8, 16, 32].map(r => `<option value="${r}" ${SG.lora.rank == r ? "selected" : ""}>${r}${r === 8 ? " (recommended)" : ""}</option>`).join("")}
              </select>
            </label>
            <label class="small">Passes (epochs) <input id="sgLoraEp" type="number" min="1" max="10" value="${SG.lora.epochs}" style="width:55px"></label>
            <span class="grow"></span>
            ${SG.enginePlan && SG.enginePlan.is_moe ? `<button class="sm" id="sgEsftBtn" ${!SG.sources.length || SG.runningJid ? "disabled" : ""}>Profile ESFT Experts</button>` : ""}
            <button id="sgStopBtn" class="${SG.runningJid ? "" : "hidden"}">Stop</button>
            <button class="primary" id="sgRunBtn" ${!SG.sources.length || SG.runningJid ? "disabled" : ""}>Start training</button>
          </div>
          ${SG.enginePlan ? `<div class="sg-pills" style="margin-top:6px"><span class="sg-pill ok">${esc(SG.enginePlan.tier.toUpperCase())} · ${esc(SG.enginePlan.arch)}</span><span class="sg-pill">Est. ${SG.enginePlan.est_ram_gb} / ${SG.enginePlan.budget_gb} GB RAM</span><span class="small muted">${esc(SG.enginePlan.reason)}</span></div>` : ""}
          ${SG.esftProfile && SG.esftProfile.experts_by_layer ? `<div class="sg-preview" style="margin-top:6px"><b>ESFT Hot Experts (${esc(SG.esftProfile.gating)} · ${SG.esftProfile.tokens_probed} tok):</b> ${Object.entries(SG.esftProfile.experts_by_layer).slice(0, 6).map(([L, exps]) => `<span class="sg-pill">L${L}: [${exps.join(", ")}]</span>`).join(" ")}</div>` : ""}
          <div class="sg-row" style="margin-top:8px">
            <label class="small" title="Automatically preserves general language fluency & unrelated knowledge using self-distilled top-32 KL anchoring"><input type="checkbox" id="sgProtectNorm" ${SG.lora.protect_normal ? "checked" : ""}> Protect normal behavior (anti-forgetting)</label>
            <label class="small" title="Adds conversational paraphrases & mid-chat recall variants on training items only"><input type="checkbox" id="sgNatKnow" ${SG.lora.natural_knowledge ? "checked" : ""}> Natural knowledge expansion (Q&amp;A)</label>
            <label class="small" title="Rho-1 soft token weighting: focuses gradient capacity on surprising facts/digits while preserving natural syntax"><input type="checkbox" id="sgRho1" ${SG.lora.rho1_keep_ratio < 0.99 ? "checked" : ""}> Focus on key facts (Rho-1)</label>
            <label class="small" title="LESS gradient-alignment coreset selection (ICML 2024): keeps the most influential training rows"><input type="checkbox" id="sgLess" ${SG.lora.use_less_coreset ? "checked" : ""}> LESS coreset</label>
          </div>
          <p class="sg-help">Uses <b>LoRA+</b>, <b>rsLoRA</b>, <b>NEFTune</b>, frozen-prefix acceleration &amp; anti-forgetting KL anchoring automatically so the model learns naturally and behaves like a native checkpoint.</p>
          <details class="sg-adv">
            <summary>Advanced settings (optional)</summary>
            <div class="sg-grid">
              <div class="sg-field"><label>Learning rate</label><input id="sgLoraLr" type="number" step="0.00001" value="${SG.lora.learning_rate}"></div>
              <div class="sg-field"><label>LoRA alpha</label><input id="sgLoraAlpha" type="number" step="1" value="${SG.lora.lora_alpha}"></div>
              <div class="sg-field"><label>Target layers (e.g. all or 20-29)</label><input id="sgLoraLayers" value="${esc(Array.isArray(SG.lora.target_layers) ? SG.lora.target_layers.join(",") : SG.lora.target_layers)}"></div>
              <div class="sg-field"><label>Max sequence length</label><input id="sgLoraSeq" type="number" min="32" max="2048" value="${SG.lora.max_seq_len}"></div>
              <div class="sg-field"><label>Grad accumulation steps</label><input id="sgLoraAccum" type="number" min="1" max="64" value="${SG.lora.grad_accum_steps}"></div>
              <div class="sg-field"><label>Weight cache budget (MB, 0 = auto)</label><input id="sgLoraCache" type="number" min="0" max="4096" value="${SG.lora.cache_budget_mb}"></div>
              <div class="sg-field"><label>LoRA+ B/A LR ratio</label><input id="sgLoraPlus" type="number" step="0.5" min="1" max="16" value="${SG.lora.lora_plus_ratio}"></div>
              <div class="sg-field"><label>KL anti-forgetting weight</label><input id="sgKlW" type="number" step="0.01" min="0" max="2" value="${SG.lora.kl_weight}"></div>
              <div class="sg-field"><label>KL target (nats)</label><input id="sgKlTgt" type="number" step="0.005" min="0.005" max="1" value="${SG.lora.kl_target}"></div>
              <div class="sg-field"><label>Logit Z-loss (anti-spike)</label><input id="sgZLoss" type="number" step="0.0001" min="0" max="0.05" value="${SG.lora.z_loss_weight}"></div>
              <div class="sg-field"><label>Early stop loss (0=off)</label><input id="sgEarlyLoss" type="number" step="0.05" min="0" max="5" value="${SG.lora.early_stop_loss}"></div>
              <div class="sg-field"><label>Prefix cache (MB, 0=off)</label><input id="sgPrefCache" type="number" step="32" min="0" max="2048" value="${SG.lora.prefix_cache_mb}"></div>
              <div class="sg-field"><label>NEFTune noise alpha</label><input id="sgNeft" type="number" step="1" min="0" max="20" value="${SG.lora.neftune_alpha}"></div>
              <div class="sg-field"><label>QAT-STE final fraction (0–0.5)</label><input id="sgQat" type="number" step="0.05" min="0" max="0.5" value="${SG.lora.qat_ste_ratio}"></div>
              <div class="sg-field"><label>KL every N steps (speed)</label><input id="sgKlEvery" type="number" min="1" max="16" value="${SG.lora.kl_every}"></div>
              <div class="sg-field"><label>Adapter file format</label>
                <select id="sgLoraDtype">
                  <option value="F16" ${SG.lora.export_dtype === "F16" ? "selected" : ""}>F16 (recommended, easiest)</option>
                  <option value="BF16" ${SG.lora.export_dtype === "BF16" ? "selected" : ""}>BF16</option>
                  <option value="F32" ${SG.lora.export_dtype === "F32" ? "selected" : ""}>F32 (largest)</option>
                  <option value="Q8_0" ${SG.lora.export_dtype === "Q8_0" ? "selected" : ""}>Q8_0 (rank must be multiple of 32)</option>
                </select>
              </div>
            </div>
            <div class="sg-row" style="margin-top:8px">
              <label class="small"><input type="checkbox" id="sgAdaptKl" ${SG.lora.adaptive_kl ? "checked" : ""}> Adaptive KL lock</label>
              <label class="small">Max KL <input id="sgKlMax" type="number" step="0.05" min="0.05" max="5" value="${SG.lora.kl_max_weight}" style="width:60px"></label>
              <label class="small">Init
                <select id="sgInitMode">
                  <option value="standard" ${SG.lora.init_mode === "standard" ? "selected" : ""}>Standard</option>
                  <option value="pissa" ${SG.lora.init_mode === "pissa" ? "selected" : ""}>PiSSA (SVD)</option>
                  <option value="milora" ${SG.lora.init_mode === "milora" ? "selected" : ""}>MiLoRA (Minor Subspace)</option>
                </select>
              </label>
              <label class="small"><input type="checkbox" id="sgLoraPro" ${SG.lora.use_lora_pro ? "checked" : ""}> LoRA-Pro (Sylvester)</label>
              <label class="small"><input type="checkbox" id="sgAlphaEdit" ${SG.lora.use_alpha_edit_nullspace ? "checked" : ""}> AlphaEdit null-space</label>
              <label class="small"><input type="checkbox" id="sgRslora" ${SG.lora.use_rslora ? "checked" : ""}> rsLoRA scaling</label>
              <label class="small"><input type="checkbox" id="sgDora" ${SG.lora.use_dora ? "checked" : ""}> DoRA (magnitude + direction)</label>
              <label class="small"><input type="checkbox" id="sgPackSeq" ${SG.lora.pack_sequences ? "checked" : ""}> Pack sequences (faster)</label>
              ${ALL_MODS.map(m => `<label class="small"><input type="checkbox" data-mod="${m}" ${SG.lora.target_modules.includes(m) ? "checked" : ""}> ${m}</label>`).join("")}
            </div>
          </details>` : SG.mode === "full_ft" ? `
          <div class="sg-row">
            <label class="small">Run name <input id="sgFftName" value="${esc(SG.fullFt.name)}" style="width:130px"></label>
            <label class="small">Optimizer
              <select id="sgFftMode">
                <option value="apollo_mini" ${SG.fullFt.mode === "apollo_mini" ? "selected" : ""}>APOLLO-Mini (default)</option>
                <option value="apollo" ${SG.fullFt.mode === "apollo" ? "selected" : ""}>APOLLO</option>
                <option value="galore" ${SG.fullFt.mode === "galore" ? "selected" : ""}>GaLore</option>
                <option value="adalomo" ${SG.fullFt.mode === "adalomo" ? "selected" : ""}>AdaLOMO</option>
                <option value="relora" ${SG.fullFt.mode === "relora" ? "selected" : ""}>ReLoRA</option>
              </select>
            </label>
            <label class="small">LR <input id="sgFftLr" type="number" step="0.00001" value="${SG.fullFt.learning_rate}" style="width:95px"></label>
            <label class="small">Passes <input id="sgFftEp" type="number" min="1" max="10" value="${SG.fullFt.epochs}" style="width:55px"></label>
            <span class="grow"></span>
            <button class="primary" id="sgRunBtn" ${!SG.sources.length || SG.runningJid ? "disabled" : ""}>Start full-param FT</button>
          </div>
          <p class="sg-help">Memory-efficient full-parameter fine-tuning (SFT/CPT) via <code>/surgery/full-ft/train</code>.</p>` : SG.mode === "align" ? `
          <div class="sg-row">
            <label class="small">Run name <input id="sgAlName" value="${esc(SG.align.name)}" style="width:130px"></label>
            <label class="small">Method
              <select id="sgAlMethod">
                <option value="orpo" ${SG.align.method === "orpo" ? "selected" : ""}>ORPO (default, ref-free)</option>
                <option value="simpo" ${SG.align.method === "simpo" ? "selected" : ""}>SimPO</option>
                <option value="dpo" ${SG.align.method === "dpo" ? "selected" : ""}>DPO</option>
                <option value="dr_grpo" ${SG.align.method === "dr_grpo" ? "selected" : ""}>Dr. GRPO (RLVR)</option>
                <option value="grpo" ${SG.align.method === "grpo" ? "selected" : ""}>GRPO</option>
              </select>
            </label>
            <label class="small">LR <input id="sgAlLr" type="number" step="0.00001" value="${SG.align.learning_rate}" style="width:95px"></label>
            <span class="grow"></span>
            <button class="primary" id="sgRunBtn" ${SG.runningJid ? "disabled" : ""}>Run alignment / RL</button>
          </div>
          <label class="small muted" style="display:block;margin-top:6px">Preference / RL prompts JSON</label>
          <textarea id="sgAlData" rows="3" style="width:100%;font-family:var(--mono);font-size:11px">${esc(SG.align.dataJson)}</textarea>` : SG.mode === "mm" ? `
          <div class="sg-row">
            <label class="small">Adapter name <input id="sgMmName" value="${esc(SG.mm.name)}" style="width:130px"></label>
            <label class="small">Steps <input id="sgMmSteps" type="number" min="1" max="100" value="${SG.mm.steps}" style="width:60px"></label>
            <label class="small"><input type="checkbox" id="sgMmVis" ${SG.mm.train_vision ? "checked" : ""}> Train ViT blocks</label>
            <button class="sm" id="sgMmProbe">Inspect mmproj</button>
            <span class="grow"></span>
            <button class="primary" id="sgRunBtn" ${SG.runningJid ? "disabled" : ""}>Train mmproj adapter</button>
          </div>
          ${SG.mm.info ? `<div class="sg-preview small">${SG.mm.info.found ? `Found <b>${esc(SG.mm.info.mmproj_path || "")}</b> (${SG.mm.info.vision_tensors || 0} vision tensors, ${esc(SG.mm.info.projector_type || "")})` : `No companion mmproj found (${esc(SG.mm.info.error || "add mmproj*.gguf beside model")})`}</div>` : ""}` : `
          <div class="sg-row">
            <label class="small">Edit name <input id="sgSurgName" value="${esc(SG.surg.name)}" style="width:150px"></label>
            <label class="small">Max fixes <input id="sgSurgMax" type="number" min="1" max="256" value="${SG.surg.max_fixes}" style="width:65px"></label>
            <label class="small">Layer (blank = auto) <input id="sgSurgLayer" value="${esc(SG.surg.layer)}" style="width:70px"></label>
            <span class="grow"></span>
            <button id="sgStopBtn" class="${SG.runningJid ? "" : "hidden"}">Stop</button>
            <button class="primary" id="sgRunBtn" ${!SG.sources.length || SG.runningJid ? "disabled" : ""}>Compute surgical fix</button>
          </div>
          <p class="sg-help">Best for small sets of factual Q&amp;A corrections where the model gives short wrong answers. Uses PyTorch autograd acceleration and works in low-memory mode too.</p>
          <details class="sg-adv">
            <summary>Advanced surgical settings (optional)</summary>
            <div class="sg-grid">
              <div class="sg-field"><label>Solve mode</label><select id="sgSurgMode"><option value="general" ${SG.surg.mode === "general" ? "selected" : ""}>general (safer)</option><option value="exact" ${SG.surg.mode === "exact" ? "selected" : ""}>exact</option></select></div>
              <div class="sg-field"><label>Part</label><select id="sgSurgPart"><option value="mlp" ${SG.surg.part === "mlp" ? "selected" : ""}>MLP (ffn_down)</option><option value="attn" ${SG.surg.part === "attn" ? "selected" : ""}>Attention (attn_output)</option></select></div>
              <div class="sg-field"><label>Rank</label><input id="sgSurgRank" type="number" min="1" max="32" value="${SG.surg.rank}"></div>
              <div class="sg-field"><label>Protection strength</label><input id="sgSurgStr" type="number" step="0.1" value="${SG.surg.strength}"></div>
            </div>
          </details>
          ${SG.lastSurgical ? `
            <div class="sg-preview">
              <b>Solved:</b> ${SG.lastSurgical.fixed}/${SG.lastSurgical.n_fixes} token fixes reached
              ${SG.lastSurgical.warning ? `<span class="sg-pill warn">${esc(SG.lastSurgical.warning)}</span>` : ""}
              <div class="sg-row" style="margin-top:8px">
                <button class="sm primary" id="sgSaveSurg">Save edit to workspace</button>
              </div>
            </div>` : ""}`}

        <div id="sgMonitor"></div>
      </div>

      <!-- STEP 4: SAVED & SIMPLE DUAL EXPORT -->
      <div class="card">
        <div class="sg-head">
          <h2><span class="sg-step">4</span>Saved adapters &amp; edits — Verify &amp; Export</h2>
          <div class="sg-row">
            <label class="small">Full model precision
              <select id="sgMergePrec">
                <option value="smart" ${SG.mergePrecision === "smart" ? "selected" : ""}>Smart-Bit Balanced (default — Q8 attn, adaptive Q5/Q6 MLP)</option>
                <option value="smart_high" ${SG.mergePrecision === "smart_high" ? "selected" : ""}>Smart-Bit High (Q8 on all edited matrices)</option>
                <option value="same" ${SG.mergePrecision === "same" ? "selected" : ""}>Strict Same-Bit (exact original quant + L2 scale)</option>
                <option value="exact" ${SG.mergePrecision === "exact" ? "selected" : ""}>Exact FP32 (largest, zero rounding)</option>
              </select>
            </label>
            <button class="sm" id="sgClusterBtn" title="Export standalone torchrun FSDP2/DDP cluster job (.zip)">Export Cluster Job</button>
            <button class="sm" id="sgRefreshSaved">Refresh</button>
          </div>
        </div>
        <p class="desc" style="margin-top:0">
          <b>Smart-Bit Merge</b> keeps ~98% of the model untouched in its original 4-bit format and upgrades only edited matrices to 8-bit (~99.8% recall fidelity, ~1–3% size increase).
        </p>
        ${SG.hwPlan ? `<div class="sg-pills" style="margin-bottom:8px">
          <span class="sg-pill ok">Hardware Advisor: <b>${esc(SG.hwPlan.mode || SG.hwPlan.recommended || "local")}</b></span>
          ${SG.hwPlan.ram_avail_gb != null ? `<span class="sg-pill">RAM Free: ${SG.hwPlan.ram_avail_gb} / Budget ${SG.hwPlan.ram_budget_gb} GB</span>` : ""}
          ${SG.hwPlan.recommend_no_repack ? `<span class="sg-pill warn">Auto --no-repack ON</span>` : ""}
          ${SG.hwPlan.ram_warning ? `<span class="sg-pill warn">${esc(SG.hwPlan.ram_warning)}</span>` : ""}
        </div>` : ""}

        <details class="sg-adv" style="margin-bottom:10px">
          <summary>Large Corpus Shards (DSIR + Adaptive Dedup)</summary>
          <div class="sg-row" style="margin-top:6px">
            <label class="small">Shard name <input id="sgShardName" value="${esc(SG.shardName)}" style="width:140px"></label>
            <label class="small">Keep docs <input id="sgShardKeep" type="number" min="1" value="${SG.shardKeep}" style="width:80px"></label>
            <label class="small">Seq len <input id="sgShardSeq" type="number" min="16" max="4096" value="${SG.shardSeqLen}" style="width:70px"></label>
          </div>
          <div class="sg-row" style="margin-top:6px">
            <input id="sgShardPaths" placeholder="/path/to/corpus1.jsonl, /path/to/corpus2.txt" value="${esc(SG.shardPaths)}" style="flex:1">
            <button class="sm" id="sgShardBuildBtn">Build Packed Shard</button>
          </div>
          ${SG.shards.length ? `<div class="sg-pills" style="margin-top:6px">${SG.shards.map(sh => `<span class="sg-pill ok">${esc(sh.name)}: ${sh.n_rows || 0} rows (${sh.n_docs || 0} docs)</span>`).join("")}</div>` : ""}
        </details>

        ${SG.adapters.length ? `
          <h3 style="margin:10px 0 6px;font-size:12.5px">Trained LoRA / DoRA Adapters</h3>
          <table class="t">
            <thead><tr><th>Pick</th><th>Name</th><th>Rank</th><th>Val Loss</th><th>Size</th><th>Created</th><th>Actions</th></tr></thead>
            <tbody>
              ${SG.adapters.map(a => `<tr>
                <td><input type="checkbox" data-compose-pick="${esc(a.name)}" ${SG.composeSelected.includes(a.name) ? "checked" : ""}></td>
                <td class="k">${esc(a.name)}${a.use_dora ? ` <span class="sg-pill">DoRA</span>` : ""}${a.method ? ` <span class="sg-pill">${esc(a.method)}</span>` : ""}</td>
                <td class="mono">${a.rank ?? "—"}</td>
                <td class="mono">${a.init_val_loss != null && a.best_val_loss != null ? `${a.init_val_loss.toFixed(2)} → ${a.best_val_loss.toFixed(2)}` : (a.best_val_loss != null ? a.best_val_loss.toFixed(2) : "—")}</td>
                <td class="mono small">${fmtBytes(a.disk_bytes || 0)}</td>
                <td class="small muted">${esc(a.created || "")}</td>
                <td><div class="sg-row" style="gap:4px">
                  <button class="sm" data-diag-lora="${esc(a.name)}">Diagnostics</button>
                  <button class="sm" data-verify-lora="${esc(a.name)}">Verify</button>
                  <button class="sm primary" data-exp-lora="${esc(a.name)}">Save Small Adapter</button>
                  <button class="sm" data-merge-lora="${esc(a.name)}">Export Full Model</button>
                  <button class="sm" data-del-lora="${esc(a.name)}">Delete</button>
                </div></td>
              </tr>`).join("")}
            </tbody>
          </table>
          ${SG.adapters.length >= 2 ? `<div class="sg-row" style="margin-top:8px">
            <label class="small">Compose output <input id="sgComposeOut" value="${esc(SG.composeOut)}" style="width:140px"></label>
            <label class="small">Method <select id="sgComposeMethod">
              <option value="dare_ties" ${SG.composeMethod === "dare_ties" ? "selected" : ""}>DARE-TIES</option>
              <option value="ties" ${SG.composeMethod === "ties" ? "selected" : ""}>TIES</option>
              <option value="linear" ${SG.composeMethod === "linear" ? "selected" : ""}>Linear</option>
            </select></label>
            <label class="small">Density <input id="sgComposeDens" type="number" step="0.1" min="0.1" max="1" value="${SG.composeDensity}" style="width:55px"></label>
            <label class="small">Drop <input id="sgComposeDrop" type="number" step="0.05" min="0" max="0.9" value="${SG.composeDrop}" style="width:55px"></label>
            <button class="sm" id="sgComposeBtn" ${SG.composeSelected.length < 2 ? "disabled" : ""}>Compose Selected (${SG.composeSelected.length})</button>
          </div>` : ""}` : `<p class="sg-help">No LoRA adapters saved yet.</p>`}

        ${SG.diagReport ? `
          <div class="sg-preview" style="margin-top:8px">
            <div class="sg-head"><b style="font-size:12.5px">Research Diagnostics — ${esc(SG.diagReport.name || "")}</b><button class="sm" id="sgDiagClose">Close</button></div>
            <div class="sg-pills">
              ${SG.diagReport.diagnostics.mean_effective_rank != null ? `<span class="sg-pill ok">Mean Eff. Rank: <b>${SG.diagReport.diagnostics.mean_effective_rank}</b></span>` : ""}
              ${SG.diagReport.diagnostics.n_layers != null ? `<span class="sg-pill">Layers: ${SG.diagReport.diagnostics.n_layers}</span>` : ""}
              ${SG.diagReport.diagnostics.frobenius_norm_total != null ? `<span class="sg-pill">Total ‖ΔW‖F: ${SG.diagReport.diagnostics.frobenius_norm_total}</span>` : ""}
            </div>
            <pre class="small mono" style="max-height:180px;overflow:auto;margin-top:6px;white-space:pre-wrap">${esc(typeof SG.diagReport.experiment_card === "string" ? SG.diagReport.experiment_card : JSON.stringify(SG.diagReport.experiment_card, null, 2))}</pre>
          </div>` : ""}

        ${SG.verifyReport ? `
          <div class="sg-preview">
            <div class="sg-pills">
              <span class="sg-pill">${SG.verifyReport.engine === "llama" ? "llama.cpp fast" : "PyTorch"}${SG.verifyReport.max_new ? ` · ${SG.verifyReport.max_new} tok` : ""}</span>
              <span class="sg-pill ${SG.verifyReport.ppl_drift_pct <= 15 ? "ok" : "warn"}">Retention: <b>${esc(SG.verifyReport.retention_verdict)}</b> (drift ${SG.verifyReport.ppl_drift_pct >= 0 ? "+" : ""}${SG.verifyReport.ppl_drift_pct}%)</span>
              ${SG.verifyReport.recall_after_pct != null ? `<span class="sg-pill">Recall: <b>${SG.verifyReport.recall_before_pct}% → ${SG.verifyReport.recall_after_pct}%</b></span>` : ""}
              ${SG.verifyReport.merge_check && SG.verifyReport.merge_check.merged_recall_pct != null ? `<span class="sg-pill ok">Merged .gguf Recall: <b>${SG.verifyReport.merge_check.merged_recall_pct}%</b></span>` : ""}
              ${SG.verifyReport.merge_check ? `<span class="sg-pill">Logit agreement: <b>${SG.verifyReport.merge_check.top1_agreement_pct}%</b></span>` : ""}
            </div>
            ${(SG.verifyReport.qa_samples || []).slice(0, 4).map(s => `
              <div class="small" style="margin-top:6px;border-top:1px solid var(--line);padding-top:4px">
                <b>Q: ${esc(s.question)}</b> <span class="muted">(expected: ${esc(s.expected)})</span><br>
                <span class="muted">Base:</span> ${esc(s.base_reply || "—")}<br>
                <span class="muted">Tuned:</span> ${esc(s.tuned_reply || "—")}${s.merged_reply != null ? `<br><span class="muted">Merged:</span> ${esc(s.merged_reply || "—")}` : ""}
              </div>`).join("")}
            ${(SG.verifyReport.anchor_samples || []).slice(0, 3).map(s => `
              <div class="small" style="margin-top:6px;border-top:1px solid var(--line);padding-top:4px">
                <b>${esc(s.prompt)}</b><br>
                <span class="muted">Base:</span> ${esc(s.base_reply || "—")}<br>
                <span class="muted">Tuned:</span> ${esc(s.tuned_reply || "—")}${s.merged_reply != null ? `<br><span class="muted">Merged:</span> ${esc(s.merged_reply || "—")}` : ""}
              </div>`).join("")}
          </div>` : ""}

        ${SG.edits.length ? `
          <h3 style="margin:14px 0 6px;font-size:12.5px">Applied Workspace Edits (ready for Full Same-Quality Export)</h3>
          <table class="t">
            <thead><tr><th>Name</th><th>Tensors</th><th>Fixes</th><th>Saved</th><th>Actions</th></tr></thead>
            <tbody>
              ${SG.edits.map(e => `<tr>
                <td class="k">${esc(e.name)}</td>
                <td class="mono small">${esc((e.tensors || [e.tensor]).slice(0, 3).join(", "))}${(e.tensors || []).length > 3 ? ` +${e.tensors.length - 3}` : ""}</td>
                <td class="small">${e.n_fixes ? `${e.fixed}/${e.n_fixes}` : "LoRA patch"}</td>
                <td class="small muted">${esc(e.saved || "")}</td>
                <td><div class="sg-row" style="gap:4px">
                  <button class="sm" data-exp-fix="${esc(e.name)}">Save Small Adapter</button>
                  <button class="sm" onclick="setTab('export')">Export Full Model →</button>
                  <button class="sm" data-del-fix="${esc(e.name)}">Delete</button>
                </div></td>
              </tr>`).join("")}
            </tbody>
          </table>` : ""}
      </div>
    `;

    bindEvents();
    renderRunStatus();
  }

  function bindEvents() {
    const q = el("sgHfInput");
    if (q) q.oninput = () => SG.hfQuery = q.value;
    const tk = el("sgHfToken");
    if (tk) tk.oninput = () => SG.hfToken = tk.value;

    const sBtn = el("sgHfSearch");
    if (sBtn) sBtn.onclick = async () => {
      if (!SG.hfQuery.trim()) return toast("Type a keyword like gsm8k, alpaca, or python", true);
      sBtn.disabled = true;
      try {
        const res = await api("POST", "/api/datasets/hf/search", { query: SG.hfQuery, hf_token: SG.hfToken || null });
        SG.hfResults = res.results || [];
        render();
      } catch (e) { toast(e.message, true); } finally { sBtn.disabled = false; }
    };

    const iBtn = el("sgHfInspect");
    if (iBtn) iBtn.onclick = () => inspectHF(SG.hfQuery);
    document.querySelectorAll("[data-pick-hf]").forEach(b => b.onclick = () => {
      SG.hfQuery = b.dataset.pickHf;
      inspectHF(b.dataset.pickHf);
    });

    const uBtn = el("sgUploadBtn");
    const fIn = el("sgFileIn");
    if (uBtn && fIn) {
      uBtn.onclick = () => fIn.click();
      fIn.onchange = async () => {
        const file = fIn.files[0];
        if (!file) return;
        const fd = new FormData();
        fd.append("file", file);
        try {
          const r = await fetch("/api/datasets/local/upload", { method: "POST", body: fd });
          const j = await r.json();
          if (!r.ok) throw new Error(j.error || r.statusText);
          SG.sources.push({
            source_id: nextSourceId(),
            category: file.name.replace(/\.[^.]+$/, "").slice(0, 32),
            origin: "local",
            filename: j.filename,
            local_path: j.local_path,
            total_rows: j.total_rows,
            take_mode: "percent",
            take_value: 100,
            sampling: "strided",
            seed: 42,
            mix_pct: SG.sources.length ? 25 : 100,
            mapping: j.detected_mapping,
            is_anchor: false,
          });
          normalizeTo100();
          toast(`Added ${file.name} (${fmtInt(j.total_rows)} rows)`);
        } catch (e) { toast(e.message, true); }
        fIn.value = "";
      };
    }

    if (el("sgCancelInspect")) el("sgCancelInspect").onclick = () => { SG.pendingInspect = null; render(); };
    if (el("sgPiCfg")) el("sgPiCfg").onchange = e => inspectHF(SG.pendingInspect.repo_id, e.target.value, null);
    if (el("sgPiSplit")) el("sgPiSplit").onchange = e => inspectHF(SG.pendingInspect.repo_id, el("sgPiCfg").value, e.target.value);
    if (el("sgPiAdd")) el("sgPiAdd").onclick = () => {
      const pi = SG.pendingInspect;
      const mapping = {
        kind: el("sgMapKind").value,
        question_col: el("sgMapQ").value.trim() || null,
        answer_col: el("sgMapA").value.trim() || null,
        messages_col: el("sgMapM").value.trim() || null,
        text_col: el("sgMapT").value.trim() || null,
      };
      SG.sources.push({
        source_id: nextSourceId(),
        category: el("sgPiCat").value.trim() || pi.repo_id.split("/").pop(),
        origin: "huggingface",
        repo_id: pi.repo_id,
        config: el("sgPiCfg").value,
        split: el("sgPiSplit").value,
        total_rows: pi.total_rows,
        take_mode: el("sgPiMode").value,
        take_value: Math.max(0.1, Number(el("sgPiTake").value) || 10),
        sampling: "strided",
        seed: 42,
        mix_pct: SG.sources.length ? 25 : 100,
        mapping,
        is_anchor: false,
      });
      SG.pendingInspect = null;
      normalizeTo100();
      toast("Dataset added to mixture");
    };

    document.querySelectorAll("[data-si]").forEach(inp => {
      const idx = Number(inp.dataset.si);
      const k = inp.dataset.k;
      inp.oninput = inp.onchange = () => {
        if (!SG.sources[idx]) return;
        if (k === "is_anchor") SG.sources[idx][k] = inp.checked;
        else if (k === "mix_pct" || k === "take_value") SG.sources[idx][k] = Number(inp.value) || 0;
        else SG.sources[idx][k] = inp.value;
        if (inp.type === "range" || inp.tagName === "SELECT" || k === "is_anchor") render();
      };
    });
    document.querySelectorAll("[data-rm]").forEach(b => b.onclick = () => {
      SG.sources.splice(Number(b.dataset.rm), 1);
      render();
    });
    if (el("sgTotal")) el("sgTotal").onchange = e => { SG.totalSamples = Math.max(4, Number(e.target.value) || 200); render(); };
    if (el("sgValPct")) el("sgValPct").onchange = e => { SG.valRatio = Math.max(0, Math.min(40, Number(e.target.value) || 0)) / 100; render(); };
    if (el("sgNormBtn")) el("sgNormBtn").onclick = normalizeTo100;
    if (el("sgEqBtn")) el("sgEqBtn").onclick = equalSplit;
    if (el("sgPreset")) el("sgPreset").onchange = e => SG.preset = e.target.value;

    if (el("sgFreeRamBtn")) el("sgFreeRamBtn").onclick = async () => {
      try {
        const res = await api("POST", wsUrl("/surgery/free-memory"), {});
        toast(`Memory freed${res.rss_mb != null ? ` (RSS: ${res.rss_mb.toFixed(0)} MB)` : ""}`);
      } catch (e) { toast(e.message, true); }
    };

    if (el("sgRecBtn")) el("sgRecBtn").onclick = async () => {
      try {
        const res = await streamJob(wsUrl("/surgery/recommend"), {
          sources: SG.sources, preset: SG.preset, probe_n: SG.probeN, hf_token: SG.hfToken || null,
        });
        SG.recommendation = res;
        toast("Optimal mix & settings ready");
        render();
      } catch (e) { toast(e.message, true); render(); }
    };

    if (el("sgApplyRec")) el("sgApplyRec").onclick = () => {
      const r = SG.recommendation;
      if (!r) return;
      SG.totalSamples = r.total_samples;
      SG.valRatio = r.val_ratio;
      SG.mode = r.recommended_mode;
      r.sources.forEach(rs => {
        const dst = SG.sources.find(s => s.source_id === rs.source_id);
        if (dst) {
          dst.mix_pct = rs.recommended_mix_pct;
          dst.take_mode = "percent";
          dst.take_value = Math.max(0.1, Math.min(100, rs.recommended_take_pct));
          dst.is_anchor = !!rs.is_anchor;
        }
      });
      Object.assign(SG.lora, r.lora_hyperparams);
      if (r.surgical_hyperparams) {
        SG.surg.layer = String(r.surgical_hyperparams.layer ?? "");
        SG.surg.rank = r.surgical_hyperparams.rank || 4;
        SG.surg.strength = r.surgical_hyperparams.strength || 0.5;
        SG.surg.max_fixes = r.surgical_hyperparams.max_fixes || 48;
      }
      toast("Recommended mix & settings applied!");
      render();
    };

    if (el("sgModeLora")) el("sgModeLora").onclick = () => { SG.mode = "lora"; render(); };
    if (el("sgModeFft")) el("sgModeFft").onclick = () => { SG.mode = "full_ft"; render(); };
    if (el("sgModeAlign")) el("sgModeAlign").onclick = () => { SG.mode = "align"; render(); };
    if (el("sgModeMm")) el("sgModeMm").onclick = () => { SG.mode = "mm"; render(); };
    if (el("sgModeSurg")) el("sgModeSurg").onclick = () => { SG.mode = "surgical"; render(); };

    // Sync form inputs into SG state
    const syncField = (id, obj, key, num = false) => {
      const node = el(id);
      if (node) node.onchange = () => obj[key] = num ? Number(node.value) : node.value;
    };
    syncField("sgLoraName", SG.lora, "name");
    if (el("sgLoraEngine")) el("sgLoraEngine").onchange = async e => {
      SG.lora.engine = e.target.value;
      try { SG.enginePlan = await api("GET", wsUrl(`/surgery/engine-plan?engine=${encodeURIComponent(SG.lora.engine)}`)); } catch { }
      render();
    };
    if (el("sgEsftBtn")) el("sgEsftBtn").onclick = async () => {
      if (!SG.sources.length) return toast("Add at least one dataset first.", true);
      const mixture = { sources: SG.sources, total_samples: Math.min(32, SG.totalSamples), val_ratio: 0.0, normalize_pct: true };
      try {
        SG.esftProfile = await streamJob(wsUrl("/surgery/esft/profile"), { mixture, top_k: 4, p_thresh: 0.25, max_probe: 8, hf_token: SG.hfToken || null });
        toast("ESFT hot experts profiled!");
        render();
      } catch (e) { toast(e.message, true); }
    };
    syncField("sgLoraRank", SG.lora, "rank", true);
    syncField("sgLoraEp", SG.lora, "epochs", true);
    syncField("sgLoraLr", SG.lora, "learning_rate", true);
    syncField("sgLoraAlpha", SG.lora, "lora_alpha", true);
    syncField("sgLoraLayers", SG.lora, "target_layers");
    syncField("sgLoraSeq", SG.lora, "max_seq_len", true);
    syncField("sgLoraAccum", SG.lora, "grad_accum_steps", true);
    syncField("sgLoraCache", SG.lora, "cache_budget_mb", true);
    syncField("sgLoraPlus", SG.lora, "lora_plus_ratio", true);
    syncField("sgKlW", SG.lora, "kl_weight", true);
    syncField("sgKlTgt", SG.lora, "kl_target", true);
    syncField("sgKlMax", SG.lora, "kl_max_weight", true);
    syncField("sgInitMode", SG.lora, "init_mode");
    if (el("sgLoraPro")) el("sgLoraPro").onchange = e => SG.lora.use_lora_pro = e.target.checked;
    if (el("sgAlphaEdit")) el("sgAlphaEdit").onchange = e => SG.lora.use_alpha_edit_nullspace = e.target.checked;
    if (el("sgRho1")) el("sgRho1").onchange = e => { SG.lora.rho1_keep_ratio = e.target.checked ? 0.55 : 1.0; };
    if (el("sgMemPreset")) el("sgMemPreset").onchange = e => {
      if (el("sgMemCustom")) el("sgMemCustom").classList.toggle("hidden", e.target.value !== "custom");
    };
    if (el("sgMemSaveBtn")) el("sgMemSaveBtn").onclick = async () => {
      try {
        const pv = el("sgMemPreset")?.value || "auto";
        const nr = el("sgNoRepack")?.value || "auto";
        const payload = pv === "auto" ? { mode: "auto", limit_gb: null, no_repack: nr }
          : { mode: "manual", limit_gb: Number(pv === "custom" ? (el("sgMemCustom")?.value || 16) : pv), no_repack: nr };
        SG.mem = await api("POST", "/api/settings/memory", payload);
        toast(`RAM budget saved: ${SG.mem.mode === "auto" ? `Auto (${SG.mem.effective_budget_gb} GB)` : `${SG.mem.limit_gb} GB`}`);
        render();
      } catch (e) { toast(e.message, true); }
    };
    syncField("sgZLoss", SG.lora, "z_loss_weight", true);
    syncField("sgEarlyLoss", SG.lora, "early_stop_loss", true);
    syncField("sgPrefCache", SG.lora, "prefix_cache_mb", true);
    syncField("sgNeft", SG.lora, "neftune_alpha", true);
    syncField("sgQat", SG.lora, "qat_ste_ratio", true);
    syncField("sgKlEvery", SG.lora, "kl_every", true);
    if (el("sgPackSeq")) el("sgPackSeq").onchange = e => SG.lora.pack_sequences = e.target.checked;
    syncField("sgFftName", SG.fullFt, "name");
    syncField("sgFftMode", SG.fullFt, "mode");
    syncField("sgFftLr", SG.fullFt, "learning_rate", true);
    syncField("sgFftEp", SG.fullFt, "epochs", true);
    syncField("sgAlName", SG.align, "name");
    syncField("sgAlMethod", SG.align, "method");
    syncField("sgAlLr", SG.align, "learning_rate", true);
    if (el("sgAlData")) el("sgAlData").oninput = e => SG.align.dataJson = e.target.value;
    syncField("sgMmName", SG.mm, "name");
    syncField("sgMmSteps", SG.mm, "steps", true);
    if (el("sgMmVis")) el("sgMmVis").onchange = e => SG.mm.train_vision = e.target.checked;
    if (el("sgMmProbe")) el("sgMmProbe").onclick = async () => {
      try { SG.mm.info = await api("GET", wsUrl("/mmproj/info")); render(); }
      catch (e) { toast(e.message, true); }
    };
    syncField("sgLoraDtype", SG.lora, "export_dtype");
    if (el("sgAdaptKl")) el("sgAdaptKl").onchange = e => SG.lora.adaptive_kl = e.target.checked;
    if (el("sgProtectNorm")) el("sgProtectNorm").onchange = e => SG.lora.protect_normal = e.target.checked;
    if (el("sgNatKnow")) el("sgNatKnow").onchange = e => SG.lora.natural_knowledge = e.target.checked;
    if (el("sgLess")) el("sgLess").onchange = e => SG.lora.use_less_coreset = e.target.checked;
    syncField("sgShardName", SG, "shardName");
    syncField("sgShardPaths", SG, "shardPaths");
    syncField("sgShardKeep", SG, "shardKeep", true);
    syncField("sgShardSeq", SG, "shardSeqLen", true);
    syncField("sgComposeOut", SG, "composeOut");
    syncField("sgComposeMethod", SG, "composeMethod");
    syncField("sgComposeDens", SG, "composeDensity", true);
    syncField("sgComposeDrop", SG, "composeDrop", true);
    if (el("sgDiagClose")) el("sgDiagClose").onclick = () => { SG.diagReport = null; render(); };
    if (el("sgShardBuildBtn")) el("sgShardBuildBtn").onclick = async () => {
      const paths = String(SG.shardPaths || "").split(",").map(s => s.trim()).filter(Boolean);
      if (!paths.length) return toast("Enter at least one local file path.", true);
      try {
        const res = await streamJob(wsUrl("/surgery/shards/build"), { name: SG.shardName, paths, keep_docs: SG.shardKeep, seq_len: SG.shardSeqLen, dedup: true });
        toast(`Built shard ${res.name}: ${res.n_rows} rows`);
        await refreshSaved();
        render();
      } catch (e) { toast(e.message, true); }
    };
    document.querySelectorAll("[data-compose-pick]").forEach(cb => cb.onchange = () => {
      const nm = cb.dataset.composePick;
      if (cb.checked && !SG.composeSelected.includes(nm)) SG.composeSelected.push(nm);
      if (!cb.checked) SG.composeSelected = SG.composeSelected.filter(x => x !== nm);
      render();
    });
    if (el("sgComposeBtn")) el("sgComposeBtn").onclick = async () => {
      if (SG.composeSelected.length < 2) return toast("Select at least 2 adapters to compose.", true);
      try {
        const res = await api("POST", wsUrl("/surgery/lora/compose"), {
          adapters: SG.composeSelected, method: SG.composeMethod, density: SG.composeDensity,
          dare_drop: SG.composeDrop, out_name: SG.composeOut || "composed_adapter",
        });
        toast(`Composed adapter '${res.name}'!`);
        SG.composeSelected = [];
        await refreshSaved();
        render();
      } catch (e) { toast(e.message, true); }
    };
    document.querySelectorAll("[data-diag-lora]").forEach(b => b.onclick = async () => {
      try {
        const res = await api("GET", wsUrl(`/surgery/lora/${encodeURIComponent(b.dataset.diagLora)}/diagnostics`));
        SG.diagReport = { name: b.dataset.diagLora, ...res };
        render();
      } catch (e) { toast(e.message, true); }
    });
    if (el("sgRslora")) el("sgRslora").onchange = e => SG.lora.use_rslora = e.target.checked;
    if (el("sgDora")) el("sgDora").onchange = e => SG.lora.use_dora = e.target.checked;
    if (el("sgMergePrec")) el("sgMergePrec").onchange = e => SG.mergePrecision = e.target.value;
    syncField("sgSurgName", SG.surg, "name");
    syncField("sgSurgMax", SG.surg, "max_fixes", true);
    syncField("sgSurgLayer", SG.surg, "layer");
    syncField("sgSurgMode", SG.surg, "mode");
    syncField("sgSurgPart", SG.surg, "part");
    syncField("sgSurgRank", SG.surg, "rank", true);
    syncField("sgSurgStr", SG.surg, "strength", true);
    document.querySelectorAll("[data-mod]").forEach(cb => cb.onchange = () => {
      const m = cb.dataset.mod;
      if (cb.checked && !SG.lora.target_modules.includes(m)) SG.lora.target_modules.push(m);
      if (!cb.checked) SG.lora.target_modules = SG.lora.target_modules.filter(x => x !== m);
    });

    if (el("sgStopBtn")) el("sgStopBtn").onclick = () => {
      if (SG.runningJid) api("POST", `/api/jobs/${SG.runningJid}/cancel`).catch(() => {});
    };

    if (el("sgRunBtn")) el("sgRunBtn").onclick = async () => {
      if ((SG.mode === "lora" || SG.mode === "surgical" || SG.mode === "full_ft") && !SG.sources.length) {
        return toast("Add at least one dataset first.", true);
      }
      SG.history = [];
      SG.lastSurgical = null;
      const mixture = {
        sources: SG.sources, total_samples: SG.totalSamples, val_ratio: SG.valRatio,
        normalize_pct: true, natural_knowledge_mode: !!SG.lora.natural_knowledge,
      };
      try {
        if (SG.mode === "lora") {
          const cfg = { ...SG.lora, lora_alpha: SG.lora.lora_alpha || (2 * SG.lora.rank) };
          await streamJob(wsUrl("/surgery/lora/train"), { mixture, config: cfg, hf_token: SG.hfToken || null }, ev => {
            if (ev.kind === "train_step") SG.history.push(ev);
          });
          await refreshSaved();
          toast("LoRA adapter saved!");
        } else if (SG.mode === "full_ft") {
          await streamJob(wsUrl("/surgery/full-ft/train"), { mixture, config: SG.fullFt, hf_token: SG.hfToken || null }, ev => {
            if (ev.kind === "train_step") SG.history.push(ev);
          });
          toast("Full-parameter FT finished!");
        } else if (SG.mode === "align") {
          const parsed = JSON.parse(SG.align.dataJson || "[]");
          const isRl = SG.align.method === "dr_grpo" || SG.align.method === "grpo";
          const ep = isRl ? "/surgery/rl/grpo" : "/surgery/align/train";
          const payload = isRl
            ? { rl_prompts: parsed, config: { name: SG.align.name, variant: SG.align.method, learning_rate: SG.align.learning_rate } }
            : { preference_data: parsed, config: { name: SG.align.name, method: SG.align.method, learning_rate: SG.align.learning_rate } };
          await streamJob(wsUrl(ep), payload, ev => {
            if (ev.kind === "train_step") SG.history.push(ev);
          });
          toast(`Alignment (${SG.align.method}) finished!`);
        } else if (SG.mode === "mm") {
          await streamJob(wsUrl("/surgery/mmproj/train"), { pairs: [], config: SG.mm }, ev => {
            if (ev.kind === "train_step") SG.history.push(ev);
          });
          toast("Multimodal mmproj training finished!");
        } else {
          const opts = { ...SG.surg, layer: SG.surg.layer.trim() === "" ? null : Number(SG.surg.layer) };
          SG.lastSurgical = await streamJob(wsUrl("/surgery/surgical/run"), { mixture, options: opts, hf_token: SG.hfToken || null });
          toast("Surgical fix computed!");
        }
        render();
      } catch (e) { toast(e.message, true); render(); }
    };

    if (el("sgSaveSurg")) el("sgSaveSurg").onclick = async () => {
      try {
        await api("POST", wsUrl("/fix/save"), { sid: SG.lastSurgical.sid, name: SG.surg.name, force: true });
        SG.lastSurgical = null;
        await refreshSaved();
        if (typeof refreshBadge === "function") refreshBadge();
        toast("Surgical edit saved to workspace!");
        render();
      } catch (e) { toast(e.message, true); }
    };

    if (el("sgClusterBtn")) el("sgClusterBtn").onclick = async () => {
      try {
        const res = await api("POST", wsUrl("/surgery/export-cluster-job"), { config: SG.lora });
        toast(`Saved ${res.filename} (${fmtBytes(res.size_bytes)})`);
        window.location.href = res.download_url;
      } catch (e) { toast(e.message, true); }
    };
    if (el("sgRefreshSaved")) el("sgRefreshSaved").onclick = async () => { await refreshSaved(); render(); };

    document.querySelectorAll("[data-exp-lora]").forEach(b => b.onclick = async () => {
      try {
        const res = await api("POST", wsUrl(`/surgery/lora/${encodeURIComponent(b.dataset.expLora)}/export-adapter`), { dtype: SG.lora.export_dtype || "F16" });
        toast(`Saved ${res.filename} (${fmtBytes(res.size_bytes)})`);
        window.location.href = res.download_url;
      } catch (e) { toast(e.message, true); }
    });
    document.querySelectorAll("[data-verify-lora]").forEach(b => b.onclick = async () => {
      try {
        SG.verifyReport = await streamJob(wsUrl(`/surgery/lora/${encodeURIComponent(b.dataset.verifyLora)}/verify`), {});
        toast(`Verified: ${SG.verifyReport.retention_verdict}`);
        render();
      } catch (e) { toast(e.message, true); }
    });
    document.querySelectorAll("[data-merge-lora]").forEach(b => b.onclick = async () => {
      try {
        const res = await streamJob(wsUrl(`/surgery/lora/${encodeURIComponent(b.dataset.mergeLora)}/export-merged`), { precision: SG.mergePrecision || "smart" });
        await refreshSaved();
        if (typeof refreshBadge === "function") refreshBadge();
        toast(`Exported ${res.filename} (${fmtBytes(res.size_bytes)})`);
        window.location.href = res.download_url;
      } catch (e) { toast(e.message, true); }
    });
    document.querySelectorAll("[data-apply-lora]").forEach(b => b.onclick = async () => {
      try {
        await api("POST", wsUrl(`/surgery/lora/${encodeURIComponent(b.dataset.applyLora)}/apply`), {});
        await refreshSaved();
        if (typeof refreshBadge === "function") refreshBadge();
        toast("Applied! Click Build on Changes & Export to save the full same-quality .gguf.");
        setTab("export");
      } catch (e) { toast(e.message, true); }
    });
    document.querySelectorAll("[data-del-lora]").forEach(b => b.onclick = async () => {
      if (!confirm(`Delete adapter ${b.dataset.delLora}?`)) return;
      try { SG.adapters = await api("DELETE", wsUrl(`/surgery/lora/${encodeURIComponent(b.dataset.delLora)}`)); render(); }
      catch (e) { toast(e.message, true); }
    });
    document.querySelectorAll("[data-exp-fix]").forEach(b => b.onclick = async () => {
      try {
        const res = await api("POST", wsUrl(`/fix/${encodeURIComponent(b.dataset.expFix)}/export-lora`), { dtype: "F16" });
        toast(`Saved ${res.filename} (${fmtBytes(res.size_bytes)})`);
        window.location.href = res.download_url;
      } catch (e) { toast(e.message, true); }
    });
    document.querySelectorAll("[data-del-fix]").forEach(b => b.onclick = async () => {
      if (!confirm(`Delete edit ${b.dataset.delFix}?`)) return;
      try { SG.edits = await api("DELETE", wsUrl(`/fix/${encodeURIComponent(b.dataset.delFix)}`)); if (typeof refreshBadge === "function") refreshBadge(); render(); }
      catch (e) { toast(e.message, true); }
    });
  }

  async function inspectHF(repo, config = null, split = null) {
    if (!String(repo || "").trim()) return toast("Enter a Hugging Face dataset name or URL first.", true);
    try {
      SG.pendingInspect = await api("POST", "/api/datasets/hf/inspect", {
        repo: repo.trim(), config, split, hf_token: SG.hfToken || null,
      });
      render();
    } catch (e) { toast(e.message, true); }
  }

  window.renderSurgery = async () => {
    if (SG.ws !== S.ws) {
      SG.ws = S.ws;
      SG.recommendation = null;
      SG.lastSurgical = null;
      SG.history = [];
    }
    try { SG.mem = await api("GET", "/api/settings/memory"); } catch (_) {}
    await refreshSaved();
    render();
  };
})();
