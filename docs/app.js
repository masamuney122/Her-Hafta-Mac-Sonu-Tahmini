(() => {
  const DATA_URL = "./data/latest.json";

  const state = {
    payload: null,
    filter: "all",
    search: "",
  };

  const fmtPct = (v) => `${(v * 100).toFixed(0)}%`;
  const fmtPct1 = (v) => `${(v * 100).toFixed(1)}%`;
  const fmtOdds = (p) => (p > 0.01 ? (1 / p).toFixed(2) : "—");

  function renderFormStrip(list) {
    if (!list || !list.length) return "";
    return `<span class="form-strip" title="Son 5 maç (soldan sağa en güncel)">${list
      .map((r) => `<span class="f-dot f-${escapeHtml(r)}">${escapeHtml(r)}</span>`)
      .join("")}</span>`;
  }

  function fmtDateTR(iso) {
    try {
      return new Intl.DateTimeFormat("tr-TR", {
        day: "2-digit",
        month: "short",
        weekday: "short",
        hour: "2-digit",
        minute: "2-digit",
        timeZone: "Europe/Istanbul",
      }).format(new Date(iso));
    } catch {
      return iso;
    }
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function friendlyModelLabel(key, fallback) {
    const map = {
      hybrid_lgbm: "Güncel Tahmin Oranları",
      dixon_coles: "Temel Gol Oranları",
      market: "Piyasa Oranları",
      base: "Lig Ortalaması (1-X-2)",
    };
    return map[key] || fallback;
  }

  async function init() {
    try {
      const res = await fetch(DATA_URL, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.payload = await res.json();
      renderAll();
    } catch (err) {
      document.getElementById("match-grid").innerHTML = `
        <div class="panel" style="grid-column:1/-1">
          <h3>Oran verisi yüklenemedi</h3>
          <p class="section-desc">
            Güncel hafta verisi bulunamadı. (${escapeHtml(err.message)})
          </p>
        </div>`;
    }
  }

  function renderAll() {
    const p = state.payload;
    const matches = p.matches || [];
    document.getElementById("nav-season-badge").textContent = `${p.season} · ${p.round}. Hafta`;
    document.getElementById("matches-heading").textContent = `${p.round}. Hafta Oran ve Skor Tahminleri`;
    document.getElementById("kpi-round").textContent = `Hafta ${p.round}`;
    document.getElementById("kpi-season").textContent = `${p.season} Süper Lig`;
    document.getElementById("kpi-match-count").textContent = `${matches.length} Maç`;

    const avgGoals = matches.length
      ? matches.reduce((acc, m) => acc + m.lambda_home + m.lambda_away, 0) / matches.length
      : 0;
    document.getElementById("kpi-avg-goals").textContent = `Ort. ${avgGoals.toFixed(2)} gol beklentisi`;

    const over25Count = matches.filter((m) => m.probs.over_25 >= 0.55).length;
    document.getElementById("kpi-over25-count").textContent = `${over25Count} / ${matches.length}`;
    document.getElementById("footer-updated").textContent = `Son güncelleme: ${fmtDateTR(p.generated_at_utc)} (TSİ)`;

    const models = p.backtest?.models || [];
    const primary = models.find((m) => m.key === "hybrid_lgbm") || models[0];
    if (primary) {
      document.getElementById("kpi-rps").textContent = primary.rps.toFixed(4);
      document.getElementById("kpi-eval-n").textContent = `${p.backtest.n_matches} maç değerlendirildi`;
    }

    renderSpotlight(matches);
    renderMatches();
    renderBacktest(p.backtest);
  }

  function pickSpotlight(matches) {
    if (!matches.length) return null;
    return [...matches].sort((a, b) => {
      const scoreA = Math.abs(a.max_edge || 0) * 5 + (a.lambda_home + a.lambda_away) * 0.25;
      const scoreB = Math.abs(b.max_edge || 0) * 5 + (b.lambda_home + b.lambda_away) * 0.25;
      return scoreB - scoreA;
    })[0];
  }

  function renderSpotlight(matches) {
    const m = pickSpotlight(matches);
    const el = document.getElementById("spotlight-container");
    if (!m) {
      el.innerHTML = "<p>Henüz maç verisi yok.</p>";
      return;
    }
    const top3Html = m.top3_scores
      .map((s) => `<span class="score-chip mono">${escapeHtml(s.score)}<span>${fmtPct(s.prob)} · ${fmtOdds(s.prob)}</span></span>`)
      .join("");
    const badgeHtml = m.edge_label
      ? `<span class="edge-chip mono">Piyasa Farkı: ${escapeHtml(m.edge_label)}</span>`
      : `<span class="badge mono">Ü2.5 · ${fmtOdds(m.probs.over_25)}</span>`;

    el.innerHTML = `
      <div class="spotlight-top">
        <span class="spotlight-badge">HAFTANIN ÖNE ÇIKAN MAÇI</span>
        ${badgeHtml}
      </div>
      <div class="spotlight-teams">
        <div>
          <div class="spotlight-team-name">${escapeHtml(m.home_team)}</div>
          ${renderFormStrip(m.form?.home)}
        </div>
        <div class="spotlight-xg mono">${m.lambda_home.toFixed(2)} – ${m.lambda_away.toFixed(2)}</div>
        <div>
          <div class="spotlight-team-name">${escapeHtml(m.away_team)}</div>
          ${renderFormStrip(m.form?.away)}
        </div>
      </div>
      <div class="prob-block">
        <div class="prob-labels mono">
          <span>1 · <strong>${fmtPct(m.probs.home)}</strong> <small>(${fmtOdds(m.probs.home)})</small></span>
          <span>X · <strong>${fmtPct(m.probs.draw)}</strong> <small>(${fmtOdds(m.probs.draw)})</small></span>
          <span>2 · <strong>${fmtPct(m.probs.away)}</strong> <small>(${fmtOdds(m.probs.away)})</small></span>
        </div>
        <div class="prob-bar">
          <div class="seg-home" style="width:${m.probs.home * 100}%"></div>
          <div class="seg-draw" style="width:${m.probs.draw * 100}%"></div>
          <div class="seg-away" style="width:${m.probs.away * 100}%"></div>
        </div>
        ${m.market ? `<div class="market-line mono"><span>Piyasa 1-X-2</span><span>${fmtOdds(m.market.home)} / ${fmtOdds(m.market.draw)} / ${fmtOdds(m.market.away)}</span></div>` : ""}
      </div>
      <div style="margin-top:1.15rem">
        <div class="kpi-label" style="margin-bottom:0.45rem">En Olası 3 Skor (Olasılık · Adil Oran)</div>
        <div class="scores-row">${top3Html}</div>
      </div>
      <div class="spotlight-meta">
        <span>2.5 Üst: <strong class="mono gold">${fmtPct(m.probs.over_25)} (${fmtOdds(m.probs.over_25)})</strong></span>
        <button class="btn btn-ghost" style="padding:0.45rem 1rem;font-size:0.8rem" id="spotlight-open">Skor Tablosunu Aç →</button>
      </div>
    `;
    document.getElementById("spotlight-open").addEventListener("click", () => openModal(m));
  }

  function filteredMatches() {
    const list = state.payload?.matches || [];
    const q = state.search.trim().toLocaleLowerCase("tr-TR");
    return list.filter((m) => {
      if (q && !`${m.home_team} ${m.away_team}`.toLocaleLowerCase("tr-TR").includes(q)) return false;
      if (state.filter === "over25") return m.probs.over_25 >= 0.55;
      if (state.filter === "under25") return m.probs.under_25 >= 0.50;
      if (state.filter === "highconf") return Math.max(m.probs.home, m.probs.away) >= 0.55;
      return true;
    });
  }

  function renderMatches() {
    const grid = document.getElementById("match-grid");
    const items = filteredMatches();
    if (!items.length) {
      grid.innerHTML = `<div class="panel" style="grid-column:1/-1"><p class="section-desc">Seçili filtreye uygun maç bulunamadı.</p></div>`;
      return;
    }

    grid.innerHTML = items.map((m) => {
      const missingCount = (m.lineups?.home?.missing?.length || 0) + (m.lineups?.away?.missing?.length || 0);
      const ouLabel = m.probs.over_25 >= 0.5
        ? `2.5 Üst ${fmtPct(m.probs.over_25)} (${fmtOdds(m.probs.over_25)})`
        : `2.5 Alt ${fmtPct(m.probs.under_25)} (${fmtOdds(m.probs.under_25)})`;

      return `
        <article class="match-card" data-match-id="${m.match_id}" tabindex="0" role="button">
          <div class="match-card-top">
            <span class="mono">${fmtDateTR(m.kickoff_utc)}</span>
            ${m.edge_label ? `<span class="edge-chip mono">${escapeHtml(m.edge_label)}</span>` : `<span class="mono">${ouLabel}</span>`}
          </div>

          <div class="match-teams">
            <div class="team-col">
              <span class="team-name">${escapeHtml(m.home_team)}</span>
              <span class="team-form-tag mono">${escapeHtml(m.lineups?.home?.formation || "-")}</span>
              ${renderFormStrip(m.form?.home)}
            </div>
            <div class="xg-pill mono">${m.lambda_home.toFixed(2)} – ${m.lambda_away.toFixed(2)}</div>
            <div class="team-col away">
              <span class="team-name">${escapeHtml(m.away_team)}</span>
              <span class="team-form-tag mono">${escapeHtml(m.lineups?.away?.formation || "-")}</span>
              ${renderFormStrip(m.form?.away)}
            </div>
          </div>

          <div class="prob-block">
            <div class="prob-labels mono">
              <span>1 <strong>${fmtOdds(m.probs.home)}</strong> <small>(${fmtPct(m.probs.home)})</small></span>
              <span>X <strong>${fmtOdds(m.probs.draw)}</strong> <small>(${fmtPct(m.probs.draw)})</small></span>
              <span>2 <strong>${fmtOdds(m.probs.away)}</strong> <small>(${fmtPct(m.probs.away)})</small></span>
            </div>
            <div class="prob-bar">
              <div class="seg-home" style="width:${m.probs.home * 100}%"></div>
              <div class="seg-draw" style="width:${m.probs.draw * 100}%"></div>
              <div class="seg-away" style="width:${m.probs.away * 100}%"></div>
            </div>
            ${m.market ? `<div class="market-line mono"><span>Piyasa</span><span>${fmtOdds(m.market.home)} · ${fmtOdds(m.market.draw)} · ${fmtOdds(m.market.away)}</span></div>` : ""}
          </div>

          <div class="scores-row">
            ${m.top3_scores.map((s) => `<span class="score-chip mono">${escapeHtml(s.score)}<span>${fmtPct(s.prob)}</span></span>`).join("")}
          </div>

          <div class="card-footer">
            <div>${missingCount > 0 ? `<span class="alert-tag">● ${missingCount} Eksik As</span>` : `<span class="mono">Ü2.5: ${fmtOdds(m.probs.over_25)} · A2.5: ${fmtOdds(m.probs.under_25)}</span>`}</div>
            <span class="card-cta">Skor &amp; Oranlar →</span>
          </div>
        </article>`;
    }).join("");

    grid.querySelectorAll(".match-card").forEach((card) => {
      const id = Number(card.dataset.matchId);
      const match = state.payload.matches.find((x) => x.match_id === id);
      const open = () => match && openModal(match);
      card.addEventListener("click", open);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      });
    });
  }

  function renderBacktest(bt) {
    const models = bt?.models || [];
    document.getElementById("backtest-count-badge").textContent = `${bt?.n_matches || 0} Maç`;
    const barsEl = document.getElementById("rps-bars");
    const tbody = document.getElementById("backtest-tbody");

    if (!models.length) {
      barsEl.innerHTML = "<p class='section-desc'>Sezon performans verisi henüz oluşmadı.</p>";
      return;
    }

    const maxRps = Math.max(...models.map((m) => m.rps), 0.25);
    barsEl.innerHTML = models.map((m) => {
      const pct = Math.max(15, (m.rps / maxRps) * 100);
      const color = m.key === "market" ? "emerald" : (m.key === "base" ? "slate" : "gold");
      const label = friendlyModelLabel(m.key, m.label);
      return `
        <div class="mbar-row">
          <div class="mbar-head">
            <span>${escapeHtml(label)}</span>
            <strong class="mono">${m.rps.toFixed(4)}</strong>
          </div>
          <div class="mbar-track">
            <div class="mbar-fill ${color}" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>`;
    }).join("");

    tbody.innerHTML = models.map((m) => `
      <tr class="${m.key === "hybrid_lgbm" ? "highlight" : ""}">
        <td>${escapeHtml(friendlyModelLabel(m.key, m.label))}</td>
        <td class="num mono">${m.rps.toFixed(4)}</td>
        <td class="num mono">${m.log_loss.toFixed(4)}</td>
        <td class="num mono">${m.brier.toFixed(4)}</td>
      </tr>`).join("");
  }

  function renderHeatmap(matrix, homeName, awayName) {
    const maxVal = Math.max(...matrix.flat(), 0.01);
    let html = `<div class="hm-head mono" title="Ev \\ Dep">E\\D</div>`;
    for (let j = 0; j < 6; j++) html += `<div class="hm-head mono">${j}</div>`;

    for (let i = 0; i < 6; i++) {
      html += `<div class="hm-head mono">${i}</div>`;
      for (let j = 0; j < 6; j++) {
        const val = matrix[i]?.[j] || 0;
        const alpha = 0.06 + (val / maxVal) * 0.72;
        const bg = i > j
          ? `rgba(212, 175, 55, ${alpha.toFixed(2)})`
          : (i === j ? `rgba(148, 163, 184, ${(alpha * 0.85).toFixed(2)})` : `rgba(16, 185, 129, ${alpha.toFixed(2)})`);
        html += `<div class="hm-cell mono" style="background:${bg}" title="${escapeHtml(homeName)} ${i}-${j} ${escapeHtml(awayName)}: ${fmtPct1(val)} (Oran ${fmtOdds(val)})">${(val * 100).toFixed(1)}%</div>`;
      }
    }
    return `<div class="heatmap">${html}</div>`;
  }

  function renderLineupColumn(teamName, lineup, formList) {
    const starters = (lineup?.starters || []).map((s) => `
      <li>
        <span><strong class="mono gold">${escapeHtml(s.position)}</strong> ${escapeHtml(s.name)}${s.replaces ? ` <small style="color:#34d399">(yedek)</small>` : ""}</span>
        <span class="mono" style="color:var(--text-muted)">${Math.round(s.play_probability * 100)}%</span>
      </li>`).join("");

    const missing = (lineup?.missing || []).length
      ? `<div class="missing-box"><strong>Eksik As Oyuncular:</strong><br/>${lineup.missing.map((x) => `${escapeHtml(x.name)} (${escapeHtml(x.position)}, ${escapeHtml(x.status)}) → ${escapeHtml(x.replacement || "-")}`).join("<br/>")}</div>`
      : "";

    return `
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem">
          <div>
            <strong>${escapeHtml(teamName)}</strong>
            <div>${renderFormStrip(formList)}</div>
          </div>
          <span class="badge mono">${escapeHtml(lineup?.formation || "-")}</span>
        </div>
        <ul class="lineup-list">${starters || "<li>Kadro verisi yok</li>"}</ul>
        ${missing}
      </div>`;
  }

  function openModal(m) {
    const modal = document.getElementById("match-modal");
    const body = document.getElementById("modal-body");

    body.innerHTML = `
      <div class="modal-header">
        <div>
          <span class="section-kicker mono">${fmtDateTR(m.kickoff_utc)} (TSİ)</span>
          <h2 id="modal-title">${escapeHtml(m.home_team)} vs ${escapeHtml(m.away_team)}</h2>
        </div>
        <div class="xg-pill mono" style="font-size:1.05rem;padding:0.5rem 0.9rem">
          Beklenen Gol: ${m.lambda_home.toFixed(2)} – ${m.lambda_away.toFixed(2)}
        </div>
      </div>

      <div class="modal-two-col">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center">
            <strong>6×6 Skor Olasılık Tablosu (0-0 .. 5-5)</strong>
            <span class="mono" style="font-size:0.74rem;color:var(--text-dim)">Altın: Ev · Gri: X · Yeşil: Dep</span>
          </div>
          ${renderHeatmap(m.score_matrix || [], m.home_team, m.away_team)}
        </div>

        <div>
          <strong>Adil Oranlar &amp; Olasılıklar</strong>
          <div class="signal-grid">
            <div class="signal-box">
              <span>1-X-2 Adil Oran</span>
              <strong class="mono gold">${fmtOdds(m.probs.home)} · ${fmtOdds(m.probs.draw)} · ${fmtOdds(m.probs.away)}</strong>
            </div>
            <div class="signal-box">
              <span>1-X-2 Olasılık</span>
              <strong class="mono">${fmtPct(m.probs.home)} / ${fmtPct(m.probs.draw)} / ${fmtPct(m.probs.away)}</strong>
            </div>
            <div class="signal-box">
              <span>2.5 Üst Oran / Olasılık</span>
              <strong class="mono emerald">${fmtOdds(m.probs.over_25)} (${fmtPct(m.probs.over_25)})</strong>
            </div>
            <div class="signal-box">
              <span>2.5 Alt Oran / Olasılık</span>
              <strong class="mono">${fmtOdds(m.probs.under_25)} (${fmtPct(m.probs.under_25)})</strong>
            </div>
            <div class="signal-box">
              <span>Piyasa 1-X-2 Oranı</span>
              <strong class="mono">${m.market ? `${fmtOdds(m.market.home)} · ${fmtOdds(m.market.draw)} · ${fmtOdds(m.market.away)}` : "—"}</strong>
            </div>
            <div class="signal-box">
              <span>En Olası Skor</span>
              <strong class="mono gold">${m.top3_scores?.[0] ? `${escapeHtml(m.top3_scores[0].score)} (${fmtOdds(m.top3_scores[0].prob)})` : "—"}</strong>
            </div>
          </div>
        </div>
      </div>

      <div class="lineup-grid">
        ${renderLineupColumn(m.home_team, m.lineups?.home, m.form?.home)}
        ${renderLineupColumn(m.away_team, m.lineups?.away, m.form?.away)}
      </div>
    `;

    modal.hidden = false;
    document.body.style.overflow = "hidden";
  }

  function closeModal() {
    document.getElementById("match-modal").hidden = true;
    document.body.style.overflow = "";
  }

  document.querySelectorAll(".pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.filter = btn.dataset.filter;
      renderMatches();
    });
  });

  document.getElementById("team-search").addEventListener("input", (e) => {
    state.search = e.target.value;
    renderMatches();
  });

  document.getElementById("modal-close").addEventListener("click", closeModal);
  document.getElementById("match-modal").addEventListener("click", (e) => {
    if (e.target.id === "match-modal") closeModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });

  init();
})();
