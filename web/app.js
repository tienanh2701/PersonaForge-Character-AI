/* =========================================================
   PersonaForge — Frontend Application Logic
   Pure Vanilla JS + Fetch ReadableStream SSE + Fallback
   ========================================================= */

(() => {
  "use strict";

  const MOOD_META = {
    calm: { label: "Bình tĩnh", emoji: "😌", cls: "mood-calm" },
    amused: { label: "Thích thú", emoji: "😏", cls: "mood-amused" },
    excited: { label: "Hào hứng", emoji: "🔥", cls: "mood-excited" },
    touched: { label: "Cảm động", emoji: "✨", cls: "mood-touched" },
    annoyed: { label: "Khó chịu", emoji: "😒", cls: "mood-annoyed" },
    angry: { label: "Giận dữ", emoji: "💢", cls: "mood-angry" },
    suspicious: { label: "Nghi ngờ", emoji: "🤨", cls: "mood-suspicious" },
    guarded: { label: "Cảnh giác", emoji: "🛡️", cls: "mood-guarded" },
    sad: { label: "Trầm buồn", emoji: "🌧️", cls: "mood-sad" },
  };

  const PRONOUN_LABELS = {
    stranger_formal: "Xã giao / Lạ mặt",
    friendly: "Thân thiện",
    hostile: "Thù địch / Căng thẳng",
    respectful: "Kính trọng / Bề trên",
  };

  const TAG_CATEGORY_LABELS = {
    all: "Tất cả",
    dere_types: "Dere",
    archetype_roles: "Hình mẫu",
    emotional_traits: "Tâm lý",
    speech_quirks: "Khẩu khí",
  };

  const DEFAULT_TAG_TAXONOMY = [
    { id: "tsundere", label: "Tsundere", category: "dere_types", vi_name: "Ngoài lạnh trong nóng / Hay xấu hổ", description: "Ngoài miệng cứng rắn, hay gắt gỏng nhưng bên trong lại rất quan tâm." },
    { id: "kuudere", label: "Kuudere", category: "dere_types", vi_name: "Lạnh lùng điềm tĩnh", description: "Bề ngoài ít biểu lộ cảm xúc, lý trí, nhưng ấm áp và bảo vệ người thân." },
    { id: "dandere", label: "Dandere", category: "dere_types", vi_name: "Ít nói / Rụt rè", description: "Trầm lặng, ngại giao tiếp, chỉ mở lòng dịu dàng với người tin cậy." },
    { id: "deredere", label: "Deredere", category: "dere_types", vi_name: "Ngọt ngào / Chân thành", description: "Luôn vui vẻ, cởi mở và bày tỏ tình cảm thẳng thắn." },
    { id: "yandere", label: "Yandere", category: "dere_types", vi_name: "Chiếm hữu / Điên cuồng vì yêu", description: "Cực kỳ chung thủy nhưng dễ ghen tuông và ám ảnh." },
    { id: "sadodere", label: "Sadodere", category: "dere_types", vi_name: "Tinh quái / Thích trêu chọc", description: "Ưa nắm thế chủ động, thích trêu ghẹo khiến đối phương bối rối." },
    { id: "himedere", label: "Himedere", category: "dere_types", vi_name: "Kiêu kỳ kiểu công chúa", description: "Tự tôn cao, muốn được chiều chuộng nhưng vẫn có nét đáng yêu." },
    { id: "genki", label: "Genki", category: "archetype_roles", vi_name: "Năng động / Nhiệt huyết", description: "Tràn đầy năng lượng, lạc quan và hành động hết mình." },
    { id: "ojou_sama", label: "Ojou-sama", category: "archetype_roles", vi_name: "Tiểu thư quý tộc", description: "Lịch thiệp, sang trọng, đôi khi kiêu hãnh và giữ lễ nghi." },
    { id: "villainess", label: "Villainess", category: "archetype_roles", vi_name: "Ác nữ mưu lược", description: "Sắc sảo, thực tế, biết tính toán để sinh tồn và làm chủ cuộc chơi." },
    { id: "onee_san", label: "Onee-san", category: "archetype_roles", vi_name: "Đàn chị trưởng thành", description: "Điềm đạm, bao dung, thích chăm sóc và dẫn dắt người khác." },
    { id: "stoic_warrior", label: "Stoic Warrior", category: "archetype_roles", vi_name: "Nữ chiến binh trầm tĩnh", description: "Kỷ luật, bền bỉ, ít nói và hành động dứt khoát." },
    { id: "bookworm", label: "Bookworm / Scholar", category: "archetype_roles", vi_name: "Mọt sách / Học giả", description: "Ham hiểu biết, thích phân tích chi tiết và logic." },
    { id: "protective", label: "Protective", category: "emotional_traits", vi_name: "Bảo vệ người thân", description: "Sẵn sàng đứng ra che chở cho đồng đội hoặc người mình quý trọng." },
    { id: "cunning", label: "Cunning / Manipulative", category: "emotional_traits", vi_name: "Mưu trí / Tinh ranh", description: "Nhạy bén, luôn đọc vị ý đồ người khác và tính trước nhiều bước." },
    { id: "hot_blooded", label: "Hot-blooded", category: "emotional_traits", vi_name: "Nhiệt huyết / Bộc trực", description: "Sống hết mình vì lý tưởng, không ngại đương đầu." },
    { id: "suspicious", label: "Suspicious / Guarded", category: "emotional_traits", vi_name: "Cảnh giác / Đề phòng", description: "Khó tin người ngay từ đầu, luôn quan sát kỹ trước khi mở lòng." },
    { id: "sharp_tongued", label: "Sharp-tongued", category: "speech_quirks", vi_name: "Sắc sảo / Miệng lưỡi sắc bén", description: "Nói chuyện thẳng thắn, châm biếm tinh tế và đánh trúng trọng tâm." },
    { id: "teasing", label: "Teasing / Playful", category: "speech_quirks", vi_name: "Hay trêu ghẹo / Đùa cợt", description: "Thường xuyên pha trò, thả thính nhẹ hoặc chọc ghẹo đối phương." },
    { id: "deadpan", label: "Deadpan / Dry-humor", category: "speech_quirks", vi_name: "Hài tỉnh bơ", description: "Nói câu hài hước với gương mặt và giọng điệu hoàn toàn nghiêm túc." },
    { id: "blunt", label: "Blunt / Direct", category: "speech_quirks", vi_name: "Thẳng thắn / Ngắn gọn", description: "Không vòng vo, đi thẳng vào vấn đề." },
  ];

  const appState = {
    mode: "preset",
    personas: [],
    worlds: [],
    sampleEvents: [],
    tagList: [...DEFAULT_TAG_TAXONOMY],
    tagByKey: {},
    activeTagCategory: "all",
    selectedPersonaId: null,
    selectedWorldId: null,
    selectedCustomDereTags: [],
    sessionId: null,
    activePersona: null,
    activeWorld: null,
    dynamicState: { mood: "calm", affinity: 0, trust: 25, stress: 20, current_goal: "" },
    isBusy: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const el = {
    pillLlm: $("pill-llm"),
    llmDot: $("llm-dot"),
    llmStatusText: $("llm-status-text"),
    personasCountText: $("personas-count-text"),
    worldsCountText: $("worlds-count-text"),
    lorebookCountText: $("lorebook-count-text"),
    datasetCountText: $("dataset-count-text"),
    pillDataset: $("pill-dataset"),

    tabPreset: $("tab-preset"),
    tabCustom: $("tab-custom"),
    panePreset: $("pane-preset"),
    paneCustom: $("pane-custom"),

    personaList: $("persona-list"),
    worldSelect: $("world-select"),
    worldPreview: $("world-preview"),
    presetSceneContext: $("preset-scene-context"),
    btnApplyPreset: $("btn-apply-preset"),

    customName: $("custom-name"),
    customTagCount: $("custom-tag-count"),
    selectedTagsBar: $("selected-tags-bar"),
    tagCatTabs: $("tag-cat-tabs"),
    customDerePicker: $("custom-dere-picker"),
    customPersonaDesc: $("custom-persona-desc"),
    customWorldDesc: $("custom-world-desc"),
    customSceneContext: $("custom-scene-context"),
    btnApplyCustom: $("btn-apply-custom"),

    eventChips: $("event-chips"),
    customEventInput: $("custom-event-input"),
    btnTriggerEvent: $("btn-trigger-event"),

    chatAvatar: $("chat-avatar"),
    activePersonaName: $("active-persona-name"),
    activeMoodPill: $("active-mood-pill"),
    activeWorldName: $("active-world-name"),
    activeSessionId: $("active-session-id"),
    btnResetChat: $("btn-reset-chat"),
    chatMessages: $("chat-messages"),
    chatInput: $("chat-input"),
    btnSend: $("btn-send"),
    streamStatusHint: $("stream-status-hint"),

    inspectorThought: $("inspector-thought"),
    inspectorMoodPill: $("inspector-mood-pill"),
    datesimStageLabel: $("datesim-stage-label"),
    statAffinityVal: $("stat-affinity-val"),
    statTrustVal: $("stat-trust-val"),
    statStressVal: $("stat-stress-val"),
    barAffinity: $("bar-affinity"),
    barTrust: $("bar-trust"),
    barStress: $("bar-stress"),
    inspectorGoalBox: $("inspector-goal-box"),
    inspectorGoalText: $("inspector-goal-text"),

    memoryCountBadge: $("memory-count-badge"),
    memoryMsChip: $("memory-ms-chip"),
    retrievedMemoriesList: $("retrieved-memories-list"),
    storedMemoriesTotal: $("stored-memories-total"),
    allMemoriesList: $("all-memories-list"),
    lorebookMatchBadge: $("lorebook-match-badge"),
    lorebookMatchesList: $("lorebook-matches-list"),

    inspectorTagsCount: $("inspector-tags-count"),
    inspectorActiveTags: $("inspector-active-tags"),
    inspectorPronouns: $("inspector-pronouns"),
    inspectorLexicon: $("inspector-lexicon"),
    inspectorForbidden: $("inspector-forbidden"),

    toastContainer: $("toast-container"),
  };

  /* -------------------- Utilities -------------------- */

  function escapeHtml(str) {
    if (str == null) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "ok") {
    const node = document.createElement("div");
    node.className = `toast toast--${type}`;
    node.textContent = message;
    el.toastContainer.appendChild(node);
    setTimeout(() => {
      node.style.opacity = "0";
      node.style.transition = "opacity 0.25s ease";
      setTimeout(() => node.remove(), 260);
    }, 3200);
  }

  function getMoodMeta(moodKey) {
    const key = String(moodKey || "calm").toLowerCase();
    return MOOD_META[key] || { label: moodKey || "Bình tĩnh", emoji: "🎭", cls: "mood-calm" };
  }

  function formatLatency(ttftMs, totalMs) {
    const parts = [];
    if (typeof ttftMs === "number" && !Number.isNaN(ttftMs)) {
      parts.push(`TTFT: ${Math.round(ttftMs)}ms`);
    }
    if (typeof totalMs === "number" && !Number.isNaN(totalMs)) {
      const sec = totalMs >= 1000 ? `${(totalMs / 1000).toFixed(2)}s` : `${Math.round(totalMs)}ms`;
      parts.push(`Total: ${sec}`);
    }
    return parts.join(" | ");
  }

  function formatDelta(val, prefix = "Thiện cảm") {
    const num = Number(val || 0);
    if (num > 0) return { text: `${prefix} +${num}`, cls: "delta-pos" };
    if (num < 0) return { text: `${prefix} ${num}`, cls: "delta-neg" };
    return { text: `${prefix} 0`, cls: "delta-zero" };
  }

  function setBusy(busy, hintText = null) {
    appState.isBusy = busy;
    el.btnSend.disabled = busy;
    el.btnApplyPreset.disabled = busy;
    el.btnApplyCustom.disabled = busy;
    el.btnTriggerEvent.disabled = busy;
    el.btnResetChat.disabled = busy;
    el.eventChips.querySelectorAll("button").forEach((b) => (b.disabled = busy));
    if (hintText !== null) {
      el.streamStatusHint.textContent = hintText;
    }
  }

  function scrollChatToBottom() {
    el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  }

  /* -------------------- API Calls -------------------- */

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail || err.message || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  async function loadHealth() {
    try {
      el.llmDot.className = "status-dot status-dot--loading";
      const data = await apiJson("/health");
      const ready = Boolean(data.llm_ready);
      el.llmDot.className = `status-dot ${ready ? "status-dot--ok" : "status-dot--warn"}`;
      const modelName = data.llm_model ? data.llm_model.replace(/\.gguf$/i, "") : "Local LLM";
      el.llmStatusText.textContent = ready ? `LLM Ready · ${modelName}` : "LLM Offline (Chế độ chờ)";

      if (typeof data.personas_count === "number") {
        el.personasCountText.textContent = `${data.personas_count} Tính cách`;
      }
      if (typeof data.worlds_count === "number") {
        el.worldsCountText.textContent = `${data.worlds_count} Bối cảnh`;
      }
    } catch (err) {
      el.llmDot.className = "status-dot status-dot--err";
      el.llmStatusText.textContent = "Mất kết nối Backend";
    }
  }

  async function loadDatasetStats() {
    try {
      const data = await apiJson("/api/datasets/stats");
      if (typeof data.personas_count === "number") {
        el.personasCountText.textContent = `${data.personas_count} Tính cách`;
      }
      if (typeof data.worlds_count === "number") {
        el.worldsCountText.textContent = `${data.worlds_count} Bối cảnh`;
      }
      if (typeof data.novel_lorebook_count === "number" && el.lorebookCountText) {
        el.lorebookCountText.textContent = `${data.novel_lorebook_count.toLocaleString("vi-VN")} LN/VN Lore`;
      }
      const total = data.total_training_records ?? 0;
      el.datasetCountText.textContent = `${total} mẫu Train JSONL`;

      if (Array.isArray(data.training_files) && data.training_files.length) {
        const breakdown = data.training_files.map((f) => `${f.name}: ${f.count}`).join("\n");
        el.pillDataset.title = `Chi tiết bộ dữ liệu JSONL:\n${breakdown}`;
      }
    } catch (_) {
      // Non-critical
    }
  }

  function indexTagTaxonomy(list) {
    const map = {};
    list.forEach((t) => {
      if (!t) return;
      if (t.id) map[String(t.id).toLowerCase()] = t;
      if (t.label) map[String(t.label).toLowerCase()] = t;
    });
    appState.tagList = list;
    appState.tagByKey = map;
  }

  function normalizeTagTaxonomyResponse(raw) {
    if (!raw) return null;
    const collected = [];
    const seen = new Set();

    const pushTag = (t, fallbackCat = "dere_types") => {
      if (!t || typeof t !== "object") return;
      const id = String(t.id || t.label || "").trim();
      if (!id || seen.has(id.toLowerCase())) return;
      seen.add(id.toLowerCase());
      collected.push({
        id,
        label: t.label || id,
        category: t.category || fallbackCat,
        vi_name: t.vi_name || "",
        description: t.description || "",
        manga_examples: Array.isArray(t.manga_examples) ? t.manga_examples : [],
      });
    };

    if (Array.isArray(raw)) {
      raw.forEach((t) => pushTag(t));
    } else if (typeof raw === "object") {
      if (Array.isArray(raw.tags)) {
        raw.tags.forEach((t) => pushTag(t));
      }
      if (raw.categories) {
        if (Array.isArray(raw.categories)) {
          raw.categories.forEach((c) => {
            const catId = c.id || c.key || "dere_types";
            if (Array.isArray(c.tags)) c.tags.forEach((t) => pushTag(t, catId));
          });
        } else if (typeof raw.categories === "object") {
          Object.entries(raw.categories).forEach(([catId, val]) => {
            if (Array.isArray(val)) {
              val.forEach((t) => pushTag(t, catId));
            } else if (val && Array.isArray(val.tags)) {
              val.tags.forEach((t) => pushTag(t, catId));
            }
          });
        }
      }
    }
    return collected.length ? collected : null;
  }

  function buildTagTooltip(tagObj, fallbackNote = "") {
    if (!tagObj) return fallbackNote;
    const parts = [];
    if (tagObj.vi_name) parts.push(tagObj.vi_name);
    if (tagObj.description) parts.push(tagObj.description);
    if (Array.isArray(tagObj.manga_examples) && tagObj.manga_examples.length) {
      parts.push(`VD: ${tagObj.manga_examples.slice(0, 3).join(", ")}`);
    }
    return parts.join(" — ") || fallbackNote;
  }

  const TAG_ALIASES = {
    cunning: "cunning_manipulative",
    manipulative: "cunning_manipulative",
    suspicious: "suspicious_guarded",
    guarded: "suspicious_guarded",
    deadpan: "deadpan_dry_humor",
    "dry-humor": "deadpan_dry_humor",
    teasing: "teasing_playful",
    playful: "teasing_playful",
    bookworm: "bookworm_scholar",
    scholar: "bookworm_scholar",
    tomboy: "bokukko_tomboy",
    bokukko: "bokukko_tomboy",
    "kuudere-lite": "kuudere",
    "yandere-lite": "yandere",
  };

  function lookupTag(key) {
    if (!key) return null;
    const k = String(key).trim().toLowerCase();
    const norm = k.replace(/[\s-]+/g, "_");
    const alias = TAG_ALIASES[k] || TAG_ALIASES[norm];
    return (
      appState.tagByKey[k] ||
      appState.tagByKey[norm] ||
      (alias ? appState.tagByKey[alias] : null) ||
      null
    );
  }

  async function loadTagTaxonomy() {
    indexTagTaxonomy(DEFAULT_TAG_TAXONOMY);
    try {
      const data = await apiJson("/api/tags");
      const normalized = normalizeTagTaxonomyResponse(data);
      if (normalized && normalized.length) {
        indexTagTaxonomy(normalized);
      }
    } catch (_) {
      // Fallback taxonomy already indexed
    }
    renderCustomDerePicker();
    if (appState.personas.length) renderPersonaCards();
    if (appState.activePersona) renderInspectorActiveTags(appState.activePersona);
  }

  async function loadPresets() {
    const data = await apiJson("/api/presets");
    appState.personas = Array.isArray(data.personas) ? data.personas : [];
    appState.worlds = Array.isArray(data.worlds) ? data.worlds : [];
    appState.sampleEvents = Array.isArray(data.sample_events) ? data.sample_events : [];

    if (data.tag_taxonomy) {
      const normalized = normalizeTagTaxonomyResponse(data.tag_taxonomy);
      if (normalized && normalized.length) {
        indexTagTaxonomy(normalized);
        renderCustomDerePicker();
      }
    }

    el.personasCountText.textContent = `${appState.personas.length} Tính cách`;
    el.worldsCountText.textContent = `${appState.worlds.length} Bối cảnh`;

    if (appState.personas.length && !appState.selectedPersonaId) {
      appState.selectedPersonaId = appState.personas[0].id;
    }
    if (appState.worlds.length && !appState.selectedWorldId) {
      appState.selectedWorldId = appState.worlds[0].id;
    }

    renderPersonaCards();
    renderWorldSelector();
  }

  /* -------------------- Left Column Renderers -------------------- */

  function extractPersonaTags(persona) {
    if (!persona) return [];
    const results = [];
    const seen = new Set();

    const addEntry = (rawKey, isPrimary = false, note = "") => {
      if (!rawKey) return;
      const clean = String(rawKey).trim();
      if (!clean) return;
      // Split composite labels like "Sadodere / Villainess" or "Tsundere / Dandere" so sub-tags aren't duplicated
      if (clean.includes("/")) {
        const subParts = clean.split("/").map((s) => s.trim()).filter(Boolean);
        if (subParts.length > 1 && subParts.every((sp) => lookupTag(sp))) {
          subParts.forEach((sp, idx) => addEntry(sp, isPrimary && idx === 0, note));
          return;
        }
      }
      const info = lookupTag(clean);
      const dedupeKey = (info ? info.id : clean).toLowerCase();
      if (seen.has(dedupeKey)) return;
      seen.add(dedupeKey);
      const fallbackCap = clean.charAt(0).toUpperCase() + clean.slice(1);
      results.push({
        id: info ? info.id : clean,
        label: info ? info.label : fallbackCap,
        category: info ? info.category : "dere_types",
        tooltip: buildTagTooltip(info, note),
        isPrimary,
      });
    };

    const dt = persona.dere_tags;
    if (dt) {
      if (typeof dt === "string") {
        addEntry(dt, true);
      } else if (Array.isArray(dt)) {
        dt.forEach((t, i) => addEntry(t, i === 0));
      } else if (typeof dt === "object") {
        const note = dt.vi_note || "";
        if (dt.primary) addEntry(dt.primary, true, note);
        if (Array.isArray(dt.secondary)) dt.secondary.forEach((t) => addEntry(t, false, note));
      }
    }

    if (Array.isArray(persona.tags)) {
      persona.tags.forEach((t) => addEntry(t, false));
    }
    if (Array.isArray(persona.custom_dere_tags)) {
      persona.custom_dere_tags.forEach((t) => addEntry(t, false));
    }

    return results;
  }

  function renderDereBadgesHtml(persona) {
    const tags = extractPersonaTags(persona);
    if (!tags.length) return "";
    const badges = tags.map((t) => {
      const catCls = t.isPrimary ? "dere-badge--primary" : `dere-badge--cat-${t.category}`;
      const titleAttr = t.tooltip ? ` title="${escapeHtml(t.tooltip)}"` : "";
      return `<span class="dere-badge ${catCls}"${titleAttr}>${t.isPrimary ? "✦ " : ""}${escapeHtml(t.label)}</span>`;
    });
    return `<div class="dere-badges">${badges.join("")}</div>`;
  }

  function renderCustomDerePicker() {
    if (!el.customDerePicker) return;

    // Update counter & selected tags summary bar
    const count = appState.selectedCustomDereTags.length;
    if (el.customTagCount) {
      el.customTagCount.textContent = `${count} đã chọn`;
    }
    if (el.selectedTagsBar) {
      el.selectedTagsBar.innerHTML = "";
      el.selectedTagsBar.classList.toggle("is-hidden", count === 0);
      appState.selectedCustomDereTags.forEach((tagId) => {
        const info = lookupTag(tagId);
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = "selected-tag-pill";
        pill.title = `Nhấn để bỏ tag ${info ? info.label : tagId}`;
        pill.textContent = `${info ? info.label : tagId} ×`;
        pill.addEventListener("click", () => {
          appState.selectedCustomDereTags = appState.selectedCustomDereTags.filter((x) => x !== tagId);
          renderCustomDerePicker();
        });
        el.selectedTagsBar.appendChild(pill);
      });
    }

    // Category tabs
    if (el.tagCatTabs) {
      const cats = ["all", "dere_types", "archetype_roles", "emotional_traits", "speech_quirks"];
      el.tagCatTabs.innerHTML = "";
      cats.forEach((catId) => {
        const tab = document.createElement("button");
        tab.type = "button";
        tab.className = `tag-cat-tab${appState.activeTagCategory === catId ? " is-active" : ""}`;
        tab.textContent = TAG_CATEGORY_LABELS[catId] || catId;
        tab.addEventListener("click", () => {
          appState.activeTagCategory = catId;
          renderCustomDerePicker();
        });
        el.tagCatTabs.appendChild(tab);
      });
    }

    // Filtered tag chips
    const visibleTags =
      appState.activeTagCategory === "all"
        ? appState.tagList
        : appState.tagList.filter((t) => t.category === appState.activeTagCategory);

    el.customDerePicker.innerHTML = "";
    visibleTags.forEach((tagObj) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const key = tagObj.id;
      const isSelected = appState.selectedCustomDereTags.includes(key);
      btn.className = `dere-chip-btn${isSelected ? " is-selected" : ""}`;
      btn.textContent = isSelected ? `✦ ${tagObj.label}` : tagObj.label;
      btn.title = buildTagTooltip(tagObj);
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.addEventListener("click", () => {
        const idx = appState.selectedCustomDereTags.indexOf(key);
        if (idx >= 0) {
          appState.selectedCustomDereTags.splice(idx, 1);
        } else {
          appState.selectedCustomDereTags.push(key);
        }
        renderCustomDerePicker();
      });
      el.customDerePicker.appendChild(btn);
    });
  }

  function renderPersonaCards() {
    if (!appState.personas.length) {
      el.personaList.innerHTML = `<div class="empty-mini">Không tìm thấy persona nào.</div>`;
      return;
    }

    el.personaList.innerHTML = "";
    appState.personas.forEach((p) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `persona-card${p.id === appState.selectedPersonaId ? " is-selected" : ""}`;
      card.dataset.personaId = p.id;

      const dereBadgesHtml = renderDereBadgesHtml(p);
      const refs = Array.isArray(p.manga_manhwa_references) ? p.manga_manhwa_references : [];
      const refChipsHtml = refs
        .slice(0, 3)
        .map((r) => {
          const text = typeof r === "string" ? r : `${r.character || ""}${r.series ? ` (${r.series})` : ""}`.trim();
          return `<span class="ref-chip">${escapeHtml(text)}</span>`;
        })
        .join("");

      card.innerHTML = `
        <div class="persona-card-top">
          <span class="persona-card-name">${escapeHtml(p.name || p.id)}</span>
          <span class="persona-card-tag">${escapeHtml(p.short_label || p.archetype || "Preset")}</span>
        </div>
        ${dereBadgesHtml}
        <div class="persona-card-summary">${escapeHtml(p.summary || "")}</div>
        ${refChipsHtml ? `<div class="ref-chips">${refChipsHtml}</div>` : ""}
      `;

      card.addEventListener("click", () => {
        appState.selectedPersonaId = p.id;
        renderPersonaCards();
      });

      el.personaList.appendChild(card);
    });
  }

  function renderWorldSelector() {
    el.worldSelect.innerHTML = "";
    appState.worlds.forEach((w) => {
      const opt = document.createElement("option");
      opt.value = w.id;
      opt.textContent = `${w.name}${w.era_category ? ` — ${w.era_category}` : ""}`;
      if (w.id === appState.selectedWorldId) opt.selected = true;
      el.worldSelect.appendChild(opt);
    });
    renderWorldPreview();
  }

  function renderWorldPreview() {
    const world = appState.worlds.find((w) => w.id === appState.selectedWorldId);
    if (!world) {
      el.worldPreview.innerHTML = `<span class="muted-text">Chọn một bối cảnh để xem chi tiết.</span>`;
      return;
    }
    const refs = Array.isArray(world.media_references) ? world.media_references : [];
    const refHtml = refs
      .slice(0, 5)
      .map((r) => `<span class="ref-chip">${escapeHtml(typeof r === "string" ? r : r.title || r.name || "")}</span>`)
      .join("");

    el.worldPreview.innerHTML = `
      <div class="world-preview-era">${escapeHtml(world.era_category || "Bối cảnh")}</div>
      <div class="world-preview-summary">${escapeHtml(world.summary || "")}</div>
      ${refHtml ? `<div class="ref-chips">${refHtml}</div>` : ""}
    `;
  }

  function renderEventChips(world) {
    const events =
      world && Array.isArray(world.ambient_events) && world.ambient_events.length
        ? world.ambient_events
        : appState.sampleEvents;

    el.eventChips.innerHTML = "";
    if (!events || !events.length) {
      el.eventChips.innerHTML = `<span class="muted-text">Nhập sự kiện tùy ý bên dưới để kích hoạt.</span>`;
      return;
    }

    events.slice(0, 5).forEach((evText) => {
      const text = typeof evText === "string" ? evText : evText.text || evText.event || "";
      if (!text) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "event-chip";
      btn.textContent = `⚡ ${text}`;
      btn.disabled = appState.isBusy;
      btn.addEventListener("click", () => triggerWorldEvent(text));
      el.eventChips.appendChild(btn);
    });
  }

  /* -------------------- Right Column (Brain Inspector) -------------------- */

  function updateDynamicStateUI(stateObj) {
    if (!stateObj) return;
    appState.dynamicState = { ...appState.dynamicState, ...stateObj };

    const { mood, affinity, trust, stress, current_goal } = appState.dynamicState;
    const moodMeta = getMoodMeta(mood);

    // Update both chat header & inspector mood pills
    [el.activeMoodPill, el.inspectorMoodPill].forEach((pill) => {
      pill.className = `mood-pill ${moodMeta.cls}`;
      pill.textContent = `${moodMeta.emoji} ${moodMeta.label}`;
    });

    // Affinity (-100 .. 100)
    const aff = Math.max(-100, Math.min(100, Number(affinity ?? 0)));
    const affPct = ((aff + 100) / 200) * 100;
    el.statAffinityVal.textContent = aff > 0 ? `+${aff}` : `${aff}`;
    el.barAffinity.style.width = `${affPct}%`;
    el.barAffinity.classList.toggle("is-negative", aff < 0);

    // Trust (0 .. 100)
    const tr = Math.max(0, Math.min(100, Number(trust ?? 25)));
    el.statTrustVal.textContent = `${tr}`;
    el.barTrust.style.width = `${tr}%`;

    // Stress (0 .. 100)
    const st = Math.max(0, Math.min(100, Number(stress ?? 20)));
    el.statStressVal.textContent = `${st}`;
    el.barStress.style.width = `${st}%`;

    // Date-Sim Relationship Stage
    if (el.datesimStageLabel) {
      let stageLabel = stateObj.affection_stage && stateObj.affection_stage.vi_label;
      if (!stageLabel) {
        if (aff <= -15) stageLabel = "Lạnh nhạt / Đề phòng";
        else if (aff < 15) stageLabel = "Mới quen / Thăm dò";
        else if (aff < 40) stageLabel = "Thân quen / Đồng hành";
        else if (aff < 75) stageLabel = "Rung động / Trên mức bạn bè";
        else stageLabel = "Tri kỷ / Gắn bó sâu sắc";
      }
      el.datesimStageLabel.textContent = `Giai đoạn: ${stageLabel}`;
    }

    if (current_goal && String(current_goal).trim()) {
      el.inspectorGoalText.textContent = current_goal;
      el.inspectorGoalBox.classList.remove("is-hidden");
    } else {
      el.inspectorGoalBox.classList.add("is-hidden");
    }
  }

  function updateLatestThoughtUI(thought) {
    if (thought && String(thought).trim()) {
      el.inspectorThought.textContent = `“${String(thought).trim()}”`;
    } else {
      el.inspectorThought.innerHTML = `<span class="muted-text">Nhân vật chưa có suy nghĩ nào. Hãy bắt đầu trò chuyện!</span>`;
    }
  }

  function renderRetrievedMemories(memories, memoryMs = null) {
    if (typeof memoryMs === "number") {
      el.memoryMsChip.textContent = `${memoryMs.toFixed(1)}ms`;
    }

    el.retrievedMemoriesList.innerHTML = "";
    if (!Array.isArray(memories) || !memories.length) {
      el.retrievedMemoriesList.innerHTML = `<div class="empty-mini">Lượt này chưa kích hoạt ký ức dài hạn.</div>`;
      return;
    }

    memories.forEach((m) => {
      const item = document.createElement("div");
      item.className = "memory-item";
      const scoreVal = typeof m.score === "number" ? m.score.toFixed(2) : null;
      const impVal = m.importance != null ? m.importance : null;
      item.innerHTML = `
        <div class="memory-text">${escapeHtml(m.text || m.content || "")}</div>
        <div class="memory-scores">
          ${scoreVal !== null ? `<span class="score-tag">Sim: ${scoreVal}</span>` : ""}
          ${impVal !== null ? `<span class="score-tag score-tag--imp">Imp: ${escapeHtml(impVal)}/10</span>` : ""}
        </div>
      `;
      el.retrievedMemoriesList.appendChild(item);
    });
  }

  function renderAllStoredMemories(memories) {
    const list = Array.isArray(memories) ? memories : [];
    el.memoryCountBadge.textContent = `${list.length} ký ức`;
    el.storedMemoriesTotal.textContent = String(list.length);

    el.allMemoriesList.innerHTML = "";
    if (!list.length) {
      el.allMemoriesList.innerHTML = `<div class="empty-mini">Chưa có ký ức dài hạn nào được lưu.</div>`;
      return;
    }

    list.forEach((m) => {
      const item = document.createElement("div");
      item.className = "memory-item";
      item.innerHTML = `
        <div class="memory-text">${escapeHtml(m.text || m.content || "")}</div>
        ${
          m.importance != null
            ? `<div class="memory-scores"><span class="score-tag score-tag--imp">Imp: ${escapeHtml(m.importance)}/10</span></div>`
            : ""
        }
      `;
      el.allMemoriesList.appendChild(item);
    });
  }

  function renderLorebookMatches(matches) {
    if (!el.lorebookMatchesList) return;
    const list = Array.isArray(matches) ? matches : [];
    if (!list.length) {
      el.lorebookMatchesList.innerHTML = `<div class="empty-mini">Sẵn sàng tra cứu trên 8.000 bộ Light Novel &amp; Visual Novel.</div>`;
      return;
    }
    el.lorebookMatchesList.innerHTML = "";
    list.slice(0, 3).forEach((m) => {
      const item = document.createElement("div");
      item.className = "memory-item";
      const simVal = typeof m.similarity === "number" ? m.similarity.toFixed(2) : null;
      const srcBadge = m.is_datesim_romance ? "💕 Date-Sim/Romance" : (m.source_type || "LN/Lore");
      const premiseShort = String(m.premise || "").slice(0, 125) + (String(m.premise || "").length > 125 ? "..." : "");
      item.innerHTML = `
        <div class="memory-text"><strong>${escapeHtml(m.title || "")}</strong> — ${escapeHtml(premiseShort)}</div>
        <div class="memory-scores">
          <span class="score-tag">${escapeHtml(srcBadge)}</span>
          ${simVal !== null ? `<span class="score-tag score-tag--imp">Match: ${simVal}</span>` : ""}
        </div>
      `;
      el.lorebookMatchesList.appendChild(item);
    });
  }

  function renderInspectorActiveTags(persona) {
    if (!el.inspectorActiveTags) return;
    const tags = extractPersonaTags(persona);
    if (el.inspectorTagsCount) {
      el.inspectorTagsCount.textContent = `${tags.length} tag`;
    }
    if (!tags.length) {
      el.inspectorActiveTags.innerHTML = `<span class="empty-mini">Chưa gắn tag tính cách.</span>`;
      return;
    }
    el.inspectorActiveTags.innerHTML = tags
      .map((t) => {
        const catCls = t.isPrimary ? "dere-badge--primary" : `dere-badge--cat-${t.category}`;
        const titleAttr = t.tooltip ? ` title="${escapeHtml(t.tooltip)}"` : "";
        return `<span class="dere-badge ${catCls}"${titleAttr}>${t.isPrimary ? "✦ " : ""}${escapeHtml(t.label)}</span>`;
      })
      .join("");
  }

  function renderWorldRules(world) {
    if (!world) return;

    // Pronoun matrix
    const pm = world.pronoun_matrix || world.pronoun_rules || {};
    const pmKeys = Object.keys(pm);
    el.inspectorPronouns.innerHTML = "";
    if (!pmKeys.length) {
      el.inspectorPronouns.innerHTML = `<div class="empty-mini">Xưng hô linh hoạt theo ngữ cảnh.</div>`;
    } else {
      pmKeys.forEach((k) => {
        const entry = pm[k];
        const label = PRONOUN_LABELS[k] || k;
        const val =
          typeof entry === "string"
            ? entry
            : `${entry.self || "tôi"} ↔ ${entry.other || "bạn"}`;
        const row = document.createElement("div");
        row.className = "pronoun-row";
        row.innerHTML = `
          <span class="pronoun-rel">${escapeHtml(label)}</span>
          <span class="pronoun-val">${escapeHtml(val)}</span>
        `;
        el.inspectorPronouns.appendChild(row);
      });
    }

    // Lexicon
    const lexicon = Array.isArray(world.lexicon) ? world.lexicon : [];
    el.inspectorLexicon.innerHTML = lexicon.length
      ? lexicon.slice(0, 14).map((w) => `<span class="lexicon-chip">${escapeHtml(w)}</span>`).join("")
      : `<span class="empty-mini">Không giới hạn từ vựng.</span>`;

    // Forbidden concepts
    const forbidden =
      (world.knowledge_boundaries && world.knowledge_boundaries.forbidden_modern_concepts) ||
      world.forbidden_modern_concepts ||
      world.forbidden_concepts ||
      [];
    el.inspectorForbidden.innerHTML = forbidden.length
      ? forbidden.slice(0, 14).map((c) => `<span class="forbidden-chip">${escapeHtml(c)}</span>`).join("")
      : `<span class="empty-mini">Không có khái niệm bị cấm.</span>`;
  }

  async function refreshInspector() {
    if (!appState.sessionId) return;
    try {
      const data = await apiJson(`/api/session/${encodeURIComponent(appState.sessionId)}/inspector`);
      if (data.state) updateDynamicStateUI(data.state);
      if (Array.isArray(data.memories)) renderAllStoredMemories(data.memories);
    } catch (_) {
      // Non-critical refresh failure
    }
  }

  /* -------------------- Chat Rendering -------------------- */

  function renderWelcomeBanner() {
    const pName = (appState.activePersona && appState.activePersona.name) || "Nhân vật";
    const wName = (appState.activeWorld && appState.activeWorld.name) || "Thế giới game";
    const starters = [
      "Chào ngươi, nơi này đang xảy ra chuyện gì vậy?",
      "Ta có một giao kèo muốn bàn với ngươi.",
      "Ngươi có tin tưởng ta không?",
    ];

    el.chatMessages.innerHTML = `
      <div class="welcome-banner">
        <h3>${escapeHtml(pName)}</h3>
        <p>Đang hiện diện trong bối cảnh <strong>${escapeHtml(wName)}</strong>. Hãy mở lời hoặc kích hoạt một sự kiện thế giới ở cột trái.</p>
        <div class="starter-prompts" id="starter-prompts"></div>
      </div>
    `;

    const container = $("starter-prompts");
    starters.forEach((s) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "starter-chip";
      chip.textContent = s;
      chip.addEventListener("click", () => {
        el.chatInput.value = s;
        sendChatMessage();
      });
      container.appendChild(chip);
    });
  }

  function clearWelcomeIfPresent() {
    const banner = el.chatMessages.querySelector(".welcome-banner");
    if (banner) banner.remove();
  }

  function appendUserMessage(text) {
    clearWelcomeIfPresent();
    const row = document.createElement("div");
    row.className = "msg-row msg-row--user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    el.chatMessages.appendChild(row);
    scrollChatToBottom();
  }

  function appendEventBanner(eventText) {
    clearWelcomeIfPresent();
    const row = document.createElement("div");
    row.className = "msg-row msg-row--event";
    row.innerHTML = `<div class="event-banner">⚡ <strong>Sự kiện thế giới:</strong> ${escapeHtml(eventText)}</div>`;
    el.chatMessages.appendChild(row);
    scrollChatToBottom();
  }

  function createAiMessageBubble(streaming = false) {
    clearWelcomeIfPresent();
    const row = document.createElement("div");
    row.className = "msg-row msg-row--ai";

    // Thought toggle container (hidden until thought arrives)
    const thoughtBox = document.createElement("div");
    thoughtBox.className = "msg-thought-box is-hidden";

    const thoughtToggle = document.createElement("button");
    thoughtToggle.type = "button";
    thoughtToggle.className = "thought-toggle";
    thoughtToggle.innerHTML = `💭 <span>Suy nghĩ thầm</span> <span class="toggle-arrow">▸</span>`;

    const thoughtContent = document.createElement("div");
    thoughtContent.className = "thought-inline-content is-hidden";

    thoughtToggle.addEventListener("click", () => {
      const hidden = thoughtContent.classList.toggle("is-hidden");
      thoughtToggle.querySelector(".toggle-arrow").textContent = hidden ? "▸" : "▾";
    });

    thoughtBox.appendChild(thoughtToggle);
    thoughtBox.appendChild(thoughtContent);

    // Bubble
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    const textSpan = document.createElement("span");
    bubble.appendChild(textSpan);

    let cursor = null;
    if (streaming) {
      cursor = document.createElement("span");
      cursor.className = "streaming-cursor";
      bubble.appendChild(cursor);
    }

    // Meta row (emotion, affinity delta, latency)
    const metaRow = document.createElement("div");
    metaRow.className = "msg-meta";

    row.appendChild(thoughtBox);
    row.appendChild(bubble);
    row.appendChild(metaRow);
    el.chatMessages.appendChild(row);
    scrollChatToBottom();

    return {
      row,
      setThought(thoughtText) {
        if (!thoughtText || !String(thoughtText).trim()) return;
        thoughtBox.classList.remove("is-hidden");
        thoughtContent.textContent = String(thoughtText).trim();
      },
      appendToken(tok) {
        textSpan.textContent += tok;
        scrollChatToBottom();
      },
      setReply(fullText) {
        const escaped = escapeHtml(fullText || "");
        textSpan.innerHTML = escaped.replace(/\*([^*]{2,90})\*/g, '<em class="vn-action">*$1*</em>');
        scrollChatToBottom();
      },
      finish({ emotion, affinity_delta, trust_delta, ttft_ms, latency_ms } = {}) {
        if (cursor) {
          cursor.remove();
          cursor = null;
        }
        const parts = [];
        if (emotion) {
          const mm = getMoodMeta(emotion);
          parts.push(`<span class="mood-pill ${mm.cls}">${mm.emoji} ${escapeHtml(mm.label)}</span>`);
        }
        if (affinity_delta !== undefined && affinity_delta !== null) {
          const d = formatDelta(affinity_delta, "Thiện cảm");
          parts.push(`<span class="delta-badge ${d.cls}">${escapeHtml(d.text)}</span>`);
        }
        if (trust_delta !== undefined && trust_delta !== null && Number(trust_delta) !== 0) {
          const dt = formatDelta(trust_delta, "Tin cậy");
          parts.push(`<span class="delta-badge ${dt.cls}">${escapeHtml(dt.text)}</span>`);
        }
        const latStr = formatLatency(ttft_ms, latency_ms);
        if (latStr) {
          parts.push(`<span class="latency-chip">${escapeHtml(latStr)}</span>`);
        }
        metaRow.innerHTML = parts.join("");
        scrollChatToBottom();
      },
    };
  }

  /* -------------------- Session Management -------------------- */

  async function createSession(payload, silent = false) {
    setBusy(true, "Đang khởi tạo phiên nhân vật...");
    try {
      const data = await apiJson("/api/session/create", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      appState.sessionId = data.session_id;
      appState.activePersona = data.persona;
      appState.activeWorld = data.world;

      const pName = (data.persona && data.persona.name) || "Nhân vật";
      const wName = (data.world && data.world.name) || "Thế giới tùy chỉnh";

      el.activePersonaName.textContent = pName;
      el.chatAvatar.textContent = pName.trim().charAt(0).toUpperCase() || "?";
      el.activeWorldName.textContent = wName;
      el.activeSessionId.textContent = data.session_id ? `#${String(data.session_id).slice(0, 8)}` : "";

      updateDynamicStateUI(data.state || { mood: "calm", affinity: 0, trust: 25, stress: 20 });
      updateLatestThoughtUI("");
      renderRetrievedMemories([], null);
      el.memoryMsChip.textContent = "—";
      renderAllStoredMemories([]);
      renderInspectorActiveTags(data.persona);
      renderWorldRules(data.world);
      renderEventChips(data.world);
      renderLorebookMatches((data.world && data.world.matched_novels) || []);
      renderWelcomeBanner();

      if (!silent) {
        showToast(`Đã áp dụng: ${pName} · ${wName}`, "ok");
      }
    } catch (err) {
      showToast(`Lỗi tạo phiên: ${err.message}`, "err");
    } finally {
      setBusy(false, "Sẵn sàng streaming SSE");
    }
  }

  async function resetCurrentSession() {
    if (!appState.sessionId || appState.isBusy) return;
    setBusy(true, "Đang đặt lại phiên...");
    try {
      const data = await apiJson(`/api/session/${encodeURIComponent(appState.sessionId)}/reset`, {
        method: "POST",
      });
      if (data.state) updateDynamicStateUI(data.state);
      updateLatestThoughtUI("");
      renderRetrievedMemories([], null);
      el.memoryMsChip.textContent = "—";
      renderAllStoredMemories([]);
      renderWelcomeBanner();
      showToast("Đã làm mới hội thoại và trạng thái tâm lý.", "ok");
    } catch (err) {
      showToast(`Không thể làm mới: ${err.message}`, "err");
    } finally {
      setBusy(false, "Sẵn sàng streaming SSE");
    }
  }

  /* -------------------- Streaming Chat (POST SSE + Fallback) -------------------- */

  async function sendChatMessage() {
    const message = el.chatInput.value.trim();
    if (!message || appState.isBusy) return;
    if (!appState.sessionId) {
      showToast("Chưa có phiên hoạt động. Hãy khởi tạo nhân vật trước!", "err");
      return;
    }

    el.chatInput.value = "";
    el.chatInput.style.height = "auto";
    appendUserMessage(message);

    const uiMsg = createAiMessageBubble(true);
    setBusy(true, "Đang suy nghĩ & truyền phát phản hồi...");

    let receivedAnyToken = false;
    let latestEmotion = appState.dynamicState.mood;
    let latestAffDelta = 0;
    let latestTrustDelta = 0;

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          session_id: appState.sessionId,
          message,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`Stream HTTP ${response.status}`);
      }

      const contentType = response.headers.get("content-type") || "";
      if (!contentType.includes("text/event-stream")) {
        throw new Error("Non-SSE response");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let currentEvent = "message";
      let dataLines = [];

      const dispatchEvent = () => {
        if (!dataLines.length) {
          currentEvent = "message";
          return;
        }
        const rawData = dataLines.join("\n").trim();
        dataLines = [];
        const evName = currentEvent;
        currentEvent = "message";
        if (!rawData || rawData === "[DONE]") return;

        let payload;
        try {
          payload = JSON.parse(rawData);
        } catch (_) {
          return;
        }

        if (evName === "meta") {
          renderRetrievedMemories(payload.retrieved_memories || [], payload.memory_ms);
          if (Array.isArray(payload.lorebook_matches) && payload.lorebook_matches.length) {
            renderLorebookMatches(payload.lorebook_matches);
          }
        } else if (evName === "thought") {
          if (payload.thought) {
            uiMsg.setThought(payload.thought);
            updateLatestThoughtUI(payload.thought);
          }
        } else if (evName === "state") {
          if (payload.state) updateDynamicStateUI(payload.state);
          if (payload.emotion) latestEmotion = payload.emotion;
          if (payload.affinity_delta !== undefined) latestAffDelta = payload.affinity_delta;
          if (payload.trust_delta !== undefined) latestTrustDelta = payload.trust_delta;
        } else if (evName === "token") {
          const tok = payload.token ?? "";
          if (tok) {
            receivedAnyToken = true;
            uiMsg.appendToken(tok);
          }
        } else if (evName === "done") {
          if (payload.thought) {
            uiMsg.setThought(payload.thought);
            updateLatestThoughtUI(payload.thought);
          }
          if (payload.reply && !receivedAnyToken) {
            uiMsg.setReply(payload.reply);
            receivedAnyToken = true;
          } else if (payload.reply) {
            // Ensure final cleaned reply matches server state
            uiMsg.setReply(payload.reply);
          }
          if (payload.state) {
            updateDynamicStateUI(payload.state);
            if (!latestEmotion && payload.state.mood) latestEmotion = payload.state.mood;
          }
          uiMsg.finish({
            emotion: payload.emotion || latestEmotion || (payload.state && payload.state.mood),
            affinity_delta: payload.affinity_delta ?? latestAffDelta,
            trust_delta: payload.trust_delta ?? latestTrustDelta,
            ttft_ms: payload.ttft_ms,
            latency_ms: payload.latency_ms,
          });
        } else if (evName === "error") {
          throw new Error(payload.error || payload.detail || "Lỗi stream");
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (line === "") {
            dispatchEvent();
          } else if (line.startsWith("event:")) {
            currentEvent = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trimStart());
          }
        }
      }

      // Flush remaining buffer if stream closed without trailing newline
      if (buffer.trim()) {
        if (buffer.startsWith("data:")) {
          dataLines.push(buffer.slice(5).trimStart());
        }
      }
      dispatchEvent();

      // Ensure cursor removed even if server skipped explicit done event
      if (!receivedAnyToken) {
        throw new Error("Empty stream response");
      }
      refreshInspector();
    } catch (streamErr) {
      // Fallback to non-streaming POST /api/chat if no tokens were streamed
      if (!receivedAnyToken) {
        el.streamStatusHint.textContent = "Đang chuyển sang chế độ /api/chat dự phòng...";
        try {
          const fallback = await apiJson("/api/chat", {
            method: "POST",
            body: JSON.stringify({ session_id: appState.sessionId, message }),
          });
          if (fallback.retrieved_memories) {
            renderRetrievedMemories(fallback.retrieved_memories, fallback.memory_ms);
          }
          if (fallback.thought) {
            uiMsg.setThought(fallback.thought);
            updateLatestThoughtUI(fallback.thought);
          }
          if (fallback.state) updateDynamicStateUI(fallback.state);
          uiMsg.setReply(fallback.reply || "(Không có phản hồi)");
          uiMsg.finish({
            emotion: fallback.emotion || (fallback.state && fallback.state.mood),
            affinity_delta: fallback.affinity_delta,
            trust_delta: fallback.trust_delta,
            ttft_ms: fallback.ttft_ms,
            latency_ms: fallback.latency_ms,
          });
          refreshInspector();
        } catch (fallbackErr) {
          uiMsg.setReply(`⚠️ Lỗi phản hồi: ${fallbackErr.message}`);
          uiMsg.finish();
          showToast(`Lỗi gửi tin nhắn: ${fallbackErr.message}`, "err");
        }
      } else {
        uiMsg.finish({
          emotion: latestEmotion,
          affinity_delta: latestAffDelta,
          trust_delta: latestTrustDelta,
        });
        showToast(`Kết nối stream gián đoạn: ${streamErr.message}`, "err");
      }
    } finally {
      setBusy(false, "Sẵn sàng streaming SSE");
      el.chatInput.focus();
    }
  }

  /* -------------------- World Events -------------------- */

  async function triggerWorldEvent(eventText) {
    const cleanText = String(eventText || "").trim();
    if (!cleanText || appState.isBusy) return;
    if (!appState.sessionId) {
      showToast("Chưa có phiên hoạt động.", "err");
      return;
    }

    appendEventBanner(cleanText);
    const uiMsg = createAiMessageBubble(true);
    setBusy(true, "Nhân vật đang phản ứng với sự kiện...");

    try {
      const data = await apiJson("/api/event", {
        method: "POST",
        body: JSON.stringify({
          session_id: appState.sessionId,
          event_text: cleanText,
        }),
      });

      if (data.retrieved_memories) {
        renderRetrievedMemories(data.retrieved_memories, data.memory_ms);
      }
      if (data.thought) {
        uiMsg.setThought(data.thought);
        updateLatestThoughtUI(data.thought);
      }
      if (data.state) updateDynamicStateUI(data.state);

      uiMsg.setReply(data.reply || "(Nhân vật im lặng quan sát)");
      uiMsg.finish({
        emotion: data.emotion || (data.state && data.state.mood),
        affinity_delta: data.affinity_delta,
        trust_delta: data.trust_delta,
        ttft_ms: data.ttft_ms,
        latency_ms: data.latency_ms,
      });

      refreshInspector();
    } catch (err) {
      uiMsg.setReply(`⚠️ Không thể xử lý sự kiện: ${err.message}`);
      uiMsg.finish();
      showToast(`Lỗi kích hoạt sự kiện: ${err.message}`, "err");
    } finally {
      setBusy(false, "Sẵn sàng streaming SSE");
    }
  }

  /* -------------------- Event Listeners -------------------- */

  function switchMode(mode) {
    appState.mode = mode;
    const isPreset = mode === "preset";
    el.tabPreset.classList.toggle("is-active", isPreset);
    el.tabPreset.setAttribute("aria-selected", String(isPreset));
    el.tabCustom.classList.toggle("is-active", !isPreset);
    el.tabCustom.setAttribute("aria-selected", String(!isPreset));
    el.panePreset.classList.toggle("is-hidden", !isPreset);
    el.paneCustom.classList.toggle("is-hidden", isPreset);
  }

  function bindEvents() {
    el.pillLlm.addEventListener("click", () => {
      loadHealth();
      loadDatasetStats();
    });

    el.tabPreset.addEventListener("click", () => switchMode("preset"));
    el.tabCustom.addEventListener("click", () => switchMode("custom"));

    el.worldSelect.addEventListener("change", (e) => {
      appState.selectedWorldId = e.target.value;
      renderWorldPreview();
    });

    el.btnApplyPreset.addEventListener("click", () => {
      if (!appState.selectedPersonaId || !appState.selectedWorldId) {
        showToast("Hãy chọn đầy đủ tính cách và bối cảnh.", "err");
        return;
      }
      createSession({
        persona_id: appState.selectedPersonaId,
        world_id: appState.selectedWorldId,
        scene_context: el.presetSceneContext.value.trim() || undefined,
      });
    });

    el.btnApplyCustom.addEventListener("click", () => {
      const name = el.customName.value.trim();
      const personaDesc = el.customPersonaDesc.value.trim();
      const worldDesc = el.customWorldDesc.value.trim();
      const dereTags = [...appState.selectedCustomDereTags];
      if (!personaDesc && !worldDesc && !dereTags.length) {
        showToast("Hãy chọn Dere tag hoặc nhập mô tả tính cách / bối cảnh thế giới.", "err");
        return;
      }
      createSession({
        custom_persona_name: name || "Nhân vật Tùy chỉnh",
        custom_persona_desc: personaDesc || undefined,
        custom_world_desc: worldDesc || undefined,
        custom_dere_tags: dereTags.length ? dereTags : undefined,
        scene_context: el.customSceneContext.value.trim() || undefined,
      });
    });

    el.btnTriggerEvent.addEventListener("click", () => {
      const text = el.customEventInput.value.trim();
      if (!text) return;
      el.customEventInput.value = "";
      triggerWorldEvent(text);
    });

    el.customEventInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        el.btnTriggerEvent.click();
      }
    });

    el.btnSend.addEventListener("click", sendChatMessage);

    el.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage();
      }
    });

    // Auto-resize composer textarea
    el.chatInput.addEventListener("input", () => {
      el.chatInput.style.height = "auto";
      el.chatInput.style.height = `${Math.min(el.chatInput.scrollHeight, 120)}px`;
    });

    el.btnResetChat.addEventListener("click", resetCurrentSession);
  }

  /* -------------------- Bootstrap -------------------- */

  async function init() {
    bindEvents();
    await Promise.allSettled([loadHealth(), loadDatasetStats(), loadTagTaxonomy(), loadPresets()]);

    if (appState.selectedPersonaId && appState.selectedWorldId) {
      await createSession(
        {
          persona_id: appState.selectedPersonaId,
          world_id: appState.selectedWorldId,
        },
        true
      );
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
