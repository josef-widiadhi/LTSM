// SLM Forge — app.js v2.0
// All IBM-specific hardcoding removed. Fully dynamic per project.

const API = '';
let currentProject = null;
let ws = null;
let chatSessionId = null;
let availableModels = { llm: [], slm: [] };
let domainPresets = {};

// ===== INIT =====
document.addEventListener('DOMContentLoaded', async () => {
  await Promise.all([
    loadModels(),
    loadDomainPresets(),
    checkOllamaStatus(),
  ]);
  await loadProjects();
});

// ===== OLLAMA STATUS =====
async function checkOllamaStatus() {
  const el = document.getElementById('ollama-status');
  try {
    const res = await fetch(`${API}/models/installed`);
    if (res.ok) {
      el.innerHTML = '<div class="status-dot online"></div><span>Ollama: online</span>';
    } else { throw new Error(); }
  } catch {
    el.innerHTML = '<div class="status-dot offline"></div><span>Ollama: offline</span>';
  }
}

// ===== VIEWS =====
function showView(name) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.getElementById(`${name}-view`).classList.add('active');
  document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
  document.querySelector(`[data-view="${name}"]`)?.classList.add('active');
  if (name === 'models') loadModelsView();
  if (name === 'dashboard') loadProjects();
}

function switchTab(tab) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.ptab').forEach(b => b.classList.remove('active'));
  document.getElementById(`${tab}-tab`).classList.add('active');
  document.querySelector(`[data-tab="${tab}"]`)?.classList.add('active');
  if (tab === 'chat') initChat();
}

// ===== MODELS =====
async function loadModels() {
  try {
    const res = await fetch(`${API}/models/available`);
    if (res.ok) availableModels = await res.json();
    populateModelSelects();
  } catch (e) { console.warn('Could not load models:', e); }
}

async function loadDomainPresets() {
  try {
    const res = await fetch(`${API}/models/domain-presets`);
    if (res.ok) domainPresets = await res.json();
    renderDomainPresets();
  } catch (e) { console.warn('Could not load presets:', e); }
}

function populateModelSelects() {
  const llmIds = ['new-llm', 'proj-llm-select'];
  const slmIds = ['new-slm', 'proj-slm-select'];

  llmIds.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = availableModels.llm.map(m =>
      `<option value="${m.name}">${m.name} ${m.installed ? '✓' : ''} — ${m.description}</option>`
    ).join('');
  });

  slmIds.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = availableModels.slm.map(m =>
      `<option value="${m.name}">${m.name} — ${m.description}</option>`
    ).join('');
  });
}

// ===== DOMAIN PRESETS =====
function renderDomainPresets() {
  const grid = document.getElementById('preset-grid');
  if (!grid) return;

  const icons = { pentest:'🔓', medical:'🏥', legal:'⚖️', devops:'⚙️', general:'◈' };
  grid.innerHTML = Object.entries(domainPresets).map(([key, preset]) => `
    <button class="preset-btn" onclick="applyPreset('${key}')" id="preset-${key}">
      <span class="preset-icon">${icons[key] || '◈'}</span>
      ${preset.name}
    </button>
  `).join('');
}

function applyPreset(key) {
  const preset = domainPresets[key];
  if (!preset) return;
  document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('selected'));
  document.getElementById(`preset-${key}`)?.classList.add('selected');
  if (preset.topic) document.getElementById('new-topic').value = preset.topic;
  if (preset.system_prompt) document.getElementById('new-system-prompt').value = preset.system_prompt;
  if (!document.getElementById('new-name').value) {
    document.getElementById('new-name').value = preset.name;
  }
}

// ===== PROJECTS =====
async function loadProjects() {
  try {
    const res = await fetch(`${API}/projects/`);
    const projects = await res.json();
    renderProjects(projects);
  } catch (e) { toast('Failed to load projects', 'error'); }
}

function renderProjects(projects) {
  const container = document.getElementById('projects-container');
  const empty = document.getElementById('projects-empty');

  if (!projects.length) {
    container.innerHTML = '';
    container.appendChild(empty);
    empty.style.display = 'block';
    return;
  }

  empty.style.display = 'none';
  container.innerHTML = projects.map(p => `
    <div class="project-card" onclick="openProject(${p.id})">
      <div class="card-top">
        <div class="card-name">${escHtml(p.name)}</div>
        <span class="status-badge ${p.status}">${p.status}</span>
      </div>
      ${p.description ? `<div class="card-desc">${escHtml(p.description)}</div>` : ''}
      <div class="card-topic">${escHtml(p.topic || '')}</div>
      <div class="card-footer">
        <span class="card-meta">${p.urls?.length || 0} sources · ${formatDate(p.created_at)}</span>
        <span class="card-meta">${p.llm_model}</span>
      </div>
    </div>
  `).join('');
}

async function openProject(id) {
  try {
    const res = await fetch(`${API}/projects/${id}`);
    currentProject = await res.json();
    renderProjectDetail();
    showView('project');
    switchTab('overview');
    connectWebSocket(id);
    updateOverviewStats();
  } catch (e) { toast('Failed to load project', 'error'); }
}

function renderProjectDetail() {
  const p = currentProject;
  document.getElementById('proj-name-header').textContent = p.name;
  document.getElementById('proj-status-badge').className = `status-badge ${p.status}`;
  document.getElementById('proj-status-badge').textContent = p.status;
  document.getElementById('proj-topic-header').textContent = p.topic || '';

  // Model selects
  const llmSel = document.getElementById('proj-llm-select');
  const slmSel = document.getElementById('proj-slm-select');
  if (llmSel) llmSel.value = p.llm_model;
  if (slmSel) slmSel.value = p.slm_model;

  // System prompt
  const sysEl = document.getElementById('proj-system-prompt');
  if (sysEl) sysEl.value = p.system_prompt || '';

  // Progress
  if (p.progress > 0) updateProgress(p.current_stage, p.progress, p.current_stage);

  // Load URLs
  loadUrls();
}

async function updateOverviewStats() {
  if (!currentProject) return;
  const p = await (await fetch(`${API}/projects/${currentProject.id}`)).json();
  document.getElementById('stat-docs').textContent = p.urls?.length || 0;
  document.getElementById('stat-urls').textContent = p.urls?.length || 0;
  document.getElementById('stat-valid').textContent = p.urls?.filter(u => u.status === 'crawled').length || 0;
  document.getElementById('stat-stage').textContent = p.current_stage || '—';
}

async function createProject() {
  const name = document.getElementById('new-name').value.trim();
  const topic = document.getElementById('new-topic').value.trim();
  if (!name || !topic) { toast('Name and Topic are required', 'error'); return; }

  const body = {
    name,
    description: document.getElementById('new-desc').value.trim(),
    topic,
    system_prompt: document.getElementById('new-system-prompt').value.trim() || null,
    llm_model: document.getElementById('new-llm').value,
    slm_model: document.getElementById('new-slm').value,
  };

  try {
    const res = await fetch(`${API}/projects/`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
    closeModal('create-project-modal');
    toast('Project created!', 'success');
    clearCreateForm();
    await loadProjects();
  } catch (e) { toast(e.message, 'error'); }
}

function clearCreateForm() {
  ['new-name','new-desc','new-topic','new-system-prompt'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = '';
  });
  document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('selected'));
}

async function updateProjectModel(type) {
  if (!currentProject) return;
  const val = document.getElementById(type === 'llm' ? 'proj-llm-select' : 'proj-slm-select').value;
  const body = type === 'llm' ? { llm_model: val } : { slm_model: val };
  await fetch(`${API}/projects/${currentProject.id}`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  currentProject[type === 'llm' ? 'llm_model' : 'slm_model'] = val;
}

async function saveSystemPrompt() {
  if (!currentProject) return;
  const prompt = document.getElementById('proj-system-prompt').value.trim();
  await fetch(`${API}/projects/${currentProject.id}`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ system_prompt: prompt || null })
  });
  currentProject.system_prompt = prompt;
  toast('System prompt saved', 'success');
}

// ===== URLS =====
async function loadUrls() {
  if (!currentProject) return;
  try {
    const res = await fetch(`${API}/projects/${currentProject.id}/urls`);
    const urls = await res.json();
    renderUrls(urls);
  } catch (e) {}
}

function renderUrls(urls) {
  const list = document.getElementById('url-list');
  if (!urls.length) {
    list.innerHTML = '<div class="empty-state-sm">No sources added yet. Use AI Suggest or add manually.</div>';
    return;
  }
  urls.sort((a, b) => b.priority - a.priority);
  list.innerHTML = urls.map(u => `
    <div class="url-item">
      <div class="url-priority">${u.priority}</div>
      <div class="url-info">
        <div class="url-title">${escHtml(u.title || u.url)}</div>
        <div class="url-href">${escHtml(u.url)}</div>
      </div>
      <span class="url-tag ${u.is_suggested ? 'suggested' : 'manual'}">${u.is_suggested ? 'AI' : 'manual'}</span>
      <span class="status-badge ${u.status}">${u.status}</span>
      <button class="btn btn-sm btn-danger" onclick="deleteUrl(${u.id})">✕</button>
    </div>
  `).join('');
}

function filterUrls() {
  const q = document.getElementById('url-search').value.toLowerCase();
  document.querySelectorAll('.url-item').forEach(el => {
    el.style.display = el.textContent.toLowerCase().includes(q) ? '' : 'none';
  });
}

async function suggestSources() {
  if (!currentProject) return;
  toast('Asking LLM for source suggestions…', 'info');
  try {
    const res = await fetch(`${API}/crawler/suggest/${currentProject.id}`, { method: 'POST' });
    const data = await res.json();
    toast(`Added ${data.suggested} suggested sources`, 'success');
    loadUrls();
  } catch (e) { toast('Suggestion failed', 'error'); }
}

async function addUrl() {
  const url = document.getElementById('new-url').value.trim();
  if (!url) { toast('URL is required', 'error'); return; }
  const body = {
    url,
    title: document.getElementById('new-url-title').value.trim() || null,
    priority: parseInt(document.getElementById('new-url-priority').value)
  };
  try {
    await fetch(`${API}/projects/${currentProject.id}/urls`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    closeModal('add-url-modal');
    document.getElementById('new-url').value = '';
    document.getElementById('new-url-title').value = '';
    loadUrls();
    toast('URL added', 'success');
  } catch (e) { toast('Failed to add URL', 'error'); }
}

async function deleteUrl(urlId) {
  if (!confirm('Delete this URL?')) return;
  await fetch(`${API}/projects/${currentProject.id}/urls/${urlId}`, { method: 'DELETE' });
  loadUrls();
}

// ===== CRAWL =====
async function startCrawl() {
  if (!currentProject) return;
  const btn = document.getElementById('start-crawl-btn');
  btn.disabled = true;

  const body = {
    project_id: currentProject.id,
    max_pages: parseInt(document.getElementById('crawl-max-pages').value),
    deduplicate: document.getElementById('crawl-dedup').checked,
    dedup_threshold: parseFloat(document.getElementById('crawl-threshold').value),
    use_llm_merge: document.getElementById('crawl-llm-merge').checked,
  };

  try {
    const res = await fetch(`${API}/crawler/start`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
    appendCrawlLog('Crawl started…', 'ok');
    toast('Crawling started', 'success');
  } catch (e) {
    btn.disabled = false;
    toast(e.message, 'error');
  }
}

function appendCrawlLog(msg, type = '') {
  const log = document.getElementById('crawl-log');
  const ts = new Date().toLocaleTimeString();
  const line = document.createElement('div');
  line.className = `log-entry ${type}`;
  line.innerHTML = `<span class="ts">[${ts}]</span> <span class="msg">${escHtml(msg)}</span>`;
  log.appendChild(line);
  log.scrollTop = log.scrollHeight;
  const placeholder = log.querySelector('.log-placeholder');
  if (placeholder) placeholder.remove();
}

// ===== TRAINING =====
async function startTraining() {
  if (!currentProject) return;
  const btn = document.getElementById('start-train-btn');
  const stopBtn = document.getElementById('stop-train-btn');
  btn.disabled = true; stopBtn.style.display = '';

  const body = {
    project_id: currentProject.id,
    epochs: parseInt(document.getElementById('train-epochs').value),
    learning_rate: parseFloat(document.getElementById('train-lr').value),
    use_dpo: document.getElementById('train-dpo').checked,
    dpo_negative_strategy: document.getElementById('dpo-strategy')?.value || 'adversarial',
  };

  try {
    const res = await fetch(`${API}/training/start`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail); }
    appendTrainLog(`Training started — ${body.epochs} epochs, lr=${body.learning_rate}`, 'ok');
    toast('Training started', 'success');
  } catch (e) {
    btn.disabled = false; stopBtn.style.display = 'none';
    toast(e.message, 'error');
  }
}

async function stopTraining() {
  if (!currentProject) return;
  await fetch(`${API}/training/stop/${currentProject.id}`, { method: 'POST' });
  document.getElementById('start-train-btn').disabled = false;
  document.getElementById('stop-train-btn').style.display = 'none';
  toast('Stop signal sent', 'info');
}

function toggleDpoOptions() {
  const show = document.getElementById('train-dpo').checked;
  document.getElementById('dpo-options').style.display = show ? 'block' : 'none';
}

function appendTrainLog(msg, type = '') {
  const log = document.getElementById('train-log');
  const ts = new Date().toLocaleTimeString();
  const line = document.createElement('div');
  line.className = `log-entry ${type}`;
  line.innerHTML = `<span class="ts">[${ts}]</span> <span class="msg">${escHtml(msg)}</span>`;
  log.appendChild(line);
  log.scrollTop = log.scrollHeight;
  const placeholder = log.querySelector('.log-placeholder');
  if (placeholder) placeholder.remove();
}

// ===== WEBSOCKET =====
function connectWebSocket(projectId) {
  if (ws) { ws.close(); ws = null; }
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/projects/${projectId}/ws`);

  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    handleProgress(data);
  };
  ws.onclose = () => setTimeout(() => { if (currentProject?.id === projectId) connectWebSocket(projectId); }, 3000);
}

function handleProgress(data) {
  const { stage, progress, message, details } = data;

  updateProgress(message, progress, stage);
  document.getElementById('stat-stage').textContent = stage;

  // Update project status badge
  const stageToStatus = {
    crawling: 'crawling', validating: 'validating', deduplicating: 'deduplicating',
    training_sft: 'training', training_dpo: 'training', saving: 'training',
    complete: 'ready', stopped: 'idle', error: 'error'
  };
  const status = stageToStatus[stage] || 'crawling';
  const badge = document.getElementById('proj-status-badge');
  if (badge) { badge.className = `status-badge ${status}`; badge.textContent = status; }

  // Crawl tab updates
  if (stage === 'crawling') {
    appendCrawlLog(message);
    if (details?.current_url) {
      document.getElementById('cm-crawled').textContent = details.current_url ? (parseInt(document.getElementById('cm-crawled').textContent) || 0) + 1 : 0;
    }
  }
  if (stage === 'deduplicating') appendCrawlLog(message, 'warn');
  if (stage === 'validating') appendCrawlLog(message);
  if (stage === 'complete' && details) {
    document.getElementById('cm-crawled').textContent = details.crawled || 0;
    document.getElementById('cm-dedup').textContent = details.after_dedup || 0;
    document.getElementById('cm-valid').textContent = details.validated || 0;
    document.getElementById('cm-reject').textContent = details.rejected || 0;
    appendCrawlLog(`✓ Complete: ${details.validated} documents saved`, 'ok');
    document.getElementById('start-crawl-btn').disabled = false;
    updateOverviewStats();
  }

  // Train tab updates
  if (stage.startsWith('training')) {
    appendTrainLog(message);
    document.getElementById('train-progress-fill').style.width = progress + '%';
    document.getElementById('train-pct').textContent = Math.round(progress) + '%';
  }
  if (stage === 'complete' && message.toLowerCase().includes('model')) {
    appendTrainLog(`✓ ${message}`, 'ok');
    document.getElementById('start-train-btn').disabled = false;
    document.getElementById('stop-train-btn').style.display = 'none';
    initChat(); // refresh chat with new model
  }
  if (stage === 'error') {
    appendCrawlLog(message, 'err');
    appendTrainLog(message, 'err');
    document.getElementById('start-crawl-btn').disabled = false;
    document.getElementById('start-train-btn').disabled = false;
    document.getElementById('stop-train-btn').style.display = 'none';
    toast(message, 'error');
  }
}

function updateProgress(message, pct, stage) {
  document.getElementById('progress-stage-label').textContent = message || stage;
  document.getElementById('progress-pct').textContent = Math.round(pct) + '%';
  document.getElementById('progress-fill').style.width = pct + '%';
  const log = document.getElementById('progress-log');
  const line = document.createElement('div');
  line.className = `log-line${stage === 'error' ? ' err' : stage === 'complete' ? ' accent' : ''}`;
  line.textContent = message;
  log.appendChild(line);
  if (log.children.length > 30) log.removeChild(log.firstChild);
  log.scrollTop = log.scrollHeight;
}

// ===== CHAT =====
function initChat() {
  if (!currentProject) return;
  chatSessionId = null;
  const modelBadge = document.getElementById('chat-model-name');
  modelBadge.textContent = currentProject.custom_slm_path
    ? `project-${currentProject.id}-slm (fine-tuned)`
    : currentProject.slm_model;

  const welcome = document.getElementById('chat-welcome');
  const welcomeText = document.getElementById('welcome-text');
  if (welcome) {
    welcome.style.display = 'flex';
    welcome.style.flexDirection = 'column';
    welcome.style.margin = 'auto';
  }
  if (welcomeText) welcomeText.textContent = currentProject.system_prompt
    ? `SLM initialized. Domain: ${currentProject.topic?.substring(0, 60)}…`
    : 'Your trained SLM is ready. Ask it anything.';
}

function clearChat() {
  chatSessionId = null;
  const msgs = document.getElementById('chat-messages');
  msgs.innerHTML = '<div class="chat-welcome" id="chat-welcome"><div class="welcome-icon">◈</div><p id="welcome-text">Chat cleared.</p></div>';
}

async function sendMessage() {
  const input = document.getElementById('chat-input');
  const msg = input.value.trim();
  if (!msg || !currentProject) return;
  input.value = '';
  input.style.height = 'auto';

  // Hide welcome
  const welcome = document.getElementById('chat-welcome');
  if (welcome) welcome.style.display = 'none';

  appendChatMsg('user', msg);

  const typing = appendChatMsg('assistant', '…');

  try {
    const res = await fetch(`${API}/inference/chat`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project_id: currentProject.id,
        message: msg,
        session_id: chatSessionId,
        use_rag: document.getElementById('chat-rag').checked,
        use_kg: document.getElementById('chat-kg').checked,
      })
    });
    const data = await res.json();
    chatSessionId = data.session_id;
    typing.querySelector('.chat-bubble').textContent = data.response;

    if (data.sources?.length) {
      const sources = document.createElement('div');
      sources.className = 'chat-sources';
      sources.innerHTML = data.sources.map(s =>
        `<span class="source-pill" title="${escHtml(s.url)}">${escHtml(s.title || s.url)}</span>`
      ).join('');
      typing.appendChild(sources);
    }
  } catch (e) {
    typing.querySelector('.chat-bubble').textContent = 'Error: ' + e.message;
    typing.querySelector('.chat-bubble').style.color = 'var(--red)';
  }

  const msgs = document.getElementById('chat-messages');
  msgs.scrollTop = msgs.scrollHeight;
}

function appendChatMsg(role, content) {
  const msgs = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = `chat-msg ${role}`;
  div.innerHTML = `
    <span class="chat-role">${role}</span>
    <div class="chat-bubble">${escHtml(content)}</div>
  `;
  msgs.appendChild(div);
  msgs.scrollTop = msgs.scrollHeight;
  return div;
}

// ===== MODELS VIEW =====
async function loadModelsView() {
  await loadModels();
  const llmGrid = document.getElementById('llm-grid');
  const slmGrid = document.getElementById('slm-grid');

  llmGrid.innerHTML = availableModels.llm.map(m => modelCard(m, 'llm')).join('');
  slmGrid.innerHTML = availableModels.slm.map(m => modelCard(m, 'slm')).join('');
}

function modelCard(m, type) {
  return `
    <div class="model-card">
      <div class="model-card-top">
        <div class="model-name">${escHtml(m.name)}</div>
        ${m.size ? `<div class="model-size">${m.size}</div>` : ''}
      </div>
      <div class="model-desc">${escHtml(m.description || '')}</div>
      <div class="model-actions">
        ${m.installed
          ? `<span class="model-installed">✓ installed</span>`
          : `<button class="btn btn-sm btn-ghost" onclick="pullModel('${m.name}', '${type}')">Pull</button>`}
      </div>
    </div>
  `;
}

async function pullModel(name, type) {
  document.getElementById('pull-model-name').textContent = name;
  document.getElementById('pull-status').textContent = 'Connecting…';
  document.getElementById('pull-progress').style.width = '0%';
  showModal('pull-model-modal');

  try {
    const res = await fetch(`${API}/models/pull`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_name: name, model_type: type })
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = dec.decode(value).split('\n').filter(l => l.startsWith('data:'));
      for (const line of lines) {
        const data = JSON.parse(line.slice(5));
        if (data.status === 'complete') {
          document.getElementById('pull-status').textContent = 'Done!';
          document.getElementById('pull-progress').style.width = '100%';
          setTimeout(() => { closeModal('pull-model-modal'); loadModelsView(); }, 1000);
        } else {
          document.getElementById('pull-status').textContent = data.status;
          document.getElementById('pull-progress').style.width = (data.progress || 0) + '%';
        }
      }
    }
  } catch (e) {
    document.getElementById('pull-status').textContent = 'Error: ' + e.message;
  }
}

// ===== MODALS =====
function showModal(id) {
  document.getElementById(id).classList.add('open');
}
function closeModal(id) {
  document.getElementById(id).classList.remove('open');
}
// Close on bg click
document.querySelectorAll('.modal-bg').forEach(bg => {
  bg.addEventListener('click', e => { if (e.target === bg) bg.classList.remove('open'); });
});

// ===== TOASTS =====
function toast(msg, type = 'info') {
  const container = document.getElementById('toasts');
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

// ===== UTILS =====
function escHtml(str) {
  if (!str) return '';
  return String(str).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function formatDate(iso) {
  if (!iso) return '';
  return new Date(iso).toLocaleDateString();
}
