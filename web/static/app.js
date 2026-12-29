/* 前端逻辑：选模型 → 流式生成 → 渲染。没有构建步骤，浏览器直接跑。 */

const $ = (id) => document.getElementById(id);
const state = { device: 'auto', mode: 'chat', abort: null, history: [] };
const DEFAULT_MODEL = 'checkpoints_sft_p2b_mix_32k/sft_step55114.pt';
const urlModel = new URLSearchParams(location.search).get('model') || '';

/* ---------------- 参数持久化 ---------------- */
const prefs = JSON.parse(localStorage.getItem('v100.prefs') || '{}');
function savePrefs() {
  localStorage.setItem('v100.prefs', JSON.stringify({
    model: $('model').value,
    temperature: $('temperature').value,
    topk: $('topk').value,
    maxTokens: $('maxTokens').value,
    device: state.device,
  }));
}

/* ---------------- 主题 ---------------- */
$('theme').onclick = () => {
  const dark = document.documentElement.dataset.theme === 'dark';
  document.documentElement.dataset.theme = dark ? 'light' : 'dark';
  localStorage.setItem('v100.theme', dark ? 'light' : 'dark');
};

/* ---------------- 滑块 ---------------- */
function bindSlider(id, out, fmt = (v) => v) {
  const el = $(id), o = $(out);
  const upd = () => { o.textContent = fmt(el.value); savePrefs(); };
  el.addEventListener('input', upd);
  upd();
}
bindSlider('temperature', 'tempOut', (v) => Number(v).toFixed(2));
bindSlider('topk', 'topkOut');
bindSlider('maxTokens', 'maxOut');

/* ---------------- 模式切换 ---------------- */
$('mode').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-mode]');
  if (!b) return;
  state.mode = b.dataset.mode;
  state.history = [];
  syncModeUI();
});

function syncModeUI() {
  const chat = state.mode === 'chat';
  [...$('mode').children].forEach((x) =>
    x.classList.toggle('on', x.dataset.mode === state.mode));
  $('title').textContent = chat ? '对话' : '续写';
  $('subtitle').textContent = chat
    ? '按 user/assistant 模板对话（SFT 模型）'
    : '给一段开头，模型会往下写（预训练模型）';
  $('modeHint').textContent = chat
    ? 'SFT 模型按 user/assistant 模板对话，生成到 <|im_end|> 停'
    : '预训练模型只做续写，不区分角色';
  $('prompt').placeholder = chat
    ? '输入问题，Enter 发送，Shift+Enter 换行'
    : '输入开头，Enter 发送，Shift+Enter 换行';
  if ($('model').options.length) updateModelMeta();
}

/* ---------------- 设备切换 ---------------- */
$('device').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-dev]');
  if (!b) return;
  state.device = b.dataset.dev;
  [...$('device').children].forEach((x) => x.classList.toggle('on', x === b));
  savePrefs();
  refreshStatus();
});

/* ---------------- 状态 ---------------- */
async function refreshStatus() {
  try {
    const s = await (await fetch('/api/status')).json();
    const gpu = s.cuda
      ? `GPU 空闲 ${s.gpu_free_gb ?? '?'} / ${s.gpu_total_gb ?? '?'} GiB`
      : '未检测到 CUDA';
    $('status').textContent = `${gpu} · 已缓存 ${s.cached} 个模型`;
    $('deviceChip').textContent = state.device === 'auto' ? '自动选择设备' : state.device.toUpperCase();
  } catch {
    $('status').textContent = '服务未连接';
  }
}

/* ---------------- 模型列表 ---------------- */
async function loadModels() {
  const list = await (await fetch('/api/models')).json();
  const sel = $('model');
  sel.innerHTML = '';
  if (!list.length) {
    sel.innerHTML = '<option>没有找到 checkpoint</option>';
    $('modelMeta').textContent = '先训练一轮，权重会出现在 checkpoints_*/';
    return;
  }
  for (const m of list) {
    const o = document.createElement('option');
    o.value = m.id;
    o.textContent = (m.id.includes('checkpoints_sft') ? '[SFT] ' : '[基座] ') + m.name;
    o.dataset.size = m.size_gb;
    sel.appendChild(o);
  }
  if (urlModel && list.some((m) => m.id === urlModel)) sel.value = urlModel;
  else if (prefs.model && list.some((m) => m.id === prefs.model)) sel.value = prefs.model;
  else if (list.some((m) => m.id === DEFAULT_MODEL)) sel.value = DEFAULT_MODEL;
  updateModelMeta();
  sel.onchange = () => { updateModelMeta(); savePrefs(); };
}

function updateModelMeta() {
  const opt = $('model').selectedOptions[0];
  if (!opt) { $('modelMeta').textContent = ''; return; }
  const isSft = opt.value.includes('checkpoints_sft');
  const warn = state.mode === 'chat' && !isSft;
  $('modelMeta').textContent = `${opt.value} · ${opt.dataset.size} GB` +
    (warn ? ' ⚠ 这是基座模型，不会对话：请切到「续写」或选择 [SFT] 模型' : '');
  $('modelMeta').style.color = warn ? '#c2410c' : '';
}

/* ---------------- 生成 ---------------- */
function addMsg(role, text) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  const label = document.createElement('div');
  label.className = 'role';
  const chat = state.mode === 'chat';
  label.textContent = role === 'user'
    ? (chat ? '提问' : '提示词')
    : (chat ? '回答' : '续写');
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  wrap.append(label, bubble);
  $('transcript').appendChild(wrap);
  $('transcript').scrollTop = $('transcript').scrollHeight;
  return bubble;
}

function setBusy(on) {
  $('send').disabled = on;
  $('stop').hidden = !on;
  $('send').textContent = on ? '生成中…' : '生成';
}

function buildBody(prompt) {
  const body = {
    model: $('model').value,
    max_tokens: Number($('maxTokens').value),
    temperature: Number($('temperature').value),
    top_k: Number($('topk').value),
    device: state.device,
    mode: state.mode,
  };
  if (state.mode === 'chat') {
    state.history.push({ role: 'user', content: prompt });
    body.messages = state.history.slice();     // 服务端按 Qwen 模板拼接
  } else {
    body.prompt = prompt;
  }
  return body;
}

async function generate(prompt) {
  const bubble = addMsg('assistant', '');
  bubble.classList.add('caret');
  const stats = document.createElement('div');
  stats.className = 'stats';
  bubble.parentElement.appendChild(stats);

  state.abort = new AbortController();
  setBusy(true);

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildBody(prompt)),
      signal: state.abort.signal,
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const part of parts) {
        const line = part.split('\n').find((l) => l.startsWith('data: '));
        if (!line) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === 'meta') {
          stats.textContent = `${ev.device} · 自研 ${(ev.params / 1e6).toFixed(1)}M · step ${ev.step} · 词表 ${ev.tokenizer.split('/').pop()}`;
          $('deviceChip').textContent = ev.device;
        } else if (ev.type === 'token') {
          bubble.textContent += ev.text;
          $('transcript').scrollTop = $('transcript').scrollHeight;
        } else if (ev.type === 'done') {
          stats.textContent += ` · ${ev.tokens} token / ${ev.secs}s / ${ev.tps} tok/s`;
          if (state.mode === 'chat') {
            state.history.push({ role: 'assistant', content: bubble.textContent });
          }
        } else if (ev.type === 'error') {
          bubble.classList.add('err');
          bubble.textContent = ev.message;
        }
      }
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      stats.textContent += ' · 已停止';
    } else {
      bubble.classList.add('err');
      bubble.textContent = `请求失败：${e.message}`;
    }
  } finally {
    bubble.classList.remove('caret');
    setBusy(false);
    state.abort = null;
  }
}

/* ---------------- 交互 ---------------- */
$('composer').addEventListener('submit', (e) => {
  e.preventDefault();
  const val = $('prompt').value.trim();
  if (!val || $('send').disabled) return;
  if ($('empty')) $('empty').remove();
  addMsg('user', val);
  generate(val);
});

$('prompt').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    $('composer').requestSubmit();
  }
});

$('stop').onclick = () => { if (state.abort) state.abort.abort(); };

document.querySelectorAll('.chip-btn').forEach((b) => {
  b.onclick = () => {
    $('prompt').value = b.dataset.p;
    $('prompt').focus();
  };
});

/* ---------------- 启动 ---------------- */
state.device = prefs.device || 'auto';
[...$('device').children].forEach((b) => b.classList.toggle('on', b.dataset.dev === state.device));
if (prefs.temperature) $('temperature').value = prefs.temperature;
if (prefs.topk) $('topk').value = prefs.topk;
if (prefs.maxTokens) $('maxTokens').value = prefs.maxTokens;
document.querySelectorAll('input[type=range]').forEach((el) => el.dispatchEvent(new Event('input')));
syncModeUI();
loadModels();
refreshStatus();
setInterval(refreshStatus, 10000);
