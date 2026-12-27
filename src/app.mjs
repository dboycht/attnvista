import {BACKBONE_SEED, BOS, EOS, CONFIG, createModel, forward, generate, serializeExperiment, softmax} from './model.mjs';
import {createComparison} from './compare.mjs';
import {loadCheckpoint, pathScale, pathStatus} from './checkpoint.mjs';
import {paintTraining, trainingMarkup} from './training-report.mjs';
import {createTrainingLab, downloadJSON} from './training-lab.mjs';
import {createBpeLab} from './bpe-lab.mjs';
import {createBenchmarkLab} from './benchmark-lab.mjs';
import {createQuantLab} from './quant-lab.mjs';
import {MERGE_START} from './bpe.mjs';
import {collectRouting,createRoutingStats,summarizeRouting} from './moe.mjs';
import {routingLegend,routingPanel} from './routing-view.mjs';

const $ = (id) => document.getElementById(id);
const ui = {visual: $('visual'), lesson: $('lesson'), generation: $('generation'), prompt: $('prompt')};
const escape = (value) => String(value).replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const fixed = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : '−∞';
const pct = (value) => `${fixed(value * 100, 1)}%`;
const stages = {
  architecture: ['▧', '架构总览', '', '一个 Transformer Block 做什么？', '每个 Block 依次运行因果自注意力和逐词元前馈网络。两个子层都先归一化，并把各自的输出加回残差流。', 'x ← x + Attention(LN(x))\nx ← x + FFN(LN(x))', '每层持有独立权重。点击层内模块可以查看该层的中间值。最后取末位置的向量来预测下一个词元。'],
  tokens: ['⌗', 'Tokenizer', '词元切分', '文字如何进入模型？', '常见字符有自己的 ID。词表外字符拆成 UTF-8 字节，每个字节也有一个 ID。BOS 标记序列开头。', 'text → tokens → IDs', '这个实验使用字符词表和字节回退。试试输入一个 Emoji，观察同一个字符产生的多个字节 ID。'],
  embedding: ['▥', 'Embedding', '向量查表', 'ID 如何变成向量？', '每个 ID 对应权重表中的一行。模型使用这组浮点数表示词元，并交给下一层计算。', 'x[t] = E[token_id[t]]', '颜色表示数值方向和幅度。绝对位置模式会把位置向量加到词元向量，RoPE 则在 Attention 中作用于 Q 和 K。'],
  attention: ['▦', 'Attention', '因果自注意力', '模型在看哪里？', '每一行代表一个查询词元。格子越亮，代表该行在汇总信息时给对应键词元分配的权重越大。', 'A = softmax(QKᵀ / √dₕ + mask)', '因果屏蔽给未来位置的分数设为 −∞，所以它们的 Softmax 权重为 0。每行可见键的权重之和为 1。单头的输出是对 V 向量逐维加权求和。'],
  ffn: ['⌁', 'FFN', '逐词元前馈', '一个词元如何更新？', '同一层的 FFN 分别处理每个位置。它先把向量升到 48 维，经 GELU 后再压回 24 维。', 'x + W↓ · GELU(W↑ · LayerNorm(x))', '切换词元对比激活。残差连接把 FFN 输出加回 Attention 后的残差流。MoE 模式会对被选中的专家输出做加权求和。'],
  logits: ['▤', 'Logits', '词表投影', '下一个词元有哪些候选？', '最后一层的末位置向量，经过归一化，再和输出权重的每一行做点积，加上偏置。每个词元得到一个原始分数。', 'logits = Wᵤ · LayerNorm(x[last]) + b', 'Logit 可以为负，且总和没有约束。用输出层标签切换 Softmax 与原始分数。全词表也包含只在序列开头使用的 BOS。'],
  sampling: ['◉', 'Sampling', '选择下一个词元', '最终选中了什么？', 'Temperature 缩放 Logit。Top-k 先保留分数靠前的候选，Top-p 再保留累计概率达到阈值的最小前缀。候选最后重新归一化。', 'pᵢ ∝ exp(logitᵢ / T)', '随机数落在某个候选的累计概率区间时，该候选被选中。种子相同、参数相同、输入相同，就能重播同一序列。'],
  cache: ['▱', 'KV Cache', '', '为什么要缓存 K 和 V？', '旧位置的表示受因果屏蔽保护。新词元加入时，当前层只需要新增这一位置的 Q、K、V，再用新 Q 查询已有的键和值。', 'K ← concat(K, kₜ), V ← concat(V, vₜ)', '首步需要处理整个提示。此图按层计算每个词元对的注意力点积次数，忽略 head 数，不代表一次性能基准测试。'],
  moe: ['⋈', 'MoE 路由', '', '这个词元经过哪些专家？', '路由器给每个专家打分，选出最高的两个。两者的 Logit 重新 Softmax 后，用归一化权重合成输出。', 'y = Σ softmax(g[top 2])ᵢ · expertᵢ(x)', '训练 MoE 时，每条词元路径只给被选中专家传主损失梯度。路由器获得门控梯度，开启负载均衡后还会获得全量概率的辅助梯度。单词元激活参数包括一个 Embedding 行、实际执行的子层和整张输出投影。'],
  position: ['∠', '位置编码', '', '模型怎么区分词元位置？', 'RoPE 用位置决定旋转角，把每头 Q 和 K 的相邻维度成对旋转。绝对位置编码则在 Embedding 阶段加上正弦和余弦向量。', 'θᵢ = pos / 10000^(2i / dₕ)', '同一维度对的旋转保留向量长度。关闭位置编码后，模型仍然保留因果屏蔽。']
};
stages.compare = ['⇄', 'A/B 对比', '', '', '', '', ''];
stages.training = ['↗', '训练记录', '', 'Loss 曲线能看出什么？', '训练集衡量模型对已见句子的拟合。验证集用来观察对留出句子的预测，并确定保存哪一轮的权重。', 'loss = −mean(log p[target])', '训练集和验证集在编码前按整句拆分。选择验证损失最低的轮次可以缓解过拟合。验证集已用于选轮，因此没有独立测试集指标。'];
stages.lab = ['✦', '训练实验室', '', '', '', '', ''];
stages.bpe = ['▨', 'BPE 分词', '', '', '', '', ''];
stages.bench = ['◴', '推理效率', '', '', '', '', ''];
stages.quant = ['◫', '权重量化', '', '', '', '', ''];
const bpeLesson = ['⌗','Tokenizer','字节合并','BPE 如何切分输入？','给文本做 UTF-8 编码，再依序应用当前模型训练得到的合并表。一个词元可能只包含部分字符的字节。','UTF-8 bytes → learned merges → IDs','每轮在一行内合并。分词表固定于权重检查点，输入提示时不会重新学习合并表。'];
const flow = ['tokens', 'embedding', 'attention', 'ffn', 'logits', 'sampling'];
const flowPlayback = () => $('play-mode').value === 'flow' && flow.includes(stage);
const advanced = ['bpe', 'cache', 'bench', 'quant', 'moe', 'position', 'compare', 'training', 'lab'];
let model;
let trainingMetadata;
let modelType = 'readout';
let selectedEpoch;
const modelLibrary = new Map();
let frames = [];
let settings;
let activePrompt = '';
let timer;
let frameIndex = 0;
let stage = 'attention';
let layer = 0;
let head = 0;
let query = null;
let key = 2;
let matrixMode = 'weights';
let logitMode = 'logit';
let expertFocus = 0;
let detailed = false;
let cacheDelta;
let ablationComparison;
const comparison = createComparison();
const trainingLab = createTrainingLab(useCustomCheckpoint);
const bpeLab = createBpeLab();
const benchmarkLab = createBenchmarkLab();
const quantLab = createQuantLab(escape);
const usesTrainedBackbone = () => modelType !== 'readout';

function nav(items) {
  return items.map((id, i) => {
    const [icon, name, subtitle] = stages[id];
    return `<button type="button" class="nav-item" data-stage="${id}"><span class="nav-icon" aria-hidden="true">${icon}</span><span><span class="nav-name">${name}</span>${subtitle ? `<span class="nav-hint">${subtitle}</span>` : ''}</span>${subtitle ? `<span class="nav-index">0${i + 1}</span>` : ''}</button>`;
  }).join('');
}
$('pipeline').innerHTML = nav(flow);
$('experiments').innerHTML = nav(advanced);
$('architecture-nav').innerHTML = nav(['architecture']);
for (let l = 0; l < CONFIG.layers; l++) {
  for (let h = 0; h < CONFIG.heads; h++) $('ablation').add(new Option(`L${l+1} · H${h+1}`, `${l}:${h}`));
}

function numberSetting(id, fallback, min, max) {
  const raw = $(id).value;
  const value = raw === '' ? fallback : Number(raw);
  return Math.min(max, Math.max(min, value));
}

function readSettings() {
  const ablatedHead = $('ablation').value;
  const [ablationLayer, ablationHead] = ablatedHead.split(':').map(Number);
  return {
    strategy: $('strategy').value, temperature: +$('temperature').value, topK: +$('topK').value,
    topP: +$('topP').value, maxNew: Math.trunc(numberSetting('maxNew', 12, 1, 16)),
    seed: Math.trunc(numberSetting('seed', 42, 0, 4294967295)),
    position: $('position').value, mode: $('mode').value, cache: $('cache').checked,
    ablation: ablatedHead ? {layer:ablationLayer, head:ablationHead} : null
  };
}

function validatePrompt() {
  if (!model) return false;
  const length = model.tokens.encode(ui.prompt.value).length;
  $('prompt-count').textContent = `${length} / ${CONFIG.context - 2} 个输入词元 · 另有 BOS`;
  const valid = length <= CONFIG.context - 2;
  const error = $('prompt-error');
  error.hidden = valid;
  error.textContent = valid ? '' : '输入超过上下文上限。请减少输入词元后再运行。';
  ui.prompt.setAttribute('aria-invalid', String(!valid));
  $('run').disabled = !valid;
  return valid;
}

function run({prompt = ui.prompt.value, reset = true, play = false} = {}) {
  if (!model || model.tokens.encode(prompt).length > CONFIG.context - 2) return;
  stop();
  activePrompt = prompt;
  settings = readSettings();
  $('mode-status').textContent = pathStatus(model,settings.mode);
  $('maxNew').value = settings.maxNew;
  $('seed').value = settings.seed;
  frames = generate(model, prompt, settings);
  frameIndex = reset ? 0 : Math.min(frameIndex, frames.length - 1);
  query = null;
  cacheDelta = undefined;
  ablationComparison = undefined;
  expertFocus = 0;
  render();
  if (play) start();
}

const frame = () => frames[frameIndex];
const label = (id) => escape(model.tokens.label(id));
const seqLabel = (index) => label(frame().trace.ids[index]);
const qIndex = () => Math.min(query ?? frame().trace.ids.length - 1, frame().trace.ids.length - 1);
const kIndex = () => Math.min(key, frame().trace.ids.length - 1);
const row = () => frame().trace.layers[layer].rows[qIndex()];
const stageButton = (action, value, text, selected) => `<button type="button" data-action="${action}" data-value="${value}" aria-pressed="${selected}">${text}</button>`;
const layerControls = () => `<div class="controls" aria-label="层"><span>层</span>${Array.from({length:CONFIG.layers}, (_, i) => stageButton('layer', i, `L${i + 1}`, layer === i)).join('')}</div>`;
const headControls = () => `<div class="controls" aria-label="注意力头"><span>注意力头</span>${Array.from({length:CONFIG.heads}, (_, i) => stageButton('head', i, `H${i + 1}`, head === i)).join('')}</div>`;
const tokenButtons = () => `<div class="tokens" aria-label="选择词元">${frame().trace.ids.map((id, i) => `<button class="token" type="button" data-action="query" data-value="${i}" aria-pressed="${i === qIndex()}" title="位置 ${i} · ID ${id}">${label(id)}<small>${i} · ${id}</small></button>`).join('')}</div>`;
const section = (title, extra = '') => `<div class="section-line"><h3>${title}</h3>${extra}</div>`;
const metric = (value, description) => `<div class="metric"><strong>${value}</strong><span>${description}</span></div>`;
const inspector = (message) => `<div class="inspector">${message}</div>`;
const controls = (title, action, options, current) => `<div class="controls" aria-label="${title}">${options.map(([value, text]) => stageButton(action, value, text, current === value)).join('')}</div>`;

function vectors(items) {
  return `<div class="vectors">${items.map(([name, values]) => {
    const max = Math.max(...values.map(Math.abs), 0.001);
    return `<div class="vector-row"><span class="caption">${name} <span class="mono">[${values.length}]</span></span><div class="vector-strip">${values.map((value, i) => `<span class="vector-cell" style="--heat:${Math.abs(value) / max};--accent:${value >= 0 ? '#258675' : '#545aa7'}" title="维度 ${i} · ${fixed(value, 8)}">${fixed(value, 1)}</span>`).join('')}</div></div>`;
  }).join('')}</div>`;
}

function showArchitecture() {
  const length = frame().trace.ids.length;
  const jump = (target, title, subtitle) => `<button class="arch-node" type="button" data-action="jump" data-value="${target}"><strong>${title}</strong><span>${subtitle}</span></button>`;
  return `<div class="arch-flow"><div class="arch-row">${jump('tokens','Tokenizer',`${length} 个词元`)}<span aria-hidden="true">→</span>${jump('embedding','Embedding',`${length} × ${CONFIG.width}`)}</div>` +
    frame().trace.layers.map(({rows}, i) => `<div class="arch-block"><div class="section-line"><h3>Transformer Block ${i+1}</h3><p>残差流 ${rows.length} × ${rows[0].output.length}</p></div><div class="arch-row">${jump(`attention:${i}`,'LayerNorm → Attention',`${CONFIG.heads} heads · ${CONFIG.width/CONFIG.heads} 维 / 头`)}<span aria-hidden="true">⊕</span>${jump(`ffn:${i}`,`LayerNorm → ${settings.mode === 'moe' ? 'MoE' : 'FFN'}`,`${CONFIG.width} → ${CONFIG.hidden} → ${CONFIG.width}`)}<span aria-hidden="true">⊕</span></div></div>`).join('') +
    `<div class="arch-row">${jump('logits','末位置 → Logits',`${frame().trace.logits.length} 个词表分数`)}<span aria-hidden="true">→</span>${jump('sampling','Sampling',`${frame().ranked.filter(({probability}) => probability > 0).length} 个保留候选`)}</div></div>` +
    inspector('<span>⊕ 表示把子层输出加回残差流。点击任意模块查看当前生成步。</span>');
}

function showTokens() {
  const {ids} = frame().trace;
  const index = qIndex();
  const id = ids[index];
  const bpe = model.tokens.kind === 'byte-bpe';
  const kind = id === BOS ? '序列起始' : id === EOS ? '序列结束' : id < MERGE_START ? 'UTF-8 字节' : bpe ? 'BPE 合并词元' : '词表字符';
  const bytes = bpe && id > EOS ? ` · ${model.tokens.describe(id).hex}` : '';
  return section('词元序列', `<p>${ids.length} 个位置 · 窗口 ${CONFIG.context}</p>`) + tokenButtons() +
    inspector(`<strong>位置 ${index}</strong><b>${label(id)}</b><span>ID ${id} · ${kind}${bytes}</span>`) +
    '<div class="subsection controls"><button type="button" data-action="jump" data-value="bpe">打开 BPE 分词实验</button></div>' +
    `<div class="subsection">${section('输入与已生成内容')}<div class="output-text">${escape(model.tokens.decode(ids)) || '∅'}</div></div>`;
}

function showEmbedding() {
  const embedding = frame().trace.embeddings[qIndex()];
  const active = settings.position === 'absolute';
  return section('选择词元') + tokenButtons() + `<div class="subsection">${section('Embedding 查表', `<p>第 ${frame().trace.ids[qIndex()]} 行</p>`)}${vectors([
    ['词元向量 E[id]', embedding.token], ...(active ? [['位置向量 PE[t]', embedding.positional], ['相加后输入', embedding.input]] : [])
  ])}</div>` + inspector(`<strong>${seqLabel(qIndex())}</strong><span>输入矩阵 ${frame().trace.ids.length} × ${CONFIG.width} · 每行对应一个词元</span>`);
}

function showAttention() {
  const {ids, layers} = frame().trace;
  const rows = layers[layer].rows;
  const useScores = matrixMode === 'scores';
  const scale = Math.max(...rows.flatMap((item) => item.attention[head].scores.map(Math.abs)), 0.01);
  const finiteScale = Number.isFinite(scale) ? scale : 1;
  const cellWidth = ids.length > 16 ? 31 : ids.length > 12 ? 34 : 39;
  let headers = '<span class="axis">Q↓ K→</span>';
  headers += ids.map((id, i) => `<span class="axis ${i === kIndex() ? 'axis-selected' : ''}" title="键位置 ${i}">${label(id)}</span>`).join('');
  const cells = rows.map((item, r) => {
    const attention = item.attention[head];
    return `<span class="axis ${r === qIndex() ? 'axis-selected' : ''}" title="查询位置 ${r}">${seqLabel(r)}</span>` + ids.map((_, c) => {
      const masked = c > r;
      const value = useScores ? attention.scores[c] ?? -Infinity : attention.weights[c] ?? 0;
      const heat = masked ? 0 : useScores ? 0.18 + 0.65 * ((value / finiteScale + 1) / 2) : Math.sqrt(value);
      const summary = masked ? '因果屏蔽' : useScores ? `分数 ${fixed(value, 6)}` : `权重 ${pct(value)}`;
      return `<button type="button" class="cell" data-action="cell" data-value="${r}:${c}" data-masked="${masked}" data-selected="${r === qIndex() && c === kIndex()}" style="--heat:${Math.min(1,heat)};--cell-ink:${heat > 0.56 ? '#082a24' : '#d1eeea'}" title="查询 ${r} → 键 ${c} · ${summary}" aria-label="查询 ${r} 到键 ${c} · ${summary}">${masked ? '·' : useScores ? fixed(value, 1) : fixed(value, 2)}</button>`;
    }).join('');
  }).join('');
  const attention = row().attention[head];
  const score = attention.scores[kIndex()] ?? -Infinity;
  const weight = attention.weights[kIndex()] ?? 0;
  const sum = attention.weights.reduce((a, b) => a + b, 0);
  return section('因果注意力矩阵', headControls()) + `<div class="view-switch">${controls('矩阵显示', 'matrix', [['weights','Softmax 权重'],['scores','屏蔽后分数']], matrixMode)}</div>` +
    `<div class="chart"><div class="matrix-scroll"><div class="matrix" style="--cells:${ids.length};--cell-width:${cellWidth}px">${headers}${cells}</div></div><div class="matrix-caption"><span>行 = Query · 列 = Key · 斜纹 = 屏蔽</span><span class="legend">${useScores ? '低' : '0'} <i class="gradient"></i> ${useScores ? '高' : '1'}</span></div></div>` +
    inspector(`<strong>${seqLabel(qIndex())} [${qIndex()}] → ${seqLabel(kIndex())} [${kIndex()}]</strong><span>分数 <b>${fixed(score)}</b></span><span>权重 <b>${pct(weight)}</b></span><span>行和 <b>${fixed(sum)}</b></span>`) +
    (settings.ablation?.layer === layer && settings.ablation.head === head ? '<p class="checks">此头的输出在汇入残差流前置零。矩阵显示置零前的权重。</p>' : '') +
    `<details class="subsection" id="qkv-detail" ${detailed ? 'open' : ''}><summary>查看 Q、K、V 与注意力输出</summary>${vectors([
      ['Q · 查询位置', row().queries[head]], ['K · 键位置', rows[kIndex()].keys[head]], ['V · 键位置', rows[kIndex()].v[head]], ['此头的加权输出', attention.output]
    ])}</details>`;
}

function showFfn() {
  const data = row().ffn;
  const selected = data.runs?.[Math.min(expertFocus, 1)] ?? data;
  return section('选择词元') + tokenButtons() + `<div class="subsection">${section('层内前馈中间值', data.runs ? controls('专家', 'expert', data.runs.map((item, i) => [i, `E${item.expert + 1}`]), expertFocus) : '<p>Dense · GELU</p>')}${vectors([
    ['归一化后的输入', row().ffnInput], ['线性升维', selected.pre], ['GELU 激活', selected.active],
    [data.runs ? '专家加权和' : '线性降维', data.output], ['加回残差流', row().output]
  ])}</div>`;
}

function bars(rows, scale = 1) {
  return `<div class="bars">${rows.map(({name, value, display, picked}) => `<div class="bar-row${picked ? ' picked' : ''}"><span>${name}</span><i style="--percent:${100 * Math.abs(value) / scale}%" aria-hidden="true"></i><b>${display}</b></div>`).join('')}</div>`;
}

function showLogits() {
  const {trace, choice} = frame();
  const probabilities = softmax(trace.logits);
  const ranked = trace.logits.map((logit, id) => ({id, logit})).sort((a,b) => b.logit-a.logit || a.id-b.id).slice(0, 12);
  const asProb = logitMode === 'prob';
  const scale = asProb ? 1 : Math.max(...ranked.map((item) => Math.abs(item.logit)), 0.01);
  if (settings.ablation && !ablationComparison) {
    const baseline = forward(model, trace.ids, {...settings, ablation:null});
    const delta = Math.max(...trace.logits.map((value,i) => Math.abs(value-baseline.logits[i])));
    ablationComparison = {delta, logits:baseline.logits};
  }
  return section('全词表分数 · 前 12 项', controls('输出层显示', 'logit', [['logit','Logit'],['prob','原始 Softmax']], logitMode)) +
    bars(ranked.map(({id, logit}) => ({name:label(id), value:asProb ? probabilities[id] : logit, display:asProb ? pct(probabilities[id]) : fixed(logit), picked:id === choice.id})), scale) +
    inspector(`<strong>${seqLabel(trace.ids.length - 1)}</strong><span>末位置向量 · ${trace.logits.length} 个分数 · 含 BOS</span>`) +
    (ablationComparison ? `<p class="checks">同一前缀下，消融使单项 Logit 最大变化 ${fixed(ablationComparison.delta)}。词元 ${label(choice.id)} 的 Logit ${fixed(ablationComparison.logits[choice.id])} → ${fixed(choice.logit)}。</p>` : '') +
    `<div class="subsection">${vectors([['输出投影的归一化输入', trace.features.slice(0,-1)]])}</div>`;
}

function showSampling() {
  const {choice, draw, ranked} = frame();
  const allowed = ranked.filter((item) => item.probability > 0);
  const before = allowed.slice(0, allowed.indexOf(choice)).reduce((sum, item) => sum + item.probability, 0);
  return `<div class="stats-grid">${metric(label(choice.id), '本步选中')}${metric(settings.strategy === 'greedy' ? 'Greedy' : fixed(draw, 5), '选择依据')}${metric(allowed.length, '保留候选')}</div>` +
    section('采样分布', '<p>过滤后重新归一化</p>') + bars(allowed.slice(0,12).map(({id, probability}) => ({name:label(id), value:probability, display:pct(probability), picked:id === choice.id}))) +
    inspector(`<strong>${label(choice.id)}</strong><span>累计区间 [${fixed(before, 5)}, ${fixed(before + choice.probability, 5)})</span><span>权重 ${pct(choice.probability)}</span>`);
}

function showCache() {
  const {trace, queries, pairs} = frame();
  const length = trace.ids.length;
  const full = length * (length + 1) / 2;
  if (cacheDelta === undefined) {
    const recomputed = forward(model, trace.ids, settings);
    cacheDelta = Math.max(...trace.logits.map((logit, i) => Math.abs(logit - recomputed.logits[i])));
  }
  const {keys,values} = trace.layers[layer];
  const reuse = settings.cache && frameIndex > 0;
  return `<div class="stats-grid">${metric(queries,'本步计算的 Query 数')}${metric(pairs,'本步可见词元对 / 头')}${metric(full - pairs,'减少的词元对 / 头')}</div>` +
    '<div class="section-line controls"><button type="button" data-action="jump" data-value="bench">打开实测效率对比</button></div>' +
    section('缓存与完整重算对比', `<p>${settings.cache ? '缓存已启用' : '缓存已关闭'}</p>`) +
    bars([{name:'当前路径',value:pairs,display:pairs},{name:'完整重算',value:full,display:full}],full) +
    `<p class="checks">本步 Logit 与完整重算的最大差值 ${cacheDelta.toExponential(2)}</p><div class="subsection">${section('K / V 按位置保存',headControls())}<div class="tokens">${trace.ids.map((id,i) => `<button type="button" class="token" data-action="query" data-value="${i}" aria-pressed="${qIndex() === i}">${label(id)}<small>${reuse && i < length-1 ? '复用' : '本步计算'}</small></button>`).join('')}</div></div>` +
    `<div class="subsection">${vectors([['K',keys[qIndex()][head]],['V',values[qIndex()][head]]])}</div>`;
}

function showMoe() {
  const data = row().ffn;
  if (!data.runs) return `<p class="caption">当前使用 Dense FFN。启用 Top-2 MoE 后可查看同一提示的路由与输出。${pathStatus(model,'moe')}。</p><div class="subsection"><button class="primary" style="min-height:36px" data-action="enable-moe" type="button">启用 Top-2 MoE</button></div>`;
  const {parameters,active} = pathScale(model,'moe');
  const routing = summarizeRouting(collectRouting(createRoutingStats(CONFIG.layers,CONFIG.experts),frame().trace));
  const trainingAssignments = model.trainedMode === 'moe' ? trainingMetadata.history[trainingMetadata.selectedEpoch].trainingAssignments : undefined;
  const population = `<div class="stats-grid">${metric(model.trainedMode === 'moe' ? parameters.toLocaleString('en-US') : '—','该路径参与训练参数')}${metric(active.toLocaleString('en-US'),'单词元激活参数')}${metric(fixed(routing.aux),'当前前缀辅助项')}</div>`;
  return `<p class="caption route-status">${pathStatus(model,'moe')}</p>`+population+
    section('前缀内逐层专家分配') + routingPanel(routing,layer,trainingAssignments)+`<p class="caption route-status">${routingLegend}</p>`+
    section('选择词元') + tokenButtons() + `<div class="subsection">${section('路由概率', '<p>选中两个专家后再次 Softmax</p>')}${bars(data.routerProbabilities.map((probability, id) => ({name:`专家 ${id+1}`, value:probability, display:pct(probability), picked:data.runs.some((item) => item.expert === id)})))}</div>` +
    inspector(data.runs.map((item) => `<strong>E${item.expert+1}</strong><span>混合权重 ${pct(item.weight)}</span>`).join('')) +
    `<div class="subsection">${vectors([['路由 Logits',data.routerLogits],...data.runs.map((item) => [`E${item.expert+1} 输出`, item.output]), ['混合输出',data.output]])}</div>`;
}

function showPosition() {
  const title = {rope:'RoPE',absolute:'绝对位置',none:'关闭'};
  const selection = controls('位置编码', 'position', Object.entries(title).map(([value, name]) => [value,name]), settings.position);
  const data = frame().trace.embeddings[qIndex()];
  const before = row().q[head];
  const after = row().queries[head];
  return section('位置编码方式', selection) + tokenButtons() + `<div class="subsection">${settings.position === 'rope' ? section('Q / K 旋转', headControls()) +
    `<div class="position-plane"><canvas id="q-plane" width="320" height="290" role="img" aria-label="Q 旋转前后的二维向量"></canvas><canvas id="k-plane" width="320" height="290" role="img" aria-label="K 旋转前后的二维向量"></canvas></div>` +
      vectors([['Q 旋转前',before],['Q 旋转后',after],['K 旋转前',row().k[head]],['K 旋转后',row().keys[head]]]) :
    vectors(settings.position === 'absolute' ? [['词元向量',data.token],['位置向量',data.positional],['合并输入',data.input]] : [['输入向量',data.input]])}</div>` +
    inspector(`<strong>位置 ${qIndex()}</strong><span>${settings.position === 'rope' ? `首对旋转角 ${fixed(qIndex())} rad · 灰蓝为旋转前，薄荷绿为旋转后` : title[settings.position]}</span>`);
}

function showTraining() {
  return trainingMarkup(usesTrainedBackbone() ? trainingMetadata : null,
    usesTrainedBackbone() ? model.trainedParameters : 0, selectedEpoch);
}

function drawPlane(id, title, before, after) {
  const canvas = $(id);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const origin = [160, 150];
  const length = Math.max(0.25, Math.hypot(...before.slice(0,2)), Math.hypot(...after.slice(0,2)));
  ctx.fillStyle = '#101d23';
  ctx.fillRect(0,0,320,290);
  ctx.strokeStyle = '#30474e';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(30,150); ctx.lineTo(290,150); ctx.moveTo(160,25); ctx.lineTo(160,274); ctx.stroke();
  ctx.beginPath(); ctx.arc(...origin,102,0,2*Math.PI); ctx.stroke();
  ctx.font = '22px monospace'; ctx.fillStyle = '#a9bfc2'; ctx.fillText(`${title} [0,1]`,15,27);
  [[before,'#8aabbb'],[after,'#68e7c4']].forEach(([vector,color]) => {
    const x = origin[0]+vector[0]*102/length;
    const y = origin[1]-vector[1]*102/length;
    const angle = Math.atan2(y-origin[1],x-origin[0]);
    ctx.strokeStyle = color; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(...origin); ctx.lineTo(x,y);
    ctx.lineTo(x-13*Math.cos(angle-.5),y-13*Math.sin(angle-.5));
    ctx.moveTo(x,y); ctx.lineTo(x-13*Math.cos(angle+.5),y-13*Math.sin(angle+.5)); ctx.stroke();
  });
}

const views = {architecture:showArchitecture, tokens:showTokens, embedding:showEmbedding, attention:showAttention, ffn:showFfn,
  logits:showLogits, sampling:showSampling, cache:showCache, moe:showMoe, position:showPosition, training:showTraining};

function render({keepFocus = false} = {}) {
  if (!frames.length) return;
  const focused = keepFocus && ui.visual.contains(document.activeElement) ? document.activeElement.dataset : null;
  const oldMatrix = keepFocus && ui.visual.querySelector('.matrix-scroll');
  const scroll = oldMatrix ? [oldMatrix.scrollLeft, oldMatrix.scrollTop] : null;
  const current = frame();
  const showingBpeTokens = stage === 'tokens' && model.tokens.kind === 'byte-bpe';
  const lessonKey = showingBpeTokens ? 'tokens-bpe' : stage;
  const [icon, title, subtitle, lessonTitle, explanation, formula, further] = showingBpeTokens ? bpeLesson : stages[stage];
  document.querySelectorAll('[data-stage]').forEach((button) => {
    if (button.dataset.stage === stage) button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
  });
  ui.visual.closest('.workspace').classList.toggle('full-workspace', ['compare','lab','bpe','bench','quant'].includes(stage));
  if (stage !== 'bench') benchmarkLab.stopPlayback();
  if (stage === 'bench') {
    benchmarkLab.show(ui.visual,{model,title:$('model-name').textContent,settings:{...settings},prompt:activePrompt});
    updateTransport();
    return;
  }
  if (stage !== 'bpe') bpeLab.stop();
  if (stage === 'quant') {
    quantLab.show(ui.visual, model, current.trace.ids, settings);
    updateTransport();
    return;
  }
  if (stage === 'bpe') {
    bpeLab.show(ui.visual);
    updateTransport();
    return;
  }
  if (stage === 'compare') {
    comparison.show(ui.visual, model, current.trace.ids, settings);
    updateTransport();
    return;
  }
  if (stage === 'lab') {
    trainingLab.show(ui.visual);
    updateTransport();
    return;
  }
  const index = flow.indexOf(stage);
  ui.visual.innerHTML = `<div class="visual-heading"><h2><span class="stage-tag">${index >= 0 ? `0${index+1} / 06` : '实验'}</span>${title}${subtitle ? ` · ${subtitle}` : ''}</h2>${['attention','ffn','cache','moe','position'].includes(stage) ? layerControls() : ''}</div><div class="visual-body stage-in">${views[stage]()}</div>`;
  ui.visual.setAttribute('aria-busy','false');
  if (scroll) ui.visual.querySelector('.matrix-scroll')?.scrollTo(...scroll);
  if (focused?.action) Array.from(ui.visual.querySelectorAll('[data-action]')).find((button) =>
    button.dataset.action === focused.action && button.dataset.value === focused.value)?.focus({preventScroll:true});
  if (stage === 'position') {
    drawPlane('q-plane','Q',row().q[head],row().queries[head]);
    drawPlane('k-plane','K',row().k[head],row().keys[head]);
  }
  if (stage === 'training' && usesTrainedBackbone()) drawTraining(selectedEpoch);
  const detailOpen = ui.lesson.querySelector('details')?.open;
  if (ui.lesson.dataset.stage !== lessonKey) {
    ui.lesson.innerHTML = `<div class="lesson-title"><span class="lesson-icon" aria-hidden="true">${icon}</span><h2>${lessonTitle}</h2></div><p>${explanation}</p><div class="equation">${formula}</div><details ${detailOpen ? 'open' : ''}><summary>深入查看</summary><p>${further}</p></details>`;
    ui.lesson.dataset.stage = lessonKey;
  }
  const prior = frames.slice(0,frameIndex).map(({choice}) => choice.id);
  const showingChoice = !flowPlayback() || stage === 'sampling';
  const generated = [...prior,...(showingChoice ? [current.choice.id] : [])];
  const leading = current.ranked.slice(0,4);
  ui.generation.innerHTML = `<div class="section-line"><h2>生成结果</h2><span class="stage-tag">${frameIndex+1} / ${frames.length}</span></div><div class="output-text"><span>${escape(activePrompt)}</span><strong>${escape(model.tokens.decode(generated))}</strong>${showingChoice && current.choice.id === EOS ? '<strong> ⟨EOS⟩</strong>' : '<i aria-hidden="true"></i>'}</div>` +
    (showingChoice ? `<div class="candidate-list" aria-label="采样候选">${leading.map(({id,probability}) => `<div class="candidate"><span>${label(id)}</span><meter min="0" max="1" value="${probability}" aria-label="${label(id)} 的采样概率"></meter><b>${pct(probability)}</b></div>`).join('')}</div><p class="caption">本步选中 ${label(current.choice.id)} · ${settings.strategy === 'greedy' ? 'Greedy' : '过滤后采样概率'}</p>` : '<p class="caption">进入 Sampling 后显示本步选中的词元。</p>');
  updateTransport();
}

function updateTransport() {
  const inFlow = flowPlayback();
  const stageIndex = Math.max(0,flow.indexOf(stage));
  const cursor = inFlow ? frameIndex * flow.length + stageIndex : frameIndex;
  const last = inFlow ? frames.length * flow.length - 1 : frames.length - 1;
  const progress = `${frameIndex+1}/${frames.length}`;
  const description = inFlow ? `词元 ${progress}，阶段 ${stageIndex+1}/6` : `生成步 ${progress}`;
  $('step-label').innerHTML = inFlow ? `<span class="progress-prefix">词元 </span>${progress} · ${stageIndex+1}/6` : `<span class="progress-prefix">生成步 </span>${progress}`;
  $('seek').max = last;
  $('seek').value = cursor;
  $('seek').setAttribute('aria-valuetext',description);
  $('previous').disabled = cursor === 0;
  $('next').disabled = cursor === last;
  $('play').textContent = timer ? 'Ⅱ' : '▶';
  $('play').setAttribute('aria-label',timer ? '暂停' : '播放');
}

function seek(cursor) {
  if (!frames.length) return;
  if (flowPlayback()) {
    const next = Math.max(0,Math.min(frames.length * flow.length-1,cursor));
    frameIndex = Math.floor(next / flow.length);
    stage = flow[next % flow.length];
  } else frameIndex = Math.max(0,Math.min(frames.length-1,cursor));
  query = null;
  cacheDelta = undefined;
  ablationComparison = undefined;
  render();
}
function stop() {
  if (timer) clearInterval(timer);
  timer = undefined;
  if (frames.length) updateTransport();
}
function start() {
  if (!frames.length || timer) return;
  if (+$('seek').value === +$('seek').max) seek(0);
  if (+$('seek').max === 0) return;
  timer = setInterval(() => {
    if (+$('seek').value < +$('seek').max) seek(+$('seek').value+1);
    if (+$('seek').value === +$('seek').max) stop();
  }, 1050 / +$('speed').value);
  updateTransport();
}

const mode = document.createElement('label');
mode.className = 'speed';
mode.innerHTML = '<span class="sr-only">播放方式</span><select id="play-mode"><option value="token">逐词元</option><option value="flow">逐阶段</option></select>';
$('speed').closest('label').before(mode);
$('run-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (!validatePrompt()) return;
  if ($('play-mode').value === 'flow') stage = 'tokens';
  run({play:true});
});
ui.prompt.addEventListener('input',validatePrompt);
document.querySelector('.presets').addEventListener('click',(event) => {
  const value = event.target.dataset.prompt;
  if (!value) return;
  ui.prompt.value = value;
  validatePrompt();
  run();
});
for (const id of ['architecture-nav','pipeline','experiments']) $(id).addEventListener('click',(event) => {
  const nextStage = event.target.closest('[data-stage]')?.dataset.stage;
  if (!nextStage || !model) return;
  stop();
  if (!flow.includes(nextStage)) $('play-mode').value = 'token';
  stage = nextStage;
  render();
});

const guide = $('learning-guide');
const taskChecks = Array.from(guide.querySelectorAll('[data-guide-done]'));
for (const check of taskChecks) {
  const title = check.closest('section').querySelector('h3').textContent.trim().slice(3);
  check.setAttribute('aria-label',`标记「${title}」完成`);
}
const progressKey = 'attnvista-learning-progress-v1';
try {
  const stored = JSON.parse(localStorage.getItem(progressKey) ?? '[]');
  if (Array.isArray(stored)) for (const check of taskChecks) check.checked = stored.includes(check.dataset.guideDone);
} catch { /* Private storage can be unavailable. */ }

function updateGuideProgress() {
  const checked = taskChecks.filter((check) => check.checked).map((check) => check.dataset.guideDone);
  $('guide-count').textContent = `已勾选 ${checked.length} / ${taskChecks.length}`;
  $('guide-progress').value = checked.length;
  return checked;
}
$('guide-open').addEventListener('click',() => {
  updateGuideProgress();
  guide.showModal();
});
$('guide-close').addEventListener('click',() => guide.close());
guide.addEventListener('change',(event) => {
  if (!taskChecks.includes(event.target)) return;
  const checked = updateGuideProgress();
  try { localStorage.setItem(progressKey,JSON.stringify(checked)); } catch { /* Keep the current session's checks. */ }
});
guide.addEventListener('click',(event) => {
  const target = event.target.closest('[data-guide-target]')?.dataset.guideTarget;
  if (!target || !model) return;
  guide.close();
  stop();
  stage = target;
  render();
  ui.visual.tabIndex = -1;
  ui.visual.focus();
});

ui.visual.addEventListener('toggle', (event) => {
  if (event.target.id === 'qkv-detail' && event.target.isConnected) detailed = event.target.open;
}, true);
ui.visual.addEventListener('click', (event) => {
  if (event.target.id === 'training-chart') {
    const canvas = event.target;
    const bounds = canvas.getBoundingClientRect();
    const progress = (event.clientX-bounds.left)/bounds.width;
    const fraction = (progress-Number(canvas.dataset.firstX))/(Number(canvas.dataset.lastX)-Number(canvas.dataset.firstX));
    drawTraining(Math.round(Math.min(1,Math.max(0,fraction))*(trainingMetadata.history.length-1)));
    return;
  }
  const button = event.target.closest('[data-action]');
  if (!button) return;
  const {action,value} = button.dataset;
  stop();
  switch (action) {
    case 'layer': layer = +value; break;
    case 'head': head = +value; break;
    case 'query': query = +value; break;
    case 'cell': [query,key] = value.split(':').map(Number); break;
    case 'matrix': matrixMode = value; break;
    case 'logit': logitMode = value; break;
    case 'expert': expertFocus = +value; break;
    case 'jump': {
      const [target, index] = value.split(':');
      stage = target;
      if (!flow.includes(target)) $('play-mode').value = 'token';
      if (index !== undefined) layer = +index;
      render();
      ui.visual.tabIndex = -1;
      ui.visual.focus({preventScroll:true});
      return;
    }
    case 'position': $('position').value = value; run({prompt:activePrompt,reset:false}); return;
    case 'enable-moe': $('mode').value = 'moe'; run({prompt:activePrompt,reset:false}); return;
    case 'load-dense': void changeModel('dense'); return;
    default: return;
  }
  render({keepFocus:true});
});
ui.visual.addEventListener('input',(event) => {
  if (event.target.id === 'training-epoch') drawTraining(+event.target.value);
});

function drawTraining(epoch) {
  selectedEpoch = epoch;
  $('training-epoch').value = epoch;
  paintTraining($('training-chart'),$('training-epoch-detail'),trainingMetadata,epoch);
  const point = trainingMetadata.history[epoch];
  const routing = point.validationRouting;
  if (routing) {
    $('training-route-detail').innerHTML = routingPanel(routing,undefined,point.trainingAssignments);
    $('training-route-aux').textContent = `验证辅助项 ${fixed(routing.aux)} · λ ${trainingMetadata.auxWeight}`;
  }
}
$('settings-toggle').addEventListener('click', () => {
  $('settings').hidden = !$('settings').hidden;
  $('settings-toggle').setAttribute('aria-expanded',String(!$('settings').hidden));
});
function updateParameterLabels() {
  $('temperature-value').textContent = fixed(+$('temperature').value,2);
  $('topK-value').textContent = $('topK').value;
  $('topP-value').textContent = fixed(+$('topP').value,2);
  for (const id of ['temperature','topK','topP']) $(id).disabled = $('strategy').value === 'greedy';
}
for (const control of $('settings').querySelectorAll('input,select')) {
  const event = control.type === 'range' ? 'input' : 'change';
  control.addEventListener(event, () => {
    updateParameterLabels();
    if (frames.length) run({prompt:activePrompt,reset:false});
  });
}
$('play-mode').addEventListener('change',() => {
  stop();
  if ($('play-mode').value === 'flow') stage = 'tokens';
  render();
});
$('seek').addEventListener('input',() => {
  const cursor = +$('seek').value;
  stop();
  seek(cursor);
});
$('previous').addEventListener('click',() => { stop(); seek(+$('seek').value-1); });
$('next').addEventListener('click',() => { stop(); seek(+$('seek').value+1); });
$('restart').addEventListener('click',() => { stop(); seek(0); start(); });
$('play').addEventListener('click',() => { if (timer) stop(); else start(); });
$('speed').addEventListener('change',() => { if (timer) { stop(); start(); } });

$('export-experiment').addEventListener('click', () => {
  const current = frame();
  const record = {
    model: {
      name:'AttnVista Tiny', variant:modelType, configuration:CONFIG, parameterCount:model.size, vocabularySize:model.tokens.size,
      tokenizer:model.tokens.kind === 'byte-bpe' ? {kind:model.tokens.kind,merges:model.tokens.merges} : {kind:model.tokens.kind},
      weights:usesTrainedBackbone() ?
        {backbone:`end-to-end trained ${model.trainedMode} path`, trainedMode:model.trainedMode, initializationSeed:modelLibrary.get(modelType).initializationSeed,
          checkpointVersion:modelLibrary.get(modelType).checkpointVersion, architecture:modelLibrary.get(modelType).architecture,
          trainedParameters:model.trainedParameters, training:trainingMetadata} :
        {backbone:'seeded initialization', backboneSeed:BACKBONE_SEED, readout:'trained output projection and bias', training:trainingMetadata}
    },
    prompt:activePrompt,
    inputTokens:model.tokens.encode(activePrompt),
    prefixTokens:current.trace.ids.map((id, position) => ({id,position,label:model.tokens.label(id)})),
    previousGeneratedTokens:frames.slice(0,frameIndex).map(({choice}) => choice.id),
    timeline:{step:frameIndex+1, totalSteps:frames.length, playbackMode:$('play-mode').value, stage},
    settings,
    selection:{layer,head,query:qIndex(),key:kIndex(),matrixMode,logitMode,expertFocus,
      ...(stage === 'training' && usesTrainedBackbone() ? {epoch:selectedEpoch} : {})},
    current,
    ...(stage === 'quant' ? {quantization:quantLab.snapshot()} : {}),
    ...(stage === 'compare' ? {comparison:comparison.snapshot()} : {})
  };
  const prefix = modelType === 'custom' ? 'attnvista-custom' : 'attnvista';
  downloadJSON(serializeExperiment(record),`${prefix}-${stage}-step-${frameIndex+1}.json`);
  $('export-status').textContent = '已交由浏览器保存实验记录。';
});

async function fetchJSON(path) {
  const response = await fetch(new URL(path,import.meta.url));
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function showModelInfo() {
  const trained = usesTrainedBackbone();
  $('model-name').textContent = modelType === 'custom' ? `自训 Tiny · ${model.trainedMode === 'moe' ? 'MoE' : 'Dense'}` : trained ? 'Tiny · 端到端训练' : 'Tiny · 输出层训练';
  $('model-size').textContent = `${model.size.toLocaleString('en-US')} 个权重 · ${model.tokens.size} 个词元`;
  $('model-description').textContent = trained ?
    (model.trainedMode === 'moe' ? 'Top-2 路由器和专家参与端到端训练。Dense FFN 由固定种子初始化。' :
      'Dense 路径从 Embedding 到 Logits 均参与训练。MoE 专家和路由器由固定种子初始化。') :
    '输出层用自写中英短句训练。其余权重按固定种子初始化。';
  $('train-stats').textContent = trained ?
    `${model.trainedParameters.toLocaleString('en-US')} 个参数参与训练 · 保存第 ${trainingMetadata.selectedEpoch} 轮` :
    `${trainingMetadata.sentences} 条短句 · 训练损失 ${trainingMetadata.initialLoss.toFixed(2)} → ${trainingMetadata.finalLoss.toFixed(2)}`;
}

function activateModel(type, entry) {
  if (entry.model.tokens.encode(activePrompt).length > CONFIG.context - 2) {
    throw new RangeError('当前提示在目标模型的词表下超过 46 个词元。请缩短并运行提示后再切换。');
  }
  ({model,report:trainingMetadata} = entry);
  modelType = type;
  $('mode').value = model.trainedMode ?? 'dense';
  selectedEpoch = trainingMetadata.selectedEpoch;
  $('model-select').value = modelType;
  showModelInfo();
  validatePrompt();
  run({prompt:activePrompt});
}

function prepareCheckpoint(payload) {
  const {model:next,report} = loadCheckpoint(payload);
  next.trainedParameters = pathScale(next,next.trainedMode).parameters;
  return {model:next,report,initializationSeed:payload.initializationSeed,
    checkpointVersion:payload.schemaVersion,architecture:payload.architecture};
}

function useCustomCheckpoint(payload) {
  if ($('model-select').disabled) throw new Error('请等当前权重加载完成后重试。');
  const entry = prepareCheckpoint(payload);
  if (entry.model.tokens.encode(activePrompt).length > CONFIG.context - 2) {
    throw new RangeError('当前提示在自训词表下太长。请缩短并运行提示后重试。');
  }
  if (!modelLibrary.has('custom')) $('model-select').add(new Option('Tiny · 本机自训','custom'));
  modelLibrary.set('custom',entry);
  $('model-status').hidden = true;
  stage = 'attention';
  activateModel('custom',entry);
  ui.visual.tabIndex = -1;
  ui.visual.focus();
}

async function changeModel(nextType) {
  const picker = $('model-select');
  if (picker.disabled || nextType === modelType) return;
  stop();
  picker.disabled = true;
  const status = $('model-status');
  status.hidden = false;
  status.textContent = '正在载入模型权重…';
  try {
    if (!modelLibrary.has(nextType)) {
      const payload = await fetchJSON('./dense-checkpoint.json');
      modelLibrary.set(nextType,prepareCheckpoint(payload));
    }
    activateModel(nextType,modelLibrary.get(nextType));
    status.hidden = true;
  } catch (error) {
    status.textContent = error instanceof RangeError ? error.message : '权重加载失败。请确认本地服务已更新后重试。';
    if (!(error instanceof RangeError)) console.error(error);
  } finally {
    picker.value = modelType;
    picker.disabled = false;
  }
}
$('model-select').addEventListener('change',(event) => void changeModel(event.target.value));

try {
  const {chars, output, metadata} = await fetchJSON('./readout.json');
  model = createModel(chars,output);
  trainingMetadata = metadata;
  modelLibrary.set('readout',{model,report:trainingMetadata});
  showModelInfo();
  validatePrompt();
  run();
  $('model-select').disabled = false;
  $('export-experiment').disabled = false;
} catch (error) {
  ui.visual.textContent = '教学权重加载失败。请通过 pnpm start 启动后刷新页面。';
  ui.visual.setAttribute('aria-busy','false');
  $('run').disabled = true;
  console.error(error);
}
