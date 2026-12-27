import {compareConfigurations, CONFIG} from './model.mjs';
import {pathStatus} from './checkpoint.mjs';

const escape = (value) => String(value).replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const format = (value, decimals = 3) => value.toFixed(decimals);
const signed = (value, decimals = 3) => `${value > 0 ? '+' : ''}${format(value, decimals)}`;
const percent = (value) => `${format(value * 100, 1)}%`;
const range = (count) => Array.from({length: count}, (_, index) => index);
const options = (pairs) => pairs.map(([value, label]) => `<option value="${value}">${label}</option>`).join('');
const select = (name, label, pairs) => `<label>${label}<select name="${name}">${options(pairs)}</select></label>`;
const keys = ['position','mode','ablation','strategy','temperature','topK','topP'];
const headChoices = range(CONFIG.layers).flatMap((layer) => range(CONFIG.heads).map((head) =>
  [`${layer}:${head}`, `L${layer+1} · H${head+1}`]));
const defaults = {strategy:'sample', temperature:0.8, topK:12, topP:0.92, position:'rope', mode:'dense', ablation:''};

function controls(side) {
  return `<fieldset class="compare-config ${side.toLowerCase()}"><legend><b>${side}</b> ${side === 'A' ? '基准配置' : '对照配置'}</legend><div class="compare-settings">
    ${select('position','位置编码',[['rope','RoPE'],['absolute','绝对位置'],['none','关闭']])}
    ${select('mode','前馈网络',[['dense','Dense FFN'],['moe','Top-2 MoE']])}
    ${select('ablation','消融注意力头',[['','关闭'],...headChoices])}
    ${select('strategy','采样方式',[['sample','随机采样'],['greedy','Greedy']])}
    <label>Temperature<input name="temperature" type="number" min="0.1" max="2" step="0.05"></label>
    <label>Top-k<input name="topK" type="number" min="0" max="40" step="1"></label>
    <label>Top-p<input name="topP" type="number" min="0.1" max="1" step="0.01"></label>
  </div></fieldset>`;
}

function initMarkup(root) {
  root.innerHTML = `<div class="visual-heading"><h2><span class="stage-tag">实验</span>A/B 对比实验室</h2><span class="caption">共享前缀 · 共享随机数</span></div>
    <div class="visual-body compare-lab"><div class="compare-context"><div><h3>本步共同前缀</h3><div data-pair-output="prefix" class="output-text"></div></div>
    <div class="compare-actions"><label>共享种子<input data-pair="seed" type="number" min="0" max="4294967295" step="1"></label><button type="button" data-pair="main">当前参数填入 A</button><button type="button" data-pair="copy">复制 A → B</button><button type="button" data-pair="swap">交换 A/B</button></div></div>
    <div class="compare-columns">${controls('A')}${controls('B')}</div><div class="compare-columns route-compare" data-pair-output="paths"></div>
    <div class="compare-metrics" data-pair-output="metrics" aria-live="polite"></div>
    <div class="section-line compare-heading"><h3>注意力矩阵</h3><div class="compare-selectors">
    <label>层 <select data-pair="layer">${options(range(CONFIG.layers).map((i) => [i, `L${i+1}`]))}</select></label>
    <label>头 <select data-pair="head">${options(range(CONFIG.heads).map((i) => [i, `H${i+1}`]))}</select></label></div></div>
    <div class="compare-columns" data-pair-output="matrix"></div><div class="inspector" data-pair-output="cell" aria-live="polite"></div>
    <div class="section-line compare-heading"><h3>词表差异</h3><div class="compare-selectors"><label>词元排序 <select data-pair="sort">${options([['prob','入选和高概率'],['delta','概率差最大'],['logit','Logit 差最大']])}</select></label></div></div>
    <div class="compare-table" data-pair-output="table"></div>
    <details class="compare-guide"><summary>如何解读这些差异</summary><p>上下步使用主时间轴当前生成步的实际前缀。两侧共享同一权重、词元序列和随机抽样值，各自只预测一个词元，方便在相同上下文下比较结果。改采样设置会改变过滤后的概率。更换位置编码、前馈路径或屏蔽注意力头会影响前向计算。被消融的头仍显示合并前计算的权重，其输出在进入残差流前置零。</p><p>Δ 表示 B − A。总变差是全词表上绝对概率差之和的一半。0 表示两个分布相同，100% 表示两个分布的候选没有重合。Top-k 为 0 时跳过候选数量限制。</p></details></div>`;
}

function readNumber(control, fallback) {
  const value = Number.isFinite(control.valueAsNumber) ? control.valueAsNumber : fallback;
  return Math.max(+control.min, Math.min(+control.max, value));
}

function config(form) {
  const get = (name) => form.querySelector(`[name="${name}"]`);
  const ablation = get('ablation').value;
  const [layer, head] = ablation.split(':').map(Number);
  return {position:get('position').value, mode:get('mode').value, ablation:ablation ? {layer,head} : null,
    strategy:get('strategy').value, temperature:readNumber(get('temperature'), defaults.temperature),
    topK:Math.trunc(readNumber(get('topK'),defaults.topK)), topP:readNumber(get('topP'),defaults.topP)};
}

function chart(side, entry, layer, head, selected, tokens, context) {
  const {ids} = entry.trace;
  const rows = entry.trace.layers[layer].rows;
  const ablated = context.ablation?.layer === layer && context.ablation?.head === head;
  const rowSum = rows[selected[0]].attention[head].weights.reduce((sum, value) => sum + value, 0);
  const axis = (id,index) => `<span class="axis" title="位置 ${index}">${escape(tokens.label(id))}</span>`;
  const headers = '<span class="axis">Q↓ K→</span>'+ids.map(axis).join('');
  const cells = rows.map((row,i) => axis(ids[i],i)+ids.map((_,j) => {
    const weight = row.attention[head].weights[j] ?? 0;
    const brightness = Math.sqrt(weight);
    const active = selected[0] === i && selected[1] === j;
    const summary = j > i ? '屏蔽' : percent(weight);
    return `<button class="cell" type="button" data-pair="cell" data-coordinate="${i}:${j}" data-selected="${active}" aria-pressed="${active}" data-masked="${j>i}" aria-label="${side} · 查询 ${i} 到键 ${j} · ${summary}" style="--heat:${brightness};--cell-ink:${brightness>0.56 ? '#082a24' : '#d1eeea'}">${j>i ? '·' : format(weight,2)}</button>`;
  }).join('')).join('');
  return `<div class="chart compare-chart ${side.toLowerCase()}"><div class="section-line"><h3>${side} · Softmax 权重</h3><p data-pair-row-sum="${side}">行和 ${format(rowSum)}${ablated ? ' · 头输出已消融' : ''}</p></div><div class="matrix-scroll"><div class="matrix" style="--cells:${ids.length}">${headers}${cells}</div></div></div>`;
}

function table(result, tokens, sort) {
  const picked = new Set([result.a.choice.id, result.b.choice.id]);
  const score = ({id, logitDelta, probabilityDelta, probabilityA, probabilityB}) => {
    if (sort === 'delta') return Math.abs(probabilityDelta);
    if (sort === 'logit') return Math.abs(logitDelta);
    return (picked.has(id) ? 2 : 0) + Math.max(probabilityA,probabilityB);
  };
  const rows = [...result.rows].sort((a,b) => score(b)-score(a) || a.id-b.id).slice(0,8);
  const delta = (value, unit = 1) => `<td class="compare-delta" data-sign="${Math.sign(value)}">${signed(value*unit,unit === 1 ? 3 : 1)}</td>`;
  return `<table><thead><tr><th scope="col">词元</th><th scope="col">Logit A</th><th scope="col">Logit B</th><th scope="col">Δ Logit</th><th scope="col">概率 A</th><th scope="col">概率 B</th><th scope="col">Δ 百分点</th></tr></thead><tbody>${rows.map((row) => {
    const choice = `${row.id === result.a.choice.id ? 'A' : ''}${row.id === result.b.choice.id ? 'B' : ''}`;
    return `<tr><th scope="row">${escape(tokens.label(row.id))}${choice ? ` <span class="stage-tag">${choice}</span>` : ''}</th><td>${format(row.logitA)}</td><td>${format(row.logitB)}</td>${delta(row.logitDelta)}<td>${percent(row.probabilityA)}</td><td>${percent(row.probabilityB)}</td>${delta(row.probabilityDelta,100)}</tr>`;
  }).join('')}</tbody></table>`;
}

export function createComparison() {
  let root, model, ids, main, result;
  let selected = [0,0];
  const state = {A:{...defaults}, B:{...defaults,position:'absolute'}, seed:42, layer:0, head:0, sort:'prob'};
  const get = (name) => root.querySelector(`[data-pair="${name}"]`);
  const output = (name) => root.querySelector(`[data-pair-output="${name}"]`);
  const forms = () => [...root.querySelectorAll('.compare-config')];
  const read = (form) => Object.fromEntries(keys.map((key) => [key,form.querySelector(`[name="${key}"]`).value]));
  const write = (form, values) => {
    for (const key of keys) form.querySelector(`[name="${key}"]`).value = values[key];
  };

  function renderCell() {
    const [i,j] = selected;
    const [a,b] = [result.a,result.b].map(({trace}) => trace.layers[state.layer].rows[i].attention[state.head]);
    const weightA = a.weights[j] ?? 0;
    const weightB = b.weights[j] ?? 0;
    output('cell').innerHTML = `<strong>${escape(model.tokens.label(ids[i]))} [${i}] → ${escape(model.tokens.label(ids[j]))} [${j}]</strong><span>A <b>${percent(weightA)}</b></span><span>B <b>${percent(weightB)}</b></span><span>Δ <b>${signed((weightB-weightA)*100,1)} 个百分点</b></span>${j>i ? '<span>因果屏蔽</span>' : ''}`;
    root.querySelectorAll('[data-coordinate]').forEach((button) => {
      const active = button.dataset.coordinate === selected.join(':');
      button.dataset.selected = active;
      button.setAttribute('aria-pressed',String(active));
    });
    [a,b].forEach((head,index) => {
      const tag = root.querySelector(`[data-pair-row-sum="${index ? 'B' : 'A'}"]`);
      const suffix = tag.textContent.includes('已消融') ? ' · 头输出已消融' : '';
      tag.textContent = `行和 ${format(head.weights.reduce((sum,value) => sum+value,0))}${suffix}`;
    });
  }

  function renderMatrices() {
    const [a,b] = forms().map(config);
    const target = output('matrix');
    const userScroll = [...target.querySelectorAll('.matrix-scroll')].map((node) => [node.scrollLeft,node.scrollTop]);
    target.innerHTML = chart('A',result.a,state.layer,state.head,selected,model.tokens,a)+chart('B',result.b,state.layer,state.head,selected,model.tokens,b);
    target.querySelectorAll('.matrix-scroll').forEach((node,i) => {
      if (userScroll[i]) node.scrollTo(...userScroll[i]);
    });
    renderCell();
  }

  function update() {
    const [a,b] = forms();
    for (const form of [a,b]) {
      const greedy = form.querySelector('[name="strategy"]').value === 'greedy';
      for (const name of ['temperature','topK','topP']) form.querySelector(`[name="${name}"]`).disabled = greedy;
    }
    const configs = [config(a),config(b)];
    output('paths').innerHTML = configs.map(({mode},i) => `<p class="caption" data-routed-path="${i ? 'B' : 'A'}">${i ? 'B' : 'A'} · ${pathStatus(model,mode)}</p>`).join('');
    result = compareConfigurations(model,ids,...configs,state.seed);
    const metric = (label,value) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`;
    output('metrics').innerHTML = metric('共同随机数',format(result.draw,5)) +
      metric('A 选中',escape(model.tokens.label(result.a.choice.id))) + metric('B 选中',escape(model.tokens.label(result.b.choice.id))) +
      metric('最大 |Δ Logit|',format(result.maxLogitDelta)) + metric('分布总变差',percent(result.totalVariation));
    renderMatrices();
    output('table').innerHTML = table(result,model.tokens,state.sort);
  }

  function handleInput(event) {
    if (!root.contains(event.target) || !output('prefix')) return;
    const target = event.target;
    if (target.tagName === 'SELECT' && event.type !== 'change') return;
    const action = target.dataset.pair;
    if (['layer','head','sort'].includes(action) && event.type === 'change') {
      state[action] = action === 'sort' ? target.value : Number(target.value);
      if (action === 'sort') output('table').innerHTML = table(result,model.tokens,state.sort);
      else renderMatrices();
      return;
    }
    if (action === 'seed') {
      if (target.value === '' && event.type === 'input') return;
      state.seed = Math.trunc(readNumber(target,42));
      if (event.type === 'change') target.value = state.seed;
      update();
      return;
    }
    const form = target.closest('.compare-config');
    if (!form || (target.value === '' && event.type === 'input')) return;
    if (target.type === 'number' && event.type === 'change') target.value = config(form)[target.name];
    state[form.classList.contains('a') ? 'A' : 'B'] = read(form);
    update();
  }

  function handleClick(event) {
    const button = event.target.closest('button[data-pair]');
    if (!button || !output('prefix')) return;
    const action = button.dataset.pair;
    if (action === 'cell') {
      selected = button.dataset.coordinate.split(':').map(Number);
      renderCell();
      return;
    }
    const [a,b] = forms();
    if (action === 'main') {
      const ablation = main.ablation ? `${main.ablation.layer}:${main.ablation.head}` : '';
      write(a,{...main,ablation});
    } else if (action === 'copy') write(b,read(a));
    else if (action === 'swap') {
      const saved = read(a);
      write(a,read(b));
      write(b,saved);
    }
    state.A = read(a);
    state.B = read(b);
    update();
  }

  function show(element, loadedModel, prefix, activeSettings) {
    if (!root) {
      root = element;
      root.addEventListener('input',handleInput);
      root.addEventListener('change',handleInput);
      root.addEventListener('click',handleClick);
      state.seed = activeSettings.seed;
    }
    if (model !== loadedModel && loadedModel.trainedMode) {
      state.A.mode = state.B.mode = loadedModel.trainedMode;
      if (output('prefix')) forms().forEach((form) => { form.querySelector('[name="mode"]').value = loadedModel.trainedMode; });
    }
    model = loadedModel;
    ids = prefix;
    main = activeSettings;
    if (!output('prefix')) {
      initMarkup(root);
      const [a,b] = forms();
      write(a,state.A);
      write(b,state.B);
      for (const key of ['seed','layer','head','sort']) get(key).value = state[key];
      selected = [ids.length-1,Math.min(2,ids.length-1)];
    }
    selected = selected.map((i) => Math.min(i,ids.length-1));
    const text = model.tokens.decode(ids);
    output('prefix').textContent = `BOS · ${text || '∅'} · ${ids.length} 个词元`;
    update();
  }
  function snapshot() {
    const [a,b] = forms().map(config);
    return {settings:{a,b,seed:state.seed}, selection:{layer:state.layer,head:state.head,query:selected[0],key:selected[1],sort:state.sort}, result};
  }
  return {show,snapshot};
}
