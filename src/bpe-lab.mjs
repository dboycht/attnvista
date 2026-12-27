import {BPE_LIMITS, MERGE_START, createBpeTokenizer, rankPairs, trainBpe} from './bpe.mjs';
import {tokenizer, vocabulary} from './model.mjs';

const CORPUS = 'the sun shines\nthe sky is blue\nthe sea is blue\n天空是蓝色的\n天空中有白云\n蓝色的天空 ☀️\n天空和大海 🌊\n大海和天空 🌊';
const defaults = {merges:32,budget:290,minFrequency:2};
const reasonLabels = {budget:'达到词表预算',merges:'达到合并轮数上限',frequency:'没有达到最小频次的字节对',pairs:'没有可合并的字节对'};
const encoder = new TextEncoder();
const escape = (value) => String(value).replace(/[&<>"']/g,(c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pageSize = 10;

function input(name,label,min,max) {
  return `<label>${label}<input name="${name}" type="number" min="${min}" max="${max}" step="1" required></label>`;
}

function layout() {
  return `<div class="visual-heading"><h2><span class="stage-tag">实验</span>Byte-level BPE 分词</h2><span class="local"><b></b>本地字节合并</span></div>
  <div class="visual-body bpe-lab" data-bpe-lab>
    <div class="bpe-columns">
      <form id="bpe-form" class="bpe-card">
        <div class="section-line"><h3>训练语料</h3><button data-bpe="demo" type="button">使用教学样例</button></div>
        <label for="bpe-corpus" class="sr-only">BPE 训练语料</label><textarea id="bpe-corpus" rows="5" maxlength="${BPE_LIMITS.bytes}" required></textarea>
        <div class="bpe-settings">${input('merges','最多合并轮数',0,BPE_LIMITS.merges)}${input('budget','词表预算，含 BOS / EOS',MERGE_START,MERGE_START+BPE_LIMITS.merges)}${input('minFrequency','最小相邻频次',1,BPE_LIMITS.minFrequency)}</div>
        <div class="bpe-form-footer"><p class="caption" id="bpe-corpus-count"></p><button class="primary" type="submit">计算合并轨迹</button></div>
        <p id="bpe-error" role="alert" hidden></p>
      </form>
      <section class="bpe-card bpe-round" aria-label="合并时间轴">
        <div class="section-line"><h3>合并时间轴</h3><span class="stage-tag" id="bpe-round-label"></span></div>
        <div class="bpe-controls"><button data-bpe="reset" type="button" title="回到第 0 轮">↺</button><button data-bpe="previous" id="bpe-previous" type="button">上一步</button><button data-bpe="play" id="bpe-play" class="primary" type="button">▶ 播放</button><button data-bpe="next" id="bpe-next" type="button">下一步</button><label class="sr-only" for="bpe-seek">合并轮次</label><input id="bpe-seek" type="range" min="0" value="0"><label class="sr-only" for="bpe-speed">合并播放速度</label><select id="bpe-speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></div>
        <div class="bpe-metrics" id="bpe-metrics"></div><div id="bpe-event" class="bpe-event" aria-live="polite"></div>
        <p class="caption">依频次排序。并列时先比左 ID，再比右 ID，取较小者。同轮从左向右替换互不重叠的实例，空格可合并，换行处断开。</p>
      </section>
    </div>
    <div class="bpe-columns">
      <section class="bpe-card" aria-label="相邻字节对频率">
        <div class="section-line"><h3>相邻对频率</h3><span id="bpe-pair-count" class="caption"></span></div>
        <div class="bpe-table" id="bpe-pairs"></div><div class="bpe-pages"><button data-bpe="page-prev" type="button">上一页</button><span id="bpe-page" class="caption"></span><button data-bpe="page-next" type="button">下一页</button></div>
      </section>
      <section class="bpe-card" aria-label="语料与词表增量">
        <div class="section-line"><h3>本轮语料</h3><label class="caption" for="bpe-line">查看行 <select id="bpe-line"></select></label></div>
        <div class="bpe-tokens" id="bpe-line-tokens"></div><div id="bpe-token-info" class="inspector" aria-live="polite"></div>
        <div class="section-line subsection"><h3>词表增量</h3><span class="caption">最近合并的词元</span></div><div id="bpe-vocab" class="bpe-tokens"></div>
      </section>
    </div>
    <section class="bpe-card bpe-preview"><div class="section-line"><h3>编码与解码预览</h3><span class="caption">使用时间轴当前轮次的合并表</span></div>
    <label class="sr-only" for="bpe-preview">要分词的文字</label><textarea id="bpe-preview" rows="2" maxlength="${BPE_LIMITS.preview}"></textarea><div id="bpe-preview-result"></div><div id="bpe-preview-token-info" class="inspector"></div>
    <details><summary>UTF-8 片段与字符回退</summary><p>单个 BPE 词元可能只包含某个字符的一部分字节，或从一个字符中间跨到下一字符。这样的词元只显示十六进制。解码时先拼接全部字节，再按 UTF-8 解码。字符回退列使用从当前训练语料构建的字符词表，其余字符用 UTF-8 字节表示。计数不加 BOS 或 EOS。</p></details></section>
  </div>`;
}

const metric = (value,label) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`;
const paint = ({label,hex}) => `<span class="bpe-glyph" title="${escape(hex)}">${escape(label)}</span>`;

export function createBpeLab() {
  let root, timer, result, activeTokenizer, comparison;
  let corpus = CORPUS;
  let preview = 'the sky is blue · 蓝色的天空 🌊';
  let settings = {...defaults};
  let step = 0;
  let speed = 1;
  let line = 0;
  let page = 0;
  let inspected;
  let pair;
  let dirty = false;
  let failure = '';
  const get = (id) => root.querySelector(`#${id}`);
  const mounted = () => Boolean(root?.querySelector('[data-bpe-lab]'));
  const frame = () => result.frames[step];

  function readForm() {
    get('bpe-corpus').value = corpus;
    get('bpe-preview').value = preview;
    get('bpe-speed').value = speed;
    for (const [key,value] of Object.entries(settings)) get('bpe-form').elements[key].value = value;
  }

  function configure() {
    stop();
    try {
      result = trainBpe(corpus,settings);
      comparison = tokenizer(vocabulary(result.lines));
      line = 0;
      failure = '';
      dirty = false;
      move(0);
      return;
    } catch (error) {
      failure = error.message;
    }
    draw();
  }

  function move(value) {
    if (!result) return;
    step = Math.max(0,Math.min(result.rules.length,value));
    page = 0;
    inspected = frame().applied?.id;
    pair = result.frames[step+1]?.applied ?? null;
    activeTokenizer = createBpeTokenizer(result.rules.slice(0,step));
    draw();
  }

  function stop() {
    if (timer) clearInterval(timer);
    timer = undefined;
    if (mounted()) get('bpe-play').textContent = '▶ 播放';
  }

  function play() {
    if (!result?.rules.length || dirty) return;
    if (step === result.rules.length) move(0);
    timer = setInterval(() => {
      move(step+1);
      if (step === result.rules.length) stop();
    },950/speed);
    get('bpe-play').textContent = 'Ⅱ 暂停';
  }

  function tokenButton(id, marked = false, fresh = false) {
    const token = activeTokenizer.describe(id);
    return `<button type="button" data-bpe="token" data-id="${id}" class="bpe-token${marked ? ' bpe-match' : ''}${fresh ? ' bpe-new' : ''}" aria-pressed="${inspected === id}">${paint(token)}<small>#${id}</small></button>`;
  }

  function drawPairs() {
    const rows = rankPairs(frame().sequences,result.vocabulary);
    const top = result.frames[step+1]?.applied;
    const pages = Math.max(1,Math.ceil(rows.length/pageSize));
    page = Math.max(0,Math.min(page,pages-1));
    get('bpe-pair-count').textContent = `${rows.length} 种 · 频次降序`;
    get('bpe-page').textContent = `${page+1} / ${pages}`;
    root.querySelector('[data-bpe="page-prev"]').disabled = page === 0;
    root.querySelector('[data-bpe="page-next"]').disabled = page === pages-1;
    get('bpe-pairs').innerHTML = rows.length ? `<table><thead><tr><th scope="col">左词元</th><th scope="col">右词元</th><th scope="col">频次</th><th scope="col">选择</th></tr></thead><tbody>${rows.slice(page*pageSize,(page+1)*pageSize).map(({left,right,count,eligible}) => {
      const picked = pair?.left === left && pair.right === right;
      const next = top?.left === left && top.right === right;
      return `<tr class="${picked ? 'bpe-pair-active' : ''}"><td>${paint(activeTokenizer.describe(left))} <small>#${left}</small></td><td>${paint(activeTokenizer.describe(right))} <small>#${right}</small></td><td>${count}</td><td><button type="button" data-bpe="pair" data-left="${left}" data-right="${right}" aria-pressed="${picked}">${next ? '下一对' : eligible ? '定位' : '超长 · 定位'}</button></td></tr>`;
    }).join('')}</tbody></table>` : '<p class="caption">本轮没有相邻字节对。</p>';
  }

  function drawLine() {
    const ids = frame().sequences[line];
    const marks = new Set();
    if (pair) ids.forEach((id,i) => {
      if (id === pair.left && ids[i+1] === pair.right) marks.add(i).add(i+1);
    });
    get('bpe-line-tokens').innerHTML = ids.length ? ids.slice(0,100).map((id,i) => tokenButton(id,marks.has(i),id === frame().applied?.id)).join('') +
      (ids.length > 100 ? `<span class="caption">另有 ${ids.length-100} 个词元</span>` : '') : '<p class="caption">空行</p>';
    get('bpe-vocab').innerHTML = step ? result.frames.slice(Math.max(1,step-7),step+1).map(({applied}) => tokenButton(applied.id)).join('') : '<p class="caption">256 个字节词元和 BOS、EOS</p>';
  }

  function drawInfo() {
    const panels = [get('bpe-token-info'),get('bpe-preview-token-info')];
    if (inspected === undefined) {
      for (const panel of panels) panel.textContent = '点击任意词元查看 ID 和原始字节。';
      return;
    }
    const {label,hex,text,bytes} = activeTokenizer.describe(inspected);
    for (const panel of panels) panel.innerHTML = `<strong>#${inspected} · ${escape(label)}</strong><span>${bytes.length} 字节 <b>${escape(hex)}</b></span><span>${text === null ? 'UTF-8 片段，不单独渲染' : '可独立按 UTF-8 解码'}</span>`;
  }

  function drawPreview() {
    const target = get('bpe-preview-result');
    const byteCount = encoder.encode(preview).length;
    if (byteCount > BPE_LIMITS.preview) {
      target.textContent = '预览最多 1,600 个 UTF-8 字节。';
      return;
    }
    const ids = activeTokenizer.encode(preview);
    const previous = comparison.encode(preview);
    const decoded = activeTokenizer.decode(ids);
    target.innerHTML = `<div class="bpe-metrics">${metric(byteCount,'原始 UTF-8 字节')}${metric(previous.length,'字符回退词元')}${metric(ids.length,'BPE 词元')}${metric(decoded === preview ? '一致' : '已规范化','解码往返')}</div>
      <div class="bpe-tokens" aria-label="BPE 词元">${ids.slice(0,100).map((id) => tokenButton(id)).join('')}${ids.length>100 ? `<span class="caption">另有 ${ids.length-100} 个词元</span>` : ''}</div>
      <div class="bpe-columns bpe-decode"><div><h3>字符回退 ID</h3><p class="output-text">${previous.slice(0,80).map((id) => `${escape(comparison.label(id))} #${id}`).join(' · ')}${previous.length>80 ? ' …' : ''}</p></div><div><h3>拼接字节后解码</h3><p class="output-text">${escape(decoded)}</p></div></div>`;
  }

  function draw() {
    if (!mounted()) return;
    get('bpe-error').hidden = !failure;
    get('bpe-error').textContent = failure;
    get('bpe-corpus-count').textContent = `${encoder.encode(corpus).length} / ${BPE_LIMITS.bytes} 字节 · ${dirty ? '编辑待应用' : '每行单独计频'}`;
    if (!result) return;
    get('bpe-round-label').textContent = `${step} / ${result.rules.length}`;
    get('bpe-previous').disabled = !step || dirty;
    get('bpe-next').disabled = step === result.rules.length || dirty;
    get('bpe-play').disabled = !result.rules.length || dirty;
    get('bpe-seek').disabled = !result.rules.length || dirty;
    get('bpe-seek').max = result.rules.length;
    get('bpe-seek').value = step;
    get('bpe-seek').setAttribute('aria-valuetext',`第 ${step} 轮，共 ${result.rules.length} 轮`);
    const {applied,sequences} = frame();
    get('bpe-metrics').innerHTML = metric(activeTokenizer.size,'当前词表项')+metric(sequences.reduce((sum,ids) => sum+ids.length,0),'语料词元，按行计')+metric(applied?.replacements ?? 0,'本轮实际替换');
    get('bpe-event').innerHTML = applied ? `<span class="caption">第 ${step} 轮 · 频次 ${applied.count}</span><div class="bpe-transition" aria-label="合并结果">${paint(activeTokenizer.describe(applied.left))}<b>+</b>${paint(activeTokenizer.describe(applied.right))}<b>→</b>${tokenButton(applied.id,false,true)}</div>` : '<p>第 0 轮，每个 UTF-8 字节是独立词元。</p>';
    if (step === result.rules.length) get('bpe-event').insertAdjacentHTML('beforeend',`<p class="caption">${reasonLabels[result.reason]}</p>`);
    const linePicker = get('bpe-line');
    linePicker.replaceChildren(...result.lines.map((_,i) => new Option(String(i+1),String(i))));
    linePicker.value = line;
    drawPairs();
    drawLine();
    drawInfo();
    drawPreview();
  }

  function click(event) {
    const button = event.target.closest('button[data-bpe]');
    if (!button) return;
    const action = button.dataset.bpe;
    if (action === 'demo') { corpus = CORPUS; settings = {...defaults}; readForm(); configure(); return; }
    if (action === 'play') { if (timer) stop(); else play(); return; }
    stop();
    if (action === 'previous') move(step-1);
    else if (action === 'next') move(step+1);
    else if (action === 'reset') move(0);
    else if (action === 'page-prev' || action === 'page-next') { page += action === 'page-prev' ? -1 : 1; drawPairs(); }
    else if (action === 'pair') {
      pair = {left:+button.dataset.left,right:+button.dataset.right};
      const found = frame().sequences.findIndex((ids) => ids.some((id,i) => id === pair.left && ids[i+1] === pair.right));
      if (found >= 0) line = found;
      get('bpe-line').value = line;
      drawPairs(); drawLine();
    } else if (action === 'token') {
      inspected = +button.dataset.id;
      root.querySelectorAll('[data-bpe="token"]').forEach((node) => node.setAttribute('aria-pressed',String(+node.dataset.id === inspected)));
      drawInfo();
    }
  }

  function show(element) {
    if (!root) {
      root = element;
      root.addEventListener('click',click);
      root.addEventListener('submit',(event) => {
        if (event.target.id !== 'bpe-form') return;
        event.preventDefault();
        settings = Object.fromEntries(Object.keys(defaults).map((key) => [key,event.target.elements[key].valueAsNumber]));
        configure();
      });
      root.addEventListener('input',(event) => {
        const target = event.target;
        if (target.id === 'bpe-seek') { stop(); move(+target.value); }
        if (target.id === 'bpe-preview') { preview = target.value; if (result) drawPreview(); }
        if (target.id === 'bpe-corpus' || target.form?.id === 'bpe-form') {
          if (target.id === 'bpe-corpus') corpus = target.value;
          else settings[target.name] = target.value;
          dirty = true;
          stop();
          get('bpe-corpus-count').textContent = `${encoder.encode(corpus).length} / ${BPE_LIMITS.bytes} 字节 · 编辑待应用`;
          for (const id of ['bpe-play','bpe-previous','bpe-next','bpe-seek']) get(id).disabled = true;
        }
      });
      root.addEventListener('change',(event) => {
        if (event.target.id === 'bpe-line') { line = +event.target.value; drawLine(); }
        if (event.target.id === 'bpe-speed') { speed = +event.target.value; if (timer) { stop(); play(); } }
      });
    }
    if (!mounted()) {
      root.innerHTML = layout();
      readForm();
      if (!result) configure(); else draw();
    }
  }

  return {show,stop};
}
