import {BENCHMARK_LIMITS,snapshotModel} from './benchmark.mjs';
import {downloadJSON} from './training-lab.mjs';

const labels = {idle:'就绪',starting:'锁定词元序列',running:'正在测量',pausing:'正在暂停',paused:'已暂停',resuming:'正在继续',done:'测量完成',cancelled:'已取消',failed:'测量中断'};
const busy = new Set(['starting','running','pausing','paused','resuming']);
const formatter = new Intl.NumberFormat('zh-CN');
const number = (value) => formatter.format(value);
const format = (value,digits=3) => value == null ? '—' : value.toFixed(digits);
const escape = (value) => String(value).replace(/[&<>"']/g,(char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const reasons = {eos:'遇到 EOS',context:'达到上下文上限',limit:'达到生成上限'};

function layout() {
  const field = (name,label,max) => `<label>${label}<input name="${name}" type="number" min="1" max="${max}" step="1" required></label>`;
  return `<div class="visual-heading"><h2><span class="stage-tag">实验</span>推理效率实验室</h2><span class="local"><b></b>本机 Worker</span></div><div class="visual-body bench-lab" data-bench-lab>
    <form id="bench-form" class="bpe-card"><div class="section-line"><h3>固定输入与工作负载</h3><span class="caption" id="bench-model"></span></div><label class="sr-only" for="bench-text">性能测试提示词</label><textarea id="bench-text" rows="2" maxlength="${BENCHMARK_LIMITS.text}"></textarea>
      <div class="bench-settings">${field('prefix','前缀词元上限，不含 BOS',BENCHMARK_LIMITS.prefix)}${field('generated','生成词元上限',BENCHMARK_LIMITS.generated)}${field('repeats','计时重复次数',BENCHMARK_LIMITS.repeats)}</div>
      <div class="bench-actions"><button class="primary" id="bench-start" type="submit">▶ 运行实测</button><button type="button" data-bench="pause" id="bench-pause">暂停</button><button type="button" data-bench="cancel" id="bench-cancel">取消</button><button type="button" data-bench="export" id="bench-export">导出 JSON</button><span class="stage-tag" id="bench-state">就绪</span></div>
      <progress id="bench-progress" value="0" max="1" aria-label="测量进度"></progress><p class="caption" id="bench-status"></p><p class="caption" id="bench-config"></p><p id="bench-error" role="alert" hidden></p>
    </form>
    <div id="bench-results" hidden>
      <div class="bench-summary" id="bench-summary"></div>
      <div class="bench-columns">
        <section class="bpe-card"><div class="section-line"><h3>Prefill → Decode 回放</h3><span id="bench-phase" class="stage-tag"></span></div>
          <div id="bench-workload" class="caption"></div><div class="bench-actions"><button type="button" data-bench="prev" aria-label="回放上一步">‹</button><button type="button" data-bench="play" id="bench-play">▶ 回放</button><button type="button" data-bench="next" aria-label="回放下一步">›</button><input id="bench-seek" type="range" min="0" value="0" aria-label="回放位置"></div>
          <div id="bench-tokens" class="bench-tokens"></div><div id="bench-paths"></div>
        </section>
        <section class="bpe-card bench-chart-card"><div class="section-line"><h3>随上下文增长</h3><label class="sr-only" for="bench-metric">曲线指标</label><select id="bench-metric"><option value="time">延迟中位数</option><option value="dots">注意力点积次数</option><option value="bytes">持久缓存字节</option></select></div>
          <div class="bench-key"><span>KV Cache</span><span>完整重算</span></div><canvas id="bench-chart" width="760" height="335" role="img" aria-label="两条推理路径随上下文长度变化的曲线"></canvas>
          <p class="caption" id="bench-chart-caption"></p>
        </section>
      </div>
      <section class="bpe-card"><div class="section-line"><h3>逐步数据</h3><span class="caption" id="bench-table-label"></span></div><div class="compare-table" id="bench-table"></div></section>
    </div>
    <details class="compare-guide"><summary>计时与缓存字节怎么算</summary><p>Worker 先用固定种子确定后续词元，再让两条路径回放同一序列。Prefill 包含 BOS 和实际前缀，产生第一个续写词元。后续 Decode 每次输入前一个续写词元。每路热身两轮，重复时交替测量先后。计时用 performance.now，只覆盖模型前向，包含当前 JS 实现的分配及读出开销。</p><p>首轮完整重算和缓存均从空状态开始。之后完整重算每步重建前缀，缓存路径只处理一个新词元。点积次数按所有层及所有头计。缓存字节仅估算跨步保留的 K/V 数值，每个元素按 Float64 的 8 字节计。完整重算也会临时生成 K/V，图中的 0 表示跨步保留为 0。</p><p>结果属于当前浏览器和教学小模型。JIT、垃圾回收、计时器精度及后台任务会带来波动。绘图、采样、Worker 消息与 Logit 对照均在计时区间外。</p></details>
  </div>`;
}

function plot(canvas, points, metric, selected) {
  const ctx = canvas.getContext('2d');
  const {width,height} = canvas;
  const band = {left:74,right:width-28,top:20,bottom:height-40};
  const data = points.map((point) => {
    if (metric === 'time') return [point.cached?.median,point.full?.median];
    if (metric === 'dots') return [point.cost.cachedDots,point.cost.fullDots];
    return [point.cost.kvBytes/1024,0];
  });
  ctx.clearRect(0,0,width,height);
  ctx.font = '15px monospace';
  if (!data.some(([value]) => Number.isFinite(value))) {
    ctx.fillStyle = '#4c5b69';
    ctx.textAlign = 'center';
    ctx.fillText('等待计时样本',width/2,height/2);
    return;
  }
  const ceiling = metric === 'time' ? Math.max(.005,...points.flatMap(({cached,full}) => [cached.p75,full.p75])) : Math.max(1,...data.flat());
  const x = (i) => points.length === 1 ? (band.left+band.right)/2 : band.left+(band.right-band.left)*i/(points.length-1);
  const y = (value) => band.bottom - (band.bottom-band.top)*value/ceiling;
  ctx.textAlign = 'right';
  for (let i=0;i<=4;i++) {
    const value = ceiling*i/4;
    ctx.beginPath(); ctx.moveTo(band.left,y(value)); ctx.lineTo(band.right,y(value));
    ctx.strokeStyle = '#d4dde5'; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = '#4c5b69';
    ctx.fillText(metric === 'time' ? format(value,2) : number(Math.round(value)),band.left-7,y(value)+4);
  }
  ctx.textAlign = 'center';
  points.forEach(({length},i) => { if (points.length < 7 || i%2 === 0 || i === points.length-1) ctx.fillText(String(length),x(i),height-14); });
  ctx.beginPath(); ctx.moveTo(x(selected),band.top); ctx.lineTo(x(selected),band.bottom);
  ctx.strokeStyle = '#6a858b'; ctx.setLineDash([3,4]); ctx.stroke(); ctx.setLineDash([]);
  ['#165d92','#5f4a96'].forEach((color,path) => {
    if (metric === 'time' && points.length > 1) {
      const key = path ? 'full' : 'cached';
      ctx.beginPath();
      points.forEach((point,i) => i ? ctx.lineTo(x(i),y(point[key].p75)) : ctx.moveTo(x(i),y(point[key].p75)));
      for (let i = points.length-1; i >= 0; i--) ctx.lineTo(x(i),y(points[i][key].p25));
      ctx.closePath();
      ctx.fillStyle = `${color}30`;
      ctx.fill();
    }
    ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 3;
    data.forEach((entry,i) => i ? ctx.lineTo(x(i),y(entry[path])) : ctx.moveTo(x(i),y(entry[path])));
    ctx.stroke();
    ctx.fillStyle = color;
    data.forEach((entry,i) => { ctx.beginPath(); ctx.arc(x(i),y(entry[path]),i === selected ? 5 : 3,0,Math.PI*2); ctx.fill(); });
  });
}

const metricCard = (value,label) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`;
const time = (value) => value == null ? '—' : `${format(value.median)} ms`;
const spread = (value) => value == null ? '—' : `${format(value.p25)}–${format(value.p75)}`;

export function createBenchmarkLab() {
  let root, context, worker, playback, frozen, plan, result, progress, failure;
  let state = 'idle';
  let text;
  let settings = {prefix:24,generated:8,repeats:7};
  let cursor = 0;
  let metric = 'time';
  const get = (id) => root?.querySelector(`#${id}`);
  const mounted = () => Boolean(get('bench-form'));

  function drawControls() {
    if (!mounted()) return;
    get('bench-model').textContent = `当前模型 · ${context.title}`;
    const active = busy.has(state);
    get('bench-start').disabled = active;
    get('bench-pause').disabled = !['running','paused'].includes(state);
    get('bench-pause').textContent = state === 'paused' ? '继续' : '暂停';
    get('bench-cancel').disabled = !active;
    get('bench-export').disabled = !result;
    for (const input of get('bench-form').querySelectorAll('input,textarea')) input.disabled = active;
    get('bench-state').textContent = labels[state];
    get('bench-state').dataset.state = state;
    get('bench-progress').value = result ? 1 : progress ? progress.complete/progress.total : 0;
    get('bench-status').textContent = state === 'cancelled' ? '已中止本轮测量，未生成完整计时报告。' : result ?
      `已完成 ${result.warmups} 轮热身和 ${result.repeats} 轮计时 · ${frozen.title}` : progress ?
        `${progress.warming ? '热身' : '测量'} · ${progress.complete} / ${progress.total} 组成对运行` : '使用当前模型和采样设置锁定一条续写序列。';
    const config = frozen?.config.settings ?? context.settings;
    const options = [config.mode === 'moe' ? 'Top-2 MoE' : 'Dense FFN', {rope:'RoPE',absolute:'绝对位置',none:'无位置编码'}[config.position],
      config.strategy === 'greedy' ? 'Greedy' : `采样种子 ${config.seed}`];
    if (config.ablation) options.push(`消融 L${config.ablation.layer+1} / H${config.ablation.head+1}`);
    get('bench-config').textContent = `${frozen ? '本轮设置' : '待运行设置'} · ${options.join(' · ')}`;
    get('bench-error').hidden = !failure;
    get('bench-error').textContent = failure ?? '';
  }

  function drawStep() {
    if (!mounted() || !plan) return;
    const steps = result?.points ?? plan.points;
    const point = steps[cursor];
    get('bench-phase').textContent = `${point.phase === 'prefill' ? 'Prefill' : 'Decode'} · ${cursor+1}/${steps.length}`;
    get('bench-seek').max = steps.length-1;
    get('bench-seek').value = cursor;
    get('bench-play').disabled = steps.length < 2;
    const ids = [...plan.prefixIds,...steps.slice(0,cursor).map(({token}) => token)];
    get('bench-tokens').innerHTML = ids.map((id,index) => `<span title="位置 ${index} · ID ${id}" data-new="${point.phase === 'prefill' || index === ids.length-1}">${escape(frozen.model.tokens.label(id))}<small>#${id}</small></span>`).join('');
    get('bench-paths').innerHTML = `<div class="bench-path"><b>KV Cache</b><span>${point.cost.cachedPositions} 个位置 · ${number(point.cost.cachedDots)} 次点积</span><strong>${time(point.cached)}</strong></div><div class="bench-path"><b>完整重算</b><span>${point.cost.fullPositions} 个位置 · ${number(point.cost.fullDots)} 次点积</span><strong>${time(point.full)}</strong></div><p class="caption">本步预测 ${escape(point.label)}［ID ${point.token}］ · K/V 理论 ${format(point.cost.kvBytes/1024,2)} KiB${point.maxDelta == null ? '' : ` · 最大 Logit 差 ${point.maxDelta.toExponential(2)}`}</p>`;
    plot(get('bench-chart'),steps,metric,cursor);
    get('bench-chart-caption').textContent = metric === 'time' ? '横轴为上下文词元数，纵轴为每步毫秒。折线为中位数，阴影为 P25–P75。' : metric === 'dots' ?
      '横轴为上下文词元数，纵轴为该步所有层、所有头实际执行的注意力点积次数。' : '横轴为上下文词元数，纵轴为该步跨步保留的 K/V 理论 KiB。';
  }

  function drawResults() {
    if (!mounted()) return;
    get('bench-results').hidden = !plan;
    if (!plan) return;
    get('bench-metric').value = metric;
    get('bench-workload').textContent = `前缀 ${plan.prefixIds.length} 词元（含 BOS），原输入 ${plan.available} 词元 · ${reasons[plan.reason]} · ${frozen.title}`;
    const ratio = result?.cached.decode?.median > 0 && result.full.decode?.median > 0 ? result.full.decode.median/result.cached.decode.median : null;
    get('bench-summary').innerHTML = metricCard(time(result?.cached.prefill),'KV Cache Prefill 中位数')+
      metricCard(time(result?.full.prefill),'完整重算 Prefill 中位数')+
      metricCard(result ? `${format(result.cached.tokensPerSecond,0)} / ${format(result.full.tokensPerSecond,0)}` : '—','Decode 词元/s · 缓存 / 重算')+
      metricCard(ratio == null ? '—' : `${format(ratio,2)}×`,'本次 Decode 重算 / 缓存')+
      metricCard(result ? result.maxDelta.toExponential(2) : '—','最大 Logit 差');
    get('bench-table-label').textContent = result ? '实测列为 P25–P75，单位 ms' : '计划已锁定，计时尚未完成';
    get('bench-table').innerHTML = `<table><thead><tr><th scope="col">阶段</th><th scope="col">上下文</th><th scope="col">缓存点积</th><th scope="col">重算点积</th><th scope="col">缓存 ms</th><th scope="col">重算 ms</th><th scope="col">Logit 差</th></tr></thead><tbody>${(result?.points ?? plan.points).map((point,i) => `<tr><th scope="row">${i ? `Decode ${i}` : 'Prefill'}</th><td>${point.length}</td><td>${number(point.cost.cachedDots)}</td><td>${number(point.cost.fullDots)}</td><td>${spread(point.cached)}</td><td>${spread(point.full)}</td><td>${point.maxDelta == null ? '—' : point.maxDelta.toExponential(2)}</td></tr>`).join('')}</tbody></table>`;
    if (result && !result.maxDelta) get('bench-table-label').textContent += ' · 全部 Logits 完全一致';
    else if (result) get('bench-table-label').textContent += result.maxDelta <= 1e-10 ? ' · Logits 在容差内一致' : ' · Logits 差异超过容差';
    drawStep();
  }

  function stopPlayback() {
    clearInterval(playback);
    playback = undefined;
    if (mounted()) get('bench-play').textContent = '▶ 回放';
  }

  function seek(next) {
    if (!plan) return;
    cursor = Math.max(0,Math.min(plan.points.length-1,next));
    drawStep();
  }

  function finish(next,error) {
    worker?.terminate();
    worker = undefined;
    state = next;
    failure = error;
    drawControls();
  }

  function start(event) {
    if (event.target.id !== 'bench-form') return;
    event.preventDefault();
    if (busy.has(state)) return;
    settings = Object.fromEntries(Object.keys(settings).map((name) => [name,event.target.elements[name].valueAsNumber]));
    frozen = {...context,config:{...settings,text,settings:context.settings}};
    plan = result = progress = failure = undefined;
    cursor = 0;
    stopPlayback();
    state = 'starting';
    drawControls(); drawResults();
    try {
      const active = new Worker(new URL('./benchmark-worker.mjs',import.meta.url),{type:'module',name:'attnvista-benchmark'});
      worker = active;
      worker.addEventListener('message',({data}) => {
        if (worker !== active) return;
        if (data.type === 'plan') { plan = data.plan; state = 'running'; drawResults(); }
        else if (data.type === 'progress') progress = data;
        else if (data.type === 'paused') state = 'paused';
        else if (data.type === 'resumed') state = 'running';
        else if (data.type === 'result') { result = data.result; finish('done'); drawResults(); }
        else if (data.type === 'error') finish('failed',data.message);
        drawControls();
      });
      worker.addEventListener('error',() => { if (worker === active) finish('failed','基准 Worker 无法启动。请检查本地服务。'); });
      active.postMessage({action:'start',model:snapshotModel(frozen.model),config:frozen.config});
    } catch (error) { finish('failed',error.message); }
  }

  function click(event) {
    const action = event.target.closest('[data-bench]')?.dataset.bench;
    if (action === 'pause' && (state === 'running' || state === 'paused')) {
      const next = state === 'paused' ? 'resume' : 'pause';
      state = next === 'resume' ? 'resuming' : 'pausing';
      worker.postMessage({action:next});
      drawControls();
    } else if (action === 'cancel' && busy.has(state)) finish('cancelled');
    else if (action === 'export' && result) downloadJSON(JSON.stringify({schemaVersion:1,model:frozen.title,config:frozen.config,result},null,2)+'\n','attnvista-inference-benchmark.json');
    else if (action === 'prev' || action === 'next') { stopPlayback(); seek(cursor+(action === 'next' ? 1 : -1)); }
    else if (action === 'play' && plan.points.length > 1) {
      if (playback) { stopPlayback(); return; }
      if (cursor === plan.points.length-1) seek(0);
      get('bench-play').textContent = 'Ⅱ 暂停回放';
      playback = setInterval(() => { seek(cursor+1); if (cursor === plan.points.length-1) stopPlayback(); },620);
    }
  }

  function show(element, nextContext) {
    context = nextContext;
    if (!root) {
      root = element;
      text = context.prompt;
      root.addEventListener('submit',start);
      root.addEventListener('click',click);
      root.addEventListener('input',({target}) => {
        if (target.id === 'bench-text') text = target.value;
        if (target.id === 'bench-seek') { stopPlayback(); seek(+target.value); }
        if (target.form?.id === 'bench-form' && target.name) settings[target.name] = target.value;
      });
      root.addEventListener('change',({target}) => { if (target.id === 'bench-metric') { metric = target.value; drawStep(); } });
    }
    if (!mounted()) {
      root.innerHTML = layout();
      get('bench-text').value = text;
      for (const [name,value] of Object.entries(settings)) get('bench-form').elements[name].value = value;
    }
    drawControls(); drawResults();
  }
  return {show,stopPlayback};
}
