import {readRecord,MAX_RECORD_BYTES} from './record.mjs';

const get = id => document.getElementById('record-'+id);
const dialog = get('dialog');
const file = get('file');
const pct = x => (100*x).toFixed(3)+'%';
const config = s => `${s.mode} · ${s.position} · ${s.strategy} · T ${s.temperature} · k ${s.topK} · p ${s.topP}`+
  (s.ablation ? ` · 消融 L${s.ablation.layer+1} H${s.ablation.head+1}` : '');
function add(parent,tag,text,style) {
  const node = document.createElement(tag);
  if (style) node.className = style;
  if (text!==undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function render(r) {
  const root = document.createDocumentFragment();
  const {model:m,current:c,timeline:t,prefixTokens:p} = r;
  const seed = m.weights.initializationSeed ?? m.weights.backboneSeed;
  add(root,'h3',`${m.name} · ${m.variant} · ${t.stage} · 第 ${t.step} / ${t.totalSteps} 步`);
  add(root,'p',`${m.weights.backbone} · 初始化种子 ${seed} · 词表 ${m.vocabularySize}`,'caption');
  add(root,'p',config(r.settings)+` · 采样种子 ${r.settings.seed} · KV ${r.settings.cache?'开':'关'}`,'caption');
  add(root,'p',r.prompt || '∅','output-text');
  add(root,'h3','已记录前缀 · 点击词元查看该位置的注意力');
  const tokens = add(root,'div',undefined,'tokens');
  const chart = add(root,'div',undefined,'record-chart');
  const traces = [['主实验',c.trace]];
  if (t.stage==='compare') {
    const {result,settings} = r.comparison;
    traces.push(['A',result.a.trace],['B',result.b.trace]);
    add(root,'h3',`A/B · 共享种子 ${settings.seed} · 总变差 ${pct(result.totalVariation)} · 最大 |Δ Logit| ${result.maxLogitDelta.toFixed(5)}`);
    add(root,'p','A · '+config(settings.a),'caption');
    add(root,'p','B · '+config(settings.b),'caption');
  }
  if (t.stage==='quant') {
    const q=r.quantization;
    add(root,'h3',`INT${q.bits} · ${q.packedBytes} B · ${q.ratio.toFixed(3)}× · 总变差 ${pct(q.prediction.totalVariation)} · 最大 |Δ Logit| ${q.prediction.maxDelta.toFixed(5)}`);
  }
  const delta = t.stage==='quant' ? r.quantization.prediction.rows : t.stage==='compare' ? r.comparison.result.rows : null;
  if (delta) {
    const rows = delta.filter(x=>x.id!==0).sort((a,b)=>Math.abs(b.probabilityDelta)-Math.abs(a.probabilityDelta)).slice(0,5);
    add(root,'p','概率变化最大的候选 · '+(t.stage==='quant'?'还原 − 原始':'B − A'),'caption');
    add(root,'div',rows.map(x=>`#${x.id}  ${(100*x.probabilityDelta).toFixed(3)} 个百分点`).join('   '),'record-data');
  }
  add(root,'h3',`主实验 · 选中 ID ${c.choice.id} · 前五个候选`);
  const grid = add(root,'div',undefined,'record-grid');
  for (const row of c.ranked.slice(0,5)) {
    const item = add(grid,'div',undefined,'metric');
    add(item,'span','#'+row.id);
    add(item,'strong',pct(row.probability));
    add(item,'span','Logit '+row.logit.toFixed(4));
  }
  function inspect(i) {
    Array.from(tokens.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
    chart.replaceChildren();
    for (const [name,trace] of traces) {
      const group = add(chart,'div');
      add(group,'h3',name+' · 查询 '+i);
      trace.layers.forEach((layer,l)=>layer.rows[i].attention.forEach(({weights},h)=>{
        const row = add(group,'div',undefined,'record-heat');
        add(row,'span',`L${l+1} H${h+1}`);
        weights.forEach((w,j)=>{
          const cell = add(row,'i');
          cell.style.opacity = String(0.07+0.93*Math.sqrt(w));
          cell.title = `键 ${j} · ${p[j].label} · ${pct(w)}`;
        });
      }));
    }
  }
  p.forEach(({id,label},i)=>{
    const button = add(tokens,'button',label,'token');
    add(button,'small',i+' · '+id);
    button.onclick = ()=>inspect(i);
  });
  inspect(p.length-1);
  return root;
}

let request = 0;
get('open').onclick = ()=>dialog.showModal();
get('close').onclick = ()=>dialog.close();
dialog.onclose = ()=>{
  request++;
  get('result').replaceChildren();
  get('status').textContent = '';
  file.value = '';
};
file.onchange = async ()=>{
  const selected = file.files[0];
  if (!selected) return;
  const id = ++request;
  const status = get('status');
  status.dataset.state = 'loading';
  status.textContent = '正在本地校验…';
  try {
    const record = await readRecord(selected);
    if (id!==request) return;
    get('result').replaceChildren(render(record));
    status.dataset.state = 'ready';
    status.textContent = '已读取 · '+selected.name;
  } catch {
    if (id!==request) return;
    status.dataset.state = 'error';
    status.textContent = (selected.size>MAX_RECORD_BYTES ? '文件超过 16 MiB。' : '无法读取，请选择有效的实验 JSON。')+' 原有内容保持不变。';
  }
};
