import {quantizePath, comparePrediction} from './quantization.mjs';
import {pathStatus} from './checkpoint.mjs';

const fmt = x => x.toLocaleString('en-US');
const pct = x => (100*x).toFixed(3)+'%';
const metric = (title,value) => `<div class="metric"><strong>${value}</strong><span>${title}</span></div>`;

export function createQuantLab(escape) {
  let root, model, ids, settings, packed, prediction;
  let bits = 4, tensor = 0, index = 0, sort = 'top';
  const get = id => root.querySelector('#quant-'+id);
  const label = id => escape(model.tokens.label(id));

  function inspect() {
    const t = packed.tensors[tensor];
    const {source,codes,scale,values,bytes} = t;
    const offset = 4 + Math.floor(index*bits/8);
    const binary = bytes[offset].toString(2).padStart(8,'0');
    const byte = Array.from(binary,(b,i) =>
      `<i class="${bits===8 || Math.floor(i/4)===1-index%2 ? 'lit' : ''}">${b}</i>`).join('');
    const position = t.columns ? `[${Math.floor(index/t.columns)}, ${index%t.columns}]` : `[${index}]`;
    get('position').textContent = position+' · #'+index;
    get('index').value = index;
    get('probe').innerHTML = `<div><small>① 原权重</small><b>${source[index].toFixed(6)}</b></div>
      <div><small>② 除以 scale 取整</small><b>${codes[index]}</b></div>
      <div><small>③ 字节 +${offset} · 0x${bytes[offset].toString(16).toUpperCase().padStart(2,'0')}</small><span class="quant-byte">${byte}</span></div>
      <div><small>④ 乘回 scale</small><b>${values[index].toFixed(6)}</b></div>`;
    get('error').textContent = `scale ${scale.toPrecision(6)} · 还原误差 ${(values[index]-source[index]).toExponential(3)} · 张量 ${fmt(bytes.length)} B`;
  }

  function selectTensor() {
    get('tensor').value = tensor;
    get('index').max = packed.tensors[tensor].count-1;
    index = Math.min(index,Number(get('index').max));
    inspect();
  }

  function chart() {
    const score = row => sort === 'logit' ? Math.abs(row.delta) :
      sort === 'delta' ? Math.abs(row.probabilityDelta) : Math.max(row.probability,row.restoredProbability);
    const rows = [...prediction.rows].sort((a,b) => score(b)-score(a) || a.id-b.id).slice(0,8);
    const peak = Math.max(...rows.flatMap(row => [row.probability,row.restoredProbability]));
    const pair = (x,y) => `<span>${x}<br>${y}</span>`;
    get('chart').innerHTML = `<div class="quant-row"><span>词元</span><span>概率对照</span><span>概率</span><span>Logit</span><span>Δ Logit</span></div>`+
      rows.map(r => `<div class="quant-row"><strong title="ID ${r.id}">${label(r.id)}</strong>
        <div class="quant-bars">${[r.probability,r.restoredProbability].map(p => `<i style="width:${peak ? 100*p/peak : 0}%"></i>`).join('')}</div>
        ${pair(pct(r.probability),pct(r.restoredProbability))}${pair(r.logit.toFixed(4),r.restoredLogit.toFixed(4))}
        <span>${r.delta>0?'+':''}${r.delta.toFixed(4)}</span></div>`).join('');
  }

  function refresh() {
    if (!packed || packed.stats.bits !== bits || packed.stats.mode !== settings.mode) {
      packed = quantizePath(model,settings.mode,bits);
    }
    prediction = comparePrediction(model,packed.model,ids,settings);
    const {stats:s,tensors} = packed;
    const [a,b] = prediction.top;
    root.innerHTML = `<div class="visual-heading"><h2><span class="stage-tag">实验</span>权重量化</h2>
      <div class="controls">${[8,4].map(n=>`<button type="button" data-bits="${n}" aria-pressed="${bits===n}">INT${n}</button>`).join('')}</div></div>
      <div class="visual-body quant-lab">
        <div class="section-line"><h3>同一前缀 · ${ids.length} 词元 · ${settings.mode==='moe'?'MoE':'Dense'}</h3><p>${pathStatus(model,settings.mode)}</p></div>
        <div class="output-text">BOS · ${escape(model.tokens.decode(ids)) || '∅'}</div>
        <div class="bench-summary">${metric('相对 FP32 存储',s.ratio.toFixed(3)+'×')+metric('打包后字节',fmt(s.packedBytes))+
          metric('权重均方根误差',s.weightRMSE.toPrecision(4))+metric('最大 |Δ Logit|',prediction.maxDelta.toFixed(5))+metric('分布总变差',pct(prediction.totalVariation))}</div>
        <div class="quant-size"><i style="width:${100/s.ratio}%"></i></div>
        <p class="caption">${fmt(s.count)} 个权重按 FP32 计 ${fmt(s.fp32Bytes)} B。INT${bits} 载荷 ${fmt(s.packedBytes-s.scaleBytes)} B + ${tensors.length} 个比例尺 ${s.scaleBytes} B。只计当前路径${s.mode==='moe'?'的路由器、全部专家及共享权重':''}，不含文件元数据。解量化后执行浮点推理，未使用低比特计算内核。</p>
        <section class="quant-card">
          <div class="section-line"><h3>拆开一个字节</h3><select id="quant-tensor" aria-label="权重张量">${tensors.map((t,i)=>`<option value="${i}">${t.name}</option>`).join('')}</select></div>
          <div class="bench-actions"><span id="quant-position"></span><input id="quant-index" aria-label="权重索引" type="range" min="0" step="1">
          <button data-shift="-1" aria-label="上一个权重">←</button><button data-shift="1" aria-label="下一个权重">→</button></div>
          <div id="quant-probe"></div><p class="caption" id="quant-error"></p>
          <p class="caption">每张量共用一个 scale，取最大绝对值 ÷ ${bits===4?7:127}，全零时取 1。${bits===4?'一个字节装两个补码，偶数索引在低四位。点箭头观察高亮切换。':'一个字节装一个有符号整数。'}切换张量仅改变观察位置。</p>
        </section>
        <section class="quant-card">
          <div class="section-line"><h3>下一词元 · 首选 ${label(a)} → ${label(b)}</h3>
          <select id="quant-sort" aria-label="预测排序"><option value="top">最高概率</option><option value="delta">最大概率差</option><option value="logit">最大 Logit 差</option></select></div>
          <div class="bench-key"><span>上行 · 原始浮点</span><span>下行 · INT${bits} 还原</span></div>
          <div id="quant-chart"></div>
          <p class="caption">条长按当前八行最大概率缩放。沿用时间轴前缀、位置编码、头消融与 FFN。概率排除 BOS，温度固定为 1，关闭采样过滤。总变差是所有候选绝对概率差之和的一半，越接近 0 表示分布越相似。Δ 为还原值减原值。</p>
        </section>
      </div>`;
    selectTensor();
    get('sort').value = sort;
    chart();
  }

  function show(element,loaded,prefix,options) {
    if (!root) {
      root = element;
      root.addEventListener('click',event => {
        const button = event.target.closest('button');
        if (button?.dataset.bits) {
          bits = Number(button.dataset.bits);
          refresh();
          root.querySelector('[aria-pressed=true][data-bits]').focus({preventScroll:true});
        } else if (button?.dataset.shift) {
          index = Math.max(0,Math.min(+get('index').max,index+Number(button.dataset.shift)));
          inspect();
        }
      });
      root.addEventListener('input',event => {
        if (event.target.id === 'quant-index') { index = +event.target.value; inspect(); }
      });
      root.addEventListener('change',event => {
        if (event.target.id === 'quant-tensor') { tensor = +event.target.value; index = 0; selectTensor(); }
        if (event.target.id === 'quant-sort') { sort = event.target.value; chart(); }
      });
    }
    if (loaded !== model || settings.mode !== options.mode) {
      packed = null;
      tensor = index = 0;
    }
    model = loaded;
    ids = prefix;
    settings = options;
    refresh();
  }
  const snapshot = () => ({...packed.stats,tensor:packed.tensors[tensor].name,index,
    scales:packed.tensors.map(({name,scale,count}) => ({name,scale,count})),
    probability:'T=1, exclude BOS, no filters',prediction});
  return {show,snapshot};
}
