const pct = (ratio) => `${(ratio*100).toFixed(1)}%`;

export function routingPanel({layers}, focusLayer, trainingAssignments) {
  const untouched = trainingAssignments?.flatMap((counts,layer) =>
    counts.flatMap((count,expert) => count ? [] : [`L${layer+1} / E${expert+1}`])) ?? [];
  return `<div class="route-grid">${layers.map(({tokens,counts,gateShare},layer) =>
    `<section class="route-card" data-layer="${layer+1}" data-active="${layer === focusLayer}"><div class="section-line"><h3>第 ${layer+1} 层</h3><span class="caption">${tokens} 个词元 · ${counts.reduce((sum,n) => sum+n,0)} 次选中</span></div>
    <p class="caption route-labels">词元覆盖率 · 门控份额</p>
    ${counts.map((count,expert) => `<div class="route-row" data-expert="${expert+1}"><span title="${trainingAssignments ? `训练批累计命中 ${trainingAssignments[layer][expert]} 次` : `专家 ${expert+1}`}">E${expert+1}</span><div class="route-meter" role="meter" aria-label="E${expert+1} 词元覆盖率" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${(count/tokens*100).toFixed(1)}"><i style="width:${pct(count/tokens)}"></i></div><span>${count} 次 · ${pct(count/tokens)}</span><span title="门控份额">${pct(gateShare[expert])}</span></div>`).join('')}</section>`).join('')}</div>` +
    (untouched.length ? `<p class="caption route-status">训练批未命中的专家仍为初始化权重：${untouched.join('、')}。</p>` : '');
}

export const routingLegend = '覆盖率为专家被选中的词元占比。每个词元选两个专家，所以合计 200%。门控份额按门控权重求和，合计 100%。';
