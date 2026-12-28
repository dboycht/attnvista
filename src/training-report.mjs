const fixed = (value) => value.toFixed(3);
const colors = {train:'#165d92', validation:'#5f4a96', selected:'#8c5611'};
const metric = (value,label) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`;

export function trainingMarkup(report, parameterCount, epoch = report?.selectedEpoch) {
  if (!report) {
    return '<div class="train-intro"><h3>查看真实训练记录</h3><p>切换到端到端权重，查看训练与验证集的交叉熵曲线。每个数据点均来自本地 CPU 训练。</p><button class="primary" type="button" data-action="load-dense">选择端到端权重</button></div>';
  }
  const best = report.history[report.selectedEpoch];
  const first = report.history[0];
  const moe = report.mode === 'moe';
  const name = moe ? 'Top-2 MoE Transformer' : 'Dense Transformer';
  return `<div class="train-report"><div class="train-overview"><div><h3>${name} · 端到端训练</h3><p>同一推理引擎执行训练和浏览器前向计算。验证集按整句划分，并用于选择保存轮次。</p></div><span class="stage-tag">当前使用此权重</span></div>
    <div class="stats-grid">${metric(parameterCount.toLocaleString('en-US'),'参与训练的参数')}${metric(`${report.trainSentences} / ${report.validationSentences}`,'训练 / 验证句子')}${metric(best.epoch,'保存轮次')}${metric(fixed(best.validation),'保存轮次验证损失')}</div>
    <div class="train-chart"><div class="section-line"><h3>下一词元交叉熵 <span class="caption">nats / 词元</span></h3><div class="train-legend"><span>训练</span><span>验证</span><span>保存轮次</span></div></div>
    <canvas id="training-chart" width="960" height="360" role="img" aria-label="训练和验证交叉熵随轮次变化，使用下方轮次滑杆查看精确值"></canvas>
    <label class="train-scrub">轮次<input id="training-epoch" type="range" min="0" max="${report.history.length-1}" value="${epoch}"></label>
    <div id="training-epoch-detail" class="inspector"></div></div>
    ${moe ? '<section class="lab-routing"><div class="section-line"><h3>验证集专家分配</h3><span class="caption" id="training-route-aux"></span></div><div id="training-route-detail"></div></section>' : ''}
    <details class="train-notes"><summary>查看训练设置</summary><p>训练 / 验证词元 ${report.trainTokens} / ${report.validationTokens}。批量 ${report.batchSize} 句，Adam 学习率 ${report.learningRate}，数据种子 ${report.shuffleSeed}。初始训练 / 验证损失 ${fixed(first.train)} / ${fixed(first.validation)}。</p><p>${moe ? '训练使用 RoPE 和 Top-2 MoE。注意力、路由器、被选专家、LayerNorm、Embedding 和输出层参与更新。Dense 路径使用初始化权重。' : '训练使用 RoPE 和 Dense FFN。Embedding、注意力投影、Dense FFN、LayerNorm 仿射参数与输出层参与更新。MoE 路由器和专家使用初始化权重。'}</p></details></div>`;
}

export function paintTraining(canvas, detail, report, epoch, selectedLabel = '已保存') {
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  const bounds = {left:52,right:width-24,top:22,bottom:height-41};
  const points = report.history;
  const maxY = Math.ceil(Math.max(...points.flatMap((point) => [point.train,point.validation])));
  const minY = Math.floor(Math.min(...points.flatMap((point) => [point.train,point.validation])));
  const x = (i) => bounds.left+i*(bounds.right-bounds.left)/Math.max(1,points.length-1);
  const y = (loss) => bounds.bottom-(loss-minY)*(bounds.bottom-bounds.top)/Math.max(1,maxY-minY);
  ctx.clearRect(0,0,width,height);
  ctx.font = '16px monospace';
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const loss = minY+i*(maxY-minY)/4;
    const level = y(loss);
    ctx.strokeStyle = '#d4dde5';
    ctx.beginPath();
    ctx.moveTo(bounds.left,level);
    ctx.lineTo(bounds.right,level);
    ctx.stroke();
    ctx.fillStyle = '#4c5b69';
    ctx.fillText(loss.toFixed(1),bounds.left-8,level+5);
  }
  ctx.textAlign = 'center';
  for (const tick of new Set([0,...[1,2,3,4].map((i) => Math.round(i*(points.length-1)/4))])) {
    ctx.fillText(String(tick),x(tick),height-14);
  }
  if (Number.isInteger(report.selectedEpoch)) {
    ctx.lineWidth = 2;
    ctx.setLineDash([5,4]);
    ctx.strokeStyle = colors.selected;
    ctx.beginPath(); ctx.moveTo(x(report.selectedEpoch),bounds.top); ctx.lineTo(x(report.selectedEpoch),bounds.bottom); ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const key of ['train','validation']) {
    ctx.beginPath();
    ctx.strokeStyle = colors[key];
    ctx.lineWidth = 3;
    points.forEach((point,i) => i ? ctx.lineTo(x(i),y(point[key])) : ctx.moveTo(x(i),y(point[key])));
    ctx.stroke();
    ctx.beginPath(); ctx.arc(x(epoch),y(points[epoch][key]),5,0,Math.PI*2);
    ctx.fillStyle = colors[key]; ctx.fill();
  }
  const point = points[epoch];
  detail.innerHTML = `<strong>第 ${epoch} 轮${epoch === report.selectedEpoch ? ` · ${selectedLabel}` : ''}</strong><span>训练 <b>${fixed(point.train)}</b></span><span>验证 <b>${fixed(point.validation)}</b></span>`;
  canvas.dataset.epoch = String(epoch);
  canvas.dataset.firstX = String(bounds.left/width);
  canvas.dataset.lastX = String(bounds.right/width);
}
