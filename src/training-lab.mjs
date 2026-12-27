import {FFN_DEFAULTS, JOB_DEFAULTS, JOB_LIMITS, TOKENIZER_DEFAULTS} from './training-job.mjs';
import {BPE_LIMITS, MERGE_START} from './bpe.mjs';
import {paintTraining} from './training-report.mjs';
import {routingLegend, routingPanel} from './routing-view.mjs';

const DEMO = [
  'The sky is blue.','The sky is clear.','The sun is warm.','The sea is blue.',
  'The moon shines at night.','The river flows to the sea.','The cat sleeps by the window.','The bird sings in the tree.',
  '天空是蓝色的。','天空中有白云。','太阳从东方升起。','河水流向大海。',
  '小猫喜欢喝牛奶。','小鸟在树上唱歌。','小狗喜欢跑。','月亮在夜晚发光。'
].join('\n');
const SCIENCE = [
  'The class measures light.','The class measures heat.','The class records data.','The lab has a prism.',
  'A prism bends light.','A lamp gives off light.','A plant needs light.','A seed needs water.',
  'The class plants a seed.','The library has a map.','The club maps stars.','The club builds a model.',
  '教室里有一盆植物。','学生记录光照。','学生测量水温。','棱镜改变光的方向。','校园里有图书馆。','科学社观测星星。'
].join('\n');

const phaseLabels = {update:'反向传播与参数更新',train:'评估训练损失',validation:'评估验证损失'};
const statusLabels = {idle:'待开始',starting:'正在检查语料',running:'训练中',pausing:'正在暂停',paused:'已暂停',
  resuming:'正在继续',stopping:'正在停止',stopped:'已停止',completed:'已完成',failed:'训练未完成'};
const locked = new Set(['starting','running','pausing','paused','resuming','stopping']);
const fixed = (number) => number.toFixed(3);

export function downloadJSON(text, filename) {
  const url = URL.createObjectURL(new Blob([text],{type:'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url),30000);
}

function numberField(name,label,min,max,step=1) {
  return `<label>${label}<input name="${name}" type="number" min="${min}" max="${max}" step="${step}" required></label>`;
}

function layout() {
  return `<div class="visual-heading"><h2><span class="stage-tag">实验</span>训练实验室</h2><span class="local"><b></b>Worker · 本机 CPU</span></div>
  <div class="visual-body lab-grid" data-lab>
    <form class="lab-form" id="lab-form">
      <div class="section-line"><h3>自定义语料</h3><div class="controls"><button type="button" data-train="demo">教学样例</button><button type="button" data-train="science">校园科学样例</button></div></div>
      <label class="sr-only" for="lab-corpus">自定义语料，每行一句</label>
      <textarea id="lab-corpus" maxlength="${JOB_LIMITS.characters}" rows="8" placeholder="每行输入一句话" spellcheck="false" required></textarea>
      <p class="caption" id="lab-corpus-count"></p>
      <div class="lab-settings">${numberField('seed','初始化 / 划分种子',0,4294967295)}${numberField('learningRate','学习率',0.0001,JOB_LIMITS.learningRate,0.0001)}${numberField('epochs','训练轮次',1,JOB_LIMITS.epochs)}${numberField('batchSize','每批句数',1,JOB_LIMITS.batch)}${numberField('validationPercent','验证比例 %',10,40)}</div>
      <div class="lab-settings"><label>分词方式<select name="tokenizerKind"><option value="characters">字符回退</option><option value="byte-bpe">Byte-level BPE</option></select></label>
      <div id="lab-bpe-options" class="lab-settings" hidden>${numberField('bpeMerges','BPE 合并轮数',0,BPE_LIMITS.merges)}${numberField('bpeBudget','BPE 词表预算',MERGE_START,MERGE_START+BPE_LIMITS.merges)}${numberField('bpeMinFrequency','BPE 最小频次',1,BPE_LIMITS.minFrequency)}</div></div>
      <p id="lab-bpe-note" class="caption" hidden>BPE 合并表仅用训练集拟合。验证文本使用同一合并表编码。</p>
      <div class="lab-settings"><label>前馈架构<select name="mode"><option value="dense">Dense FFN</option><option value="moe">Top-2 MoE</option></select></label>
      <div id="lab-aux-setting" hidden>${numberField('auxWeight','负载均衡系数 λ',0,0.5,0.01)}</div></div>
      <p id="lab-moe-note" class="caption" hidden>每层有三个专家，每个词元只执行两个。训练目标为交叉熵 + λ × 负载均衡项，保存轮次以验证交叉熵为准。</p>
      <div class="lab-buttons"><button class="primary" id="lab-start" type="submit">▶ 开始训练</button><button type="button" data-train="pause" id="lab-pause">暂停</button><button type="button" data-train="stop" id="lab-stop">停止</button></div>
      <details id="lab-split" hidden><summary>查看本次训练 / 验证划分</summary><div class="lab-split"><div><h3>训练</h3><pre id="lab-train-lines"></pre></div><div><h3>验证</h3><pre id="lab-validation-lines"></pre></div></div></details>
    </form>
    <div class="lab-results">
      <div class="section-line"><h3>训练进度</h3><span class="stage-tag" id="lab-state" data-state="idle">待开始</span></div>
      <progress id="lab-progress" value="0" max="1" aria-label="训练进度"></progress>
      <p id="lab-progress-text" class="caption">配置语料后开始训练</p>
      <p id="lab-error" role="alert" hidden></p>
      <div class="lab-metrics" id="lab-metrics"></div>
      <div class="lab-handoff"><label>权重检查点<select id="lab-checkpoint" disabled><option value="best">验证最优训练轮次</option></select></label><button class="primary" type="button" data-train="use" id="lab-use" disabled>在推理实验台使用</button><button type="button" data-train="save" id="lab-save" disabled>下载权重</button></div>
      <p id="lab-note" class="caption" role="status" hidden></p>
      <div class="train-chart lab-chart"><div class="section-line"><h3>交叉熵</h3><div class="train-legend"><span>训练</span><span>验证</span><span>验证最优</span></div></div>
        <canvas id="lab-chart" width="960" height="345" role="img" aria-label="训练和验证交叉熵曲线" hidden></canvas>
        <div id="lab-chart-empty" class="lab-chart-empty">完成首轮评估后显示曲线</div>
        <div class="inspector" id="lab-loss" hidden></div>
      </div>
      <section id="lab-routing" class="lab-routing" hidden><div class="section-line"><h3>逐层专家分配</h3><label class="caption">数据集 <select id="lab-routing-split"><option value="validation">验证</option><option value="train">训练</option></select></label></div>
      <p id="lab-routing-loss" class="caption"></p><div id="lab-routing-stats"></div><p class="caption">${routingLegend}</p>
      <details><summary>辅助损失如何影响路由？</summary><p class="caption">每层计算 3 × Σ fᵢpᵢ，f 是 Top-2 分配槽位的份额，p 是全量路由概率的均值，然后对层取平均。Top-2 分配视作固定，梯度通过全量 Softmax，鼓励把部分概率转给使用率较低的专家。</p></details></section>
      <div class="lab-file"><label for="lab-import">载入本机权重文件</label><input id="lab-import" type="file" accept=".json,application/json"></div>
      <p class="caption">训练损失继续下降、验证损失回升时，模型可能在记忆语料。检查点只包含已完成的训练轮次。</p>
    </div>
  </div>`;
}

export function createTrainingLab(onUse) {
  let root;
  let worker;
  let state = 'idle';
  let corpus = DEMO;
  let settings = {...JOB_DEFAULTS,...TOKENIZER_DEFAULTS,...FFN_DEFAULTS};
  let jobSettings = settings;
  let history = [];
  let report,scale,split,progress;
  let chosen = 'best';
  let routingSplit = 'validation';
  let failure = '';
  let note = '';
  let requesting = false;
  const find = (id) => root?.querySelector(`#${id}`);
  const mounted = () => Boolean(find('lab-form'));
  const best = () => history.slice(1).reduce((winner,point) => !winner || point.validation < winner.validation ? point : winner,null);

  function refreshForm() {
    find('lab-corpus').value = corpus;
    for (const [key,value] of Object.entries(settings)) find('lab-form').elements[key].value = value;
    countCorpus();
  }

  function countCorpus() {
    const count = new Set(corpus.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)).size;
    find('lab-corpus-count').textContent = `${count} 条不同句子 · ${corpus.length} / ${JOB_LIMITS.characters} 字符 · 每行一句`;
  }

  function showSplit() {
    if (!mounted()) return;
    find('lab-split').hidden = !split;
    if (split) {
      find('lab-train-lines').textContent = split.train.join('\n');
      find('lab-validation-lines').textContent = split.validation.join('\n');
    }
  }

  function draw() {
    if (!mounted()) return;
    const busy = locked.has(state);
    const current = history.at(-1);
    const saved = best();
    find('lab-state').textContent = statusLabels[state];
    find('lab-state').dataset.state = state;
    for (const input of find('lab-form').querySelectorAll('input,textarea,select,[data-train="demo"],[data-train="science"]')) input.disabled = busy;
    const bpe = settings.tokenizerKind === 'byte-bpe';
    find('lab-bpe-options').hidden = !bpe;
    find('lab-bpe-note').hidden = !bpe;
    for (const field of find('lab-bpe-options').querySelectorAll('input')) field.disabled = busy || !bpe;
    const moe = settings.mode === 'moe';
    find('lab-aux-setting').hidden = !moe;
    find('lab-moe-note').hidden = !moe;
    find('lab-form').elements.auxWeight.disabled = busy || !moe;
    find('lab-start').disabled = busy;
    const toggle = find('lab-pause');
    toggle.disabled = !['running','paused'].includes(state);
    toggle.textContent = state === 'paused' ? '继续' : '暂停';
    find('lab-stop').disabled = !['running','paused'].includes(state);
    find('lab-error').hidden = !failure;
    find('lab-error').textContent = failure;
    find('lab-use').disabled = !saved || requesting;
    find('lab-save').disabled = !saved || requesting;
    find('lab-import').disabled = requesting;
    find('lab-note').hidden = !note;
    find('lab-note').textContent = note;
    const select = find('lab-checkpoint');
    select.disabled = !saved || requesting;
    if (select.options.length !== Math.max(1,history.length)) {
      const label = saved ? `验证最优 · 第 ${saved.epoch} 轮` : '验证最优训练轮次';
      select.replaceChildren(new Option(label,'best'),...history.slice(1).map(({epoch,validation}) => new Option(`第 ${epoch} 轮 · 验证 ${fixed(validation)}`,String(epoch))));
      select.value = chosen;
    }
    const metadata = report ? [
      [`${report.trainSentences} / ${report.validationSentences}`,'训练 / 验证句'],
      [scale.vocabulary,'词表'],[scale.trainedParameters.toLocaleString('en-US'),'训练参数'],
      ...(report.mode === 'moe' ? [[scale.activeParameters.toLocaleString('en-US'),'单词元激活参数']] : []),
      [current ? fixed(current.train) : '—','训练损失'],[current ? fixed(current.validation) : '—','验证损失']
    ] : [];
    find('lab-metrics').innerHTML = metadata.map(([value,label]) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`).join('');
    const bar = find('lab-progress');
    let description = '配置语料后开始训练';
    let value = 0;
    if (progress) {
      const phases = progress.epoch ? ['update','train','validation'] : ['train','validation'];
      const fraction = (phases.indexOf(progress.phase)+progress.completed/progress.total)/phases.length;
      value = (progress.epoch+fraction)/(jobSettings.epochs+1);
      description = `第 ${progress.epoch} / ${jobSettings.epochs} 轮 · ${phaseLabels[progress.phase]} · ${progress.completed}/${progress.total} 句`;
    }
    if (current) value = Math.max(value,(current.epoch+1)/(jobSettings.epochs+1));
    if (state === 'completed') { value=1; description=`已完成 ${jobSettings.epochs} 轮训练`; }
    if (state === 'stopped') description = `停止于第 ${progress?.epoch ?? current?.epoch ?? 0} 轮，已完成的训练轮次可继续用于推理。`;
    bar.value = value;
    find('lab-progress-text').textContent = description;
    find('lab-chart').hidden = !current;
    find('lab-chart-empty').hidden = Boolean(current);
    find('lab-loss').hidden = !current;
    if (current) paintTraining(find('lab-chart'),find('lab-loss'),{history,selectedEpoch:saved?.epoch},
      chosen === 'best' ? current.epoch : Number(chosen),'验证最优');
    const point = chosen === 'best' ? current : history[Number(chosen)];
    const routing = point?.[`${routingSplit}Routing`];
    find('lab-routing').hidden = !routing;
    if (routing) {
      find('lab-routing-split').value = routingSplit;
      find('lab-routing-loss').textContent = `第 ${point.epoch} 轮 · 交叉熵 ${fixed(point[routingSplit])} · 辅助项 ${fixed(routing.aux)} · 加权辅助量 ${fixed(report.auxWeight*routing.aux)}`;
      find('lab-routing-stats').innerHTML = routingPanel(routing,undefined,point.trainingAssignments);
    }
  }

  function onMessage({data}) {
    switch (data.type) {
      case 'state': state = data.state; break;
      case 'ready': ({report,scale,split} = data); showSplit(); break;
      case 'epoch': history.push(data.point); break;
      case 'progress': progress = data; break;
      case 'error': failure = data.message; requesting = false; break;
      case 'checkpoint':
        requesting = false;
        try {
          if (data.purpose === 'save') {
            downloadJSON(JSON.stringify(data.payload)+'\n',`attnvista-checkpoint-epoch-${data.payload.report.selectedEpoch}.json`);
            note = '已交由浏览器保存本机权重。';
          } else onUse(data.payload);
        } catch (error) { failure = error.message; }
        break;
      default: return;
    }
    draw();
  }

  function start(event) {
    if (event.target.id !== 'lab-form') return;
    event.preventDefault();
    if (locked.has(state)) return;
    settings = Object.fromEntries(Object.keys(settings).map((key) => {
      const control = event.target.elements[key];
      return [key,control.tagName === 'SELECT' ? control.value : control.valueAsNumber];
    }));
    jobSettings = {...settings};
    worker?.terminate();
    history = [];
    report = scale = split = progress = undefined;
    chosen = 'best';
    failure = '';
    note = '';
    requesting = false;
    state = 'starting';
    showSplit();
    draw();
    try {
      const active = new Worker(new URL('./training-worker.mjs',import.meta.url),{type:'module',name:'attnvista-training'});
      worker = active;
      worker.addEventListener('message',(event) => { if (worker === active) onMessage(event); });
      worker.addEventListener('error',() => {
        if (worker !== active) return;
        state = 'failed';
        failure = '训练 Worker 无法启动。请刷新页面并使用本地服务重试。';
        requesting = false;
        draw();
      });
      worker.postMessage({action:'start',settings:jobSettings,text:corpus});
    } catch (error) {
      state = 'failed';
      failure = error.message;
      draw();
    }
  }

  function click(event) {
    const action = event.target.closest('[data-train]')?.dataset.train;
    if (!action) return;
    if (action === 'demo' || action === 'science') {
      corpus = action === 'science' ? SCIENCE : DEMO;
      refreshForm();
    } else if (action === 'pause' && ['running','paused'].includes(state)) {
      const resume = state === 'paused';
      state = resume ? 'resuming' : 'pausing';
      worker.postMessage({action:resume ? 'resume' : 'pause'});
    } else if (action === 'stop' && ['running','paused'].includes(state)) {
      state = 'stopping';
      worker.postMessage({action:'stop'});
    } else if (['use','save'].includes(action) && best() && !requesting) {
      requesting = true;
      failure = '';
      note = '';
      worker.postMessage({action:'checkpoint',purpose:action,epoch:chosen === 'best' ? best().epoch : Number(chosen)});
    }
    draw();
  }

  async function importWeights(file) {
    if (!file || requesting) return;
    failure = '';
    note = '';
    requesting = true;
    draw();
    try {
      if (file.size > 1600000) throw new RangeError('权重文件需小于 1.6 MB。');
      const checkpoint = JSON.parse(await file.text());
      onUse(checkpoint);
    } catch (error) {
      failure = error instanceof RangeError ? error.message : '无法加载权重。请选择 AttnVista 导出的兼容 JSON。';
    } finally {
      requesting = false;
      draw();
    }
  }

  function show(element) {
    if (!root) {
      root = element;
      root.addEventListener('submit',start);
      root.addEventListener('click',click);
      root.addEventListener('input',(event) => {
        if (event.target.id === 'lab-corpus') {
          corpus = event.target.value;
          countCorpus();
        } else if (event.target.form?.id === 'lab-form' && event.target.name) {
          settings[event.target.name] = event.target.value;
        }
      });
      root.addEventListener('change',(event) => {
        if (['mode','tokenizerKind'].includes(event.target.name) && event.target.form?.id === 'lab-form') {
          settings[event.target.name] = event.target.value;
          draw();
          return;
        }
        if (event.target.id === 'lab-routing-split') {
          routingSplit = event.target.value;
          draw();
          return;
        }
        if (event.target.id === 'lab-import') {
          const file = event.target.files[0];
          event.target.value = '';
          void importWeights(file);
          return;
        }
        if (event.target.id !== 'lab-checkpoint') return;
        chosen = event.target.value;
        draw();
      });
    }
    if (!mounted()) {
      root.innerHTML = layout();
      refreshForm();
      showSplit();
    }
    draw();
  }

  return {show};
}
