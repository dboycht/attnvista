import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';

const browserPath = process.env.BROWSER_BIN;
assert.ok(browserPath, 'Set BROWSER_BIN to a Chromium-based browser executable');
const profile = new URL('../.tmp/browser/', import.meta.url);
const screenshots = new URL('../out/shots/', import.meta.url);
const downloads = new URL(`../.tmp/downloads-${process.pid}/`, import.meta.url);
await Promise.all([profile,screenshots,downloads].map((path) => mkdir(path,{recursive:true})));
const browser = spawn(browserPath, [
  '--headless=new', '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
  '--disable-extensions', '--disable-sync', '--remote-debugging-pipe',
  `--user-data-dir=${fileURLToPath(profile)}`, 'about:blank'
], {stdio:['ignore','ignore','ignore','pipe','pipe']});
const pending = new Map();
const errors = [];
let id = 0;
let buffer = '';
browser.stdio[4].setEncoding('utf8');
browser.stdio[4].on('data', (chunk) => {
  buffer += chunk;
  let end;
  while ((end = buffer.indexOf('\0')) >= 0) {
    const message = JSON.parse(buffer.slice(0,end));
    buffer = buffer.slice(end+1);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails.text);
    if (message.method === 'Log.entryAdded' && message.params.entry.level === 'error') errors.push(message.params.entry.text);
    const completion = pending.get(message.id);
    if (!completion) continue;
    pending.delete(message.id);
    clearTimeout(completion.timeout);
    if (message.error) completion.reject(new Error(message.error.message));
    else completion.resolve(message.result);
  }
});
browser.on('error', (error) => {
  for (const request of pending.values()) { clearTimeout(request.timeout); request.reject(error); }
  pending.clear();
});
function cdp(method, params = {}, sessionId) {
  const request = ++id;
  return new Promise((resolve,reject) => {
    const timeout = setTimeout(() => { pending.delete(request); reject(new Error(`Timed out: ${method}`)); }, 10000);
    pending.set(request,{resolve,reject,timeout});
    browser.stdio[3].write(JSON.stringify({id:request,method,params,sessionId})+'\0');
  });
}
try {
  const {targetId} = await cdp('Target.createTarget',{url:'about:blank'});
  const {sessionId} = await cdp('Target.attachToTarget',{targetId,flatten:true});
  const command = (method, params) => cdp(method,params,sessionId);
  const evaluate = async (expression) => {
    const result = await command('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text);
    return result.result.value;
  };
  const viewport = (width,height,mobile = false) => command('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile});
  const click = async (selector) => {
    const point = await evaluate(`(() => { const node = document.querySelector(${JSON.stringify(selector)}); if (!node) throw Error('Missing selector'); node.scrollIntoView({block:'nearest',inline:'nearest'}); const {x,y,width,height}=node.getBoundingClientRect(); return {x:x+width/2,y:y+height/2}; })()`);
    await command('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...point});
    await command('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...point});
  };
  const change = (selector,value,event = 'change') => evaluate(`(() => { const node=document.querySelector(${JSON.stringify(selector)}); node.value=${JSON.stringify(value)}; node.dispatchEvent(new Event(${JSON.stringify(event)},{bubbles:true})); })()`);
  const snap = async (filename) => {
    await delay(360);
    const {data} = await command('Page.captureScreenshot',{format:'png'});
    await writeFile(new URL(filename,screenshots),Buffer.from(data,'base64'));
  };
  const byStage = (stage) => `[data-stage="${stage}"]`;
  const text = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)})?.textContent ?? ''`);
  async function until(expression, message) {
    for (let attempts=0; attempts<120; attempts++) {
      if (await evaluate(expression)) return;
      await delay(50);
    }
    throw new Error(message);
  }
  async function download(filename, selector = '#export-experiment') {
    await click(selector);
    for (let attempts=0; attempts<50; attempts++) {
      try {
        return JSON.parse(await readFile(new URL(filename,downloads),'utf8'));
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
        await delay(100);
      }
    }
    throw new Error(`Download missing: ${filename}`);
  }
  await command('Page.enable');
  await command('Runtime.enable');
  await command('Log.enable');
  await cdp('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:fileURLToPath(downloads)});
  await viewport(1440, 960);
  await command('Page.navigate',{url:process.env.ATTNVISTA_URL ?? 'http://127.0.0.1:4173/'});
  for (let attempts=0; attempts<50; attempts++) {
    if (await evaluate('Boolean(document.querySelector(".matrix"))')) break;
    await delay(100);
  }
  assert.equal(await evaluate('document.title.startsWith("AttnVista")'), true);
  assert.equal(await evaluate('document.querySelectorAll(".matrix .cell").length'),121);
  const attentionExport = await download('attnvista-attention-step-1.json');
  assert.equal(attentionExport.schemaVersion,1);
  assert.equal(attentionExport.prompt,'The sky is');
  assert.equal(attentionExport.prefixTokens.length,11);
  assert.equal(attentionExport.timeline.stage,'attention');
  assert.equal(attentionExport.current.trace.logits.length,attentionExport.model.vocabularySize);
  assert.equal(attentionExport.current.trace.layers[0].rows[0].attention[0].weights[0],1);
  await snap('attention-1440x960.png');
  await click(byStage('architecture'));
  assert.equal(await evaluate('document.querySelectorAll(".arch-block").length'),2);
  await snap('architecture-1440x960.png');
  await click('[data-value="attention:1"]');
  assert.equal(await evaluate('document.querySelector(\'[data-action="layer"][aria-pressed="true"]\').dataset.value'),'1');
  await click('[data-action="head"][data-value="2"]');
  await click('[data-value="0:1"]');
  assert.equal(await evaluate('document.querySelector(".cell[data-selected=true]").dataset.masked'),'true');
  await click('[data-action="matrix"][data-value="scores"]');
  assert.equal(await text('.cell[data-selected=true]'),'\u00b7');
  await click(byStage('tokens'));
  assert.equal(await evaluate('document.querySelectorAll(".token").length'),11);
  await click(byStage('embedding'));
  assert.equal(await evaluate('document.querySelectorAll(".vector-cell").length'),24);
  await click(byStage('ffn'));
  assert.ok(await evaluate('document.querySelectorAll(".vector-cell").length') >= 100);
  await click(byStage('logits'));
  assert.equal(await evaluate('document.querySelectorAll(".bar-row").length'),12);
  await click(byStage('sampling'));
  const sampleBefore = await text('.inspector');
  await click('#settings-toggle');
  await change('#strategy','greedy');
  assert.notEqual(await text('.inspector'),sampleBefore);
  assert.equal(await evaluate('document.querySelector("#temperature").disabled'),true);
  await change('#strategy','sample');
  await change('#temperature','1.40','input');
  assert.equal(await text('#temperature-value'),'1.40');
  assert.notEqual(await text('.inspector'),sampleBefore);
  await change('#temperature','0.80','input');
  await change('#ablation','1:2');
  await click(byStage('logits'));
  assert.match(await text('.checks'),/Logit/);
  await change('#ablation','');
  await click('#settings-toggle');
  await click('#next');
  await click(byStage('cache'));
  assert.match(await text('.checks'),/0\.00e\+0/);
  assert.equal(await text('.metric strong'),'1');
  await snap('kv-cache-1440x960.png');
  await click('#settings-toggle');
  await click('#cache');
  assert.equal(await text('.metric strong'),'12');
  await click('#cache');
  await click('#settings-toggle');
  await click(byStage('moe'));
  await click('[data-action="enable-moe"]');
  assert.equal(await evaluate('document.querySelectorAll(".bar-row.picked").length'),2);
  await snap('moe-1440x960.png');
  await click(byStage('position'));
  assert.equal(await evaluate('document.querySelectorAll("canvas").length'),2);
  await click('[data-action="position"][data-value="absolute"]');
  assert.equal(await evaluate('document.querySelectorAll(".vector-cell").length'),72);
  await click('[data-action="position"][data-value="rope"]');
  await change('#play-mode','flow');
  assert.equal(await evaluate('document.querySelector("[aria-current=step]").dataset.stage'),'tokens');
  await click('#next');
  assert.equal(await evaluate('document.querySelector("[aria-current=step]").dataset.stage'),'embedding');
  await change('#speed','4');
  await click('#play');
  const speedStart = await evaluate('+document.querySelector("#seek").value');
  await delay(330);
  await click('#play');
  const pausedAt = await evaluate('+document.querySelector("#seek").value');
  assert.ok(pausedAt > speedStart);
  await delay(320);
  assert.equal(await evaluate('+document.querySelector("#seek").value'),pausedAt);
  await click('#restart');
  assert.equal(await evaluate('+document.querySelector("#seek").value'),0);
  await click('#play');
  await change('#play-mode','token');
  await change('#prompt','a'.repeat(47),'input');
  assert.equal(await evaluate('document.querySelector("#run").disabled'),true);
  await change('#prompt','Sky \ud83c\udf0c','input');
  await click('#run');
  await click(byStage('tokens'));
  assert.ok(await evaluate('Array.from(document.querySelectorAll(".token")).some(node=>node.textContent.startsWith("0xF0"))'));
  await click('.presets button');
  await click(byStage('attention'));
  await click('[data-action="matrix"][data-value="weights"]');
  await click(byStage('compare'));
  assert.equal(await evaluate('document.querySelectorAll(".compare-chart").length'),2);
  assert.ok(await evaluate('parseFloat(document.querySelectorAll(".compare-metrics strong")[3].textContent)>0'));
  await evaluate('window.scrollTo(0,0)');
  await snap('comparison-1440x960.png');
  await evaluate('document.querySelector(\'[data-pair-output="matrix"]\').scrollIntoView({block:"start"})');
  await snap('comparison-results-1440x960.png');
  await click('[data-pair="copy"]');
  const compareExport = await download('attnvista-compare-step-1.json');
  assert.equal(compareExport.timeline.stage,'compare');
  assert.equal(compareExport.comparison.settings.seed,42);
  assert.equal(compareExport.comparison.result.totalVariation,0);
  assert.deepEqual(compareExport.comparison.result.a.trace.ids,attentionExport.current.trace.ids);
  assert.deepEqual(compareExport.comparison.result.a.trace.logits,compareExport.comparison.result.b.trace.logits);
  assert.equal(await evaluate('document.querySelectorAll(".compare-metrics strong")[3].textContent'),'0.000');
  assert.equal(await evaluate('document.querySelectorAll(".compare-metrics strong")[4].textContent'),'0.0%');
  await change('.compare-config.b [name="strategy"]','greedy');
  assert.equal(await evaluate('document.querySelectorAll(".compare-metrics strong")[3].textContent'),'0.000');
  assert.ok(await evaluate('parseFloat(document.querySelectorAll(".compare-metrics strong")[4].textContent)>0'));
  await change('.compare-config.b [name="position"]','none');
  await change('.compare-config.b [name="ablation"]','0:1');
  await change('[data-pair="head"]','1');
  assert.match(await text('[data-pair-row-sum="B"]'),/\u5df2\u6d88\u878d/);
  await change('.compare-config.b [name="mode"]','moe');
  await change('[data-pair="seed"]','5');
  assert.notEqual(await evaluate('document.querySelector(".compare-metrics strong").textContent'),'0.25235');
  await click('.compare-chart.a [data-coordinate="0:1"]');
  assert.equal(await evaluate('document.querySelectorAll(\'[data-coordinate="0:1"][aria-pressed="true"]\').length'),2);
  await click('[data-pair="swap"]');
  assert.equal(await evaluate('document.querySelector(\'.compare-config.a [name="mode"]\').value'),'moe');
  await click('#next');
  assert.match(await text('[data-pair-output="prefix"]'),/12/);
  await click('#previous');
  await click(byStage('attention'));
  await viewport(390,844,true);
  await evaluate('window.scrollTo(0,0)');
  assert.equal(await evaluate('document.documentElement.scrollWidth'),390);
  await snap('attention-390x844.png');
  await click(byStage('compare'));
  await evaluate('window.scrollTo(0,0)');
  assert.equal(await evaluate('document.documentElement.scrollWidth'),390);
  await snap('comparison-390x844.png');
  await viewport(1440,960);
  await click(byStage('training'));
  assert.ok(await evaluate('Boolean(document.querySelector(\'[data-action="load-dense"]\'))'));
  await click('[data-action="load-dense"]');
  for (let attempts=0; attempts<50; attempts++) {
    if (await evaluate('Boolean(document.querySelector("#training-chart"))')) break;
    await delay(100);
  }
  assert.equal(await evaluate('document.querySelector("#model-select").value'),'dense');
  assert.equal(await evaluate('Number(document.querySelector("#training-chart").dataset.epoch)'),10);
  assert.match(await text('#training-epoch-detail'),/3\.234/);
  await evaluate('window.scrollTo(0,0)');
  await snap('training-1440x960.png');
  await change('#training-epoch','0','input');
  assert.match(await text('#training-epoch-detail'),/6\.263/);
  await click('#training-chart');
  assert.ok(await evaluate('Number(document.querySelector("#training-chart").dataset.epoch)>0'));
  await viewport(390,844,true);
  await evaluate('document.querySelector("#training-chart").scrollIntoView({block:"center"})');
  assert.equal(await evaluate('document.documentElement.scrollWidth'),390);
  await snap('training-390x844.png');
  await viewport(1440,960);
  const trainingExport = await download('attnvista-training-step-1.json');
  assert.equal(trainingExport.model.variant,'dense');
  assert.equal(trainingExport.model.weights.checkpointVersion,1);
  assert.notDeepEqual(trainingExport.current.trace.logits,attentionExport.current.trace.logits);
  assert.equal(trainingExport.model.weights.training.selectedEpoch,10);
  await click(byStage('cache'));
  await click('#next');
  assert.match(await text('.checks'),/0\.00e\+0/);
  await click(byStage('compare'));
  await click('[data-pair="copy"]');
  assert.equal(await evaluate('document.querySelectorAll(".compare-metrics strong")[3].textContent'),'0.000');
  await change('#model-select','readout');
  for (let attempts=0; attempts<50; attempts++) {
    if (await evaluate('!document.querySelector("#model-select").disabled')) break;
    await delay(100);
  }
  assert.equal(await evaluate('document.querySelector("#model-select").value'),'readout');
  await click(byStage('lab'));
  await change('#lab-corpus','Too short','input');
  await click('#lab-start');
  await until('document.querySelector("#lab-state").dataset.state === "failed"','short corpus was accepted');
  assert.match(await text('#lab-error'),/8/);
  await click('[data-train="demo"]');
  await change('#lab-form [name="epochs"]','24','input');
  await change('#lab-form [name="seed"]','98','input');
  await click('#lab-start');
  await until('document.querySelector("#lab-state").dataset.state === "running"','worker did not start');
  await click('#lab-pause');
  await until('document.querySelector("#lab-state").dataset.state === "paused"','worker did not pause');
  const paused = await text('#lab-progress-text');
  await delay(240);
  assert.equal(await text('#lab-progress-text'),paused);
  await click('#lab-pause');
  await until('!document.querySelector("#lab-use").disabled','worker did not resume and finish a round');
  await click('#lab-stop');
  await until('document.querySelector("#lab-state").dataset.state === "stopped"','worker did not confirm cancellation');
  const stopped = await text('#lab-progress-text');
  await delay(190);
  assert.equal(await text('#lab-progress-text'),stopped);
  await change('#lab-checkpoint','1');
  await click('#lab-use');
  await until('document.querySelector("#model-select").value === "custom"','worker checkpoint did not reach inference');
  const customized = await download('attnvista-custom-attention-step-1.json');
  assert.equal(customized.model.variant,'custom');
  assert.equal(customized.model.weights.initializationSeed,98);
  assert.equal(customized.model.weights.training.selectedEpoch,1);
  assert.notDeepEqual(customized.current.trace.logits,attentionExport.current.trace.logits);
  await click(byStage('cache'));
  await click('#next');
  assert.match(await text('.checks'),/0\.00e\+0/);
  await click(byStage('compare'));
  await click('[data-pair="copy"]');
  assert.equal(await evaluate('document.querySelectorAll(".compare-metrics strong")[3].textContent'),'0.000');
  await change('#model-select','readout');
  assert.equal(await evaluate('document.querySelector("#model-select").value'),'readout');
  await click(byStage('lab'));
  await change('#lab-form [name="epochs"]','5','input');
  await click('#lab-start');
  await until('document.querySelector("#lab-state").dataset.state === "completed"','worker did not finish five rounds');
  await change('#lab-checkpoint','5');
  const checkpointFilename = 'attnvista-checkpoint-epoch-5.json';
  const checkpoint = await download(checkpointFilename,'#lab-save');
  assert.equal(checkpoint.initializationSeed,98);
  assert.equal(checkpoint.report.selectedEpoch,5);
  assert.ok(checkpoint.report.history[5].train < checkpoint.report.history[0].train);
  assert.equal(Object.hasOwn(checkpoint,'corpus'),false);
  const {root: documentRoot} = await command('DOM.getDocument');
  const {nodeId} = await command('DOM.querySelector',{nodeId:documentRoot.nodeId,selector:'#lab-import'});
  await command('DOM.setFileInputFiles',{nodeId,files:[fileURLToPath(new URL(checkpointFilename,downloads))]});
  await until('document.querySelector("#model-select").value === "custom"','downloaded checkpoint could not be imported');
  await click(byStage('lab'));
  await evaluate('window.scrollTo(0,0)');
  await snap('training-lab-1440x960.png');
  await viewport(390,844,true);
  await evaluate('document.querySelector("#lab-chart").scrollIntoView({block:"center"})');
  assert.equal(await evaluate('document.documentElement.scrollWidth'),390);
  await snap('training-lab-390x844.png');
  assert.deepEqual(errors,[]);
  console.log('Chromium browser checks passed; twelve viewport screenshots saved.');
} finally {
  await cdp('Browser.close').catch(() => browser.kill());
}
