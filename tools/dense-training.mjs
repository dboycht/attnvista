import {BOS, EOS, CONFIG, GELU_CUBIC, GELU_SCALE, createSession, dot, random, rotate, softmax} from '../src/model.mjs';
import {trainableParameters} from '../src/checkpoint.mjs';
import {collectRouting,createRoutingStats,summarizeRouting} from '../src/moe.mjs';

const zeros = (size) => Array(size).fill(0);
const sums = (a,b) => a.map((value,i) => value+b[i]);
const accumulate = (target, source, scale = 1) => {
  for (let i = 0; i < target.length; i++) target[i] += source[i] * scale;
};

function zeroTree(value) {
  if (typeof value === 'number') return 0;
  if (Array.isArray(value)) return value.map(zeroTree);
  return Object.fromEntries(Object.entries(value).map(([key,child]) => [key,zeroTree(child)]));
}

function tensorRows(tree) {
  if (Array.isArray(tree) && typeof tree[0] === 'number') return [tree];
  return Object.values(tree).flatMap(tensorRows);
}

function linearBackward(matrix, input, upstream, gradient) {
  const result = zeros(input.length);
  for (let row = 0; row < matrix.length; row++) {
    const d = upstream[row];
    const weights = matrix[row];
    const update = gradient[row];
    for (let col = 0; col < input.length; col++) {
      result[col] += d * weights[col];
      update[col] += d * input[col];
    }
  }
  return result;
}

function normBackward({standard,scale}, affine, upstream, gradient) {
  const inputGradient = upstream.map((value,i) => {
    gradient.gain[i] += value * standard[i];
    gradient.bias[i] += value;
    return value * affine.gain[i];
  });
  const mean = inputGradient.reduce((sum,value) => sum + value,0)/standard.length;
  const correlation = dot(inputGradient,standard)/standard.length;
  return inputGradient.map((value,i) => (value - mean - standard[i]*correlation)/scale);
}

function geluGradient(x) {
  const t = Math.tanh(GELU_SCALE * (x + GELU_CUBIC*x**3));
  return (1+t)/2 + x/2 * (1-t*t) * GELU_SCALE * (1+3*GELU_CUBIC*x*x);
}

function attentionBackward(rows, upstream) {
  const {width,heads} = CONFIG;
  const headSize = width/heads;
  const dq = rows.map(() => rangeHeads());
  const dk = rows.map(() => rangeHeads());
  const dv = rows.map(() => rangeHeads());
  const scale = 1/Math.sqrt(headSize);
  function rangeHeads() {
    return Array.from({length:heads},() => zeros(headSize));
  }
  for (const [i,row] of rows.entries()) {
    for (let head = 0; head < heads; head++) {
      const gradient = upstream[i].slice(head*headSize,(head+1)*headSize);
      const weights = row.attention[head].weights;
      const dWeights = weights.map((_, j) => dot(gradient,rows[j].v[head]));
      // Apply the softmax Jacobian without allocating a matrix.
      const mean = dot(weights,dWeights);
      for (const [j,weight] of weights.entries()) {
        const dScore = scale * weight * (dWeights[j]-mean);
        accumulate(dq[i][head],rows[j].keys[head],dScore);
        accumulate(dk[j][head],row.queries[head],dScore);
        accumulate(dv[j][head],gradient,weight);
      }
    }
  }
  const unrotate = (source) => source.map((headsAtPosition,i) => headsAtPosition.flatMap((head) => rotate(head,-i)));
  return {q:unrotate(dq), k:unrotate(dk), v:dv.map((head) => head.flat())};
}

export function trainingExample(model, text) {
  const encoded = model.tokens.encode(text);
  if (encoded.length + 1 > CONFIG.context) throw new RangeError('Training sentence exceeds context');
  return {input:[BOS,...encoded], target:[...encoded,EOS]};
}

function lossFor(logits, target) {
  const max = Math.max(...logits);
  const sum = logits.reduce((acc,value) => acc + Math.exp(value-max),0);
  return max + Math.log(sum) - logits[target];
}

export function forwardTraining(model, example, mode = model.trainedMode ?? 'dense') {
  const session = createSession(model,{mode});
  const predictions = example.input.map((id) => session.append(id));
  const loss = predictions.reduce((sum,{logits},i) => sum + lossFor(logits,example.target[i]),0);
  return {predictions, trace:session.trace(predictions.at(-1)), loss};
}

function ffnBackward(weights, run, input, upstream, gradient) {
  const dActivation = linearBackward(weights.down,run.active,upstream,gradient.down);
  const dPre = run.pre.map((value,j) => dActivation[j]*geluGradient(value));
  return linearBackward(weights.up,input,dPre,gradient.up);
}

function moeBackward(block, row, upstream, gradient, balance, auxScale) {
  const {runs,routerProbabilities} = row.ffn;
  const input = row.ffnInput;
  const dNorm = zeros(input.length);
  const dGates = runs.map(({output}) => dot(upstream,output));
  const gateMean = runs.reduce((sum,run,i) => sum + run.weight*dGates[i],0);
  const balanceMean = dot(routerProbabilities,balance);
  // Treat the discrete top-k assignments as fixed. The auxiliary gradient flows through the full softmax.
  const dRouter = routerProbabilities.map((probability,i) => auxScale*probability*(balance[i]-balanceMean));
  for (const [i,run] of runs.entries()) {
    dRouter[run.expert] += run.weight*(dGates[i]-gateMean);
    const dExpert = upstream.map((value) => value*run.weight);
    accumulate(dNorm,ffnBackward(block.experts[run.expert],run,input,dExpert,gradient.experts[run.expert]));
  }
  accumulate(dNorm,linearBackward(block.router,input,dRouter,gradient.router));
  return dNorm;
}

function routingFor(passes) {
  const stats = createRoutingStats(CONFIG.layers,CONFIG.experts);
  for (const {trace} of passes) collectRouting(stats,trace);
  return summarizeRouting(stats);
}

export function gradientsFor(model, example, gradient, {mode = model.trainedMode ?? 'dense',auxWeight = 0, routing,pass} = {}) {
  gradient ??= zeroTree(trainableParameters(model,mode));
  pass ??= forwardTraining(model,example,mode);
  const {predictions,trace,loss} = pass;
  const moe = mode === 'moe';
  const balance = moe ? routing ?? routingFor([pass]) : null;
  const auxScale = auxWeight*CONFIG.experts/CONFIG.layers;
  let upstream = predictions.map(({logits,features,finalNorm},i) => {
    const dLogits = softmax(logits);
    dLogits[example.target[i]] -= 1;
    const dFeatures = linearBackward(model.output,features,dLogits,gradient.output).slice(0,CONFIG.width);
    return normBackward(finalNorm,model.normOutput,dFeatures,gradient.normOutput);
  });
  for (let layer = model.blocks.length-1; layer >= 0; layer--) {
    const block = model.blocks[layer];
    const gradients = gradient.blocks[layer];
    const {rows} = trace.layers[layer];
    const dResidual = rows.map((row,i) => {
      const dNorm = moe ?
        moeBackward(block,row,upstream[i],gradients,balance.layers[layer].assignmentShare,auxScale) :
        ffnBackward(block.dense,row.ffn,row.ffnInput,upstream[i],gradients.dense);
      return sums(upstream[i],normBackward(row.ffnNorm,block.normFfn,dNorm,gradients.normFfn));
    });
    const dHeads = rows.map((row,i) => linearBackward(block.output,row.attention.flatMap(({output}) => output),dResidual[i],gradients.output));
    const attention = attentionBackward(rows,dHeads);
    upstream = rows.map(({attentionNorm},i) => {
      const dNorm = linearBackward(block.query,attentionNorm.value,attention.q[i],gradients.query);
      accumulate(dNorm,linearBackward(block.key,attentionNorm.value,attention.k[i],gradients.key));
      accumulate(dNorm,linearBackward(block.value,attentionNorm.value,attention.v[i],gradients.value));
      return sums(dResidual[i],normBackward(attentionNorm,block.normAttention,dNorm,gradients.normAttention));
    });
  }
  example.input.forEach((id,i) => accumulate(gradient.embedding[id],upstream[i]));
  return {gradient,loss,aux:balance?.aux};
}

export function shuffled(values, next) {
  const order = [...values];
  for (let i = order.length-1; i > 0; i--) {
    const j = Math.floor(next()*(i+1));
    [order[i],order[j]] = [order[j],order[i]];
  }
  return order;
}

export function* denseTrainingSteps(model, train, validation, {epochs,batchSize,learningRate,shuffleSeed,keepEpochs = false,auxWeight = 0}) {
  const mode = model.trainedMode ?? 'dense';
  const moe = mode === 'moe';
  const parameters = trainableParameters(model,mode);
  const weights = tensorRows(parameters);
  const first = weights.map((row) => zeros(row.length));
  const second = weights.map((row) => zeros(row.length));
  const next = random(shuffleSeed);
  let updateCount = 0;
  const history = [];
  let best;
  let checkpoint;
  const trainingAssignments = moe ? Array.from({length:CONFIG.layers},() => zeros(CONFIG.experts)) : null;
  function* evaluate(examples, phase, epoch) {
    let loss = 0;
    let count = 0;
    const stats = moe ? createRoutingStats(CONFIG.layers,CONFIG.experts) : null;
    for (const [i,example] of examples.entries()) {
      const pass = forwardTraining(model,example,mode);
      loss += pass.loss;
      if (stats) collectRouting(stats,pass.trace);
      count += example.input.length;
      yield {type:'progress',phase,epoch,completed:i+1,total:examples.length};
    }
    return {loss:loss/count,routing:stats ? summarizeRouting(stats) : null};
  }
  for (let epoch = 0; epoch <= epochs; epoch++) {
    const order = epoch ? shuffled(train,next) : [];
    for (let offset = 0; offset < order.length; offset += batchSize) {
      const batch = order.slice(offset,offset+batchSize);
      const gradient = zeroTree(parameters);
      if (moe) {
        const passes = batch.map((example) => forwardTraining(model,example,mode));
        const routing = routingFor(passes);
        routing.layers.forEach(({counts},i) => accumulate(trainingAssignments[i],counts));
        batch.forEach((example,i) => gradientsFor(model,example,gradient,{mode,auxWeight,routing,pass:passes[i]}));
      } else for (const example of batch) gradientsFor(model,example,gradient);
      const grads = tensorRows(gradient);
      const count = batch.reduce((sum,{input}) => sum + input.length,0);
      const norm = Math.sqrt(grads.reduce((sum,row) => sum + dot(row,row),0));
      // Average by predicted tokens, then clip the global gradient norm to 1.
      const scale = 1/Math.max(count,norm);
      updateCount++;
      const correction1 = 1 - 0.9**updateCount;
      const correction2 = 1 - 0.999**updateCount;
      for (const [i,row] of weights.entries()) {
        for (let j = 0; j < row.length; j++) {
          const value = grads[i][j]*scale;
          first[i][j] = 0.9*first[i][j] + 0.1*value;
          second[i][j] = 0.999*second[i][j] + 0.001*value*value;
          row[j] -= learningRate * (first[i][j]/correction1)/(Math.sqrt(second[i][j]/correction2)+1e-8);
        }
      }
      yield {type:'progress',phase:'update',epoch,completed:Math.min(offset+batchSize,order.length),total:order.length};
    }
    const trainEval = yield* evaluate(train,'train',epoch);
    const validationEval = yield* evaluate(validation,'validation',epoch);
    const point = {epoch,train:trainEval.loss,validation:validationEval.loss,
      ...(moe ? {trainRouting:trainEval.routing,validationRouting:validationEval.routing,
        trainingAssignments:trainingAssignments.map((counts) => [...counts])} : {})};
    if (![point.train,point.validation].every(Number.isFinite)) throw new Error('Non-finite loss');
    history.push(point);
    const improved = !best || point.validation < best.validation;
    const snapshot = improved || (keepEpochs && epoch > 0) ? structuredClone(parameters) : undefined;
    if (improved) {
      best = point;
      checkpoint = snapshot;
    }
    yield {type:'epoch',point,parameters:keepEpochs && epoch > 0 ? snapshot : undefined};
  }
  return {parameters:checkpoint,history,selectedEpoch:best.epoch};
}

export function trainDense(model, train, validation, {onEpoch = () => {},...options}) {
  const steps = denseTrainingSteps(model,train,validation,options);
  for (;;) {
    const update = steps.next();
    if (update.done) return update.value;
    if (update.value.type === 'epoch') onEpoch(update.value.point);
  }
}
