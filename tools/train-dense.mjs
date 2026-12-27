import {mkdir, mkdtemp, readFile, rename, rm, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {BACKBONE_SEED, random, vocabulary} from '../src/model.mjs';
import {ARCHITECTURE_ID, CHECKPOINT_VERSION, createTrainableModel, loadCheckpoint} from '../src/checkpoint.mjs';
import {shuffled, trainDense, trainingExample} from './dense-training.mjs';

const sources = ['corpus.json','corpus-dense.json'];
const fromSource = (file) => readFile(new URL(`../src/${file}`,import.meta.url),'utf8').then(JSON.parse);
const corpus = [...new Set((await Promise.all(sources.map(fromSource))).flat())];
const shuffleSeed = 84527;
const sentences = shuffled(corpus,random(shuffleSeed));
const validationSentences = sentences.slice(0,Math.ceil(sentences.length*0.15));
const trainSentences = sentences.slice(validationSentences.length);
const chars = vocabulary(trainSentences);
const model = createTrainableModel(chars);
const train = trainSentences.map((line) => trainingExample(model,line));
const validation = validationSentences.map((line) => trainingExample(model,line));
const epochs = 28;
const learningRate = 0.003;
const batchSize = 5;
const {parameters,history,selectedEpoch} = trainDense(model,train,validation,{
  epochs,batchSize,learningRate,shuffleSeed,
  onEpoch:({epoch,train,validation}) => console.log(`Epoch ${epoch}: train ${train.toFixed(4)} / validation ${validation.toFixed(4)}`)
});
const countTokens = (examples) => examples.reduce((sum,{input}) => sum+input.length,0);
const report = {sources,shuffleSeed,batchSize,learningRate,selectedEpoch,history,
  trainSentences:train.length, validationSentences:validation.length, trainTokens:countTokens(train), validationTokens:countTokens(validation)};
const checkpoint = {schemaVersion:CHECKPOINT_VERSION,architecture:ARCHITECTURE_ID,initializationSeed:BACKBONE_SEED,chars,report,parameters};
loadCheckpoint(checkpoint);
const tempRoot = new URL('../.tmp/',import.meta.url);
await mkdir(tempRoot,{recursive:true});
const staging = await mkdtemp(fileURLToPath(new URL('dense-training-',tempRoot)));
try {
  const pending = join(staging,'dense-checkpoint.json');
  await writeFile(pending,JSON.stringify(checkpoint)+'\n');
  await rename(pending,new URL('../src/dense-checkpoint.json',import.meta.url));
} finally {
  await rm(staging,{recursive:true,force:true});
}
console.log(`Saved epoch ${selectedEpoch} to src/dense-checkpoint.json`);
