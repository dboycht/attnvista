import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';

const assets = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/index.html', ['index.html', 'text/html; charset=utf-8']],
  ['/src/style.css', ['src/style.css', 'text/css; charset=utf-8']],
  ['/src/app.mjs', ['src/app.mjs', 'text/javascript; charset=utf-8']],
  ['/src/record.mjs', ['src/record.mjs', 'text/javascript; charset=utf-8']],
  ['/src/record-view.mjs', ['src/record-view.mjs', 'text/javascript; charset=utf-8']],
  ['/src/compare.mjs', ['src/compare.mjs', 'text/javascript; charset=utf-8']],
  ['/src/checkpoint.mjs', ['src/checkpoint.mjs', 'text/javascript; charset=utf-8']],
  ['/src/bpe.mjs', ['src/bpe.mjs', 'text/javascript; charset=utf-8']],
  ['/src/bpe-lab.mjs', ['src/bpe-lab.mjs', 'text/javascript; charset=utf-8']],
  ['/src/training-report.mjs', ['src/training-report.mjs', 'text/javascript; charset=utf-8']],
  ['/src/training-lab.mjs', ['src/training-lab.mjs', 'text/javascript; charset=utf-8']],
  ['/src/training-job.mjs', ['src/training-job.mjs', 'text/javascript; charset=utf-8']],
  ['/src/training-worker.mjs', ['src/training-worker.mjs', 'text/javascript; charset=utf-8']],
  ['/tools/dense-training.mjs', ['tools/dense-training.mjs', 'text/javascript; charset=utf-8']],
  ['/src/model.mjs', ['src/model.mjs', 'text/javascript; charset=utf-8']],
  ['/src/quantization.mjs', ['src/quantization.mjs', 'text/javascript; charset=utf-8']],
  ['/src/quant-lab.mjs', ['src/quant-lab.mjs', 'text/javascript; charset=utf-8']],
  ['/src/benchmark.mjs', ['src/benchmark.mjs', 'text/javascript; charset=utf-8']],
  ['/src/benchmark-lab.mjs', ['src/benchmark-lab.mjs', 'text/javascript; charset=utf-8']],
  ['/src/benchmark-worker.mjs', ['src/benchmark-worker.mjs', 'text/javascript; charset=utf-8']],
  ['/src/moe.mjs', ['src/moe.mjs', 'text/javascript; charset=utf-8']],
  ['/src/routing-view.mjs', ['src/routing-view.mjs', 'text/javascript; charset=utf-8']],
  ['/src/readout.json', ['src/readout.json', 'application/json; charset=utf-8']],
  ['/src/dense-checkpoint.json', ['src/dense-checkpoint.json', 'application/json; charset=utf-8']]
]);
const root = new URL('../', import.meta.url);
const headers = {
  'cache-control': 'no-store',
  'x-content-type-options': 'nosniff',
  'content-security-policy': "default-src 'self'; worker-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
};
const server = createServer(async (request, response) => {
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405, {...headers, allow: 'GET, HEAD'}).end();
    return;
  }
  const path = request.url.split('?')[0];
  const asset = assets.get(path);
  if (!asset) {
    response.writeHead(path === '/favicon.ico' ? 204 : 404, headers).end();
    return;
  }
  try {
    const body = await readFile(new URL(asset[0], root));
    response.writeHead(200, {...headers, 'content-type': asset[1], 'content-length': body.length});
    response.end(request.method === 'HEAD' ? undefined : body);
  } catch {
    response.writeHead(500, headers).end();
  }
});
const port = Number(process.env.PORT ?? 4173);
server.listen(port, '127.0.0.1', () => {
  console.log(`AttnVista · http://127.0.0.1:${server.address().port}`);
});
