// ============================================================
// Reversi Zero v7 — Web Worker (MT SharedArrayBuffer + ST Fallback)
// ============================================================
'use strict';

const MAX_STAGES = 60;
const STAGE_STRIDE = 167265;
const MAX_WEIGHTS = MAX_STAGES * STAGE_STRIDE;
const PARAMS_LEN = MAX_STAGES * 3 + 1;

let mode = 'st';
let tid = 0;
let ex = null;
let memBuf = null;
let resultView = null;

function loadModelST(wInt16, meta) {
  const numStages = Math.max(1, Math.min(MAX_STAGES, (meta.num_stages | 0) || 30));
  ex.set_num_stages(numStages);
  const wView = new Int16Array(memBuf, ex.get_weights_ptr(), MAX_WEIGHTS);
  const pView = new Float32Array(memBuf, ex.get_params_ptr(), PARAMS_LEN);
  wView.set(wInt16);
  for (let i = 0; i < numStages; i++) {
    pView[i] = (meta.bias && meta.bias[i]) ? meta.bias[i] : 0;
    pView[MAX_STAGES + i] = (meta.mob_w && meta.mob_w[i] !== undefined) ? meta.mob_w[i] : 1.0;
    pView[MAX_STAGES * 2 + i] = (meta.parity_w && meta.parity_w[i]) ? meta.parity_w[i] : 0;
  }
  pView[MAX_STAGES * 3] = 1.0 / (meta.scale || 1.0);
  ex.fold_weights();
}

self.onmessage = function (e) {
  const msg = e.data;
  try {
    if (msg.type === 'init_mt') {
      mode = 'mt';
      tid = msg.tid | 0;
      const inst = new WebAssembly.Instance(msg.wasmModule, {
        env: {
          memory: msg.memory,
          now_ms: () => performance.now()
        }
      });
      ex = inst.exports;
      // Assign isolated 64 KB C++ stack in shared linear memory
      ex.__stack_pointer.value = ex.get_thread_stack_top(tid);
      memBuf = msg.memory.buffer;
      resultView = new Float64Array(memBuf, ex.get_thread_result_ptr(tid), 6);
      self.postMessage({ type: 'ready', tid, mode: 'mt' });
    } else if (msg.type === 'init_st') {
      mode = 'st';
      tid = 0;
      const inst = new WebAssembly.Instance(msg.wasmModule, {
        env: {
          now_ms: () => performance.now()
        }
      });
      ex = inst.exports;
      ex.init_engine();
      memBuf = ex.memory.buffer;
      resultView = new Float64Array(memBuf, ex.get_result_ptr(), 6);
      const wInt16 = new Int16Array(msg.weightsBuf);
      loadModelST(wInt16, msg.meta);
      self.postMessage({ type: 'ready', tid: 0, mode: 'st' });
    } else if (msg.type === 'clear_tt') {
      if (ex) ex.clear_tt();
    } else if (msg.type === 'search') {
      if (!ex) throw new Error('Worker WASM not initialized');
      let sq;
      if (mode === 'mt') {
        sq = ex.wasm_search_thread(
          tid,
          msg.numThreads | 0,
          msg.pLo >>> 0,
          msg.pHi >>> 0,
          msg.oLo >>> 0,
          msg.oHi >>> 0,
          msg.maxDepth | 0,
          msg.endgameDepth | 0,
          Number(msg.timeLimitMs) || 4500,
          Number(msg.noise) || 0,
          msg.useMPC ? 1 : 0
        );
      } else {
        sq = ex.wasm_find_best_move(
          msg.pLo >>> 0,
          msg.pHi >>> 0,
          msg.oLo >>> 0,
          msg.oHi >>> 0,
          msg.maxDepth | 0,
          msg.endgameDepth | 0,
          Number(msg.timeLimitMs) || 4500,
          Number(msg.noise) || 0,
          msg.useMPC ? 1 : 0
        );
        if (ex.memory.buffer !== memBuf) {
          memBuf = ex.memory.buffer;
          resultView = new Float64Array(memBuf, ex.get_result_ptr(), 6);
        }
      }
      self.postMessage({
        type: 'done',
        token: msg.token,
        tid,
        sq,
        score: resultView[1],
        depth: resultView[2],
        nodes: resultView[3],
        exact: resultView[4] !== 0,
        wldOnly: resultView[4] === 2,
        elapsedMs: resultView[5]
      });
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      token: msg && msg.token,
      tid,
      message: err && err.message ? err.message : String(err)
    });
  }
};
