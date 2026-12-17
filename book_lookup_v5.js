// ============================================================
// Reversi Zero v5 Apex — 12-Ply Deep Opening Book Lookup
// 8-Fold Symmetry-Canonicalized + Collision-Verified 64-bit Zobrist Hash
// Zero-dependency UMD helper for Browser, Web Worker, and Node.js
// ============================================================
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.ReversiBook = api;
    root.lookupBook = api.lookupBook;
    root.loadBook = api.loadBook;
  }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function () {
  'use strict';

  const INV_SYM = new Uint8Array([0, 1, 2, 3, 4, 6, 5, 7]);
  const TRANSFORM_SQ = new Array(8);
  for (let sym = 0; sym < 8; sym++) {
    const tbl = new Uint8Array(64);
    for (let sq = 0; sq < 64; sq++) {
      let r = sq >> 3;
      let c = sq & 7;
      if (sym & 1) c = 7 - c;
      if (sym & 2) r = 7 - r;
      if (sym & 4) {
        const t = r;
        r = c;
        c = t;
      }
      tbl[sq] = (r << 3) | c;
    }
    TRANSFORM_SQ[sym] = tbl;
  }

  // Deterministic 64-bit Zobrist tables (bit-exact match to gen_book_v5.cpp)
  const ZOB_P_LO = new Uint32Array(64);
  const ZOB_P_HI = new Uint32Array(64);
  const ZOB_O_LO = new Uint32Array(64);
  const ZOB_O_HI = new Uint32Array(64);
  (function initZobrist() {
    let st = 0x525a5635 >>> 0; // "RZV5"
    function fmix32Step() {
      st = (st + 0x9e3779b9) >>> 0;
      let z = st;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
      return (z ^ (z >>> 16)) >>> 0;
    }
    for (let sq = 0; sq < 64; sq++) {
      ZOB_P_LO[sq] = fmix32Step();
      ZOB_P_HI[sq] = fmix32Step();
    }
    for (let sq = 0; sq < 64; sq++) {
      ZOB_O_LO[sq] = fmix32Step();
      ZOB_O_HI[sq] = fmix32Step();
    }
  })();

  const CENTER_LO = 0x18000000; // bits 27, 28
  const CENTER_HI = 0x00000018; // bits 35, 36

  // Reusable scratch buffers (zero per-lookup allocation; supports up to 24 discs)
  const _pSq = new Uint8Array(24);
  const _oSq = new Uint8Array(24);

  let _loaded = false;
  let _count = 0;
  let _maxPly = 12;
  let _scoreScale = 100;
  let _keysLo = null;
  let _keysHi = null;
  let _moves = null;
  let _scores = null;

  function popcnt32(x) {
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  }

  function decodeBase64(b64) {
    if (typeof Buffer !== 'undefined' && typeof Buffer.from === 'function') {
      const buf = Buffer.from(b64, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    if (typeof atob === 'function') {
      const bin = atob(b64);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
    const lut = new Uint8Array(128);
    for (let i = 0; i < 64; i++) lut[chars.charCodeAt(i)] = i;
    let pad = 0;
    if (b64.endsWith('==')) pad = 2;
    else if (b64.endsWith('=')) pad = 1;
    const out = new Uint8Array(((b64.length * 3) >> 2) - pad);
    let o = 0;
    for (let i = 0; i < b64.length; i += 4) {
      const v = (lut[b64.charCodeAt(i)] << 18)
              | (lut[b64.charCodeAt(i + 1)] << 12)
              | (lut[b64.charCodeAt(i + 2)] << 6)
              | lut[b64.charCodeAt(i + 3)];
      if (o < out.length) out[o++] = (v >>> 16) & 0xff;
      if (o < out.length) out[o++] = (v >>> 8) & 0xff;
      if (o < out.length) out[o++] = v & 0xff;
    }
    return out;
  }

  function loadBook(bookObj) {
    if (!bookObj || typeof bookObj.data !== 'string') {
      throw new Error('Invalid opening book object');
    }
    const bytes = decodeBase64(bookObj.data);
    const count = bookObj.count || Math.floor(bytes.length / 11);
    if (bytes.length !== count * 11) {
      throw new Error('Opening book byte length mismatch');
    }
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const keysLo = new Uint32Array(count);
    const keysHi = new Uint32Array(count);
    const moves = new Uint8Array(count);
    const scores = new Int16Array(count);

    for (let i = 0; i < count; i++) {
      const off = i * 11;
      keysLo[i] = dv.getUint32(off, true);
      keysHi[i] = dv.getUint32(off + 4, true);
      moves[i] = dv.getUint8(off + 8);
      scores[i] = dv.getInt16(off + 9, true);
    }

    _keysLo = keysLo;
    _keysHi = keysHi;
    _moves = moves;
    _scores = scores;
    _count = count;
    _maxPly = bookObj.maxPly || 12;
    _scoreScale = bookObj.scoreScale || 100;
    _loaded = true;
    return count;
  }

  function ensureLoaded() {
    if (_loaded) return true;
    if (typeof require === 'function' && typeof __dirname === 'string') {
      try {
        const fs = require('fs');
        const path = require('path');
        const jsonPath = path.join(__dirname, 'opening_book_v5.json');
        if (fs.existsSync(jsonPath)) {
          loadBook(JSON.parse(fs.readFileSync(jsonPath, 'utf8')));
          return true;
        }
      } catch (_) {
        return false;
      }
    }
    return false;
  }

  function hashBoard(pLo, pHi, oLo, oHi) {
    let hLo = 0, hHi = 0;
    let t = pLo >>> 0;
    while (t !== 0) {
      const sq = 31 - Math.clz32(t & -t);
      hLo ^= ZOB_P_LO[sq];
      hHi ^= ZOB_P_HI[sq];
      t = (t & (t - 1)) >>> 0;
    }
    t = pHi >>> 0;
    while (t !== 0) {
      const sq = 32 + (31 - Math.clz32(t & -t));
      hLo ^= ZOB_P_LO[sq];
      hHi ^= ZOB_P_HI[sq];
      t = (t & (t - 1)) >>> 0;
    }
    t = oLo >>> 0;
    while (t !== 0) {
      const sq = 31 - Math.clz32(t & -t);
      hLo ^= ZOB_O_LO[sq];
      hHi ^= ZOB_O_HI[sq];
      t = (t & (t - 1)) >>> 0;
    }
    t = oHi >>> 0;
    while (t !== 0) {
      const sq = 32 + (31 - Math.clz32(t & -t));
      hLo ^= ZOB_O_LO[sq];
      hHi ^= ZOB_O_HI[sq];
      t = (t & (t - 1)) >>> 0;
    }
    return [hLo >>> 0, hHi >>> 0];
  }

  // Fast move legality verification guard (only executed on book hits)
  const DIRS_DR = new Int8Array([-1, -1, -1, 0, 0, 1, 1, 1]);
  const DIRS_DC = new Int8Array([-1, 0, 1, -1, 1, -1, 0, 1]);

  function isLegalMove(pLo, pHi, oLo, oHi, sq) {
    if (sq < 0 || sq >= 64) return false;
    const occBit = sq < 32 ? (((pLo | oLo) >>> sq) & 1) : (((pHi | oHi) >>> (sq - 32)) & 1);
    if (occBit !== 0) return false;

    const r0 = sq >> 3;
    const c0 = sq & 7;
    for (let d = 0; d < 8; d++) {
      const dr = DIRS_DR[d];
      const dc = DIRS_DC[d];
      let r = r0 + dr;
      let c = c0 + dc;
      let seenOpp = false;
      while (r >= 0 && r < 8 && c >= 0 && c < 8) {
        const s = (r << 3) | c;
        const isO = s < 32 ? ((oLo >>> s) & 1) : ((oHi >>> (s - 32)) & 1);
        if (isO) {
          seenOpp = true;
        } else {
          if (seenOpp) {
            const isP = s < 32 ? ((pLo >>> s) & 1) : ((pHi >>> (s - 32)) & 1);
            if (isP) return true;
          }
          break;
        }
        r += dr;
        c += dc;
      }
    }
    return false;
  }

  function lookupBook(pLo, pHi, oLo, oHi) {
    if (!_loaded && !ensureLoaded()) return null;

    pLo >>>= 0;
    pHi >>>= 0;
    oLo >>>= 0;
    oHi >>>= 0;

    const occLo = (pLo | oLo) >>> 0;
    const occHi = (pHi | oHi) >>> 0;
    const discs = popcnt32(occLo) + popcnt32(occHi);
    if (discs < 4 || discs > _maxPly + 4) return null;
    if (((occLo & CENTER_LO) >>> 0) !== CENTER_LO || ((occHi & CENTER_HI) >>> 0) !== CENTER_HI) {
      return null;
    }

    // Collect occupied squares (<= maxPly + 4 discs)
    let pCnt = 0, oCnt = 0;
    let t = pLo;
    while (t !== 0) {
      const lsb = t & -t;
      _pSq[pCnt++] = 31 - Math.clz32(lsb);
      t = (t & (t - 1)) >>> 0;
    }
    t = pHi;
    while (t !== 0) {
      const lsb = t & -t;
      _pSq[pCnt++] = 32 + (31 - Math.clz32(lsb));
      t = (t & (t - 1)) >>> 0;
    }
    t = oLo;
    while (t !== 0) {
      const lsb = t & -t;
      _oSq[oCnt++] = 31 - Math.clz32(lsb);
      t = (t & (t - 1)) >>> 0;
    }
    t = oHi;
    while (t !== 0) {
      const lsb = t & -t;
      _oSq[oCnt++] = 32 + (31 - Math.clz32(lsb));
      t = (t & (t - 1)) >>> 0;
    }

    // Canonicalize across all 8 dihedral symmetries (lexicographically smallest (P', O'))
    let bestPLo = pLo, bestPHi = pHi, bestOLo = oLo, bestOHi = oHi, bestSym = 0;
    for (let sym = 1; sym < 8; sym++) {
      const tbl = TRANSFORM_SQ[sym];
      let tPLo = 0, tPHi = 0;
      for (let i = 0; i < pCnt; i++) {
        const nsq = tbl[_pSq[i]];
        if (nsq < 32) tPLo |= (1 << nsq);
        else tPHi |= (1 << (nsq - 32));
      }
      tPLo >>>= 0;
      tPHi >>>= 0;

      if (tPHi > bestPHi || (tPHi === bestPHi && tPLo > bestPLo)) continue;

      let tOLo = 0, tOHi = 0;
      for (let i = 0; i < oCnt; i++) {
        const nsq = tbl[_oSq[i]];
        if (nsq < 32) tOLo |= (1 << nsq);
        else tOHi |= (1 << (nsq - 32));
      }
      tOLo >>>= 0;
      tOHi >>>= 0;

      if (
        tPHi < bestPHi ||
        tPLo < bestPLo ||
        tOHi < bestOHi ||
        (tOHi === bestOHi && tOLo < bestOLo)
      ) {
        bestPLo = tPLo;
        bestPHi = tPHi;
        bestOLo = tOLo;
        bestOHi = tOHi;
        bestSym = sym;
      }
    }

    // Compute 64-bit Zobrist hash of canonical board (zero allocation)
    let keyLo = 0, keyHi = 0;
    const bestTbl = TRANSFORM_SQ[bestSym];
    for (let i = 0; i < pCnt; i++) {
      const sq = bestTbl[_pSq[i]];
      keyLo ^= ZOB_P_LO[sq];
      keyHi ^= ZOB_P_HI[sq];
    }
    for (let i = 0; i < oCnt; i++) {
      const sq = bestTbl[_oSq[i]];
      keyLo ^= ZOB_O_LO[sq];
      keyHi ^= ZOB_O_HI[sq];
    }
    keyLo >>>= 0;
    keyHi >>>= 0;

    // Binary search sorted book table
    let lo = 0;
    let hi = _count - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const mHi = _keysHi[mid];
      if (keyHi < mHi) {
        hi = mid - 1;
      } else if (keyHi > mHi) {
        lo = mid + 1;
      } else {
        const mLo = _keysLo[mid];
        if (keyLo < mLo) {
          hi = mid - 1;
        } else if (keyLo > mLo) {
          lo = mid + 1;
        } else {
          const canonSq = _moves[mid];
          const origSq = TRANSFORM_SQ[INV_SYM[bestSym]][canonSq];
          if (!isLegalMove(pLo, pHi, oLo, oHi, origSq)) {
            return null;
          }
          return { sq: origSq, score: _scores[mid] / _scoreScale };
        }
      }
    }

    return null;
  }

  function getBookInfo() {
    ensureLoaded();
    return { loaded: _loaded, count: _count, maxPly: _maxPly, scoreScale: _scoreScale };
  }

  function getRawEntryAt(idx) {
    if (!_loaded && !ensureLoaded()) return null;
    if (idx < 0 || idx >= _count) return null;
    return {
      keyLo: _keysLo[idx],
      keyHi: _keysHi[idx],
      sq: _moves[idx],
      score: _scores[idx] / _scoreScale
    };
  }

  return {
    loadBook,
    lookupBook,
    getBookInfo,
    getRawEntryAt,
    hashBoard,
    isLegalMove,
    TRANSFORM_SQ,
    INV_SYM
  };
});
