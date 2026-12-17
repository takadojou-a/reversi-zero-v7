# Reversi Zero v7 — 並列 WASM SIMD128 オセロAI (GitHub Pages 対応)

ブラウザ上で動作する **マルチスレッド Lazy SMP + WASM SIMD128** オセロAIです。  
`coi-serviceworker.min.js` により、**GitHub Pages にそのまま置くだけで `SharedArrayBuffer` が有効化**され、最大8スレッド並列探索が動作します。

## 主な特徴

- **並列 WASM SIMD128 エンジン (`engine_v7_mt.wasm` / 49.5 KB)**
  - `SharedArrayBuffer` 上の 32 MB ロックレス XOR 検証付き置換表（209万エントリ）を全スレッドで共有
  - スレッドごとに独立した 64 KB C++ スタックと `ThreadCtx` を割り当て（データ競合ゼロ）
  - `crossOriginIsolated` 非対応環境では単一スレッド版 (`engine_v7_st.wasm`) へ自動フォールバック
- **最大60段階（1手刻み・1,003万重み）対応の評価関数**
  - 初期同梱は 60段階・1,003万重み (`weights.bin.gz` / 約6.4 MiB)
  - 60段階学習済みモデル (`model_meta.json` + `weights.bin.gz`) に差し替えるだけで無改修で自動切替
- **IndexedDB キャッシュによる高速起動**
  - 初回のみ `weights.bin.gz` を `DecompressionStream('gzip')` で展開して IndexedDB に保存
  - 2回目以降は **100ms 未満**で起動
- **12手深掘り定跡 (`opening_book_v5.json`) + 終盤 WLD+ProbCut 最大28手読み**

## GitHub Pages へのデプロイ手順

1. GitHub で新しいリポジトリを作成し、このディレクトリの中身をそのままリポジトリルート（または `docs/`）に push します。
2. リポジトリの **Settings → Pages → Build and deployment** で **Source: Deploy from a branch** を選び、対象ブランチとフォルダ（`/` または `/docs`）を保存します。
3. 公開 URL にアクセスすると、`coi-serviceworker.min.js` が自動的に COOP/COEP ヘッダを付与し、初回のみ1回リロードして **並列WASM SIMD128 (Nスレッド)** モードで起動します。

### Cloudflare Pages を使う場合（初回リロード不要）

同梱の `_headers` ファイルがそのまま認識されるため、初回アクセス時からリロードなしで `crossOriginIsolated = true` になります。

## ローカル動作確認

```bash
python3 -m http.server 8080
```

ブラウザで `http://localhost:8080/` を開いてください（`localhost` は Secure Context のため Service Worker が動作し、マルチスレッドが有効になります）。

## GitHub Actions による 60段階モデルの無料クラウド学習（任意）

`.github/workflows/train-weights.yml` を使うと、GitHub Actions の無料 4コアランナー上で最大5.5時間の 60段階 C++ 学習を実行し、`weights.bin.gz` と `model_meta.json` を自動生成・コミットできます。

1. 60段階対応トレーナーは `scripts/train_v7_60s.cpp` に同梱済み。
2. GitHub の **Actions → Train Reversi Zero v7 60-Stage Weights → Run workflow** を実行。
3. 完了後、Artifacts からダウンロードするか `commit_to_site: true` で自動反映されます。
