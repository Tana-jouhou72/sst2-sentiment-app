[English](README.md) | **日本語**

# SST-2 感情分類アプリ（BERT）

英語の文を **positive（ポジティブ）** か **negative（ネガティブ）** に分類するターミナルアプリです。BERTモデルを、`Trainer` APIを使わずに**自作のPyTorch学習ループ**でファインチューニングしました。ローカル環境でもDockerコンテナ内でも動作します。

```
$ docker run -it --rm sst2-sentiment
Loading model...
Type a sentence (or 'q' to quit):
> it is not bad
positive (99.94%)
> it is not good
negative (99.91%)
```

**Hugging Face上のモデル：** [TanaPeacer/sst2-bert-sentiment](https://huggingface.co/TanaPeacer/sst2-bert-sentiment)

## 結果

SST-2の検証データ（872文）での正解率：

| 学習データ | 検証データの正解率 |
|---|---|
| 5,000文のサブセット | 89.8% |
| 学習データ全体（67,349文） | **93.2%** |

参考として、BERTの原論文ではBERT-baseのSST-2での正解率が約93%と報告されています。

## 仕組み

1. **データ：** [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue)。映画レビューの文に、negative（0）または positive（1）のラベルが付いたデータセットです。
2. **トークン化：** `bert-base-uncased` のトークナイザーで、長すぎる文は切り詰めます。パディングはバッチごとに行います（`DataCollatorWithPadding` による動的パディング）。
3. **モデル：** `bert-base-uncased` に、新しく2クラス分類用のヘッドを追加しました。
4. **学習：** 自作のPyTorch学習ループ。AdamW（学習率 5e-5）、学習率の線形スケジュール、バッチサイズ32、2エポック、ColabのT4 GPUで学習しました。
5. **評価：** 検証データでの正解率を計算しました。
6. **デプロイ：** モデルをHugging Face Hubにアップロードし、アプリは `transformers` の pipeline でモデルを読み込んで、Dockerコンテナ内で動作します。

## 実行方法

### Dockerを使う場合（推奨）

```bash
git clone https://github.com/Tana-jouhou72/sst2-sentiment-app.git
cd sst2-sentiment-app
docker build -t sst2-sentiment .
docker run -it --rm sst2-sentiment
```

### Dockerを使わない場合

```bash
git clone https://github.com/Tana-jouhou72/sst2-sentiment-app.git
cd sst2-sentiment-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predict.py
```

初回の実行時にモデル（約440MB）がダウンロードされます。

## 制限事項

- **2クラスのみ。** 中立的な文や、ポジティブとネガティブが混ざった文も、どちらかに無理やり分類されます。その場合、確信度は低くなることが多いです（例：「it is normal」→ negative、59.8%）。
- **タイプミスに弱い。** 「i like and hat it」（hate のつもりで hat と入力）は、高い確信度で positive に分類されます。「hat」には感情を表す意味がないためです。
- **検証データをテストデータとして使用。** SST-2のテストデータのラベルはGLUEベンチマークで非公開のため、報告している正解率は検証データでの値です。検証データはハイパーパラメータの調整には使っていません。
- **ドメイン。** 映画レビューで学習しているため、それ以外の種類の文章では精度が下がる可能性があります。

## ディレクトリ構成

```
sst2-sentiment-app/
├── sst2_fine_tuning.ipynb  # 学習用ノートブック（Colab）
├── predict.py        # ターミナルアプリ
├── requirements.txt  # Pythonの依存パッケージ（バージョン固定）
├── Dockerfile        # コンテナのビルド手順
├── .dockerignore
└── .gitignore
```

## 学んだこと

- ファインチューニングの流れを一から自分で実装したこと：トークン化、DataLoader、順伝播、`loss.backward()`、オプティマイザとスケジューラの更新
- 動的パディングで計算量を減らせる理由と、評価時に `model.eval()` と `torch.no_grad()` が必要な理由
- 実際のエラーのデバッグ。例えば、データセットIDに名前空間（`nyu-mll/glue`）が必要になっていたことや、データセットをスライスするとDatasetではなくdictが返ってくることなど
- MLモデルをアプリとしてパッケージ化すること：モデルの重みはHugging Face Hub、再現可能な実行環境はDockerで管理
