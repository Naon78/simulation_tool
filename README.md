# Tokyo Concentration Simulation - Phase 2 (v2)

東京一極集中の政策シミュレーションツール（Phase 2 v2）

## 概要

Shinka Evolveを使用して、東京の人口・経済集中パターンを分析する多都市シミュレータを生成・進化させるプロジェクトです。

**Phase 2の目標**: 9候補都市から第2・第3都市を自動選定し、集中投資政策を進化させる

## プロジェクト構成

```
simulation_tool/
├── config/
│   └── ph2_tokyo_simulation_v2.yaml   # Phase 2統合設定（v2）
├── data/
│   ├── ph2_initial_conditions_v2.json # Phase 2初期条件（9候補都市）
│   └── raw/                           # クリーニング済みデータ
│       ├── 2024_salary.csv
│       ├── 2024_people_movement_between_prefectures.csv
│       └── population_prediction.csv
├── src/
│   ├── ph2_common_v2.py               # Phase 2基底クラス（v2）
│   ├── ph2_initial_krugman_v2.py      # Krugman多都市版（v2）
│   ├── ph2_initial_abm_v2.py          # ABM多都市版（v2）
│   ├── ph2_initial_issue1_v2.py       # Issue1多都市版（v2）
│   └── ph2_evaluate_v2.py             # Phase 2評価スクリプト（v2）
├── results/                           # 進化結果
├── run_evolution_ph2a_v2.sh           # Phase 2a実行スクリプト
├── run_evolution_ph2b_v2.sh           # Phase 2b実行スクリプト
├── LATEST_SCORING_LOGIC.md            # Phase 2配点ロジックまとめ
├── requirements.txt                   # Python依存パッケージ
└── README.md                          # このファイル
```

## Phase 2のシミュレータ（多都市版 v2）

Phase 2では3モデルに絞り、多都市・政策進化にフォーカスします。

1. **Krugman Multi-City Model (v2)**
2. **ABM Multi-City Model (v2)**
3. **Issue1 Multi-City Model (v2)**

## セットアップ

### 1. 仮想環境の準備

```bash
cd /Users/naon/python/sakana/usecase_evol
source venv/bin/activate
```

### 2. 依存パッケージのインストール

```bash
cd simulation_tool
pip install -r requirements.txt
```

**注意**: Shinka Evolveは別途インストールが必要です。

### 3. APIキーの設定

`.env`ファイルを作成（オプション）:
```bash
# .env
ANTHROPIC_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
```

## 実行方法

### Phase 2a: 評価固定 + シミュレータ進化（v2）

```bash
# 全3モデル実行（Krugman, ABM, Issue1）
./run_evolution_ph2a_v2.sh all

# 単一モデルのみ
./run_evolution_ph2a_v2.sh krugman
```

### Phase 2b: 評価関数も進化（v2）

```bash
# Phase 2aの最良プログラムを初期値として使用
./run_evolution_ph2b_v2.sh all
```

## 評価基準（Phase 2の配点ロジック v2）

Phase 2は以下の2軸を各50点で合算します（合計100点）:

1. **New Core Growth（0-50）**
   - Tokyo + 9候補都市のGDP成長比の平均を指数化
   - 5x成長で50点に到達（上限あり）
2. **Literature Compliance（0-50）**
   - 集積規模・企業分散・人的資本・双方向移動性・政策継続性の合算（0-30点）を50点にスケール

詳細は `LATEST_SCORING_LOGIC.md` を参照。

## Anti-Goodhart対策

Phase 2の制約条件:

- 人口変化: 月次1.2%以内
- 政策コスト: 総額20兆円以内
- 現実的軌道: V字回復なし、振動なし
- 物理制約: 負の人口なし

## 結果の確認

進化実行後、以下のディレクトリに結果が保存されます:

```
results/ph2a_YYYYMMDD_HHMMSS/
├── krugman/
├── abm/
└── issue1/

results/ph2b_YYYYMMDD_HHMMSS/
├── krugman/
├── abm/
└── issue1/
```

各世代のフォルダには:
- `main.py`: 進化したシミュレータコード
- `metrics.json`: 評価メトリクス
- `correct.json`: バリデーション結果

## 詳細仕様

詳細な仕様とShinka Evolveへの指示は`layout.md`と`README_phase2_v2.md`を参照してください。
Phase 2の成果は`FINAL_REPORT_v4.md`にまとめています。

## トラブルシューティング

### 実行エラー（共通）

```bash
# Pythonパスを確認
which python

# Shinka Evolveが正しくインストールされているか確認
python -c "import shinka; print(shinka.__version__)"

# 設定ファイルの確認
cat config/ph2_tokyo_simulation_v2.yaml
```

### Phase 2特有のエラー

```bash
Error: ph2_initial_conditions_v2.json not found
Warning: Phase 2a best program not found
```

対処:
- `data/ph2_initial_conditions_v2.json` の存在を確認
- Phase 2bを実行する前にPhase 2aを完了

## Phase 2の展開

- 政策レバーを有効化
- 各シミュレータに対して最適政策を探索
- 3モデル × 発見された政策でクロス評価
- ロバストな政策（すべてのシミュレータで効果的）を特定

詳細は `README_phase2_v2.md` と `FINAL_REPORT_v4.md` を参照してください。

## 参考資料

- Krugman (1991) "Increasing Returns and Economic Geography"
- Agent-Based Modeling: Mesa framework
- System Dynamics: Forrester (1961)
- 日本の地域政策: 国土交通省、総務省資料
