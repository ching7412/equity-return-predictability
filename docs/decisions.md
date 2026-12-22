# 專案決策紀錄（Decision Log）

**版本**：v1.4（2026-12-20）

## 文件分工

| 文件 | 內容 |
|---|---|
| [`experimental_protocol.md`](experimental_protocol.md) | **實驗設計的主要依據**：target、驗證切分、purging、模型、調參、評估指標 |
| [`../configs/model_config.yaml`](../configs/model_config.yaml) | 模型、搜尋範圍與評估設定（供程式讀取） |
| [`../configs/universe_config.yaml`](../configs/universe_config.yaml) | 選股規則 |
| 本文件 | 討論過程中做的決定、protocol 沒有涵蓋的補充、進度與變更紀錄 |

**如果本文件和 protocol 有衝突，以 protocol 為準。** 依 protocol 第 13 節的規定，修改 protocol 時要在這裡記錄。

參考文獻：Gu, Kelly & Xiu (2020)，PDF 放在 `references/`，不放進 git。

---

## 1. 討論後的決定

| 日期 | 決定 | 理由 |
|---|---|---|
| 2026-12-20 | 研究期間維持 2015–2025，**不納入 2026** | 2026 年初的價格只用來計算 2025 年最後幾筆的 label，見 protocol 4.3 |
| 2026-12-20 | 調參採用 protocol 的 **randomized search**，不用 Optuna | 每組參數獨立抽樣，比較單純，也比較不會追著 validation 的雜訊跑。如果實測後發現 Random Forest 或 XGBoost 算太久，再考慮改用 Optuna（TPE）減少 trials |
| 2026-12-20 | **V1 不做回測**，只評估預測能力（protocol 10.5） | 先把預測做扎實。之後可以仿照 GKX 的多空價差組合，當作獨立的 portfolio analysis 階段，目前先不規劃 |
| 2026-12-20 | `dollar_volume_ma20`、`amihud_20d` **取 log** | 數值從幾百萬到幾百億都有，分布極度偏斜，不取 log 的話線性模型會被極端值主導 |
| 2026-12-20 | `vix_change_5d` 用**點數差** | VIX 本身已經是百分比單位，相減比較直觀 |
| 2026-12-20 | `relative_sector_ret_20d` 的產業平均**排除自己** | 有些產業股數少，把自己算進平均會稀釋差距 |
| 2026-12-20 | 價格從 **2014 年中**開始下載 | 最長的 lookback 是 60 天，這樣 2015 年第一天就有完整的特徵 |
| 2026-12-20 | Ridge 的 alpha 改用**每筆樣本的尺度**（傳給 sklearn 的是 alpha × 訓練筆數），搜尋範圍不變（protocol open item 3） | sklearn Ridge 對誤差的總和加懲罰。在 30 萬筆資料下，原本的 alpha 範圍（≤ 1000）最多只讓係數和 OLS 差 4.5%，等於沒有調參。改成這樣之後，Ridge 和 Lasso、ElasticNet 用的是同一種尺度 |
| 2026-12-20 | 有任何特徵缺值的列（20 筆，CCI）不用於訓練，也不用於評估（protocol open item 2） | 所有模型都在同一批資料上比較；缺值太少，不值得另外設計補值規則 |
| 2026-12-20 | Rank IC IR **不年化**；DM 檢定的 Newey-West lag 主要用 4，另以 10 做敏感度分析（protocol open items 5、7） | 5 日 target 互相重疊，年化會誇大結果。lag 4 是 protocol 規定的下限 |
| 2026-12-20 | 每組參數每年 v 只訓練一次（v = 2018–2025），同時供 inner 評分和 outer 預測使用 | 每個 fold 的訓練資料和參數清單都相同，所以結果和 protocol 的逐 fold 做法完全一樣，計算量約只剩 1/4。測試已確認選參數時讀不到 outer test 的預測 |
| 2026-12-20 | Random Forest 改用 **XGBoost 的 RF 模式**（`XGBRFRegressor`，4,096 個分箱），搜尋範圍的數值不變（protocol open item 4） | sklearn 版本最重的一次訓練要 368 秒，全部跑完約需 5–10 小時；新版本最重的一次只要 18 秒。在看到任何 RF 結果之前就已經更換。同樣的參數下，兩者的預測相關係數是 0.965（sklearn 只換 seed 時是 0.98）。256 個分箱只有 0.62，exact 模式又不支援每個節點隨機抽特徵，所以採用 4,096 個分箱 |
| 2026-12-20 | **V1 universe 只當作技術 benchmark**，不代表 2015–2025 年的美股母體（protocol 3.2） | 候選池是 2026 年的 S&P 500 成分股，有成分股的 look-ahead 和 survivorship bias |

---

## 2. Universe 選股結果（已完成）

規則見 `universe_config.yaml` 和 protocol 第 3 節。

**結果**：候選 503 支 → 2014 年底前有價格資料 455 支 → 通過流動性門檻 430 支 → 選出 120 支（88 支流動性領先 + 32 支隨機抽樣）。

- 同一家公司只保留一種股票：以 SEC CIK 判斷，留下成交較活躍的那種（例如 GOOG／GOOGL 只留一個）
- 各產業股數：Financials 17、Industrials 17、IT 15、Health Care 14、Consumer Discretionary 12、Consumer Staples 9、Real Estate 8、Utilities 8、Energy 7、Materials 7、Communication Services 6
- 產業採用現行 GICS 分類（retrospective sector mapping）。Communication Services 是 2018 年才成立的產業

---

## 3. Protocol 沒有涵蓋的補充（已定案，已寫入 `feature_config.yaml`）

### Feature 公式
Protocol 第 5 節只列出特徵名稱。下列公式寫進 `feature_config.yaml` 時以此為準，之後也只在那份 config 維護。

符號：P = 調整後收盤價（yfinance `Adj Close`），r = 日報酬，V = 成交量，C^raw = 只做分割調整、沒做配息調整的收盤價（yfinance `Close`），MA_N = 含當天的過去 N 日平均。

| Feature | 定義 |
|---|---|
| `ret_Nd`（1、5、10、20、60） | P_t / P_{t−N} − 1，simple return |
| `close_maN_ratio` | P_t / MA_N(P) − 1 |
| `vol_Nd` | 過去 N 日日報酬的標準差，不年化 |
| `downside_vol_20d` | sqrt(mean(min(r, 0)²))，20 日 |
| `volume_ma20_ratio` | V_t / MA_20(V) |
| `volume_change_1d` | V_t / V_{t−1} − 1 |
| `dollar_volume_ma20` | log( MA_20(C^raw × V) ) |
| `amihud_20d` | log( MA_20( \|r\| / (C^raw × V) ) × 10⁶ ) |
| `spy_ret_5d`、`spy_ret_20d`、`qqq_ret_5d` | ETF 的 P_t / P_{t−N} − 1 |
| `vix_level` | VIXCLS_t |
| `vix_change_5d` | VIX_t − VIX_{t−5}（點數差） |
| `yield_10y` | DGS10_{t−1} |
| `yield_spread` | DGS10_{t−1} − DGS2_{t−1} |
| `ret_5d_rank`、`ret_20d_rank`、`vol_20d_rank`、`volume_ratio_rank` | 當日 universe 內的百分位排名（0–1），只用當天的資料；`volume_ratio_rank` 排的是 `volume_ma20_ratio` |
| `relative_sector_ret_20d` | ret_20d − 當日同產業**其他**股票 ret_20d 的等權平均（排除自己） |

成交金額用 `Close` × `Volume` 計算，不用 `Adj Close`。`Adj Close` 會隨著之後的配息被回頭修改；`Close` 和 `Volume` 都只做分割調整，兩者相乘剛好等於當天實際的成交金額。

### 資料可用時間（lag policy，暫定）
- OHLCV、VIXCLS：t 日收盤後可用
- DGS10／DGS2：用 t−1 的值。FRED 的 observation date 不等於發布時間，實際採用的規則要記錄在資料處理的 log 裡

### M1 資料檢查結果（2026-12-20 下載）
- 122 支（120 支股票加 SPY、QQQ）全部下載成功，每支都涵蓋 2014-06-02 到 2026-01-30，共 2,935 個交易日，覆蓋率 100%
- 超過 ±50% 的日報酬都是真實事件，**保留不處理**：APA 2020-03-09（石油價格戰）、GL 2024-04-11（做空報告）、PCG 2019-01-14 和 01-24（破產與山火調查結果）
- **CCI 2020-07-31 成交量為 0**，判斷是資料錯誤。計算特徵時把這天的成交量當成缺值
- 沒有任何股票在 2025 年底前停止交易，這和 survivorship bias 的限制一致
- FRED（透過官方 API）：VIXCLS 2,963 筆，DGS10、DGS2 各 2,917 筆，都涵蓋 2014-06-02 到 2026-01-30，最長缺口 2 個工作日（假日）
- 資料品質檢查：0 個 error

### 資料品質檢查（`src/data/validate.py`）
缺失值、重複的 ticker-date、≤ 0 的價格、異常報酬、零成交量、split 和 dividend 調整是否正確、交易日曆是否對齊、每支股票的歷史資料是否完整。

---

## 4. 環境與工具（已定案）

- **conda 環境 `fml`**（Python 3.11）。系統 Python 是 3.9，而且之後可能做 Graph Learning 或用 GPU，所以選 conda
- 套件用 pip 安裝，版本鎖在 `requirements.txt`；`environment.yml` 重建環境時會一併安裝這些套件
- 各步驟之間用檔案溝通（raw → processed → experiments → reports），每一步都能單獨用 `python -m ...` 執行
- 資料檔（`raw/`、`processed/`）不放進 git；股票名單（`data/universe/`）放進 git
- `.env` 用來放 FRED API key，不放進 git

---

## 5. 進度與下一步

**已完成**
- [x] 專案架構、conda 環境、`environment.yml`、`requirements.txt`、README、`.gitignore`
- [x] Universe 選股 pipeline 和 6 個測試
- [x] Experimental protocol 和 `model_config.yaml`
- [x] `git init`

**下一步**
- [ ] 把 V1 universe 的定位和 retrospective sector mapping 寫進 README 和 `universe_config.yaml` 的 limitations
- [ ] 第一次 git commit
- [ ] 建立 GitHub repo 並 push
- [x] **M1 資料下載**：120 支股票加 SPY、QQQ，價格從 2014 年中抓到 2026 年初，以便計算 2025 年的 label；保留未調整的 OHLC、Adj Close、配息與分割資料。FRED 下載 VIXCLS、DGS10、DGS2，並記錄下載時間
- [x] M1 資料品質檢查
- [x] **M2 特徵與 target**：`configs/feature_config.yaml`、`src/features/build.py`，輸出 `data/processed/panel.parquet`。共 331,920 筆（2,766 個交易日 × 120 支），只有 20 筆有缺值（CCI 成交量為 0 的影響範圍）。每筆的 label 區間都是 5 個交易日；截斷測試確認沒有用到未來的資料
- [x] **M3 切分**：`src/validation/splits.py`。6 個 outer fold（測試年 2020–2025）和 27 個 inner fold；每個邊界都 purge 5 個交易日，最後一個 inner validation 年再截掉 5 天（protocol 6.4 第 4 條）。測試已確認，把 purging 或 truncation 關掉時會失敗
- [x] **M4 模型比較**：10 個模型全部完成，結果見 `reports/v1_results.md`。沒有任何模型在 MSE 上贏過 zero predictor；Rank IC 約 0.01，不顯著。Random Forest 用 XGBoost RF 模式在節能核心上跑了 8.2 小時
- [x] **特徵重要性**（protocol 第 11 節）：`reports/v1_feature_importance.md`。排序訊號幾乎全部來自 momentum／volatility 這一類特徵，其中以 `vol_60d` 為主，但它主要是 beta 曝險：接下來 5 天大盤上漲時 Rank IC 是 +0.13，下跌時是 −0.16。V2 應改用依 beta 調整的 target
- [ ] 實測一個 outer fold 的計算時間（protocol open item 4）

其他尚未定案的事項見 protocol 第 13 節。

---

## 變更紀錄
- **v1.0**（2026-12-20）：從規劃對話整理出初版
- **v1.1**（2026-12-20）：依審閱意見修改（universe 定位、target、指標細節等）
- **v1.2**（2026-12-20）：研究期間不納入 2026
- **v1.3**（2026-12-20）：改以 `experimental_protocol.md` 和 `model_config.yaml` 作為實驗設計的主要依據，刪除和它們衝突的內容：
  - open-to-open target 和 demeaned target
  - FS0–FS4 逐步加入特徵
  - 舊的 fold 切分
  - Rank IC 作為選參數的依據
  - early stopping
  - 回測規則
  - 舊的 baseline 清單

  另外記錄了 randomized search 和不做回測這兩項決定。
- **v1.4**（2026-12-20）：特徵公式定案：成交金額和 Amihud 取 log、`vix_change_5d` 用點數差、產業平均排除自己、價格從 2014 年中開始下載
- **v1.5**（2026-12-20）：M2–M4 完成。Ridge 的 alpha 改用每筆樣本的尺度、Random Forest 改用 XGBoost 的 RF 模式；缺值處理、IC 不年化、DM 檢定 lag 等 protocol open items 也已定案
