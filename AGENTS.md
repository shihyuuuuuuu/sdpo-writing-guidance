# Project Guidelines (`sdpo_feedback`)

## 1. Environment & Common Commands
- **Python 環境**：優先使用專案虛擬環境 `.venv/bin/python`（或 `uv run python`）。
- **Phase 1 訓練（Style-Aligned Story Continuation）**：
  ```bash
  bash ./scripts/eval_online_sdpo.sh --run_id <name> [overrides...]
  ```
  - 參數預設讀自 `.env`，可直接以 CLI flag 覆寫（支援 `--dry-run` 預覽指令）。
- **Phase 2 訓練（User Simulator / Feedback Model）**：
  ```bash
  RUN_ID=<name> bash ./scripts/train_phase2.sh [overrides...]
  ```
- **重建所有實驗報告與總表**：
  ```bash
  .venv/bin/python scripts/generate_reports.py
  ```

## 2. Repository Map
- `online_sdpo/`：核心訓練與評估邏輯（`eval_online_sdpo.py`、`train_phase2_simulator.py`、`online_sdpo_updater.py`、`helpers/`）。
- `prompts/`：Writer、Critic、Judge 的 prompt 模板。
- `judge/`：Local / OpenAI pairwise judge 實作。
- `scripts/`：訓練入口 shell scripts、報告產生與輔助評估腳本。
- `eval/`：每次實驗的輸出目錄（含自動產出的 `report.md`、`eval_metrics.png` 與總表 `SUMMARY.md` / `summary.csv`）。
- `docs/EXPERIMENT_JOURNAL.md`：研究日誌（記錄實驗 Insight 與里程碑）。
- **避免無故掃描或修改**：`data/`、`books/`、`papers/`、`eval_old/`，以及外部 checkpoint 目錄 `/shareData/shihyu/outputs/`（禁止覆蓋或刪除既有 checkpoint）。

## 3. Experiment Tracking & Journal Rules
- **開工前先同步脈絡**：規劃新實驗、調參或分析結果前，先閱讀 `eval/SUMMARY.md` 與 `docs/EXPERIMENT_JOURNAL.md`（若剛有手動跑的新實驗，可先跑 `.venv/bin/python scripts/generate_reports.py` 更新總表）。
- **自動報告機制**：`eval_online_sdpo.py` 與 `train_phase2_simulator.py` 結束（或中斷）時會自動在 `eval/<run_id>/` 產生 `report.md` + `eval_metrics.png`，並更新 `eval/SUMMARY.md` 與 `eval/summary.csv`。
- **Agent 跑實驗必寫日誌**：凡是由 Agent 執行的實驗、完成的診斷分析、或達成的重要里程碑，結束後**必須自動在 `docs/EXPERIMENT_JOURNAL.md` 最上方新增一則條目**（包含 Run 連結、動機、關鍵數據、Insight 與下一步）。
- **跑實驗前先檢查**：
  1. 用 `nvidia-smi` 確認 GPU 可用，**禁止** kill 非本次啟動的 GPU process。
  2. 改動核心訓練邏輯後，先跑小步數 smoke test 確認無 OOM / shape mismatch 再開正式長訓練。
  3. 訓練 log 導向檔案查看關鍵行，不要將大量進度條直接印滿終端機。

## 4. Clean Code & Editing Rules
我很尊崇 clean code，所以請確保你寫的程式有良好的可讀性、適當的物件包裝、並且足夠優雅，我非常不希望在 agent 的幫忙快速迭代下，幾個回合我就看不懂我的程式在寫什麼，或是 code base 越來越亂，反而需要大量時間來理解與重構。
- **最小改動原則（Minimal Diff）**：只修改與當前任務直接相關的程式碼，不要順手重構或重排無關檔案。
- **實驗變體用參數控制**：新增實驗選項一律透過 CLI flag / config / `.env` 控制，禁止在核心 trainer 堆疊硬編碼 hack 分支。
- **不留死碼**：不要把舊程式碼註解掉留著（歷史版本由 git 保存）。
- **大改動先提案**：若修改會影響超過 3 個檔案或變更共用介面（config schema / updater / evaluator / prompt 格式），先列出計畫並確認後再動手。
- **改完必驗**：修改 Python 程式碼後，至少確認語法與 import 正常（或跑相關最小驗證）。