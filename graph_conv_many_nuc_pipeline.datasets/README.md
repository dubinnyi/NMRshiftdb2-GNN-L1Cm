# NMRShiftDB2 Pickle Datasets (`graph_conv_many_nuc_pipeline.datasets`)

[English](#english) | [Русский](#русский)

---

<a id="english"></a>
## English

This directory stores pre-processed NMRShiftDB2 datasets in `.pickle` format (`MAX_N = 64`, including explicit hydrogens, allowed elements `H, C, N, O, F, P, S, Cl`) used by `respredict_pipeline.py` and evaluation scripts.

### Naming Convention

```text
graph_conv_many_nuc_pipeline.data.{nucleus}.nmrshiftdb_hconfspcl_nmrshiftdb.aromatic.{max_n}.{cv_i}.mol_dict.pickle
```

- `{nucleus}`: `13C` or `1H`
- `{max_n}`: maximum atom count including explicit hydrogens (`64`)
- `{cv_i}`: dataset version / split index passed via `--cv_i` to `respredict_pipeline.py`

### Dataset Summary

| `cv_i` | Nuclei | Split | Spectra (train / val / test) | Total shifts | Min shifts | Description |
|---|---|---|---|---|---|---|
| **`0`** | `13C` | 2-way (80 / 20) | 26,913 (21,523 / — / 5,390) | 266,843 | 1 | Original publication dataset (*Jonas & Kuhn, 2019*) |
| **`1`** | `1H` | 2-way (80 / 20) | 12,806 (10,252 / — / 2,554) | 86,677 | 1 | Original publication dataset (*Jonas & Kuhn, 2019*) |
| **`3`** | `13C`, `1H` | 2-way (80 / 20) | `13C`: 32,093 (25,674 / — / 6,419)<br>`1H`: 15,311 (12,248 / — / 3,063) | `13C`: 321,998<br>`1H`: 99,440 | 1 | Early rebuild from updated 2D SDF (`sd_to_pickle.py` v0) |
| **`5`** | `1H` only | 2-way (80 / 20) | `1H`: 12,806 (10,252 / — / 2,554) | `1H`: 100,589 | 1 | Original `cv_i=1` with CH₂ proton annotations fixed (`fix_1h_ch2_dataset.py`) |
| **`6`** | `13C`, `1H` | 3-way (80 / 10 / 10) | `13C`: 34,563 (27,543 / 3,506 / 3,514)<br>`1H`: 13,983 (11,179 / 1,392 / 1,412) | `13C`: 357,520<br>`1H`: 138,792 | 1 | Merged 3D+2D NMRShiftDB2 + original pickles, CH₂/CH₃ cleaned, leak-free canonical SMILES 3-way split |
| **`7`** | `13C`, `1H` | 3-way (50 / 25 / 25) | `13C`: 34,563 (17,303 / 8,484 / 8,776)<br>`1H`: 13,983 (6,984 / 3,459 / 3,540) | `13C`: 357,520<br>`1H`: 138,792 | 1 | Same combined database as `cv_i=6`, re-split 50/25/25 for Round 1 of the two-round consistency experiment (`exp_50_25_25`) |
| **`8`** | `13C`, `1H` | 3-way (50 / 25 / 25) | `13C`: 30,123 (15,223 / 7,326 / 7,574)<br>`1H`: 11,229 (5,684 / 2,735 / 2,810) | `13C`: 333,708<br>`1H`: 126,849 | 5 | Cleaned version of `cv_i=7` for Round 2 (`n_signals >= 5` and Round 1 ICC-NLL outlier molecules removed) |

### Version Details

- **`cv_i=0` (`13C`) and `cv_i=1` (`1H`) — Original Publication Reference**  
  Provided with the original repository (*Jonas & Kuhn, J. Cheminform. 2019*). Top-level dict keys: `['train_df', 'test_df', 'MAX_N', 'spectra_config', 'tgt_nucs']`. DataFrame columns: `['molecule_id', 'rdmol', 'spectra_ids', 'value']`.
- **`cv_i=3` (`13C`, `1H`) — First 2D SDF Rebuild**  
  Built with the initial version (`v0`) of `sd_to_pickle.py` from `nmrshiftdb2withsignals.sd` (2D SDF, first spectrum per record, 80/20 train/test split, no 3D conformer repair, no CH₂/CH₃ cleanup).
- **`cv_i=5` (`1H`) — CH₂-Fixed Variant of `cv_i=1`**  
  Derived directly from `cv_i=1` via `fix_1h_ch2_dataset.py` preserving the exact same 12,806 molecules, train/test split, and metadata columns (`molecule_id`, `spectra_ids`, `spectra_config`). For every CH₂ group:
  1. If only 1 of the 2 protons had an assigned shift, that shift was copied to its partner (+13,912 shifts total: 86,677 → 100,589; spectra with ≥5 shifts increased from 8,644 to 9,541).
  2. If both diastereotopic CH₂ protons had differing shifts, they were sorted ascending along atom index order (`h1 < h2` → `min`, `max`).
- **`cv_i=6` (`13C`, `1H`) — Unified 3D+2D 3-Way Dataset (80 / 10 / 10)**  
  Built with the updated `sd_to_pickle.py` by merging `nmrshiftdb2withsignals_3d.sd` (3D SDF), `nmrshiftdb2withsignals.sd` (2D SDF with ETKDGv3 3D conformer generation), and the original `cv_i=0, 1` pickles. Includes exact-spectrum deduplication, CH₃/CH₂ conflict cleanup (dropping conflicting CH₃ groups, filling/sorting CH₂ groups), shift range filtering (`13C`: −20..260 ppm, `1H`: −5..25 ppm), and deterministic canonical-SMILES 3-way splitting (`train_df` / `val_df` / `test_df`) with zero cross-split or cross-nucleus leakage. Default null-model parameters in `nmr_consistency_test.py` are calibrated on `cv_i=6`.
- **`cv_i=7` (`13C`, `1H`) — 50 / 25 / 25 Split for Round 1 (`exp_50_25_25`)**  
  Contains the exact same spectra and shifts as `cv_i=6` (34,563 `13C` / 13,983 `1H`), re-split 50% train / 25% val / 25% test by canonical SMILES for the two-round outlier-filtering experiment (`exp_50_25_25`). The subset with ≥5 signals comprises 31,442 `13C` and 11,732 `1H` spectra (43,174 total).
- **`cv_i=8` (`13C`, `1H`) — Outlier-Cleaned 50 / 25 / 25 Dataset for Round 2 (`exp_50_25_25`)**  
  Derived from `cv_i=7` by removing:
  1. All spectra with fewer than 5 signals (3,121 `13C` and 2,251 `1H` spectra; strictly `min_shifts = 5`).
  2. Molecules rejected by the Round 1 ICC-NLL consistency test at α = 0.05 (1,177 unique molecules out of 31,055, removing 1,319 `13C` and 503 `1H` spectra; 1,822 spectra total).

### Pickle Schema & Environment Compatibility

Each `.pickle` file stores a Python `dict` with:
- `train_df`, `test_df`, and (for `cv_i >= 6`) `val_df`: `pandas.DataFrame` with at least columns `rdmol` (RDKit `Mol` with explicit H atoms) and `value` (`[{atom_idx: shift_ppm}]`).
- `tgt_nucs`: `['13C']` or `['1H']`.
- `MAX_N`: `64`.

> **Note:** Production pickles are serialized for `pandas < 2` and `numpy < 2` (conda environment `nmrshift`). When inspecting under `pandas >= 2` / `numpy >= 2`, use `load_pickle_compat()` from `sd_to_pickle.py`.

### Usage Example

```bash
conda activate nmrshift
python3.10 respredict_pipeline.py --nucleus 13C --cv_i 6
python3.10 respredict_pipeline.py --nucleus 1H --cv_i 6
```

---

<a id="русский"></a>
## Русский

В этой папке хранятся предобработанные датасеты NMRShiftDB2 в формате `.pickle` (`MAX_N = 64` с учётом явных атомов водорода, допустимые элементы `H, C, N, O, F, P, S, Cl`), используемые в `respredict_pipeline.py` и скриптах статистического анализа.

### Формат имён файлов

```text
graph_conv_many_nuc_pipeline.data.{nucleus}.nmrshiftdb_hconfspcl_nmrshiftdb.aromatic.{max_n}.{cv_i}.mol_dict.pickle
```

- `{nucleus}` — ядро (`13C` или `1H`);
- `{max_n}` — максимальное число атомов с явными водородами (`64`);
- `{cv_i}` — индекс версии/разбиения датасета, передаваемый через `--cv_i` в `respredict_pipeline.py`.

### Сводная таблица датасетов

| `cv_i` | Ядра | Разбиение | Спектры (train / val / test) | Всего сдвигов | Мин. сдвигов | Описание |
|---|---|---|---|---|---|---|
| **`0`** | `13C` | 2-way (80 / 20) | 26 913 (21 523 / — / 5 390) | 266 843 | 1 | Оригинальный датасет из публикации (*Jonas & Kuhn, 2019*) |
| **`1`** | `1H` | 2-way (80 / 20) | 12 806 (10 252 / — / 2 554) | 86 677 | 1 | Оригинальный датасет из публикации (*Jonas & Kuhn, 2019*) |
| **`3`** | `13C`, `1H` | 2-way (80 / 20) | `13C`: 32 093 (25 674 / — / 6 419)<br>`1H`: 15 311 (12 248 / — / 3 063) | `13C`: 321 998<br>`1H`: 99 440 | 1 | Первая пересборка из обновлённого 2D SDF (`sd_to_pickle.py` v0) |
| **`5`** | только `1H` | 2-way (80 / 20) | `1H`: 12 806 (10 252 / — / 2 554) | `1H`: 100 589 | 1 | Оригинальный `cv_i=1` с исправленными аннотациями CH₂-протонов (`fix_1h_ch2_dataset.py`) |
| **`6`** | `13C`, `1H` | 3-way (80 / 10 / 10) | `13C`: 34 563 (27 543 / 3 506 / 3 514)<br>`1H`: 13 983 (11 179 / 1 392 / 1 412) | `13C`: 357 520<br>`1H`: 138 792 | 1 | Объединённый 3D+2D NMRShiftDB2 + исходные pickle, чистка CH₂/CH₃, 3-way сплит по каноническим SMILES без утечек |
| **`7`** | `13C`, `1H` | 3-way (50 / 25 / 25) | `13C`: 34 563 (17 303 / 8 484 / 8 776)<br>`1H`: 13 983 (6 984 / 3 459 / 3 540) | `13C`: 357 520<br>`1H`: 138 792 | 1 | Та же объединённая база, что и `cv_i=6`, переразбитая 50/25/25 для Раунда 1 эксперимента `exp_50_25_25` |
| **`8`** | `13C`, `1H` | 3-way (50 / 25 / 25) | `13C`: 30 123 (15 223 / 7 326 / 7 574)<br>`1H`: 11 229 (5 684 / 2 735 / 2 810) | `13C`: 333 708<br>`1H`: 126 849 | 5 | Очищенная версия `cv_i=7` для Раунда 2 (`n_signals >= 5` + удалены выбросы по ICC-NLL тесту Раунда 1) |

### Подробное описание версий

- **`cv_i=0` (`13C`) и `cv_i=1` (`1H`) — эталонные файлы из статьи**  
  Входят в исходный репозиторий (*Jonas & Kuhn, J. Cheminform. 2019*). Ключи словаря: `['train_df', 'test_df', 'MAX_N', 'spectra_config', 'tgt_nucs']`. Колонки таблиц: `['molecule_id', 'rdmol', 'spectra_ids', 'value']`.
- **`cv_i=3` (`13C`, `1H`) — первая пересборка из 2D SDF**  
  Сформированы ранней версией (`v0`) скрипта `sd_to_pickle.py` из `nmrshiftdb2withsignals.sd` (только первый спектр на запись, разбиение 80/20 без `val_df`, без генерации 3D-координат и без чистки CH₂/CH₃).
- **`cv_i=5` (`1H`) — версия `cv_i=1` с исправленными CH₂-протонами**  
  Получен из авторского `cv_i=1` скриптом `fix_1h_ch2_dataset.py` с сохранением тех же 12 806 молекул, сплита и метаданных (`molecule_id`, `spectra_ids`, `spectra_config`). Для каждой CH₂-группы:
  1. Если был размечен только 1 из 2 протонов, его сдвиг скопирован на второй протон (+13 912 сдвигов: 86 677 → 100 589; число спектров с ≥5 сигналами выросло с 8 644 до 9 541).
  2. Если у диастереотопных протонов CH₂ были два разных сдвига, они упорядочены по возрастанию в порядке индексов атомов (`h1 < h2` → `min`, `max`).
- **`cv_i=6` (`13C`, `1H`) — основной объединённый 3D+2D датасет (80 / 10 / 10)**  
  Собран актуальной версией `sd_to_pickle.py` путём объединения `nmrshiftdb2withsignals_3d.sd` (3D SDF), `nmrshiftdb2withsignals.sd` (2D SDF с восстановлением 3D-геометрии через ETKDGv3) и старых pickle-файлов (`cv_i=0, 1`). Включает дедупликацию спектров, очистку конфликтующих CH₃/CH₂-групп, фильтрацию диапазонов сдвигов (`13C`: −20..260 ppm, `1H`: −5..25 ppm) и детерминированное 3-way разбиение (`train_df` / `val_df` / `test_df`) по каноническим SMILES без утечек между сплитами и ядрами. Параметры нулевой модели по умолчанию в `nmr_consistency_test.py` откалиброваны на `cv_i=6`.
- **`cv_i=7` (`13C`, `1H`) — разбиение 50 / 25 / 25 для Раунда 1 (`exp_50_25_25`)**  
  Содержит ровно тот же набор спектров и сдвигов, что и `cv_i=6` (34 563 для `13C` и 13 983 для `1H`), но переразбитый в пропорции 50% train / 25% val / 25% test по каноническим SMILES для двухэтапного эксперимента фильтрации выбросов (`exp_50_25_25`). Подмножество с ≥5 сигналами включает 31 442 спектра `13C` и 11 732 спектра `1H` (43 174 всего).
- **`cv_i=8` (`13C`, `1H`) — очищенная версия `cv_i=7` для Раунда 2 (`exp_50_25_25`)**  
  Получена из `cv_i=7` удалением:
  1. Всех спектров с числом сигналов `< 5` (3 121 для `13C` и 2 251 для `1H`; строго `min_shifts = 5`).
  2. Молекул, не прошедших ICC-NLL тест согласованности в Раунде 1 при α = 0.05 (1 177 уникальных молекул из 31 055, что соответствует удалению 1 319 спектров `13C` и 503 спектров `1H`; всего 1 822 спектра).

### Структура `.pickle` и совместимость окружения

Каждый `.pickle`-файл хранит словарь `dict`:
- `train_df`, `test_df` и (для `cv_i >= 6`) `val_df` — таблицы `pandas.DataFrame` с колонками `rdmol` (молекула RDKit с явными водородами) и `value` (`[{atom_idx: shift_ppm}]`);
- `tgt_nucs` — `['13C']` или `['1H']`;
- `MAX_N` — `64`.

> **Примечание:** Рабочие `.pickle`-файлы сериализованы под `pandas < 2` и `numpy < 2` (conda-окружение `nmrshift`). Для чтения в окружениях с `pandas >= 2` / `numpy >= 2` используйте `load_pickle_compat()` из `sd_to_pickle.py`.

### Пример запуска

```bash
conda activate nmrshift
python3.10 respredict_pipeline.py --nucleus 13C --cv_i 6
python3.10 respredict_pipeline.py --nucleus 1H --cv_i 6
```
