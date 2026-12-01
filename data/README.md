# Data sources and preparation

The pilot uses the `cais/mmlu` dataset at revision `c30699e8356da336a370243923dbaf21066bb9fe`. Run `python download_assets.py` followed by `python prepare_data.py` from the repository root to fetch missing source files and regenerate the selected split. Twelve subject/split Parquet snapshots and `selected_mmlu.json` record the input questions; `mmlu_manifest.json` records source URLs, hashes and selected indices. Validation supplies the 60 calibration examples; test supplies 60 held-out examples. Duplicate question texts across splits are excluded. The upstream MMLU MIT license is reproduced in `MMLU_LICENSE.txt`.

GSM8K train/test files come from https://github.com/openai/grade-school-math and were downloaded and checked for the `####` answer marker. No GSM8K inference was done. These files are not included in the public repository; the download script fetches them. Large model files are downloaded separately as described in the root README.
