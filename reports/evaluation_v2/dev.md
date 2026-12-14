# Evaluation v1 · dev

{'planned': 438, 'recorded': 438, 'exceptions': 6, 'passed': 354, 'failed': 53, 'blocked': 5, 'skipped': 26}

Route | Strict accuracy | Macro F1 | Risk recall | False support | Coverage
---|---:|---:|---:|---:|---:
llm | 0.800 | 0.826 | 0.933 | 0.000 | 0.933
nli | 0.933 | 0.930 | 0.933 | 0.000 | 0.967
full | 0.800 | 0.826 | 0.933 | 0.000 | 0.933
selective | 0.800 | 0.826 | 0.933 | 0.000 | 0.933
adaptive | 0.900 | 0.896 | 0.933 | 0.000 | 0.967

Route | Correctness agreement | Faithfulness agreement | Relevance agreement | False full
---|---:|---:|---:|---:
llm | 0.846 | 0.760 | 0.885 | 0
nli | 0.846 | 0.920 | 0.885 | 0
full | 0.846 | 0.760 | 0.885 | 0
selective | 0.846 | 0.760 | 0.885 | 0
adaptive | 0.846 | 0.880 | 0.885 | 0

Reference alignment agreement 0.923. The table above uses the prior independent correctness judge.
