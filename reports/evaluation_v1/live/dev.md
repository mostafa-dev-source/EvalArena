# Evaluation v1 · dev

{'planned': 356, 'recorded': 356, 'exceptions': 5, 'passed': 249, 'failed': 77, 'blocked': 4, 'skipped': 26}

Route | Strict accuracy | Macro F1 | Risk recall | False support | Coverage
---|---:|---:|---:|---:|---:
llm | 0.767 | 0.784 | 0.933 | 0.000 | 0.933
nli | 0.833 | 0.816 | 0.867 | 0.067 | 0.967
full | 0.767 | 0.784 | 0.933 | 0.000 | 0.933
selective | 0.767 | 0.777 | 0.867 | 0.067 | 0.933

Route | Correctness agreement | Faithfulness agreement | Relevance agreement | False full
---|---:|---:|---:|---:
llm | 0.846 | 0.760 | 0.115 | 0
nli | 0.846 | 0.840 | 0.115 | 1
full | 0.846 | 0.760 | 0.115 | 0
selective | 0.846 | 0.760 | 0.115 | 1
