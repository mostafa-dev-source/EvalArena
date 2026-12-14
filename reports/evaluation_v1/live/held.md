# Evaluation v1 · held

{'planned': 356, 'recorded': 356, 'exceptions': 5, 'passed': 285, 'failed': 67, 'blocked': 4, 'skipped': 0}

Route | Strict accuracy | Macro F1 | Risk recall | False support | Coverage
---|---:|---:|---:|---:|---:
llm | 0.800 | 0.791 | 0.933 | 0.000 | 0.933
nli | 0.900 | 0.896 | 0.933 | 0.000 | 0.967
full | 0.800 | 0.805 | 0.933 | 0.000 | 0.933
selective | 0.800 | 0.805 | 0.933 | 0.000 | 0.933

Route | Correctness agreement | Faithfulness agreement | Relevance agreement | False full
---|---:|---:|---:|---:
llm | 0.808 | 0.840 | 0.962 | 0
nli | 0.808 | 0.880 | 0.962 | 0
full | 0.808 | 0.800 | 0.962 | 0
selective | 0.808 | 0.800 | 0.962 | 0
original | 0.654 | 0.520 | 0.385 | 0
