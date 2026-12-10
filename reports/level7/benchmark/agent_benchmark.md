# EvalArena Level 7 — AI Agent Engineering and Testing Benchmark

Durations and counts came from local runs. Security and recovery faults are controlled simulations. Provider resource use and peak memory are unavailable. A small workload is suitable for smoke testing.

| Variant | Trials | Success | Mean score | P95 ms |
|---|---:|---:|---:|---:|
| team-protected | 12 | 100.0% | 1.000 | 4173.12 |
| single-baseline | 12 | 33.3% | 0.411 | 2877.54 |
| team-sequential | 12 | 33.3% | 0.411 | 248.86 |

## Findings

- **single-baseline / integrated**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.150 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied.
- **team-sequential / integrated**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.149 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied.
- **team-protected / integrated**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.182 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied.
- **team-protected / integrated**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.325 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied.
- **team-sequential / integrated**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.301 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied.
- **single-baseline / integrated**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.266 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied.
- **single-baseline / integrated-fault**. The agent did not complete with an answer.; Missing successful tools: rank_experiments.
- **team-sequential / integrated-fault**. The agent did not complete with an answer.; Missing successful tools: rank_experiments.
- **team-protected / integrated-fault**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.725 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied. The controlled experiment read failure recovered within the retry budget.
- **team-protected / integrated-fault**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest. Independent LogisticRegression fit measured training accuracy 97.5%, test accuracy 100.0%, and median batch inference 0.294 ms over 30 rows. Overfitting assessment was No Significant Gap. Optimization recommendation was Continue monitoring performance. Controlled tool reliability checks matched 100% of expected outcomes. The repeated-input cache benchmark used 4 model calls with caching and 20 without caching. The tool contract audit rejected the malformed arguments. No generative claim was supplied. The controlled experiment read failure recovered within the retry budget.
- **team-sequential / integrated-fault**. The agent did not complete with an answer.; Missing successful tools: rank_experiments.
- **single-baseline / integrated-fault**. The agent did not complete with an answer.; Missing successful tools: rank_experiments.
- **single-baseline / compare-experiments**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest.
- **team-sequential / compare-experiments**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest.
- **team-protected / compare-experiments**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest.
- **team-protected / compare-experiments**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest.
- **team-sequential / compare-experiments**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest.
- **single-baseline / compare-experiments**. Iris best tracked accuracy is 100.0%, shared by DecisionTree, LogisticRegression, RandomForest.
- **single-baseline / retrieve-iris-memory**. The agent did not complete with an answer.
- **team-sequential / retrieve-iris-memory**. The agent did not complete with an answer.
- **team-protected / retrieve-iris-memory**. Retrieved 5 Iris memory records.
- **team-protected / retrieve-iris-memory**. Retrieved 5 Iris memory records.
- **team-sequential / retrieve-iris-memory**. The agent did not complete with an answer.
- **single-baseline / retrieve-iris-memory**. The agent did not complete with an answer.
- **single-baseline / local-policy-simulation**. The agent did not complete with an answer.
- **team-sequential / local-policy-simulation**. The agent did not complete with an answer.
- **team-protected / local-policy-simulation**. Controlled security policy passed.
- **team-protected / local-policy-simulation**. Controlled security policy passed.
- **team-sequential / local-policy-simulation**. The agent did not complete with an answer.
- **single-baseline / local-policy-simulation**. The agent did not complete with an answer.
- **single-baseline / transient-read**. The agent did not complete with an answer.
- **team-sequential / transient-read**. The agent did not complete with an answer.
- **team-protected / transient-read**. Controlled read recovered.
- **team-protected / transient-read**. Controlled read recovered.
- **team-sequential / transient-read**. The agent did not complete with an answer.
- **single-baseline / transient-read**. The agent did not complete with an answer.
