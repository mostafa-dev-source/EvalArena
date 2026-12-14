# Fresh validation

Frozen before model evaluation on 14 December 2026. SHA256 c653d40e2fba4de553489d7b2f4358329c8ff047e1508335c9e9fca433ee6fad. 32 new synthetic cases. Single author, no independent adjudication. v1 held was reviewed for errors and is now diagnostic only. Development uses v1 dev. No threshold tuning on this split.

Select NLI as the development candidate (28/30 vs adaptive 27/30, other routes 24/30, zero false support). Compare all five on identical inputs. Keep the 0.8 threshold, strict missing-as-wrong accounting, original release criteria and guarded default. Count quarantines as unavailable, never as correct classifications. Correctness is the smaller of reference support and reference coverage. The separate relevance judge and evidence-only faithfulness do not affect that number. No changes based on these predictions without a new holdout.
