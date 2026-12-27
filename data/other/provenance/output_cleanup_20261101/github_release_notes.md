Version v1.1.0 updates the public scientific distribution with the complete-source primary benchmark: six models across five frozen spatial folds, 30 callable fitted artifacts, keyed predictions, memberships and selection receipts.

Evaluation now reports ordinary MAE and signed bias on valid predicted dates, counts prediction failures separately, and intersects valid observations for paired comparisons. Archived fits and original training/selection objectives are preserved. Eleven revised PNG figures, Excel plotting data and captions accompany the updated evidence.

The repository uses the portable code/, model/, data/ and paper/figures/ layout. Two new checksummed archives provide the full-source models and revised evaluation evidence. Three unchanged v1.0.0 base-data archives are reused at their original URLs; all 2,369 reused files match the current manifest byte for byte. The five archives together restore all required data/ inputs and results. See README.md and release_assets.json for restoration and reproduction commands. Earlier releases remain unchanged.

Unpublished manuscript text, author administration, review records and submission documents are excluded.

Validation: all 3,144 distributed files verified against SHA-256 hashes after archive restoration; 98 public scientific tests passed with deterministic sequential joblib execution; weather and local-history saved-model examples replayed successfully. The original full local source suite also passed 100 tests. No full-study optimizer reruns or live provider acquisition were performed.
