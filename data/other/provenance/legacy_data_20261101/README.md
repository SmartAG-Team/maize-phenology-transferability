Historical release archive created on 2026-11-01.

`archive.zip` preserves 7,546 original files (11,157,163,945 uncompressed bytes) under their original repository-relative canonical paths. `index.json` records every member path, size and SHA-256, together with the archive SHA-256 and original directory inventory. Existing layout-manifest hashes matched for all 7,525 applicable payloads.

`verification_before_removal.json` records full container and member verification plus the second source-byte check completed before removal. `cleanup_report.json` records the files and directories removed. `runtime_archive_verification.json` records real legacy-path hash checks after removal, without extraction. `historical_dependency_audit.json` describes historical-only rebuild dependencies identified before the parent runtime changes.

From the project root, verify the complete archive without extracting it:

```sh
.venv/bin/python code/scripts/archive_legacy_data.py --verify-only
```

`simulation.provenance.verify_recorded_hash(path, expected_sha256)` resolves recorded legacy paths and verifies the exact archived member bytes. It does not restore archived files to the working tree. Explicit inspection of one historical member can use `zipfile.ZipFile` with its canonical path from `index.json`.

The current QC observations, weather and fitted results remain outside this archive. The earlier immutable source and data-source snapshot archives retain their separate indexes and behavior.
