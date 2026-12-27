# Historical data-source snapshots

The ZIP retains the exact bytes of sixteen source snapshots formerly stored alongside historical data releases. They record previous analysis, acquisition and model implementations; current executable workflows are under code/, model/ and simulation/.

index.json binds every archive member to its SHA-256 checksum and binds the ZIP itself to its checksum. Members use their location after the five-folder migration. Frozen receipts using original locations are verified through data_paths.resolve_legacy_path and simulation.provenance.verify_recorded_hash. No historical code is imported or executed during that verification.
