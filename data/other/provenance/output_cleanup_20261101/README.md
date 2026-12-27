# Output cleanup, 1 November 2026

retained_output_history.zip preserves unique numerical pilot/results files, source snapshots, revision scripts, verification receipts and logs from the former outputs directory. history_index.json binds each retained file to its original path, archive member, byte size and SHA-256 checksum. Identical payloads share an archive member. Scientific files already preserved elsewhere in the repository were excluded from this history archive when their bytes matched the repository manifest.

removed_output_inventory.json records the temporary files and symlinks removed. Large old manuscript/release packages, repeated renderings, temporary publication checkout, caches and reproducible outputs were removed. Symlink targets were not followed or removed. The historical publication receipt and cleanup-request draft remain directly available in this folder.

Current model implementations, trained parameters, observations, weather, retained simulation results and the delivered paper remain in their canonical directories. outputs is reserved for disposable new runs.
