# Original source provenance

`source.zip` preserves the exact source tree before the model/simulation reorganization, including superseded paper versions. `index.json` records the archive checksum and the SHA-256 of each original file. These files are historical evidence, rather than an additional active implementation.

The current paper uses only the five model folders in `model/`, with matching calibration and validation folders in `simulation/`. Historical fitted receipts retain their original hashes. `simulation.provenance.verify_recorded_hash` explicitly verifies an original version against the archived bytes when its old path has been removed or changed. It never substitutes an archived checksum for the checksum of a current source file. New calibration receipts identify the actual current sources.
