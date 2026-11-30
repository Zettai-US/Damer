# E2 four-stage startup failure, request 014

Source 8e038f878e5a0dd186b8f78e36f4749e2c65ad34. All four host processes exited 1 before any pipeline measurement. Cold image builds completed on spark-d1d8 and spark-44d7, but their containers failed in manifest.py with KeyError HOST: sudo stripped environment variables referenced by Docker pass-through options. spark-9773 and spark-d5fe consequently timed out establishing adjacent control connections. No native four-stage correctness or timing result was collected. Original logs, available manifests, topology inventories, plans, image-build logs and request are retained.

The retry passes HOST, HOSTS, RANK and REQ_ID as explicit Docker environment values, so sudo cannot remove their values. The physical ring, numerical implementation and measurement settings are unchanged. Existing two-stage validation remains separate evidence. Missing host manifests are not reconstructed as measurements.
