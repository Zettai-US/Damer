# Exited experiment-container log archive

Captured before container removal:77 exited experiment containers across four hosts (per-host counts below). Every container has its exact ID,name,state,image identity,exit code and timestamped Docker log. Published logs are sanitized; original bytes remain protected on-host with hashes in the manifest. Request073 records the capture and sanitization procedure. Application-level raw outputs remain in the serving and window archives.

Removal uses these frozen IDs after this archive is committed and pushed. It checks live state remains exited and removes containers with docker rm, retaining images,volumes,raw result directories and all other containers.

## Removal receipts

The log archive was pushed as 93c1dd2 before removal. Every frozen full container ID was rechecked as exited, with the same name, before docker rm. All 77 IDs were removed exactly once; all four post-removal prefix inventories are empty. Images, volumes, result directories and other containers remain outside the removal command.

| Host | Removed |
|---|---:|
| spark-44d7 | 18 |
| spark-9773 | 21 |
| spark-d1d8 | 19 |
| spark-d5fe | 19 |

All four removal receipts completed by 2026-12-01T03:19:31Z. Request 074 records the exact bounded removal procedure. Original Docker logs remain protected under the on-host result directory; published sanitized logs and per-file hashes are retained here.
