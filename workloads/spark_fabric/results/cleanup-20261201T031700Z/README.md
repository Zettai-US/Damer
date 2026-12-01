# Exited experiment-container log archive

Captured before container removal:77 exited experiment containers across four hosts (21,19,18,19 in Spark A–D order). Every container has its exact ID,name,state,image identity,exit code and timestamped Docker log. Published logs are sanitized; original bytes remain protected on-host with hashes in the manifest. Request073 records the capture and sanitization procedure. Application-level raw outputs remain in the serving and window archives.

Removal uses these frozen IDs after this archive is committed and pushed. It checks live state remains exited and removes containers with docker rm, retaining images,volumes,raw result directories and all other containers.
