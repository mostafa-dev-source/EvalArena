# EvalArena engineering workspace

## Storage rules for every session

- Check free disk space before and after major operations. Stop work and notify the user below 8 GB. Obtain explicit approval before any operation expected to use over 500 MB of storage.
- Reuse existing virtual environments, dependencies, project directories, Docker images and containers. Do not duplicate environments or checkouts. Avoid persistent build caches and unnecessary image rebuilds.
- Use `pip install --no-cache-dir` for necessary Python installs. Get approval before downloading models, large datasets or Docker images.
- Avoid unnecessary checkpoints, logs, reports and temporary files. Clean up only unnecessary temporary files and caches created during the current task. Never delete existing databases, Docker volumes, source code, credentials, trained models or important experiment results.
- Preserve production quality, functionality, security and test coverage. Reuse the existing implementations. Run relevant tests and verify changes without repeating completed work.
- Update the single progress file `documents/FRONTEND_INTEGRATION_HANDOVER.md` immediately after each meaningful task. Record the current state, files, commands, evidence, limitations and exact next action without secrets.
- Report completed and remaining tasks, files created or modified, test outcomes, installations, storage used and recovered, and remaining free space before finishing. Distinguish directly measured artifacts from changes in system-wide free space.
