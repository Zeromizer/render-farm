# Vendored: ptr_core.py

- Source: https://github.com/Mantux775/ComfyUI-and-side-Projects, folder "Product Text Restore/ComfyUI-ProductTextRestore"
- Upstream commit: e50c9cc7821e786836e7f1411be63ce3b6b50445 (release product-text-restore-v1.1.0)
- Licence: MIT, see LICENSE-ptr_core (Copyright (c) 2026 Mantux775)
- Unmodified. Everything specific to plates (outline lock, path repair, run choice, checks) lives in restore.py,
  so a new upstream ptr_core.py can be dropped in and re-tested with tests/test_plate_restore.py.
