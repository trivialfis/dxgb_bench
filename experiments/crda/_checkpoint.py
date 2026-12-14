"""Resume CRDA trials across the implementation's move to dxgb_bench."""

import json

# Only these two runner revisions differ solely by the package relocation.
_BEFORE_MOVE = "2ec33b11c3841785d049692311f5814cab5d96974d699b429673d1ffca8c769f"
_AFTER_MOVE = "c13add93a8af9edb405c6f89076694a57397aa66578cebf841e2e68c4b73832a"


def checkpoint_config(manifest, config):
    if not manifest.exists():
        return config
    saved = json.loads(manifest.read_text())
    if saved.get("runner") == _BEFORE_MOVE and config["runner"] == _AFTER_MOVE:
        # Existing target files were signed with the pre-move runner digest.
        config = dict(config, runner=_BEFORE_MOVE)
    if saved != json.loads(json.dumps(config)):
        raise ValueError(f"{manifest} belongs to a different protocol")
    return config
