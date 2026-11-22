"""Fetch a trained checkpoint from W&B, for sessions that only run inference.

Every improvement of a run is uploaded as a version of the artifact <run name>-best (see
SFTTrainer.save_checkpoint), so a later session can try new decoding settings on that
model without training: download best.pth into the run folder the inference cell reads.

    download_checkpoint("webnlg-full-delex-02-best:latest",
                        "expts/webnlg-full-delex-02/checkpoints/best.pth", project="hw4p2")
"""
import shutil
import tempfile
from pathlib import Path


def download_checkpoint(artifact, target, entity=None, project=None):
    """Download the single .pth file of a W&B model artifact to `target`.

    `artifact` is "name:alias" (entity and project are filled in; the entity defaults to
    your W&B default entity) or a full "entity/project/name:alias". Returns
    (version, metadata) so the notebook can print which epoch it loaded.
    """
    import wandb
    api = wandb.Api()
    if artifact.count("/") < 2:
        if not project:
            raise ValueError("Give the W&B project, or a full entity/project/name:alias")
        artifact = f"{entity or api.default_entity}/{project}/{artifact}"
    found = api.artifact(artifact, type="model")
    target = Path(target)
    with tempfile.TemporaryDirectory() as folder:
        files = sorted(Path(found.download(root=folder)).glob("*.pth"))
        if len(files) != 1:
            raise FileNotFoundError(f"{artifact} should hold one .pth file, found {[f.name for f in files]}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(files[0], target)
    return found.version, dict(found.metadata or {})
