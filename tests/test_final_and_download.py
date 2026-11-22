"""promote_last_to_best (train + dev runs) and download_checkpoint (inference-only sessions)."""
import sys
import types

import torch

from tests.test_sft_trainer import trainer


def test_promote_last_to_best_keeps_final_epoch_weights_only(tmp_path):
    from hw4lib.utils.sft_experiment import load_base_weights
    t = trainer(tmp_path)
    t.current_epoch = 3
    with torch.no_grad():
        t.model.table.weight.fill_(0.5)
    t.save_checkpoint("last.pth")
    path = t.promote_last_to_best()
    assert path == t.best_model_path
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert "optimizer_state_dict" not in payload and payload["epoch"] == 3
    fresh = trainer(tmp_path, name="fresh")
    load_base_weights(fresh.model, path)
    assert torch.equal(fresh.model.table.weight, t.model.table.weight)


def test_download_checkpoint_resolves_name_and_copies_the_file(tmp_path, monkeypatch):
    from hw4lib.utils.checkpoints import download_checkpoint
    requested = []

    class FakeArtifact:
        version, metadata = "v8", {"epoch": 10, "best_metric": 65.2}

        def download(self, root):
            (tmp_path / "dl").mkdir(exist_ok=True)
            (tmp_path / "dl" / "best.pth").write_bytes(b"weights")
            return str(tmp_path / "dl")

    class FakeApi:
        default_entity = "me"

        def artifact(self, name, type=None):
            requested.append((name, type))
            return FakeArtifact()

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=FakeApi))
    target = tmp_path / "expts" / "run" / "checkpoints" / "best.pth"
    version, metadata = download_checkpoint("run-best:latest", target, project="hw4p2")
    assert requested == [("me/hw4p2/run-best:latest", "model")]
    assert target.read_bytes() == b"weights" and version == "v8" and metadata["epoch"] == 10
    download_checkpoint("team/proj/run-best:v2", target, entity="ignored", project="ignored")
    assert requested[-1] == ("team/proj/run-best:v2", "model")
