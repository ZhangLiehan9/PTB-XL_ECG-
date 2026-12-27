from tempfile import TemporaryDirectory

from train import LOSSES, Path, fit, np, torch, yaml

torch.set_num_threads(2)
rng = np.random.default_rng(42)
cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text())
cfg.update(epochs=3, patience=1, batch_size=4, lr=0.)
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for i, split in enumerate(["train", "val"]):
        ids = np.arange(7, dtype=np.int64) + i * 10
        y = np.eye(5, dtype=np.float32)[ids % 5]
        y[0, 1] = 1
        np.savez(root / f"{split}.npz", x=np.zeros((7, 12, 1000), np.float32),
                 y=y, ecg_id=ids, patient_id=ids)
    for group in LOSSES:
        fit(cfg, group, root, root)
        folder = root / "checkpoints" / group
        assert len((folder / "history.csv").read_text().splitlines()) == 3
        assert torch.load(folder / "best.pt", weights_only=True)["epoch"] == 1
        with np.load(root / "results" / "predictions" / f"{group}_val.npz") as out:
            np.testing.assert_array_equal(out["ecg_id"], ids)
            np.testing.assert_array_equal(out["y"], y)
            assert out["prob"].shape == y.shape and out["prob"].dtype == np.float32
print("PASS")
