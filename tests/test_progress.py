import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pretrained_model  # noqa: E402
import progress  # noqa: E402


def test_track_prints_percent_and_restores_hook(tmp_path, monkeypatch, capsys):
    log = tmp_path / "run.log"
    monkeypatch.setenv("PROGRESS_LOG", str(log))
    monkeypatch.setenv("PROGRESS_STEP", "4")
    progress.start_step(200)
    with progress.track("vit5 | demo", 100):
        for done in range(16, 101, 16):  # mô phỏng các batch 16 câu của ViT5
            pretrained_model.PROGRESS_HOOK(min(done, 100), 100)
        pretrained_model.PROGRESS_HOOK(100, 100)
    assert pretrained_model.PROGRESS_HOOK is None
    lines = log.read_text(encoding="utf-8").splitlines()
    assert "0/100 câu (0%)" in lines[0] and "100/100 câu (100%)" in lines[-1]
    assert "bước 4: 50%" in lines[-1] and "toàn kế hoạch: 68%" in lines[-1]  # 5+45+5 + 25*0.5
    with progress.track("ml | demo", 100):  # mô hình không gọi hook vẫn in 0% và 100%
        pass
    assert "bước 4: 100%" in log.read_text(encoding="utf-8").splitlines()[-1]
    assert "100/100" in capsys.readouterr().out
