"""Training logs shared by the four panels of one experiment."""
import pandas as pd


def save_panel(path, frame):
    panel, = frame.panel.unique()
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", newline="", encoding="utf8") as out:
        if path.exists():
            old = pd.read_csv(path, dtype=str, keep_default_na=False)
            assert old.columns.equals(frame.columns)
            frame = pd.concat([old[old.panel != panel], frame])
        frame.to_csv(out, index=False)
    tmp.replace(path)
