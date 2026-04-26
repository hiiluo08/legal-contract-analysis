from __future__ import annotations

from pathlib import Path
from typing import Any


def _load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("config.yaml must be a key-value mapping.")
        return data
    except ImportError:
        # Lightweight fallback if PyYAML is unavailable.
        data: dict[str, Any] = {}
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            data[key.strip()] = value.strip()
        return data


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    # Last-resort decode to avoid dropping a contract file.
    return path.read_text(encoding="latin-1")


def merge_raw_contracts(config_path: str | Path = "config.yaml") -> tuple[int, Path]:
    config = _load_config(config_path)
    raw_dir = Path(str(config.get("raw_contracts_dir", "data/raw/")))
    output_path = Path(str(config.get("input_file", "input/raw_contracts.txt")))

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_contracts_dir does not exist: {raw_dir}")

    txt_files = sorted(
        [path for path in raw_dir.glob("*.txt") if path.is_file()],
        key=lambda item: item.name.lower(),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    chunks: list[str] = []
    for source_path in txt_files:
        marker = f"=== CONTRACT: {source_path.name} ==="
        content = _read_text_file(source_path).rstrip()
        chunks.append(f"{marker}\n{content}".rstrip())

    merged = "\n\n".join(chunks)
    if merged:
        merged += "\n"
    output_path.write_text(merged, encoding="utf-8")

    return len(txt_files), output_path


def main(config_path: str | Path = "config.yaml") -> bool:
    merged_count, output_path = merge_raw_contracts(config_path)
    print(f"[INFO] preprocess: merged {merged_count} contracts into {output_path.as_posix()}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
