from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import requests


NP_POS_TAGS = {"N", "Nc", "Np", "Nu", "M", "L", "P"}
DEFAULT_VNCORENLP_JAR_URL = (
    "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/VnCoreNLP-1.2.jar"
)
DEFAULT_VNCORENLP_ZIP_URL = "https://github.com/vncorenlp/VnCoreNLP/archive/refs/heads/master.zip"
MODEL_SENTINEL = Path("models/wordsegmenter/wordsegmenter.rdr")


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
        data: dict[str, Any] = {}
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, value = line.split(":", 1)
            data[key.strip()] = value.strip()
        return data


def _download_vncorenlp_jar(target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(DEFAULT_VNCORENLP_JAR_URL, stream=True, timeout=120)
    response.raise_for_status()

    with target_path.open("wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 512):
            if chunk:
                file.write(chunk)


def _download_file(url: str, target_path: Path) -> None:
    response = requests.get(url, stream=True, timeout=180)
    response.raise_for_status()
    with target_path.open("wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 512):
            if chunk:
                file.write(chunk)


def _ensure_vncorenlp_models(vncorenlp_dir: Path, step_name: str) -> None:
    sentinel = vncorenlp_dir / MODEL_SENTINEL
    if sentinel.exists():
        return

    print(
        f"[INFO] {step_name}: downloading VnCoreNLP models to "
        f"{(vncorenlp_dir / 'models').as_posix()} ..."
    )

    vncorenlp_dir.mkdir(parents=True, exist_ok=True)
    archive_path = vncorenlp_dir / "_vncorenlp_master.zip"
    _download_file(DEFAULT_VNCORENLP_ZIP_URL, archive_path)

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            with zipfile.ZipFile(archive_path, "r") as zip_ref:
                zip_ref.extractall(temp_root)

            extracted_models = None
            for candidate in temp_root.glob("VnCoreNLP-*/models"):
                if candidate.is_dir():
                    extracted_models = candidate
                    break

            if extracted_models is None:
                raise RuntimeError("Cannot find models directory in downloaded VnCoreNLP archive.")

            shutil.copytree(extracted_models, vncorenlp_dir / "models", dirs_exist_ok=True)
    finally:
        if archive_path.exists():
            archive_path.unlink()


def _resolve_vncorenlp_jar(path: Path) -> Path:
    if path.is_file() and path.suffix.lower() == ".jar":
        return path

    if path.is_dir():
        jars = sorted(path.glob("VnCoreNLP-*.jar"), key=lambda item: item.name.lower())
        if jars:
            return jars[-1]

        target = path / "VnCoreNLP-1.2.jar"
        print(f"[INFO] np_chunk: downloading VnCoreNLP to {target.as_posix()} ...")
        _download_vncorenlp_jar(target)
        return target

    raise FileNotFoundError(f"Invalid vncorenlp_path: {path}")


def _load_annotator(vncorenlp_path: Path):
    try:
        from vncorenlp import VnCoreNLP  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependency
        raise RuntimeError(
            "vncorenlp is not installed. Install dependencies before running np_chunk."
        ) from exc

    jar_path = _resolve_vncorenlp_jar(vncorenlp_path)
    _ensure_vncorenlp_models(jar_path.parent, step_name="np_chunk")
    return VnCoreNLP(address=str(jar_path), annotators="wseg,pos,ner,parse", quiet=True)


def _pos_tag_clause(annotator: Any, text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for sentence in annotator.pos_tag(text):
        for token, pos_tag in sentence:
            tokens.append((str(token).replace("_", " "), str(pos_tag)))

    return tokens


def _labels_from_pos(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    labels: list[tuple[str, str]] = []
    inside_np = False

    for token, pos_tag in tokens:
        if pos_tag in NP_POS_TAGS:
            label = "I-NP" if inside_np else "B-NP"
            inside_np = True
        else:
            label = "O"
            inside_np = False
        labels.append((token, label))

    return labels


def run_np_chunk(config_path: str | Path = "config.yaml") -> tuple[int, int]:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))
    vncorenlp_path = Path(str(config.get("vncorenlp_path", "lib/VnCoreNLP/")))

    clauses_path = output_dir / "clauses.txt"
    chunks_path = output_dir / "chunks.txt"

    if not clauses_path.exists():
        raise FileNotFoundError(f"Missing clauses input: {clauses_path}")

    clauses = [
        line.strip()
        for line in clauses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    annotator = _load_annotator(vncorenlp_path)
    lines: list[str] = []
    token_total = 0

    try:
        for idx, clause_text in enumerate(clauses, start=1):
            try:
                pos_tokens = _pos_tag_clause(annotator, clause_text)
                if not pos_tokens:
                    raise ValueError("VnCoreNLP returned no tokens.")
            except Exception as exc:
                # Do not drop clauses on failure: fallback to whitespace + O.
                print(f"[WARN] np_chunk: clause {idx} failed ({exc}); fallback to O labels.")
                pos_tokens = [(token, "") for token in clause_text.split()]

            labeled = _labels_from_pos(pos_tokens)
            token_total += len(labeled)
            for token, label in labeled:
                lines.append(f"{token}\t{label}")
            lines.append("")
    finally:
        close_fn = getattr(annotator, "close", None)
        if callable(close_fn):
            close_fn()

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text("\n".join(lines), encoding="utf-8")
    return len(clauses), token_total


def main(config_path: str | Path = "config.yaml") -> bool:
    clause_count, token_count = run_np_chunk(config_path=config_path)
    print(f"[INFO] np_chunk: clauses={clause_count}, tokens={token_count}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
