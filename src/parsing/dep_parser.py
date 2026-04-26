from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import requests

from src.utils import load_clauses, save_json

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
        print(f"[INFO] dep_parse: downloading VnCoreNLP to {target.as_posix()} ...")
        _download_vncorenlp_jar(target)
        return target

    raise FileNotFoundError(f"Invalid vncorenlp_path: {path}")


def _load_annotator(vncorenlp_path: Path):
    try:
        from vncorenlp import VnCoreNLP  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependency
        raise RuntimeError(
            "vncorenlp is not installed. Install dependencies before running dep_parse."
        ) from exc

    jar_path = _resolve_vncorenlp_jar(vncorenlp_path)
    _ensure_vncorenlp_models(jar_path.parent, step_name="dep_parse")
    return VnCoreNLP(address=str(jar_path), annotators="wseg,pos,ner,parse", quiet=True)


def _token_pos(entry: dict[str, Any]) -> str:
    return str(entry.get("posTag") or entry.get("pos") or "")


def _token_head(entry: dict[str, Any]) -> int:
    value = entry.get("head")
    try:
        return int(value)
    except Exception:
        return 0


def _token_dep_rel(entry: dict[str, Any]) -> str:
    return str(entry.get("depLabel") or entry.get("dep_rel") or entry.get("depRel") or "")


def _sentence_local_index(entry: dict[str, Any], fallback: int) -> int:
    value = entry.get("index") or entry.get("id")
    try:
        return int(value)
    except Exception:
        return fallback


def _parse_clause(annotator: Any, text: str) -> list[dict[str, Any]]:
    annotation = annotator.annotate(text, annotators="wseg,pos,ner,parse")
    sentences = annotation.get("sentences", []) if isinstance(annotation, dict) else []
    parsed_tokens: list[dict[str, Any]] = []
    offset = 0

    for sentence in sentences:
        if not isinstance(sentence, list):
            continue

        sentence_size = len(sentence)
        for local_pos, token in enumerate(sentence, start=1):
            if not isinstance(token, dict):
                continue
            local_id = _sentence_local_index(token, local_pos)
            local_head = _token_head(token)
            global_id = offset + local_id
            global_head = 0 if local_head == 0 else offset + local_head

            parsed_tokens.append(
                {
                    "id": global_id,
                    "token": str(token.get("form", "")).replace("_", " "),
                    "head": global_head,
                    "dep_rel": _token_dep_rel(token),
                    "pos": _token_pos(token),
                }
            )
        offset += sentence_size

    # Normalize ids in case tool output has gaps/non-sequential ids.
    id_map = {token["id"]: idx for idx, token in enumerate(parsed_tokens, start=1)}
    normalized: list[dict[str, Any]] = []
    for idx, token in enumerate(parsed_tokens, start=1):
        head = token["head"]
        normalized.append(
            {
                "id": idx,
                "token": token["token"],
                "head": 0 if head == 0 else id_map.get(head, 0),
                "dep_rel": token["dep_rel"],
                "pos": token["pos"],
            }
        )

    if not normalized:
        return normalized

    root_positions = [i for i, token in enumerate(normalized) if token["dep_rel"] == "root"]
    if len(root_positions) == 0:
        normalized[0]["dep_rel"] = "root"
        normalized[0]["head"] = 0
        root_positions = [0]

    if len(root_positions) > 1:
        main_root_id = normalized[root_positions[0]]["id"]
        for pos in root_positions[1:]:
            normalized[pos]["dep_rel"] = "dep"
            normalized[pos]["head"] = main_root_id

    return normalized


def run_dep_parse(config_path: str | Path = "config.yaml") -> tuple[int, int]:
    config = _load_config(config_path)
    output_dir = Path(str(config.get("output_dir", "output/")))
    vncorenlp_path = Path(str(config.get("vncorenlp_path", "lib/VnCoreNLP/")))

    clauses_path = output_dir / "clauses.txt"
    dep_path = output_dir / "dependency.json"

    clauses = load_clauses(clauses_path)
    annotator = _load_annotator(vncorenlp_path)
    results: list[dict[str, Any]] = []
    token_total = 0

    try:
        for clause in clauses:
            clause_id = str(clause.get("clause_id", ""))
            text = str(clause.get("text", ""))

            try:
                tokens = _parse_clause(annotator, text)
            except Exception as exc:
                # Do not drop clauses if parsing fails.
                print(f"[WARN] dep_parse: clause {clause_id} failed ({exc}); tokens=[]")
                tokens = []

            token_total += len(tokens)
            results.append(
                {
                    "clause_id": clause_id,
                    "text": text,
                    "tokens": tokens,
                }
            )
    finally:
        close_fn = getattr(annotator, "close", None)
        if callable(close_fn):
            close_fn()

    save_json(results, dep_path)
    return len(results), token_total


def main(config_path: str | Path = "config.yaml") -> bool:
    clause_count, token_count = run_dep_parse(config_path=config_path)
    print(f"[INFO] dep_parse: clauses={clause_count}, tokens={token_count}")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
