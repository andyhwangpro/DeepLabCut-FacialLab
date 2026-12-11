from __future__ import annotations

import argparse
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def safe_name(value: str) -> str:
    name = value.replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
        raise ValueError(f"Unsafe ZIP member name: {value!r}")
    return path.as_posix()


def windows_info(name: str, source: zipfile.ZipInfo | None = None) -> zipfile.ZipInfo:
    date_time = source.date_time if source is not None else (2026, 1, 1, 0, 0, 0)
    info = zipfile.ZipInfo(name, date_time=date_time)
    info.create_system = 0
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0x20
    return info


def normalize_zip(
    source: Path,
    destination: Path,
    replacements: dict[str, Path] | None = None,
) -> None:
    replacements = replacements or {}
    written_replacements: set[str] = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source, "r") as reader, zipfile.ZipFile(
        destination,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as writer:
        for entry in reader.infolist():
            if entry.is_dir():
                continue
            mode = entry.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise RuntimeError(f"Portable archive unexpectedly contains a symbolic link: {entry.filename}")
            name = safe_name(entry.filename)
            replacement = replacements.get(name)
            if replacement is not None:
                with replacement.open("rb") as source_stream, writer.open(
                    windows_info(name, entry), "w", force_zip64=True
                ) as target_stream:
                    shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
                written_replacements.add(name)
            else:
                with reader.open(entry, "r") as source_stream, writer.open(
                    windows_info(name, entry), "w", force_zip64=True
                ) as target_stream:
                    shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
        for name, replacement in replacements.items():
            if name in written_replacements:
                continue
            with replacement.open("rb") as source_stream, writer.open(
                windows_info(name), "w", force_zip64=True
            ) as target_stream:
                shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)


def pack_directory(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        destination,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as writer:
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(source).as_posix()
            with path.open("rb") as source_stream, writer.open(
                windows_info(name), "w", force_zip64=True
            ) as target_stream:
                shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)


def validate(path: Path) -> None:
    with zipfile.ZipFile(path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"CRC validation failed for {bad_member}")
        if not any(item.filename == "START_DLC_FacialLab.cmd" for item in archive.infolist()):
            raise RuntimeError("START_DLC_FacialLab.cmd is missing from the archive.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a Windows Explorer-compatible ZIP.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source-zip", type=Path)
    source_group.add_argument("--source-directory", type=Path)
    parser.add_argument(
        "--replace",
        action="append",
        default=[],
        metavar="ZIP_PATH=LOCAL_FILE",
        help="Replace or add a file while normalizing an existing ZIP.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output = args.output.resolve()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="faciallab_zip_", suffix=".zip", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        replacements: dict[str, Path] = {}
        for item in args.replace:
            if "=" not in item:
                raise ValueError(f"Invalid --replace value: {item!r}")
            archive_name, local_name = item.split("=", 1)
            archive_name = safe_name(archive_name)
            local_path = Path(local_name).resolve()
            if not local_path.is_file():
                raise FileNotFoundError(f"Replacement file was not found: {local_path}")
            replacements[archive_name] = local_path
        if args.source_zip is not None:
            normalize_zip(args.source_zip.resolve(), temporary, replacements=replacements)
        else:
            if replacements:
                raise ValueError("--replace can be used only with --source-zip.")
            pack_directory(args.source_directory.resolve(), temporary)
        validate(temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
