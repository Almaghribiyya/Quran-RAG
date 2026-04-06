import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "node_modules",
    "build",
    ".dart_tool",
    ".idea",
    ".gradle",
    ".kotlin",
    "ephemeral",
    ".plugin_symlinks",
    "results",
}

COMMON_DUPLICATE_BASENAMES = {
    "readme.md",
    ".gitignore",
    "pubspec.lock",
    "analysis_options.yaml",
    "build.gradle.kts",
    "gradle.properties",
}


def should_skip(path: Path) -> bool:
    return any(part in SKIP_DIR_NAMES for part in path.parts)


def run_audit(root: Path) -> dict:
    duplicate_names = defaultdict(list)
    empty_dirs = []
    file_like_dirs = []
    top_level = []

    for child in sorted(root.iterdir()):
        top_level.append(str(child.relative_to(root)).replace("\\", "/"))

    for path in root.rglob("*"):
        if should_skip(path):
            continue

        rel = str(path.relative_to(root)).replace("\\", "/")

        if path.is_dir():
            try:
                next(path.iterdir())
            except StopIteration:
                empty_dirs.append(rel)

            if "." in path.name:
                file_like_dirs.append(rel)
            continue

        duplicate_names[path.name.lower()].append(rel)

    duplicate_groups = []
    for name, paths in duplicate_names.items():
        if len(paths) < 2 or name in COMMON_DUPLICATE_BASENAMES:
            continue
        duplicate_groups.append({"name": name, "count": len(paths), "paths": sorted(paths)})

    duplicate_groups.sort(key=lambda item: (-item["count"], item["name"]))

    actionable_duplicate_groups = []
    for item in duplicate_groups:
        paths = item["paths"]
        has_non_frontend = any(not path.startswith("apps/frontend/") for path in paths)
        if has_non_frontend:
            actionable_duplicate_groups.append(item)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "root": str(root),
        "summary": {
            "top_level_items": len(top_level),
            "duplicate_groups_total": len(duplicate_groups),
            "duplicate_groups_actionable": len(actionable_duplicate_groups),
            "empty_dirs": len(empty_dirs),
            "file_like_dirs": len(file_like_dirs),
        },
        "top_level_items": top_level,
        "duplicate_groups": duplicate_groups,
        "actionable_duplicate_groups": actionable_duplicate_groups,
        "empty_dirs": sorted(empty_dirs),
        "file_like_dirs": sorted(file_like_dirs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit folder structure for duplication and clutter.")
    parser.add_argument("--root", default=".", help="Workspace root path.")
    parser.add_argument(
        "--output",
        default="docs/structure_audit_latest.json",
        help="Output JSON path for audit report.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    report = run_audit(root)

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = root / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Audit report written: {output_path}")
    print(
        "Summary:",
        json.dumps(report["summary"], ensure_ascii=False),
    )


if __name__ == "__main__":
    main()
