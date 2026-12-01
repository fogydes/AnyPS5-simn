import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

from kyty_manifest_float_modes import HEADER, MAX_FILE_BYTES, manifest_paths, title_of


STAGES = ("vs", "mesh", "ls", "hs", "tes", "ps", "cs")
RESOURCE_FAMILIES = {"si": "images", "sb": "buffers", "ss": "samplers"}
INTERFACE_FIELDS = frozenset("""
attr vbuf emap in
""".split())
FAMILIES = ("images", "buffers", "samplers", "interface", "other")


def read_manifest(path):
    if not path.is_file():
        raise ValueError(f"{path}: input must be a regular file")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path}: larger than {MAX_FILE_BYTES} bytes")
    modules = {}
    pipelines = 0
    header = False
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not header:
                if not line:
                    continue
                if line != HEADER + "1":
                    raise ValueError(f"{path}:{number}: expected kyty pipeline manifest v1")
                header = True
                continue
            tokens = line.split()
            if not tokens or tokens[0].startswith("#"):
                continue
            if tokens[0] == "P":
                pipelines += 1
                continue
            if tokens[0] == "T":
                continue
            where = f"{path}:{number}"
            if tokens[0] != "M" or len(tokens) < 4 or tokens[2] not in STAGES:
                raise ValueError(f"{where}: invalid module record or stage")
            module_id, stage = tokens[1:3]
            if module_id in modules:
                raise ValueError(f"{where}: duplicate module ID")
            fields = {}
            for token in tokens[3:]:
                key, separator, value = token.partition("=")
                if not key or key in fields or (separator and not value):
                    raise ValueError(f"{where}: invalid or duplicate module field")
                fields[key] = value if separator else None
            code = fields.pop("code", "")
            if not isinstance(code, str) or not re.fullmatch(r"[0-9a-fA-F]{1,16}", code) or int(code, 16) == 0:
                raise ValueError(f"{where}: code must be a nonzero 64-bit hexadecimal hash")
            modules[module_id] = (stage, int(code, 16), fields)
    if not header:
        raise ValueError(f"{path}: expected kyty pipeline manifest v1")
    return modules, pipelines


def count(path):
    modules, pipelines = read_manifest(path)
    programs = defaultdict(lambda: defaultdict(list))
    for stage, code, fields in modules.values():
        programs[stage][code].append(fields)
    stages = {}
    for stage in STAGES:
        if stage not in programs:
            continue
        groups = programs[stage].values()
        histogram = Counter(len(group) for group in groups)
        differences = dict.fromkeys(FAMILIES, 0)
        for group in groups:
            if len(group) < 2:
                continue
            changed = set()
            for key in set().union(*group):
                if len({(key in fields, fields.get(key)) for fields in group}) > 1:
                    changed.add(RESOURCE_FAMILIES.get(
                        key, "interface" if key in INTERFACE_FIELDS else "other"))
            for family in changed:
                differences[family] += 1
        stages[stage] = {
            "programs": len(programs[stage]),
            "modules": sum(size * number for size, number in histogram.items()),
            "histogram": dict(sorted(histogram.items())),
            "maximum": max(histogram),
            "split_programs": sum(number for size, number in histogram.items() if size > 1),
            "differences": differences,
        }
    return {"title": title_of(path), "modules": len(modules), "pipelines": pipelines, "stages": stages}


def write_text(results, out):
    for result in results:
        out.write(f"{result['title']}: {result['modules']} modules, {result['pipelines']} pipelines\n")
        for stage, row in result["stages"].items():
            histogram = ", ".join(f"{size}:{number}" for size, number in row["histogram"].items())
            out.write(f"  {stage}: {row['programs']} programs, {row['modules']} modules, "
                      f"max={row['maximum']}, histogram (modules:programs)={histogram}\n")
            families = ", ".join(f"{family}={number}" for family, number in row["differences"].items())
            out.write(f"    {row['split_programs']} split programs; differing families: {families}\n")


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(
        description="Count shader variants per guest program and stage in Kyty .kpm manifests. "
                    "Differing-family counts are numbers of split programs, and can overlap; "
                    "they describe serialized fields, not causal attribution of extra modules.")
    parser.add_argument("inputs", nargs="+", help=".kpm files, or folders searched for them")
    args = parser.parse_args(argv)
    try:
        paths = manifest_paths(args.inputs)
        if not paths:
            raise ValueError("no .kpm file found")
        results = [count(path) for path in paths]
    except (OSError, UnicodeError, ValueError) as error:
        print(f"kyty_manifest_variants: {error}", file=sys.stderr)
        return 2
    write_text(results, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
