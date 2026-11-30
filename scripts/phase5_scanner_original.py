"""Reconstruct and hash-check the pre-repair scanner for audit, never execute it."""
from pathlib import Path
import hashlib


def reconstruct():
    path = Path('scripts/phase5_evaluation.py')
    current = path.read_text(encoding='utf-8')
    old = current[:current.index('def _reference_classification(')] + ORIGINAL + current[current.index('\n\ndef strict_clear('):]
    expected = 'a9115077011f575546008dae56a5074aa0e82a80f62209a9b78a48d88ef435ba'
    for data in (old.encode(), old.replace('\n', '\r\n').encode()):
        if hashlib.sha256(data).hexdigest() == expected:
            return data
    raise ValueError('Reconstructed original scanner does not match reviewed Phase5B hash')


ORIGINAL = '''def novelty_search(exclude=None):
    """Whole-project artifact census, including ignored output and archive metadata.

    Dependencies/git caches are excluded, not experiment outputs. Source/docs
    declarations are not executions. Integer tokens exclude float fractions and
    hash substrings; seed-bearing NPZ arrays and ZIP JSON metadata are inspected.
    """
    native = [check_seed(seed) for seed in SEEDS]
    targets = set(SEEDS) | set(native)
    if len(targets) != 80:
        raise ValueError("Panel external/native seed collision")
    pattern = re.compile(r"(?<![A-Za-z0-9_.])(?:"+"|".join(map(str, sorted(targets)))+r")(?![A-Za-z0-9_.])")
    census, hits, blockers, binary, issues, formats = {}, [], [], [], [], Counter()
    excluded_path = Path(exclude).resolve() if exclude else None
    def walk_error(exc):
        issues.append(dict(path=str(exc.filename), error=repr(exc)))
    for base, dirs, names in os.walk(".", followlinks=False, onerror=walk_error):
        dirs[:] = [d for d in dirs if d not in EXCLUDED and
                   (excluded_path is None or (Path(base)/d).resolve() != excluded_path)]
        for directory in list(dirs):
            candidate = Path(base)/directory
            if candidate.is_symlink() or candidate.is_junction():
                issues.append(dict(path=str(candidate), error="Directory link not followed; census incomplete"))
                dirs.remove(directory)
        for name in names:
            path = Path(base)/name
            is_artifact = path.parts[0] == "output" or "baselines" in path.parts
            try:
                data = path.read_bytes()
                census[str(path)] = __import__("hashlib").sha256(data).hexdigest()
            except OSError as exc:
                census[str(path)] = None
                if is_artifact:
                    issues.append(dict(path=str(path), error=repr(exc)))
                continue
            texts, numeric, file_issues, fmt = _scan_payload(path, data, targets)
            declaration = False
            if fmt == "text" and path.suffix == ".json":
                try:
                    document = json.loads(texts[0][1])
                    # A successful search receipt lists candidate seeds; it is not
                    # itself an execution. Keep/report its hits as declarations.
                    declaration = (document.get("schema") == "phase5-seed-novelty-2" and
                        document.get("executed_seeds") == [] and document.get("artifact_blockers") == [] and
                        document.get("verification_issues") == [] and document.get("targets_external") == list(SEEDS) and
                        document.get("targets_native") == native and isinstance(document.get("census"), dict))
                except (ValueError, IndexError, AttributeError):
                    pass
            formats[fmt] += 1
            if fmt not in ("text", "text-with-zip-extension"):
                binary.append(str(path))
            if is_artifact:
                issues.extend(dict(path=str(path), error=error) for error in file_issues)
            for member, value in numeric:
                hit = dict(path=str(path), member=member, token=value)
                hits.append(hit)
                if is_artifact and not declaration:
                    blockers.append(hit)
            for member, text in texts+[("path", str(path))]:
                found = pattern.findall(text)
                if found:
                    hit = dict(path=str(path), member=member, tokens=sorted(set(found)),
                               classification="search-receipt-declaration" if declaration else "artifact-reference" if is_artifact else "source-or-doc-declaration")
                    hits.append(hit)
                    if is_artifact and not declaration:
                        blockers.append(hit)
    return dict(schema="phase5-seed-novelty-2", executed_seeds=[], checked_at=now(), targets_external=list(SEEDS), targets_native=native,
                files=len(census), census=census, hits=hits, artifact_blockers=blockers,
                binary_files=binary, formats=dict(formats), verification_issues=issues,
                novelty_established=not blockers and not issues, exclusions=sorted(EXCLUDED),
                limits="No claim about deleted/external/unrecorded experiments; object pickle/tensor contents are not executed. "
                       "Monitor/JSON/CSV/logs, paths, printable binary metadata, ZIP data JSON and numeric NPZ arrays searched.")
'''
