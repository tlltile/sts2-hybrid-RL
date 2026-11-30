"""Failure-only references to closed authoritative journals, never new records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

VERSION='card-reliability-error-reference-1'


def evidence_reference(output: Path,case: Path | None,assignment: dict | None,run_id=None) -> dict:
    output=output.resolve()
    if case is not None:case=case.resolve()
    result=dict(version=VERSION,assignment_id=None if assignment is None else assignment['assignment_id'],
                run_id=run_id,events=None,case_receipt=None,error_records=[],constructor_rejections=[],missing_evidence=[])
    if case is None or not case.resolve().is_relative_to(output.resolve()):
        result['missing_evidence'].append('no_valid_case_directory');return result
    for name,key in (('events.jsonl','events'),('receipt.json','case_receipt')):
        path=case/name
        try:
            result[key]=dict(path=path.relative_to(output).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        except OSError as error:
            result['missing_evidence'].append(f'{name}: {type(error).__name__}');continue
        if name!='events.jsonl':continue
        try:
            with path.open(encoding='utf-8') as stream:
                for line,text in enumerate(stream,1):
                    try:row=json.loads(text)
                    except ValueError:
                        result['missing_evidence'].append(f'journal_parse_error_line:{line}');continue
                    if not isinstance(row,dict):
                        result['missing_evidence'].append(f'journal_nonobject_line:{line}');continue
                    kind=row.get('kind')
                    if kind not in ('native_step_error','rng_constructor_rejected'):continue
                    if result['run_id'] is None:result['run_id']=row.get('run_id')
                    key='error_records' if kind=='native_step_error' else 'constructor_rejections'
                    if len(result[key])>=8:
                        if 'reference_capacity_exceeded' not in result['missing_evidence']:result['missing_evidence'].append('reference_capacity_exceeded')
                        continue
                    record=dict(line=line,kind=kind,sha256=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())
                    if kind=='native_step_error':
                        diagnostic=row.get('diagnostic')
                        native=diagnostic.get('native_errors') if isinstance(diagnostic,dict) else None
                        record['original_traceback_available']=isinstance(native,list) and any(isinstance(e,dict) and bool(e.get('traceback')) for e in native)
                    result[key].append(record)
        except (OSError,UnicodeError,ValueError) as error:
            result['missing_evidence'].append(f'journal_read_error: {type(error).__name__}')
    if not result['error_records']:result['missing_evidence'].append('no_native_step_error_record')
    if not result['constructor_rejections']:result['missing_evidence'].append('no_constructor_rejection_record')
    if result['run_id'] is None:result['missing_evidence'].append('run_id_unavailable')
    return result
