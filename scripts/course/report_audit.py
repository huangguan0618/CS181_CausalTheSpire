"""Read-only execution and frozen-reference checks shared by panel reporters."""
from hashlib import sha256
import json
from pathlib import Path
import re


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def audit_execution(receipt, audit):
    device = receipt.get('device', '')
    if not isinstance(device, str) or not re.fullmatch(r'cuda:\d+', device):
        raise ValueError('non-CUDA evaluation receipt')
    fields = ('gpu', 'compute_capability', 'torch_version', 'cuda_version',
              'cublas_workspace_config', 'host_command')
    signature = {k: receipt.get(k) for k in fields}
    if any(not value for value in signature.values()):
        raise ValueError('incomplete execution provenance')
    command = signature['host_command']
    if not isinstance(command, list) or len(command) < 2:
        raise ValueError('invalid execution host command')
    signature['host_command'] = [command[0], Path(command[1]).name, *command[2:]]
    if audit.get('signature', signature) != signature:
        raise ValueError('evaluation device/runtime mismatch')
    audit['signature'] = signature
    counts = audit.setdefault('devices', {})
    counts[device] = counts.get(device, 0) + 1
    audit['groups_validated'] = audit.get('groups_validated', 0) + 1


def reference_metadata(root, references, seeds):
    """Nonempty historical panels require a separately frozen provenance record.

    Source hashes describe the frozen upstream evidence and need not resolve on
    the evaluation host. The reference hash pins every inherited outcome.
    """
    if not references:
        return None
    path = root / 'reference-metadata.json'
    metadata = json.loads(path.read_bytes())
    if (metadata.get('schema') != 1
            or metadata.get('reference_sha256') != file_sha(root / 'reference.json')
            or metadata.get('scored_seeds') != seeds
            or set(metadata.get('checkpoints_sha256', {})) != set(references)):
        raise ValueError('historical reference provenance mismatch')
    digests = [*metadata['checkpoints_sha256'].values(),
               *metadata.get('source_sha256', {}).values()]
    if (not metadata.get('source_sha256') or any(
            not isinstance(v, str) or not re.fullmatch(r'[a-f0-9]{64}', v) for v in digests)):
        raise ValueError('invalid historical source/checkpoint hashes')
    return dict(metadata, metadata_sha256=file_sha(path))
