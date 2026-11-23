"""Diagnostics for public iteration bases; never hash local genotype matrices."""
import hashlib
import numpy as np


def matrix_hash(matrix):
    digest = hashlib.sha256()
    digest.update(str(matrix.shape).encode('ascii'))
    # Bounded extra memory, canonical float64 byte order.
    for start in range(0, len(matrix), 128):
        digest.update(np.asarray(matrix[start:start+128], dtype='<f8', order='C').tobytes())
    return digest.hexdigest()


def validate_basis_replies(replies):
    signatures = []
    partitions = []
    for reply in replies:
        cfg = reply.content['config']
        partitions.append(int(cfg['_partition_id']))
        meta = reply.content['metadata']
        signatures.append(tuple(meta[key] for key in
                                ('stack_hash', 'basis_hash', 'stack_rows', 'stack_cols', 'basis_rows')))
    if not signatures or len(set(partitions)) != len(partitions):
        raise RuntimeError('Basis diagnostic: missing replies or duplicate partitions')
    if len(set(signatures)) != 1:
        raise RuntimeError('Basis diagnostic mismatch: clients have different H_stack or P; aggregation stopped')
    print(f'BASIS DIAGNOSTIC: identical H_stack and P across {len(replies)} clients', flush=True)
