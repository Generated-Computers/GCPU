"""environment variables -> config dict."""
from .keys import check_key, split_name
from .values import decode_value


def unflatten(env, prefix="APP"):
    """Rebuild the config from the variables named PREFIX__... in `env` (see README.md).

    Containers whose segments are all decimal numbers become lists ordered by index; the indices must be
    exactly 0..n-1 (ValueError otherwise). Conflicting variables (APP__db=1 and APP__db__host=x) raise
    ValueError.
    """
    check_key(prefix)
    root = {}
    for name in sorted(env):
        if not name.startswith(prefix + "__"):
            continue
        segments = split_name(name)[1:]
        if not segments:
            continue
        node = root
        for seg in segments[:-1]:
            child = node.setdefault(seg, {})
            if not isinstance(child, dict):
                raise ValueError("conflicting variables for %s" % name)
            node = child
        if segments[-1] in node:
            raise ValueError("conflicting variables for %s" % name)
        node[segments[-1]] = decode_value(env[name])
    return _listify(root)


def _listify(node):
    """Turn dicts whose keys are all indices into lists (recursively)."""
    if not isinstance(node, dict):
        return node
    node = {key: _listify(value) for key, value in node.items()}
    if node and all(key.isdigit() for key in node):
        indices = sorted(node, key=int)
        if [int(k) for k in indices] != list(range(len(node))) or any(k != str(int(k)) for k in indices):
            raise ValueError("list indices must be 0..%d, got %s" % (len(node) - 1, ", ".join(indices)))
        return [node[key] for key in indices]
    return node
