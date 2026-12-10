"""Loading exporter plugins from Python files."""
import importlib.util
import os


def load_plugin(path):
    """Execute the plugin file `path` as a module (it registers its formats on import) and return the module."""
    name = "tabular_plugin_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None:
        raise ImportError("cannot load plugin %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
