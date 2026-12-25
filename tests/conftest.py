import importlib.metadata

pytest_plugins = ["pytester"]

# An installed axisguard registers its plugin by itself; a bare checkout does not.
if not any(
    e.name == "axisguard" for d in importlib.metadata.distributions() for e in d.entry_points
):
    pytest_plugins.append("axisguard.pytest_plugin")
