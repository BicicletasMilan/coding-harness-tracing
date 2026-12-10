"""Shared install, config and span-export code for every harness.

Hooks import this package, so it stays on the standard library.
"""

FALLBACK_VERSION = "0.0.0"


def version() -> str:
    """Return the package version. Never raises.

    The only version reader: everything that reports a version calls this.
    Tries, in order:

    1. ``core/_version.py``, which setuptools-scm writes at build time. A Nuitka
       binary has no installed metadata, so this is its only source.
    2. The installed distribution's metadata.
    3. ``FALLBACK_VERSION``, e.g. on the Claude plugin path, where nothing is
       installed and no build has run.
    """
    try:
        from core._version import version as built
    except ImportError:
        pass
    else:
        return built
    # Imported here, not at module level, to keep hook start-up cheap.
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as dist_version

    try:
        return dist_version("coding-harness-tracing")
    except PackageNotFoundError:
        return FALLBACK_VERSION


_PLUGIN_MANIFEST = ("..", ".claude-plugin", "plugin.json")


def tracer_version() -> str:
    """Version of the code that emits the spans, for the ``tracer.version`` attribute. Never raises.

    On the Claude plugin path nothing is installed and no build has run, so
    ``version()`` would answer ``FALLBACK_VERSION``. There the version is the
    plugin's own: the ``plugin.json`` next to the ``core`` package (the plugin
    root is its parent). Anywhere else, ``version()``.
    """
    global _TRACER_VERSION
    if _TRACER_VERSION is None:
        _TRACER_VERSION = _read_plugin_version() or version()
    return _TRACER_VERSION


_TRACER_VERSION: "str | None" = None


def _read_plugin_version() -> str:
    import json
    import os

    try:
        # normpath collapses ".." lexically: through the plugin's ``core`` symlink the OS would resolve it
        # to the repository root instead of the plugin root.
        manifest = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *_PLUGIN_MANIFEST))
        with open(manifest, encoding="utf-8") as f:
            found = json.load(f).get("version")
    except (OSError, ValueError, AttributeError):
        return ""
    return found if isinstance(found, str) and found else ""
