"""Message templates ([templates] section): <directory>/<locale>/<name>.txt with $placeholders."""
import os
import string
from collections import namedtuple

from . import config

TemplateSettings = namedtuple("TemplateSettings", "directory default_locale locales strict")


def template_settings(cfg=None):
    cfg = cfg if cfg is not None else config.load_config()
    sec = config.section(cfg, "templates")
    locales = list(sec.get("locales", ["en"]))
    return TemplateSettings(
        directory=config.project_path(sec.get("directory", "templates")),
        default_locale=sec.get("default_locale", "en"),
        locales=locales,
        strict=bool(sec.get("strict", False)),
    )


def pick_locale(requested, cfg=None):
    """`requested` if it is a configured locale; otherwise the default locale, or ConfigError when strict."""
    s = template_settings(cfg)
    if requested in s.locales:
        return requested
    if s.strict:
        raise config.ConfigError("unsupported locale %r" % (requested,))
    return s.default_locale


def render(name, locale, context, cfg=None):
    s = template_settings(cfg)
    path = os.path.join(s.directory, pick_locale(locale, cfg), name + ".txt")
    with open(path, encoding="utf-8") as f:
        return string.Template(f.read()).substitute(context)
