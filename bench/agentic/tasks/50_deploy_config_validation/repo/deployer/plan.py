"""Rollout plans."""


def make_plan(cfg):
    """Lines describing the rollout of a config with defaults applied."""
    image = "%s:%s" % (cfg["image"]["repo"], cfg["image"]["tag"])
    lines = ["deploy %s as %s to %s (%s, %d replica%s)" % (
        image, cfg["name"], cfg["region"], cfg["strategy"], cfg["replicas"], "" if cfg["replicas"] == 1 else "s")]
    for s in cfg["servers"]:
        lines.append("  server %s:%d weight %g" % (s["host"], s["port"], s["weight"]))
    hc = cfg["healthcheck"]
    lines.append("  healthcheck %s every %ds (timeout %gs)" % (hc["path"], hc["interval"], hc["timeout"]))
    for key in sorted(cfg["env"]):
        lines.append("  env %s=%s" % (key, cfg["env"][key]))
    if cfg["debug"]:
        lines.append("  debug mode")
    return lines
