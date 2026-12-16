"""What counts as a routable container group, for both submission modes.

Kelpie routes a job by container group UUID. A Portal display NAME is not an id
and reaches no group, so a mode configured with a name posts jobs that are never
claimed. Nothing reports an error, because from the queue's side nothing is
wrong: the jobs are simply pending, and stay pending.

There are two checks here and only the first can be automated.

  * FORMAT. A bare UUID, or refuse. That is what this module does.
  * IDENTITY. Which group the UUID actually names. An id belonging to the CPU
    group, sitting in the GPU variable, is valid by format and routes silently
    to the wrong hardware. No format check can see that. The refusal message
    says so, because the moment somebody is fixing a rejected value is the one
    moment they are certain to be looking at the variable.

Deliberately not done here:

  * No trimming and no case repair. A value that needs cleaning before it is an
    id is a value nobody checked, and repairing it quietly hides that.
  * No name-to-UUID lookup. Resolving a display name would be convenient, and
    would send a stale name to whichever group carries it today. The id is the
    thing being checked; substituting a lookup for it defeats the check.

Self-test:  python3 salad_routing.py
"""
import re

# 8-4-4-4-12 hexadecimal, matched over the whole value.
_UUID = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def group_id_ok(value) -> bool:
    """True only for a bare container group UUID. Never raises."""
    return isinstance(value, str) and _UUID.fullmatch(value) is not None


def refusal(value, mode: str, env_var: str):
    """None when the value is routable, otherwise the message to exit with.

    Returns rather than exiting so the caller decides. A real submission
    refuses; a dry run prints and carries on, since inspecting is what a dry
    run is for.
    """
    if group_id_ok(value):
        return None
    return (
        f"refusing to submit: the {mode} container group {value!r} is not a "
        f"UUID. Kelpie routes by container group UUID, and a Portal name "
        f"reaches no group, so these jobs would sit unclaimed with nothing "
        f"reporting a fault. Set {env_var} to the id read from the Portal or "
        f"the API, or pass --container-group-id. While you are there, check "
        f"WHICH group it names: a valid UUID in the other mode's variable "
        f"routes silently to the wrong hardware, and no format check sees that."
    )


if __name__ == "__main__":
    ok = "0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a"   # shape only, not a real group
    assert group_id_ok(ok) and group_id_ok(ok.upper())
    for bad in ("", None, 0, "a-portal-name", "GPU_CONTAINER_GROUP_ID",
                ok[:-1], " " + ok, ok + " "):
        assert group_id_ok(bad) is False, bad
    assert refusal(ok, "GPU MD", "GPU_CONTAINER_GROUP_ID") is None
    msg = refusal("a-portal-name", "CPU docking", "CPU_CONTAINER_GROUP_ID")
    assert "a-portal-name" in msg and "CPU docking" in msg and "UUID" in msg
    print("salad_routing self-test ok")
