"""The order RoboCasa samples a counter's reset regions in. RoboCasa 1.0.1's ``Counter.get_reset_regions``
deduplicates its candidate top geoms with ``set()``; ElementTree elements hash by identity, so that order, and with it
the region a seed's draw picks, follows memory addresses: one seed can place an object on either side of a sink in
two processes. Halo puts the candidates in geom-name order."""

import inspect
import re
from collections.abc import Iterable
from xml.etree.ElementTree import Element

from robocasa.models.fixtures import counter

# The one builtin set() call RoboCasa 1.0.1's counter module makes: the reset-region dedup this module replaces.
_REGION_DEDUP = "list(set(valid_geoms))"
_BUILTIN_SET_CALL = re.compile(r"(?<![\w.])set\(")


def geoms_in_name_order(geoms: Iterable[Element]) -> list[Element]:
    """``geoms`` without repeats (by identity, as ``set()`` drops them), in the order of their names, then their
    positions."""
    unique = list({id(geom): geom for geom in geoms}.values())
    return sorted(unique, key=lambda geom: (geom.get("name") or "", geom.get("pos") or ""))


def patch_counter_region_order() -> None:
    """Makes RoboCasa's counter module deduplicate reset-region geoms with :func:`geoms_in_name_order`, so a seed
    picks the same region in every process. Raises when the module calls ``set()`` anywhere but that one dedup, as it
    may after a RoboCasa upgrade."""
    if vars(counter).get("set") is geoms_in_name_order:
        return
    source = inspect.getsource(counter)
    calls = len(_BUILTIN_SET_CALL.findall(source))
    if calls != 1 or _REGION_DEDUP not in source:
        raise RuntimeError(
            f"robocasa.models.fixtures.counter calls set() {calls} times, not only in {_REGION_DEDUP!r}; the region "
            "order patch was written for RoboCasa 1.0.1. Check the new dedup and update patch_counter_region_order"
        )
    counter.set = geoms_in_name_order
