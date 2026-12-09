"""The region-order patch without kitchen assets: geoms come out deduplicated in name order whatever order they went
in, RoboCasa's counter module dedups through it once patched, and a counter module with another set() call is
refused."""

from xml.etree.ElementTree import Element

import pytest
from halo_robocasa import region_order
from halo_robocasa.region_order import geoms_in_name_order, patch_counter_region_order
from robocasa.models.fixtures import counter


def _geom(name: str) -> Element:
    return Element("geom", {"name": name, "pos": "0 0 0"})


def test_geoms_come_out_once_each_in_name_order():
    left, right, top = _geom("counter_top_left"), _geom("counter_top_right"), _geom("counter_top")
    assert geoms_in_name_order([right, left, right, top]) == [top, left, right]
    assert geoms_in_name_order([top, left, right]) == geoms_in_name_order([left, right, top])


def test_the_counter_module_dedups_regions_through_the_patch(monkeypatch):
    monkeypatch.delitem(vars(counter), "set", raising=False)
    patch_counter_region_order()
    patch_counter_region_order()
    left, right = _geom("counter_top_left"), _geom("counter_top_right")
    assert counter.set([right, left, right]) == [left, right]


def test_a_counter_module_that_calls_set_elsewhere_is_refused(monkeypatch):
    monkeypatch.delitem(vars(counter), "set", raising=False)
    source = region_order.inspect.getsource(counter)
    monkeypatch.setattr(region_order.inspect, "getsource", lambda module: source + "\nseen = set(range(3))\n")
    with pytest.raises(RuntimeError, match="calls set\\(\\) 2 times"):
        patch_counter_region_order()
    assert "set" not in vars(counter)
