"""Mocked-HTTP unit tests: each tool makes the right REST call and handles errors. No live calls."""

import inspect
import json
from typing import Any, Dict, Optional

import httpx
import pytest
import respx
from llama_index.core.tools import FunctionTool
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.crossly import CrosslyAPIWrapper, CrosslyToolSpec, __version__
from llama_index.tools.crossly._operations import OPERATIONS, OPERATIONS_BY_NAME

BASE = "https://crossly.net/api"
KEY = "crossly_pat_test"
LID = "4f0c6a64-3a51-4c43-9d36-5b2f6f9a1e10"

EXPECTED = [
    "crossly_search",
    "crossly_list_listings",
    "crossly_get_listing",
    "crossly_create_draft_listing",
    "crossly_update_listing_price",
    "crossly_crosspost_listing",
    "crossly_delist_listing",
    "crossly_list_inventory",
    "crossly_adjust_inventory_quantity",
    "crossly_list_orders",
    "crossly_get_order",
    "crossly_mark_order_shipped",
    "crossly_list_offers",
    "crossly_respond_to_offer",
    "crossly_get_sales_summary",
]


def _spec(**kw: Any) -> CrosslyToolSpec:
    return CrosslyToolSpec(api_key=KEY, **kw)


def _tool(name: str, **kw: Any) -> FunctionTool:
    return {t.metadata.name: t for t in _spec(**kw).to_tool_list()}[name]


def _call(name: str, args: Dict[str, Any], method: str, path: str, reply: Any = None) -> httpx.Request:
    """Run a tool the way an agent does and return the one HTTP request it made."""
    with respx.mock(assert_all_called=True) as router:
        route = router.request(method, BASE + path).mock(return_value=httpx.Response(200, json=reply or {"ok": 1}))
        out = _tool(name).call(**args)
        assert not out.is_error
        assert json.loads(out.raw_output) == (reply or {"ok": 1})
        assert route.call_count == 1
        return route.calls.last.request


def _body(request: httpx.Request) -> Optional[Dict[str, Any]]:
    return json.loads(request.content) if request.content else None


# ── The spec ─────────────────────────────────────────────────────────────────


def test_class() -> None:
    assert BaseToolSpec.__name__ in [b.__name__ for b in CrosslyToolSpec.__mro__]


def test_spec_functions_are_the_expected_tools() -> None:
    assert CrosslyToolSpec.spec_functions == EXPECTED
    assert [op.name for op in OPERATIONS] == EXPECTED
    for name in EXPECTED:
        assert callable(getattr(CrosslyToolSpec, name))
        assert inspect.iscoroutinefunction(getattr(CrosslyToolSpec, f"a{name}"))


def test_to_tool_list_exposes_every_tool_with_schema_and_description() -> None:
    tools = _spec().to_tool_list()
    assert [t.metadata.name for t in tools] == EXPECTED
    for tool in tools:
        op = OPERATIONS_BY_NAME[tool.metadata.name]
        assert tool.metadata.description == op.description
        assert tool.metadata.fn_schema is op.args_schema
        assert tool.metadata.to_openai_tool()["function"]["name"] == op.name


def test_methods_match_the_argument_schemas() -> None:
    """Every method (and its async twin) takes the schema's fields with the schema's defaults."""
    for op in OPERATIONS:
        fields = op.args_schema.model_fields
        for prefix in ("", "a"):
            params = dict(inspect.signature(getattr(CrosslyToolSpec, prefix + op.name)).parameters)
            params.pop("self")
            assert set(params) == set(fields), op.name
            for field_name, field in fields.items():
                default = params[field_name].default
                if field.is_required():
                    assert default is inspect.Parameter.empty, (op.name, field_name)
                else:
                    assert default == field.default, (op.name, field_name)


def test_docstrings_state_units() -> None:
    for name in ("crossly_update_listing_price", "crossly_crosspost_listing", "crossly_respond_to_offer"):
        assert "decimal dollars" in (getattr(CrosslyToolSpec, name).__doc__ or "")
    assert "decimal dollars" in (CrosslyToolSpec.crossly_create_draft_listing.__doc__ or "")
    assert "integer cents" in (CrosslyToolSpec.crossly_get_sales_summary.__doc__ or "")
    for name in EXPECTED:
        assert "Returns:" in (getattr(CrosslyToolSpec, name).__doc__ or "")


def test_filters() -> None:
    read_only = _spec(read_only=True).spec_functions
    assert "crossly_list_orders" in read_only
    assert "crossly_update_listing_price" not in read_only and "crossly_delist_listing" not in read_only
    assert read_only == CrosslyToolSpec.read_only_functions

    safe = _spec(include_destructive=False).spec_functions
    assert set(safe).isdisjoint({"crossly_delist_listing", "crossly_respond_to_offer"})
    assert "crossly_crosspost_listing" in safe
    assert CrosslyToolSpec.destructive_functions == ["crossly_delist_listing", "crossly_respond_to_offer"]

    picked = _spec(selected_tools=["crossly_get_order"]).to_tool_list()
    assert [t.metadata.name for t in picked] == ["crossly_get_order"]

    with pytest.raises(ValueError, match="crossly_nope"):
        _spec(selected_tools=["crossly_nope"])

    # The class attribute is untouched by filtered instances.
    assert CrosslyToolSpec.spec_functions == EXPECTED


def test_to_tool_list_accepts_spec_functions_and_metadata_overrides() -> None:
    from llama_index.core.tools.types import ToolMetadata

    custom = ToolMetadata(name="orders", description="List orders.")
    tools = _spec().to_tool_list(
        spec_functions=["crossly_list_orders", "crossly_get_order"],
        func_to_metadata_mapping={"crossly_list_orders": custom},
    )
    assert [t.metadata.name for t in tools] == ["orders", "crossly_get_order"]


def test_api_key_is_never_in_repr() -> None:
    spec = _spec()
    assert KEY not in repr(spec)
    assert KEY not in repr(spec.api_wrapper)
    assert spec.api_key is not None and spec.api_key.get_secret_value() == KEY


# ── One request per tool ─────────────────────────────────────────────────────


def test_search() -> None:
    req = _call("crossly_search", {"query": "nike", "types": ["listings", "orders"]}, "GET", "/v1/search")
    assert dict(req.url.params) == {"q": "nike", "types": "listings,orders", "limit": "5"}


def test_list_listings_maps_filters_and_sends_auth() -> None:
    req = _call(
        "crossly_list_listings",
        {"status": "active", "platform": "ebay", "sort_by": "days_listed", "sort_order": "desc"},
        "GET",
        "/v1/listings",
    )
    assert req.headers["Authorization"] == f"Bearer {KEY}"
    assert req.headers["User-Agent"] == f"llama-index-tools-crossly/{__version__}"
    assert "Idempotency-Key" not in req.headers
    assert dict(req.url.params) == {
        "page": "1",
        "limit": "25",
        "status": "active",
        "platform": "ebay",
        "sortBy": "days_listed",
        "sortOrder": "desc",
    }


def test_get_listing() -> None:
    req = _call("crossly_get_listing", {"listing_id": LID}, "GET", f"/v1/listings/{LID}")
    assert not req.url.params and not req.content


def test_create_draft_posts_an_inventory_item_with_cost_in_cents() -> None:
    req = _call(
        "crossly_create_draft_listing",
        {"title": "Better Sweater", "brand": "Patagonia", "cost": 12.5, "colors": ["grey"]},
        "POST",
        "/v1/inventory",
    )
    assert req.headers["Idempotency-Key"]
    assert _body(req) == {
        "defaultTitle": "Better Sweater",
        "brand": "Patagonia",
        "color": ["grey"],
        "quantity": 1,
        "costBasisCents": 1250,
    }


def test_update_price_sends_dollars() -> None:
    req = _call(
        "crossly_update_listing_price",
        {"listing_id": LID, "price": 39.99, "platforms": ["ebay"]},
        "PATCH",
        f"/v1/listings/{LID}",
    )
    assert _body(req) == {"changes": {"price": 39.99}, "platforms": ["ebay"]}


def test_crosspost_existing_listing() -> None:
    req = _call(
        "crossly_crosspost_listing",
        {"listing_id": LID, "platforms": ["poshmark"]},
        "POST",
        "/v1/listings/bulk-crosspost",
    )
    assert _body(req) == {"listingIds": [LID], "platforms": ["poshmark"], "skipListed": True}


def test_crosspost_inventory_item() -> None:
    req = _call(
        "crossly_crosspost_listing",
        {"inventory_item_id": "item-1", "platforms": ["ebay"], "price": 60, "description": "Like new."},
        "POST",
        "/v1/listings",
    )
    assert _body(req) == {
        "inventoryItemId": "item-1",
        "platforms": ["ebay"],
        "data": {"price": 60.0, "description": "Like new."},
    }


def test_delist_is_marked_destructive() -> None:
    req = _call(
        "crossly_delist_listing",
        {"listing_id": LID, "platforms": ["mercari", "depop"]},
        "DELETE",
        f"/v1/listings/{LID}",
    )
    assert req.url.params["platforms"] == "mercari,depop"
    assert _tool("crossly_delist_listing").metadata.description.startswith("DESTRUCTIVE")


def test_list_inventory() -> None:
    req = _call("crossly_list_inventory", {"search": "sweater"}, "GET", "/v1/inventory")
    assert dict(req.url.params) == {"page": "1", "limit": "25", "search": "sweater"}


def test_adjust_quantity() -> None:
    req = _call(
        "crossly_adjust_inventory_quantity",
        {"inventory_item_id": "item-1", "reason": "damaged", "delta": -1, "note": "torn"},
        "POST",
        "/v1/inventory/item-1/adjust",
    )
    assert _body(req) == {"reason": "damaged", "syncMarketplaces": True, "delta": -1, "note": "torn"}


def test_list_orders() -> None:
    req = _call(
        "crossly_list_orders",
        {"status": "paid", "order_number": "123", "updated_since": "2026-12-01T00:00:00Z"},
        "GET",
        "/v1/orders",
    )
    assert dict(req.url.params) == {
        "page": "1",
        "limit": "25",
        "status": "paid",
        "orderNumber": "123",
        "updatedSince": "2026-12-01T00:00:00Z",
    }


def test_get_order() -> None:
    _call("crossly_get_order", {"order_id": "o-1"}, "GET", "/v1/orders/o-1")


def test_mark_shipped_with_tracking() -> None:
    req = _call(
        "crossly_mark_order_shipped",
        {"order_id": "o-1", "tracking_number": "9400", "carrier": "USPS"},
        "POST",
        "/v1/orders/o-1/tracking",
    )
    assert _body(req) == {"trackingNumber": "9400", "carrier": "USPS"}


def test_mark_shipped_without_tracking() -> None:
    req = _call("crossly_mark_order_shipped", {"order_id": "o-1"}, "POST", "/v1/orders/bulk-mark-shipped")
    assert _body(req) == {"orderIds": ["o-1"]}


def test_list_offers_sources() -> None:
    req = _call("crossly_list_offers", {}, "GET", "/v1/offers")
    assert dict(req.url.params) == {"status": "pending", "limit": "25"}
    req = _call("crossly_list_offers", {"source": "marketplaces"}, "GET", "/v1/inbox")
    assert dict(req.url.params) == {"filter": "needs_reply", "limit": "25"}


def test_respond_to_crossly_offer_counter_in_cents() -> None:
    req = _call(
        "crossly_respond_to_offer",
        {"offer_id": "of-1", "action": "counter", "counter_price": 45.5},
        "POST",
        "/v1/offers/of-1/respond",
    )
    assert _body(req) == {"action": "counter", "counterCents": 4550}


def test_respond_to_marketplace_offer_counter_in_dollars() -> None:
    req = _call(
        "crossly_respond_to_offer",
        {"conversation_id": "c-1", "action": "counter", "counter_price": 45.5},
        "POST",
        "/v1/inbox/c-1/offer",
    )
    assert _body(req) == {"action": "counter", "counterAmount": 45.5}
    req = _call(
        "crossly_respond_to_offer", {"conversation_id": "c-1", "action": "accept"}, "POST", "/v1/inbox/c-1/offer"
    )
    assert _body(req) == {"action": "accept"}


def test_sales_summary() -> None:
    req = _call(
        "crossly_get_sales_summary", {"days": 7, "timezone": "America/New_York"}, "GET", "/v1/analytics/summary"
    )
    assert dict(req.url.params) == {"days": "7", "tz": "America/New_York"}


def test_path_ids_are_escaped() -> None:
    _call("crossly_get_order", {"order_id": "a/b"}, "GET", "/v1/orders/a%2Fb")


def test_direct_method_call_returns_json_string() -> None:
    with respx.mock:
        respx.get(f"{BASE}/v1/orders/o-1").mock(return_value=httpx.Response(200, json={"id": "o-1"}))
        out = _spec().crossly_get_order("o-1")
    assert out == '{"id":"o-1"}'


# ── Errors ───────────────────────────────────────────────────────────────────


def test_invalid_arguments_are_explained_without_a_request() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.route().mock(return_value=httpx.Response(200, json={}))
        spec = _spec()
        assert "exactly one of listing_id or inventory_item_id" in spec.crossly_crosspost_listing(platforms=["ebay"])
        assert "exactly one of delta or set_to" in spec.crossly_adjust_inventory_quantity(
            "i", "recount", delta=1, set_to=3
        )
        assert "counter_price is required" in spec.crossly_respond_to_offer("counter", offer_id="of-1")
        out = spec.crossly_update_listing_price(LID, price=0)
        assert out.startswith("Error: invalid arguments: price:")
        assert not route.called


def test_api_error_is_returned_to_the_agent() -> None:
    with respx.mock:
        respx.get(f"{BASE}/v1/orders/missing").mock(
            return_value=httpx.Response(
                404, json={"error": {"code": "not_found", "message": "Order not found"}, "correlationId": "c1"}
            )
        )
        out = _tool("crossly_get_order").call(order_id="missing")
    assert out.raw_output == "Error: Crossly API error 404 not_found: Order not found [correlationId c1]"


def test_missing_key_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CROSSLY_API_KEY", raising=False)
    out = CrosslyToolSpec().crossly_get_sales_summary()
    assert out.startswith("Error:") and "CROSSLY_API_KEY" in out


def test_rate_limit_is_retried_with_the_same_idempotency_key() -> None:
    with respx.mock:
        route = respx.post(f"{BASE}/v1/inventory/i/adjust").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"code": "rate_limited"}}),
                httpx.Response(200, json={"available": 3}),
            ]
        )
        out = _spec().crossly_adjust_inventory_quantity("i", "recount", set_to=3)
    assert json.loads(out) == {"available": 3}
    keys = {call.request.headers["Idempotency-Key"] for call in route.calls}
    assert route.call_count == 2 and len(keys) == 1


def test_server_error_on_a_write_is_not_retried() -> None:
    with respx.mock:
        route = respx.post(f"{BASE}/v1/inventory").mock(return_value=httpx.Response(503))
        out = _spec().crossly_create_draft_listing("x")
    assert route.call_count == 1
    assert out.startswith("Error: Crossly API error 503")


def test_server_error_on_a_read_is_retried() -> None:
    with respx.mock:
        route = respx.get(f"{BASE}/v1/offers").mock(
            side_effect=[httpx.Response(502, headers={"Retry-After": "0"}), httpx.Response(200, json={"offers": []})]
        )
        out = _spec().crossly_list_offers()
    assert route.call_count == 2 and json.loads(out) == {"offers": []}


def test_empty_response_body() -> None:
    with respx.mock:
        respx.delete(f"{BASE}/v1/listings/{LID}").mock(return_value=httpx.Response(204))
        out = _spec().crossly_delist_listing(LID)
    assert json.loads(out) == {"ok": True, "status": 204}


# ── Configuration and async ──────────────────────────────────────────────────


def test_key_and_base_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CROSSLY_API_KEY", KEY)
    monkeypatch.setenv("CROSSLY_BASE_URL", "http://localhost:4010/api")
    with respx.mock:
        route = respx.get("http://localhost:4010/api/v1/offers").mock(return_value=httpx.Response(200, json={}))
        CrosslyToolSpec().crossly_list_offers()
    assert route.called
    assert route.calls.last.request.headers["Authorization"] == f"Bearer {KEY}"


def test_base_url_argument_and_api_wrapper() -> None:
    with respx.mock:
        route = respx.get("http://mock.test/api/v1/orders/o-1").mock(return_value=httpx.Response(200, json={}))
        _spec(base_url="http://mock.test/api/").crossly_get_order("o-1")
        wrapper = CrosslyAPIWrapper(api_key=KEY, base_url="http://mock.test/api")
        spec = CrosslyToolSpec(api_wrapper=wrapper)
        spec.crossly_get_order("o-1")
    assert route.call_count == 2 and spec.api_wrapper is wrapper


async def test_async_tool_call() -> None:
    with respx.mock:
        route = respx.get(f"{BASE}/v1/analytics/summary").mock(return_value=httpx.Response(200, json={"days": 30}))
        out = await _tool("crossly_get_sales_summary").acall(days=30)
    assert json.loads(out.raw_output) == {"days": 30}
    assert dict(route.calls.last.request.url.params) == {"days": "30"}


async def test_async_write_and_error() -> None:
    spec = _spec()
    with respx.mock:
        route = respx.post(f"{BASE}/v1/orders/o-1/tracking").mock(return_value=httpx.Response(200, json={"ok": 1}))
        respx.get(f"{BASE}/v1/listings/nope").mock(return_value=httpx.Response(404, json={"error": "Not found"}))
        out = await spec.acrossly_mark_order_shipped("o-1", tracking_number="9400", carrier="USPS")
        err = await spec.acrossly_get_listing("nope")
    assert json.loads(out) == {"ok": 1}
    assert _body(route.calls.last.request) == {"trackingNumber": "9400", "carrier": "USPS"}
    assert err == "Error: Crossly API error 404: Not found"
    assert "carrier together" in await spec.acrossly_mark_order_shipped("o-1", tracking_number="9400")
