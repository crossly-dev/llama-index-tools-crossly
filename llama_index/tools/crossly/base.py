"""The Crossly tool spec for LlamaIndex.

:class:`CrosslyToolSpec` gives an agent the Crossly seller API (https://crossly.net/api/v1) as a set of tools.
Each tool makes one REST call and returns the API's JSON response as a string. Invalid arguments and API errors
are returned as text starting with ``Error:`` so the agent can correct itself or report the problem.

Money: every price or cost argument is in decimal dollars (``24.99``, never cents). In responses, a field whose
name ends in ``Cents`` is integer cents; any other price field is decimal dollars.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence

from llama_index.core.tools import FunctionTool
from llama_index.core.tools.tool_spec.base import SPEC_FUNCTION_TYPE, BaseToolSpec
from llama_index.core.tools.types import ToolMetadata
from pydantic import SecretStr, ValidationError

from llama_index.tools.crossly._client import CrosslyAPIWrapper, CrosslyError, to_json
from llama_index.tools.crossly._operations import OPERATIONS, OPERATIONS_BY_NAME, Request

SearchType = Literal["inventory", "listings", "orders", "sales", "customers", "offers"]
ListingStatus = Literal["draft", "active", "sold", "paused", "archived"]
ListingSort = Literal["created_at", "updated_at", "price", "days_listed", "views", "likes"]
SortOrder = Literal["asc", "desc"]
Condition = Literal["new", "like_new", "good", "fair", "poor"]
AdjustReason = Literal[
    "received", "found", "returned", "recount", "lost", "damaged", "written_off", "transfer", "correction"
]
OfferSource = Literal["crossly", "marketplaces"]
OfferStatus = Literal["pending", "accepted", "declined", "countered", "expired", "withdrawn"]
OfferAction = Literal["accept", "decline", "counter"]


def _validation_message(error: ValidationError) -> str:
    """The validation problems in words the model can act on."""
    problems = [
        (".".join(str(p) for p in e.get("loc", ())) + ": " if e.get("loc") else "")
        + e["msg"].removeprefix("Value error, ")
        for e in error.errors()
    ]
    return "Error: invalid arguments: " + "; ".join(problems)


class CrosslyToolSpec(BaseToolSpec):
    """Crossly tool spec: listings, crossposting, inventory, orders, offers and sales for a reseller.

    Install ``llama-index-tools-crossly`` and set ``CROSSLY_API_KEY`` to a Crossly Personal Access Token
    (``crossly_pat_…``, from Crossly → Settings → Developer), or pass ``api_key``.

    .. code-block:: python

        from llama_index.tools.crossly import CrosslyToolSpec

        tools = CrosslyToolSpec().to_tool_list()

    Every tool returns the API's JSON response as a string; errors come back as a string starting with
    ``Error:``. Price and cost arguments are decimal dollars. Each tool also has an async twin
    (``acrossly_search`` for ``crossly_search``) that :meth:`to_tool_list` wires in as the tool's async function.

    Args:
        api_key: A Crossly Personal Access Token. Defaults to the ``CROSSLY_API_KEY`` environment variable.
            It is checked when a tool runs, so the spec can be built before the key is configured.
        base_url: API root. Defaults to ``CROSSLY_BASE_URL`` or ``https://crossly.net/api``.
        read_only: Only the tools that read data (nothing is listed, repriced, shipped or answered).
        include_destructive: Include the tools that end listings or answer offers (default True).
        selected_tools: Only these tool names, e.g. ``["crossly_list_orders", "crossly_get_order"]``.
        api_wrapper: A configured :class:`CrosslyAPIWrapper` (overrides ``api_key`` and ``base_url``).

    """

    spec_functions: List[SPEC_FUNCTION_TYPE] = [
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

    destructive_functions: List[str] = [op.name for op in OPERATIONS if op.destructive]
    """Tools that end listings or answer offers: confirm with a human before running them."""

    read_only_functions: List[str] = [op.name for op in OPERATIONS if op.read_only]
    """Tools that only read data."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        read_only: bool = False,
        include_destructive: bool = True,
        selected_tools: Optional[Sequence[str]] = None,
        api_wrapper: Optional[CrosslyAPIWrapper] = None,
    ) -> None:
        if api_wrapper is None:
            settings: Dict[str, Any] = {}
            if api_key is not None:
                settings["api_key"] = api_key
            if base_url is not None:
                settings["base_url"] = base_url
            api_wrapper = CrosslyAPIWrapper(**settings)
        self.api_wrapper = api_wrapper
        if selected_tools is not None:
            unknown = sorted(set(selected_tools) - set(OPERATIONS_BY_NAME))
            if unknown:
                raise ValueError(f"Unknown Crossly tool(s): {', '.join(unknown)}")
        names: List[SPEC_FUNCTION_TYPE] = []
        for op in OPERATIONS:
            if read_only and not op.read_only:
                continue
            if not include_destructive and op.destructive:
                continue
            if selected_tools is not None and op.name not in selected_tools:
                continue
            names.append(op.name)
        self.spec_functions = names

    def __repr__(self) -> str:
        return f"CrosslyToolSpec(base_url={self.api_wrapper.base_url!r}, tools={len(self.spec_functions)})"

    @property
    def api_key(self) -> Optional[SecretStr]:
        """The Personal Access Token in use (from ``CROSSLY_API_KEY`` unless given)."""
        return self.api_wrapper.api_key

    # ── Tool list ────────────────────────────────────────────────────────────

    def to_tool_list(
        self,
        spec_functions: Optional[List[SPEC_FUNCTION_TYPE]] = None,
        func_to_metadata_mapping: Optional[Dict[str, ToolMetadata]] = None,
    ) -> List[FunctionTool]:
        """Convert the spec to a list of tools, one per function, with sync and async calls.

        Each tool's description and argument schema come from the shared Crossly operation list (the same ones
        langchain-crossly and crewai-crossly use), unless ``func_to_metadata_mapping`` gives another.
        """
        mapping = func_to_metadata_mapping or {}
        tools: List[FunctionTool] = []
        for spec in spec_functions or self.spec_functions:
            name = spec if isinstance(spec, str) else spec[0]
            op = OPERATIONS_BY_NAME.get(name)
            if op is None:
                raise ValueError(f"Unknown Crossly tool: {name}")
            metadata = mapping.get(name) or ToolMetadata(
                name=op.name, description=op.description, fn_schema=op.args_schema
            )
            tools.append(
                FunctionTool.from_defaults(
                    fn=getattr(self, name), async_fn=getattr(self, f"a{name}"), tool_metadata=metadata
                )
            )
        return tools

    # ── Transport ────────────────────────────────────────────────────────────

    def build_request(self, name: str, **kwargs: Any) -> Request:
        """Validate a tool's arguments and return (method, path, query, body). Raises ValidationError."""
        op = OPERATIONS_BY_NAME[name]
        return op.build(op.args_schema(**kwargs))

    def _run(self, name: str, **kwargs: Any) -> str:
        try:
            method, path, params, body = self.build_request(name, **kwargs)
        except ValidationError as exc:
            return _validation_message(exc)
        try:
            return to_json(self.api_wrapper.request(method, path, params=params, body=body))
        except CrosslyError as exc:
            return f"Error: {exc}"

    async def _arun(self, name: str, **kwargs: Any) -> str:
        try:
            method, path, params, body = self.build_request(name, **kwargs)
        except ValidationError as exc:
            return _validation_message(exc)
        try:
            return to_json(await self.api_wrapper.arequest(method, path, params=params, body=body))
        except CrosslyError as exc:
            return f"Error: {exc}"

    # ── Tools ────────────────────────────────────────────────────────────────

    def crossly_search(self, query: str, types: Optional[List[SearchType]] = None, limit: int = 5) -> str:
        """
        Search the seller's whole Crossly business at once: inventory, listings, orders, sales, customers and
        offers. Exact identifiers (SKU, barcode, order or tracking number, marketplace listing URL) rank first,
        then fuzzy title, brand and buyer matches. Use it to find the id of something before acting on it.

        Args:
            query (str): What to look for: a title, brand, SKU, barcode, order number, tracking number, buyer
                email, marketplace listing id or a pasted listing URL (at most 300 characters). Operators such
                as sku:, order:, buyer:, tracking: and status: are allowed.
            types (Optional[List[str]]): Only these result groups, from "inventory", "listings", "orders",
                "sales", "customers", "offers". Omit to search all of them.
            limit (int): Hits per group, 1-50 (default 5).

        Returns:
            str: The API's JSON response, or a message starting with "Error:".

        """
        return self._run("crossly_search", query=query, types=types, limit=limit)

    def crossly_list_listings(
        self,
        status: Optional[ListingStatus] = None,
        platform: Optional[str] = None,
        sku: Optional[str] = None,
        sort_by: Optional[ListingSort] = None,
        sort_order: Optional[SortOrder] = None,
        page: int = 1,
        limit: int = 25,
    ) -> str:
        """
        List the seller's listings across every connected marketplace (eBay, Poshmark, Mercari, Depop, Etsy,
        Shopify and more), with per-marketplace status and price. Filter by status, marketplace or SKU.

        Args:
            status (Optional[str]): Lifecycle filter: "draft", "active", "sold", "paused" or "archived". Most
                questions want "active" (live on a marketplace).
            platform (Optional[str]): Only listings on this marketplace, e.g. "ebay", "poshmark", "mercari",
                "depop", "etsy".
            sku (Optional[str]): Exact SKU match.
            sort_by (Optional[str]): "created_at" (default), "updated_at", "price", "days_listed", "views" or
                "likes". "days_listed" with desc = stalest first.
            sort_order (Optional[str]): "asc" or "desc" (default).
            page (int): Page number, starting at 1.
            limit (int): Rows per page, 1-100 (default 25).

        Returns:
            str: The API's JSON response (listing prices are decimal dollars), or a message starting with
                "Error:".

        """
        return self._run(
            "crossly_list_listings",
            status=status,
            platform=platform,
            sku=sku,
            sort_by=sort_by,
            sort_order=sort_order,
            page=page,
            limit=limit,
        )

    def crossly_get_listing(self, listing_id: str) -> str:
        """
        Get one listing by id with every marketplace copy: its status, price, public URL and any publish error.

        Args:
            listing_id (str): The Crossly listing id (a UUID from crossly_list_listings).

        Returns:
            str: The API's JSON response (prices are decimal dollars), or a message starting with "Error:".

        """
        return self._run("crossly_get_listing", listing_id=listing_id)

    def crossly_create_draft_listing(
        self,
        title: str,
        brand: Optional[str] = None,
        size: Optional[str] = None,
        condition: Optional[Condition] = None,
        colors: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        sku: Optional[str] = None,
        quantity: int = 1,
        cost: Optional[float] = None,
        notes: Optional[str] = None,
    ) -> str:
        """
        Save a new item to Crossly inventory as an unlisted draft. Nothing is published to any marketplace.
        Price and description are set when you publish it with crossly_crosspost_listing (pass the returned
        inventory item id as inventory_item_id).

        Args:
            title (str): Item title, used as the default on every marketplace (at most 140 characters).
            brand (Optional[str]): Brand or maker, e.g. "Patagonia".
            size (Optional[str]): Size as the tag reads, e.g. "M" or "10.5".
            condition (Optional[str]): "new", "like_new", "good", "fair" or "poor".
            colors (Optional[List[str]]): Colors, e.g. ["black", "white"].
            images (Optional[List[str]]): Public image URLs, cover photo first.
            sku (Optional[str]): Your SKU for the item.
            quantity (int): Units on hand (default 1).
            cost (Optional[float]): What one unit cost you, in decimal dollars, e.g. 12.5 (sent to the API as
                integer cents in costBasisCents).
            notes (Optional[str]): Private notes (never shown to buyers).

        Returns:
            str: The API's JSON response with the new inventory item, or a message starting with "Error:".

        """
        return self._run(
            "crossly_create_draft_listing",
            title=title,
            brand=brand,
            size=size,
            condition=condition,
            colors=colors,
            images=images,
            sku=sku,
            quantity=quantity,
            cost=cost,
            notes=notes,
        )

    def crossly_update_listing_price(self, listing_id: str, price: float, platforms: Optional[List[str]] = None) -> str:
        """
        Change a listing's price on every marketplace it is live on, or only on the ones you name. This
        updates live listings that buyers can see.

        Args:
            listing_id (str): The Crossly listing id.
            price (float): The new price in decimal dollars (the listing's currency), e.g. 24.99. Not cents.
            platforms (Optional[List[str]]): Only reprice on these marketplaces, e.g. ["ebay"]. Omit for
                every one.

        Returns:
            str: The API's JSON response, or a message starting with "Error:".

        """
        return self._run("crossly_update_listing_price", listing_id=listing_id, price=price, platforms=platforms)

    def crossly_crosspost_listing(
        self,
        platforms: List[str],
        listing_id: Optional[str] = None,
        inventory_item_id: Optional[str] = None,
        price: Optional[float] = None,
        description: Optional[str] = None,
        title: Optional[str] = None,
    ) -> str:
        """
        Publish an item to one or more marketplaces: an existing listing (listing_id) to more marketplaces,
        or a draft inventory item (inventory_item_id, with price and description). This creates public
        listings; each marketplace is published by a background job, so check crossly_get_listing for the
        result.

        Args:
            platforms (List[str]): Marketplaces to publish to (1-15), e.g. ["ebay", "poshmark", "mercari"].
                Each must be connected.
            listing_id (Optional[str]): An existing Crossly listing to publish to more marketplaces. Pass
                exactly one of listing_id or inventory_item_id.
            inventory_item_id (Optional[str]): A draft item (from crossly_create_draft_listing or
                crossly_list_inventory) to list.
            price (Optional[float]): Asking price in decimal dollars, e.g. 60 or 59.99. Required with
                inventory_item_id.
            description (Optional[str]): Listing description. Required with inventory_item_id.
            title (Optional[str]): Listing title; defaults to the item's title.

        Returns:
            str: The API's JSON response, or a message starting with "Error:".

        """
        return self._run(
            "crossly_crosspost_listing",
            platforms=platforms,
            listing_id=listing_id,
            inventory_item_id=inventory_item_id,
            price=price,
            description=description,
            title=title,
        )

    def crossly_delist_listing(self, listing_id: str, platforms: Optional[List[str]] = None) -> str:
        """
        DESTRUCTIVE: end a listing on every marketplace it is live on, or only on the marketplaces you name.
        Buyers can no longer purchase it there, and relisting may create a new marketplace listing. Confirm
        with the user before calling.

        Args:
            listing_id (str): The Crossly listing id.
            platforms (Optional[List[str]]): Only end it on these marketplaces, e.g. ["mercari"]. Omit to end
                it everywhere.

        Returns:
            str: The API's JSON response, or a message starting with "Error:".

        """
        return self._run("crossly_delist_listing", listing_id=listing_id, platforms=platforms)

    def crossly_list_inventory(
        self,
        search: Optional[str] = None,
        status: Optional[str] = None,
        sku: Optional[str] = None,
        page: int = 1,
        limit: int = 25,
    ) -> str:
        """
        List inventory items (the physical stock behind listings) with quantities, SKUs and where each is
        listed. Search by text or exact SKU.

        Args:
            search (Optional[str]): Free-text search over title, brand and SKU.
            status (Optional[str]): Status filter, e.g. "active" or "sold".
            sku (Optional[str]): Exact SKU match.
            page (int): Page number, starting at 1.
            limit (int): Rows per page, 1-100 (default 25).

        Returns:
            str: The API's JSON response (fields ending in Cents, such as costBasisCents, are integer cents),
                or a message starting with "Error:".

        """
        return self._run("crossly_list_inventory", search=search, status=status, sku=sku, page=page, limit=limit)

    def crossly_adjust_inventory_quantity(
        self,
        inventory_item_id: str,
        reason: AdjustReason,
        delta: Optional[int] = None,
        set_to: Optional[int] = None,
        note: Optional[str] = None,
        sync_marketplaces: bool = True,
    ) -> str:
        """
        Change an inventory item's available quantity by a delta or to an exact count, with a reason for the
        stock ledger. By default the new count is pushed to its live marketplace listings.

        Args:
            inventory_item_id (str): The inventory item id.
            reason (str): Why the stock changed: "received", "found", "returned", "recount", "lost",
                "damaged", "written_off", "transfer" or "correction".
            delta (Optional[int]): Signed change to available units, e.g. -1 or 3. Pass exactly one of delta
                or set_to.
            set_to (Optional[int]): The available count (whole units, 0 or more) to end at.
            note (Optional[str]): Optional note for the stock ledger.
            sync_marketplaces (bool): Push the new count to live marketplace listings (default True).

        Returns:
            str: The API's JSON response, or a message starting with "Error:".

        """
        return self._run(
            "crossly_adjust_inventory_quantity",
            inventory_item_id=inventory_item_id,
            reason=reason,
            delta=delta,
            set_to=set_to,
            note=note,
            sync_marketplaces=sync_marketplaces,
        )

    def crossly_list_orders(
        self,
        status: Optional[str] = None,
        platform: Optional[str] = None,
        order_number: Optional[str] = None,
        updated_since: Optional[str] = None,
        page: int = 1,
        limit: int = 25,
    ) -> str:
        """
        List orders from every marketplace with sale price, fees, buyer, line items and shipping status.
        Filter by status, marketplace, order number or update time.

        Args:
            status (Optional[str]): Order status, e.g. "pending", "paid", "shipped", "delivered", "cancelled".
            platform (Optional[str]): Only orders from this marketplace, e.g. "ebay".
            order_number (Optional[str]): Find one order by the number the buyer quotes.
            updated_since (Optional[str]): ISO 8601 time: only orders created or changed since then.
            page (int): Page number, starting at 1.
            limit (int): Rows per page, 1-100 (default 25).

        Returns:
            str: The API's JSON response (fields ending in Cents are integer cents, other money fields are
                decimal dollars), or a message starting with "Error:".

        """
        return self._run(
            "crossly_list_orders",
            status=status,
            platform=platform,
            order_number=order_number,
            updated_since=updated_since,
            page=page,
            limit=limit,
        )

    def crossly_get_order(self, order_id: str) -> str:
        """
        Get one order by id: line items, sale price, fees, buyer, ship-to address and tracking.

        Args:
            order_id (str): The Crossly order id (a UUID from crossly_list_orders).

        Returns:
            str: The API's JSON response (fields ending in Cents are integer cents, other money fields are
                decimal dollars), or a message starting with "Error:".

        """
        return self._run("crossly_get_order", order_id=order_id)

    def crossly_mark_order_shipped(
        self, order_id: str, tracking_number: Optional[str] = None, carrier: Optional[str] = None
    ) -> str:
        """
        Mark an order shipped and tell the marketplace. Pass tracking_number and carrier to upload tracking
        (recommended); without them the order is only marked shipped.

        Args:
            order_id (str): The Crossly order id.
            tracking_number (Optional[str]): Tracking number for the parcel. Pass it together with carrier.
            carrier (Optional[str]): Carrier, e.g. "USPS", "UPS", "FedEx".

        Returns:
            str: The API's JSON response, or a message starting with "Error:".

        """
        return self._run(
            "crossly_mark_order_shipped", order_id=order_id, tracking_number=tracking_number, carrier=carrier
        )

    def crossly_list_offers(
        self, source: OfferSource = "crossly", status: Optional[OfferStatus] = "pending", limit: int = 25
    ) -> str:
        """
        List buyer offers waiting for the seller: offers on Crossly Shop listings (source=crossly) or buyer
        conversations on the marketplaces that need a reply, including pending offers (source=marketplaces).

        Args:
            source (str): "crossly": offers on your Crossly Shop listings (respond with offer_id).
                "marketplaces": buyer conversations on eBay, Poshmark, Mercari, Depop and others that need a
                reply, including pending offers (respond with conversation_id).
            status (Optional[str]): Crossly offers only: "pending" (default), "accepted", "declined",
                "countered", "expired" or "withdrawn".
            limit (int): Maximum rows, 1-100 (default 25).

        Returns:
            str: The API's JSON response (fields ending in Cents are integer cents, other money fields are
                decimal dollars), or a message starting with "Error:".

        """
        return self._run("crossly_list_offers", source=source, status=status, limit=limit)

    def crossly_respond_to_offer(
        self,
        action: OfferAction,
        offer_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        counter_price: Optional[float] = None,
    ) -> str:
        """
        DESTRUCTIVE: accept, decline or counter a buyer offer. Accepting can create a binding sale at that
        price and a decline cannot be undone. Use offer_id for a Crossly Shop offer or conversation_id for a
        marketplace conversation. Confirm with the user before calling.

        Args:
            action (str): "accept", "decline" or "counter".
            offer_id (Optional[str]): A Crossly Shop offer id (source=crossly). Pass exactly one of offer_id
                or conversation_id.
            conversation_id (Optional[str]): A marketplace conversation id carrying the offer
                (source=marketplaces).
            counter_price (Optional[float]): Your counter price in decimal dollars, e.g. 45.5. Required when
                action is "counter".

        Returns:
            str: The API's JSON response, or a message starting with "Error:".

        """
        return self._run(
            "crossly_respond_to_offer",
            action=action,
            offer_id=offer_id,
            conversation_id=conversation_id,
            counter_price=counter_price,
        )

    def crossly_get_sales_summary(self, days: int = 30, timezone: Optional[str] = None) -> str:
        """
        Headline sales numbers for the last N days across every marketplace: number of sales, units sold,
        revenue, marketplace fees, net sales and net profit.

        Args:
            days (int): Calendar days back, today included, 1-365 (default 30).
            timezone (Optional[str]): IANA time zone for day boundaries, e.g. "America/New_York". Default UTC.

        Returns:
            str: The API's JSON response (the *Cents fields are integer cents), or a message starting with
                "Error:".

        """
        return self._run("crossly_get_sales_summary", days=days, timezone=timezone)

    # ── Async twins ──────────────────────────────────────────────────────────

    async def acrossly_search(self, query: str, types: Optional[List[SearchType]] = None, limit: int = 5) -> str:
        """Async :meth:`crossly_search`."""
        return await self._arun("crossly_search", query=query, types=types, limit=limit)

    async def acrossly_list_listings(
        self,
        status: Optional[ListingStatus] = None,
        platform: Optional[str] = None,
        sku: Optional[str] = None,
        sort_by: Optional[ListingSort] = None,
        sort_order: Optional[SortOrder] = None,
        page: int = 1,
        limit: int = 25,
    ) -> str:
        """Async :meth:`crossly_list_listings`."""
        return await self._arun(
            "crossly_list_listings",
            status=status,
            platform=platform,
            sku=sku,
            sort_by=sort_by,
            sort_order=sort_order,
            page=page,
            limit=limit,
        )

    async def acrossly_get_listing(self, listing_id: str) -> str:
        """Async :meth:`crossly_get_listing`."""
        return await self._arun("crossly_get_listing", listing_id=listing_id)

    async def acrossly_create_draft_listing(
        self,
        title: str,
        brand: Optional[str] = None,
        size: Optional[str] = None,
        condition: Optional[Condition] = None,
        colors: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        sku: Optional[str] = None,
        quantity: int = 1,
        cost: Optional[float] = None,
        notes: Optional[str] = None,
    ) -> str:
        """Async :meth:`crossly_create_draft_listing` (``cost`` is decimal dollars)."""
        return await self._arun(
            "crossly_create_draft_listing",
            title=title,
            brand=brand,
            size=size,
            condition=condition,
            colors=colors,
            images=images,
            sku=sku,
            quantity=quantity,
            cost=cost,
            notes=notes,
        )

    async def acrossly_update_listing_price(
        self, listing_id: str, price: float, platforms: Optional[List[str]] = None
    ) -> str:
        """Async :meth:`crossly_update_listing_price` (``price`` is decimal dollars)."""
        return await self._arun("crossly_update_listing_price", listing_id=listing_id, price=price, platforms=platforms)

    async def acrossly_crosspost_listing(
        self,
        platforms: List[str],
        listing_id: Optional[str] = None,
        inventory_item_id: Optional[str] = None,
        price: Optional[float] = None,
        description: Optional[str] = None,
        title: Optional[str] = None,
    ) -> str:
        """Async :meth:`crossly_crosspost_listing` (``price`` is decimal dollars)."""
        return await self._arun(
            "crossly_crosspost_listing",
            platforms=platforms,
            listing_id=listing_id,
            inventory_item_id=inventory_item_id,
            price=price,
            description=description,
            title=title,
        )

    async def acrossly_delist_listing(self, listing_id: str, platforms: Optional[List[str]] = None) -> str:
        """Async :meth:`crossly_delist_listing`. DESTRUCTIVE."""
        return await self._arun("crossly_delist_listing", listing_id=listing_id, platforms=platforms)

    async def acrossly_list_inventory(
        self,
        search: Optional[str] = None,
        status: Optional[str] = None,
        sku: Optional[str] = None,
        page: int = 1,
        limit: int = 25,
    ) -> str:
        """Async :meth:`crossly_list_inventory`."""
        return await self._arun("crossly_list_inventory", search=search, status=status, sku=sku, page=page, limit=limit)

    async def acrossly_adjust_inventory_quantity(
        self,
        inventory_item_id: str,
        reason: AdjustReason,
        delta: Optional[int] = None,
        set_to: Optional[int] = None,
        note: Optional[str] = None,
        sync_marketplaces: bool = True,
    ) -> str:
        """Async :meth:`crossly_adjust_inventory_quantity`."""
        return await self._arun(
            "crossly_adjust_inventory_quantity",
            inventory_item_id=inventory_item_id,
            reason=reason,
            delta=delta,
            set_to=set_to,
            note=note,
            sync_marketplaces=sync_marketplaces,
        )

    async def acrossly_list_orders(
        self,
        status: Optional[str] = None,
        platform: Optional[str] = None,
        order_number: Optional[str] = None,
        updated_since: Optional[str] = None,
        page: int = 1,
        limit: int = 25,
    ) -> str:
        """Async :meth:`crossly_list_orders`."""
        return await self._arun(
            "crossly_list_orders",
            status=status,
            platform=platform,
            order_number=order_number,
            updated_since=updated_since,
            page=page,
            limit=limit,
        )

    async def acrossly_get_order(self, order_id: str) -> str:
        """Async :meth:`crossly_get_order`."""
        return await self._arun("crossly_get_order", order_id=order_id)

    async def acrossly_mark_order_shipped(
        self, order_id: str, tracking_number: Optional[str] = None, carrier: Optional[str] = None
    ) -> str:
        """Async :meth:`crossly_mark_order_shipped`."""
        return await self._arun(
            "crossly_mark_order_shipped", order_id=order_id, tracking_number=tracking_number, carrier=carrier
        )

    async def acrossly_list_offers(
        self, source: OfferSource = "crossly", status: Optional[OfferStatus] = "pending", limit: int = 25
    ) -> str:
        """Async :meth:`crossly_list_offers`."""
        return await self._arun("crossly_list_offers", source=source, status=status, limit=limit)

    async def acrossly_respond_to_offer(
        self,
        action: OfferAction,
        offer_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        counter_price: Optional[float] = None,
    ) -> str:
        """Async :meth:`crossly_respond_to_offer` (``counter_price`` is decimal dollars). DESTRUCTIVE."""
        return await self._arun(
            "crossly_respond_to_offer",
            action=action,
            offer_id=offer_id,
            conversation_id=conversation_id,
            counter_price=counter_price,
        )

    async def acrossly_get_sales_summary(self, days: int = 30, timezone: Optional[str] = None) -> str:
        """Async :meth:`crossly_get_sales_summary`."""
        return await self._arun("crossly_get_sales_summary", days=days, timezone=timezone)
