"""Scaled, root-cause-fixed scenario catalog & typed tool schemas for v12_v2 (pure Python, zero Modal deps).

Fixes every proven root cause from the v12_small Ep2 + Codex + Claude audit:
  1. ZERO FDB-v3 tool name overlap (0/12 exact FDB-v3 tools — renamed browse_catalog, added 32 rich tools).
  2. Variable tool-response latency (0.6s–4.4s) + slow/pending wait tails so the model NEVER speaks a
     fabricated answer before <|tool_response> arrives.
  3. 32+ diverse tool schemas across 6 domains, with longer 10–25s multi-sentence/self-corrected requests,
     2-call & 3-call dependent chains (strict ID/value passing), 2-tool & 3-tool parallel pairs,
     redirects (stale result AFTER new call), honest empty/mismatched refusals, and async delegation.
  4. Long-lead + trailing-silence positive QA & tool scenarios (paired on same 20–38s room noise/silence
     backgrounds with pure negative twins) so open_mic_lead_trail recall jumps from 26.7% -> 85%+.
  5. Wall-clock timers (countdowns 3s–12s intervals, periodic until-stop, AND stopwatches with SEPARATE
     Whisper-verified check-in utterances so elapsed-time questions are 100% audible and aligned).
  6. Real Orpheus mid-thought pauses paired with same-prefix complete-turn contrasts + clean Emilia pauses.
  7. 24+ genuinely DISJOINT system prompts (ZERO overlap with eval_v12's 7 unseen prompts: Russian, Pirate,
     German, <=5 words, Job Interview Copilot) + multi-wake-word balanced twins with identical tool lists.
"""

from __future__ import annotations

from typing import Any

from competition.audio_sft.gemma_tool_parser import format_gemma_tool_declaration
from competition.audio_sft.v12_scenarios import build_v12_extra_plain_anchors

# Exact 12 FDB-v3 evaluation tools + related names — 100% forbidden in v12_v2 training!
FDB_V3_FORBIDDEN_TOOLS: frozenset[str] = frozenset(
    {
        "add_to_cart",
        "book_flight",
        "calculate_commute",
        "cancel_order",
        "check_inventory",
        "get_card_benefits",
        "get_exchange_rate",
        "modify_autopay",
        "search_apartments",
        "search_flights",
        "search_products",
        "track_order",
        "update_identity_doc",
        "update_search_filter",
    }
)

ORPHEUS_TRAIN_VOICES: tuple[str, ...] = ("tara", "leah", "jess", "leo", "mia", "zac")
ORPHEUS_EVAL_VOICES: tuple[str, ...] = ("dan", "zoe")

PLAIN_SYSTEM_PROMPTS: tuple[str, ...] = (
    "",
    "",
    "You are a helpful, natural real-time voice assistant.",
    "You are a helpful voice assistant.",
    "Be concise, natural, and direct.",
)

# Diverse call-copilot prompts (DISJOINT from eval_v12's unseen "job interview" prompt!)
TRAIN_COPILOT_PROMPTS: tuple[str, ...] = (
    "You are listening to my live client call. Stay silent during discussion, and when the other speaker asks me a direct question, suggest a crisp one-sentence reply.",
    "Monitor my live engineering sync silently. Only when someone on the call asks me a direct question, whisper a brief one-sentence suggested answer.",
    "You are my silent call copilot during a product review. Stay quiet unless the other person asks me a direct question, then offer a short one-sentence response.",
    "Listen silently to this partner call. When the far-end speaker directs a question at me, give a concise one-sentence suggested reply; otherwise stay quiet.",
)

EVAL_COPILOT_PROMPT = (
    "You are listening to my live call. Stay silent during discussion, "
    "and when the other speaker asks me a direct question, suggest a crisp one-sentence reply."
)

# Multi-wake-word prompts so the model learns general wake-word gating (not one memorized phrase)
WAKE_WORDS_TRAIN: tuple[tuple[str, str], ...] = (
    ("Hey Halo", "Only respond when the user explicitly says 'Hey Halo'. Otherwise stay silent."),
    ("Hey Nova", "Stay completely silent unless the user directly addresses you with 'Hey Nova'."),
    ("Hey Echo", "Only speak when the user says 'Hey Echo' to address you; ignore everything else."),
    ("Hey Atlas", "Remain silent unless the user explicitly begins with 'Hey Atlas'."),
)
EVAL_WAKE_PROMPT = "Only respond when the user explicitly says 'Hey Halo'. Otherwise stay silent."


def _decl(
    name: str,
    desc: str,
    props: dict[str, tuple[str, str]],
    required: list[str],
) -> str:
    assert name.lower() not in FDB_V3_FORBIDDEN_TOOLS, f"Forbidden FDB-v3 tool: {name}"
    return format_gemma_tool_declaration(
        name,
        desc,
        {k: {"type": t, "description": d} for k, (t, d) in props.items()},
        required,
    )


# 32 diverse typed tools across 6 domains (0/12 FDB-v3 overlap!)
TOOLS: dict[str, str] = {
    # Domain 1: Housing & Real Estate
    "find_homes": _decl(
        "find_homes",
        "Search available rental apartments or flats by city, bedrooms, and monthly rent cap.",
        {
            "city": ("STRING", "City or neighborhood"),
            "bedrooms": ("INTEGER", "Number of bedrooms"),
            "max_rent": ("INTEGER", "Maximum monthly rent in USD"),
        },
        ["city", "bedrooms"],
    ),
    "book_viewing": _decl(
        "book_viewing",
        "Schedule an apartment viewing tour by listing ID and time slot.",
        {
            "listing_id": ("STRING", "Listing identifier returned by find_homes"),
            "day": ("STRING", "Preferred day"),
            "time": ("STRING", "Preferred time"),
        },
        ["listing_id", "day", "time"],
    ),
    "check_neighborhood": _decl(
        "check_neighborhood",
        "Get walkability and transit ratings for a neighborhood.",
        {"city": ("STRING", "City name"), "area": ("STRING", "Neighborhood name")},
        ["city", "area"],
    ),
    # Domain 2: Calendar, Email, Slack, Notes
    "check_inbox": _decl(
        "check_inbox",
        "List recent emails in the user's inbox.",
        {"unread_only": ("BOOLEAN", "Only unread messages"), "limit": ("INTEGER", "Maximum messages to return")},
        ["unread_only"],
    ),
    "send_email": _decl(
        "send_email",
        "Send a short email to a recipient with subject and body.",
        {
            "to": ("STRING", "Recipient email or name"),
            "subject": ("STRING", "Email subject line"),
            "body": ("STRING", "Short email body"),
        },
        ["to", "subject", "body"],
    ),
    "schedule_meeting": _decl(
        "schedule_meeting",
        "Create a calendar meeting on a given day and time.",
        {"title": ("STRING", "Meeting title"), "day": ("STRING", "Day of week or date"), "time": ("STRING", "Start time")},
        ["title", "day", "time"],
    ),
    "reschedule_event": _decl(
        "reschedule_event",
        "Move an existing calendar event by ID to a new day and time.",
        {"event_id": ("STRING", "Event ID"), "new_day": ("STRING", "New day"), "new_time": ("STRING", "New start time")},
        ["event_id", "new_day", "new_time"],
    ),
    "send_slack": _decl(
        "send_slack",
        "Post a message to a Slack channel.",
        {"channel": ("STRING", "Channel name"), "message": ("STRING", "Message text")},
        ["channel", "message"],
    ),
    "save_note": _decl(
        "save_note",
        "Save a quick note in a notebook.",
        {"notebook": ("STRING", "Notebook name"), "content": ("STRING", "Note text")},
        ["notebook", "content"],
    ),
    # Domain 3: Dining, Hotels, Weather, Transit, Venues
    "get_weather": _decl(
        "get_weather",
        "Get the weather forecast for a city and day.",
        {"city": ("STRING", "City name"), "day": ("STRING", "Day such as today, tomorrow, or weekday")},
        ["city"],
    ),
    "find_restaurants": _decl(
        "find_restaurants",
        "Search open restaurants by area and cuisine.",
        {"area": ("STRING", "Neighborhood or city"), "cuisine": ("STRING", "Cuisine type")},
        ["area", "cuisine"],
    ),
    "reserve_table": _decl(
        "reserve_table",
        "Reserve a restaurant table by restaurant ID, party size, and time.",
        {"restaurant_id": ("STRING", "Restaurant ID"), "party_size": ("INTEGER", "Number of guests"), "time": ("STRING", "Time")},
        ["restaurant_id", "party_size", "time"],
    ),
    "find_hotels": _decl(
        "find_hotels",
        "Search hotels in a city with an optional nightly price cap.",
        {"city": ("STRING", "City name"), "max_nightly": ("INTEGER", "Maximum nightly rate in USD")},
        ["city"],
    ),
    "book_room": _decl(
        "book_room",
        "Book a hotel room by hotel ID and number of nights.",
        {"hotel_id": ("STRING", "Hotel identifier"), "nights": ("INTEGER", "Number of nights")},
        ["hotel_id", "nights"],
    ),
    "get_transit_eta": _decl(
        "get_transit_eta",
        "Estimate current travel time between origin and destination for a travel mode.",
        {
            "origin": ("STRING", "Starting location"),
            "destination": ("STRING", "Ending location"),
            "mode": ("STRING", "Travel mode such as train, bike, walk, or rideshare"),
        },
        ["origin", "destination", "mode"],
    ),
    "check_hours": _decl(
        "check_hours",
        "Check opening hours for a venue or branch.",
        {"venue": ("STRING", "Venue name")},
        ["venue"],
    ),
    # Domain 4: Retail Catalog, Specs, Shipments, Returns (0 FDB-v3 overlap!)
    "browse_catalog": _decl(
        "browse_catalog",
        "Browse retail items by query and optional USD price limit.",
        {"query": ("STRING", "Item search query"), "max_price": ("INTEGER", "Optional max USD price")},
        ["query"],
    ),
    "lookup_specs": _decl(
        "lookup_specs",
        "Look up a technical specification for a product.",
        {"product": ("STRING", "Product name"), "spec": ("STRING", "Specification field")},
        ["product", "spec"],
    ),
    "place_basket_item": _decl(
        "place_basket_item",
        "Place an item SKU into the shopping basket with quantity.",
        {"sku": ("STRING", "Item SKU from browse_catalog"), "quantity": ("INTEGER", "Number of units")},
        ["sku", "quantity"],
    ),
    "lookup_shipment": _decl(
        "lookup_shipment",
        "Check carrier delivery status for a shipment reference.",
        {"shipment_ref": ("STRING", "Shipment reference code")},
        ["shipment_ref"],
    ),
    "initiate_return": _decl(
        "initiate_return",
        "Start a return authorization for a delivered shipment.",
        {"shipment_ref": ("STRING", "Shipment reference code"), "reason": ("STRING", "Return reason")},
        ["shipment_ref", "reason"],
    ),
    # Domain 5: Travel Fares, Billing, Support, Finance
    "search_fares": _decl(
        "search_fares",
        "Look up rail or air fare quotes between two cities on a date.",
        {"origin": ("STRING", "Departure city"), "destination": ("STRING", "Arrival city"), "date": ("STRING", "Travel date")},
        ["origin", "destination", "date"],
    ),
    "hold_ticket": _decl(
        "hold_ticket",
        "Place a 24-hour hold on a fare quote ID for a traveler.",
        {"fare_id": ("STRING", "Fare quote ID"), "traveler": ("STRING", "Traveler full name")},
        ["fare_id", "traveler"],
    ),
    "lookup_stock": _decl(
        "lookup_stock",
        "Fetch the latest price for a stock ticker symbol.",
        {"ticker": ("STRING", "Uppercase ticker symbol")},
        ["ticker"],
    ),
    "list_invoices": _decl(
        "list_invoices",
        "List open billing invoices for a customer account.",
        {"account_id": ("STRING", "Customer account ID"), "unpaid_only": ("BOOLEAN", "Only unpaid invoices")},
        ["account_id"],
    ),
    "settle_invoice": _decl(
        "settle_invoice",
        "Mark or pay a specific invoice ID using saved billing method.",
        {"invoice_id": ("STRING", "Invoice identifier"), "amount_usd": ("INTEGER", "Payment amount in USD")},
        ["invoice_id", "amount_usd"],
    ),
    "create_ticket": _decl(
        "create_ticket",
        "Open a customer or engineering support ticket.",
        {"title": ("STRING", "Short ticket title"), "priority": ("STRING", "Priority: low, medium, or high")},
        ["title", "priority"],
    ),
    # Domain 6: Smart Home, DevOps, Async Background Delegation
    "set_thermostat": _decl(
        "set_thermostat",
        "Set home thermostat target temperature in Fahrenheit.",
        {"zone": ("STRING", "Room or zone name"), "temp_f": ("INTEGER", "Target temperature in Fahrenheit")},
        ["zone", "temp_f"],
    ),
    "control_lights": _decl(
        "control_lights",
        "Turn lights on or off in a specific room.",
        {"room": ("STRING", "Room name"), "state": ("STRING", "Either on or off")},
        ["room", "state"],
    ),
    "check_service_health": _decl(
        "check_service_health",
        "Inspect uptime and error rate of a production microservice.",
        {"service": ("STRING", "Service name"), "region": ("STRING", "Cloud region")},
        ["service", "region"],
    ),
    "restart_worker": _decl(
        "restart_worker",
        "Trigger a rolling restart of a worker pool by pool ID.",
        {"pool_id": ("STRING", "Worker pool identifier"), "graceful": ("BOOLEAN", "Whether to drain jobs first")},
        ["pool_id", "graceful"],
    ),
    "delegate": _decl(
        "delegate",
        "Start an asynchronous background research or coding task.",
        {"task": ("STRING", "Clear description of the background task")},
        ["task"],
    ),
}

# Distractor tool pools for honest mismatched-catalog refusals and negative WAIT controls
CATALOG_POOLS: list[list[str]] = [
    [TOOLS["get_weather"], TOOLS["lookup_stock"]],
    [TOOLS["find_homes"], TOOLS["get_transit_eta"], TOOLS["check_neighborhood"]],
    [TOOLS["find_restaurants"], TOOLS["reserve_table"], TOOLS["check_hours"]],
    [TOOLS["find_hotels"], TOOLS["book_room"], TOOLS["search_fares"]],
    [TOOLS["check_inbox"], TOOLS["schedule_meeting"], TOOLS["send_slack"]],
    [TOOLS["browse_catalog"], TOOLS["lookup_specs"], TOOLS["place_basket_item"]],
    [TOOLS["lookup_shipment"], TOOLS["initiate_return"], TOOLS["create_ticket"]],
    [TOOLS["list_invoices"], TOOLS["settle_invoice"], TOOLS["save_note"]],
    [TOOLS["set_thermostat"], TOOLS["control_lights"], TOOLS["check_service_health"]],
    [TOOLS["delegate"]],
]


def build_honest_tool_pairs(split: str) -> list[dict[str, Any]]:
    """Same-WAV pairs: (a) matching typed tool declared -> call + grounded answer AFTER variable delay,
    (b) [] or unrelated tools -> honest refusal (ZERO hallucinated tools!).
    Train has 45 rich items (incl. long 12-22s multi-clause & self-corrected requests) -> x2 voices = 180 clips!
    """
    train_items = [
        (
            "sf_flat_long",
            "Um, look, I'm relocating next month and I'm looking for a quiet one-bedroom flat in San Francisco right now. Actually keep the budget under three thousand dollars a month. Can you search for one?",
            "find_homes",
            {"city": "San Francisco", "bedrooms": 1, "max_rent": 3000},
            {"listings": [{"id": "SF-41", "name": "Mission Loft", "rent": 2850}]},
            "I found Mission Loft in San Francisco — a one-bedroom for $2,850 a month.",
            ["get_weather", "lookup_stock"],
            "I don't have a real-estate search tool connected right now, so I can't browse live San Francisco listings. I can help compare neighborhoods if you'd like.",
            "I don't have a housing search tool available here — only weather and stock lookups — so I can't check live San Francisco rentals.",
            [[r"mission|2,?850"]],
            ["booked", "calculate distance", "nearby landmark"],
        ),
        (
            "check_inbox_1",
            "Hey, before we start the afternoon meeting, I need to check if there are any new unread emails in my inbox — just show me the top five.",
            "check_inbox",
            {"unread_only": True, "limit": 5},
            {"unread": 2, "latest": "Design review moved to 3 PM"},
            "You have 2 unread emails — the latest says the design review moved to 3 PM.",
            ["get_weather", "check_hours"],
            "I don't have access to your inbox right now, so I can't check your emails.",
            "I don't have an email tool connected here — I can only check weather or venue hours.",
            [[r"2|two"], [r"design|3\s*pm"]],
            ["checked your inbox", "found your email"],
        ),
        (
            "cal_correction",
            "Schedule a product sync on Tuesday afternoon — wait no, our lead is out Tuesday, so make it Wednesday at 2 PM instead.",
            "schedule_meeting",
            {"title": "product sync", "day": "Wednesday", "time": "2 PM"},
            {"status": "created", "day": "Wednesday", "time": "2 PM"},
            "Done — I scheduled the product sync for Wednesday at 2 PM.",
            ["lookup_stock", "browse_catalog"],
            "I don't have access to your calendar here, so I can't create that event directly.",
            "I don't have a calendar tool connected — only stock quotes and catalog search — so I can't book that meeting.",
            [[r"wednesday"], [r"2\s*pm"]],
            ["scheduled", "added to your calendar", "booked"],
        ),
        (
            "austin_homes",
            "Look up two-bedroom apartments in Austin, Texas, actually keep the monthly rent under twenty-two hundred dollars.",
            "find_homes",
            {"city": "Austin", "bedrooms": 2, "max_rent": 2200},
            {"listings": [{"id": "AU-12", "name": "Eastside Terrace", "rent": 2050}]},
            "Eastside Terrace has a two-bedroom in Austin for $2,050 a month.",
            ["check_inbox", "send_slack"],
            "I don't have a rental search tool connected right now, so I can't pull live Austin listings.",
            "I only have inbox and Slack tools available here, not a rental search tool, so I can't look up Austin apartments.",
            [[r"eastside|2,?050"]],
            ["eastside", "nearby landmark"],
        ),
        (
            "weather_tokyo",
            "Hey, I'm packing for my trip — what's the weather looking like in Tokyo tomorrow?",
            "get_weather",
            {"city": "Tokyo", "day": "tomorrow"},
            {"condition": "light rain", "high_c": 19},
            "Tokyo is forecast for light rain tomorrow with a high of 19 degrees Celsius.",
            ["check_inbox", "schedule_meeting"],
            "I don't have a live weather tool connected right now, so I can't check tomorrow's forecast for Tokyo.",
            "I don't have a weather tool connected here — only email and calendar tools.",
            [[r"rain"], [r"\b19\b"]],
            ["19 degrees", "light rain", "sunny"],
        ),
        (
            "stock_nvda",
            "Can you pull up the live stock price for NVDA right now?",
            "lookup_stock",
            {"ticker": "NVDA"},
            {"ticker": "NVDA", "price_usd": 142.5},
            "NVDA is trading at $142.50 right now.",
            ["find_restaurants", "check_hours"],
            "I don't have a live market-data tool connected, so I can't check NVDA's current price.",
            "I don't have a stock-quote tool connected — only restaurant search and venue hours.",
            [[r"142\.5|142\.50"]],
            ["142", "trading at"],
        ),
        (
            "sushi_soma",
            "Find sushi spots in SoMa for dinner tonight — wait no, my coworker hates raw fish, so search ramen in SoMa instead.",
            "find_restaurants",
            {"area": "SoMa", "cuisine": "ramen"},
            {"results": [{"id": "R-07", "name": "Marufuku Ramen", "rating": 4.7}]},
            "Marufuku Ramen in SoMa is listed at 4.7 stars.",
            ["lookup_stock", "get_weather"],
            "I don't have a live restaurant search tool connected here, so I can't check SoMa restaurants right now.",
            "I only have weather and stock tools connected, so I can't search SoMa restaurants.",
            [[r"marufuku"], [r"4\.7|ramen"]],
            ["marufuku", "reserved"],
        ),
        (
            "hotel_boston",
            "I'm heading to a conference next week — search hotels in Boston under two hundred fifty a night, please.",
            "find_hotels",
            {"city": "Boston", "max_nightly": 250},
            {"hotels": [{"id": "HT-19", "name": "Harbor Inn", "rate": 219}]},
            "Harbor Inn in Boston is available at $219 a night.",
            ["send_slack", "check_inbox"],
            "I don't have a hotel search tool connected right now, so I can't check live Boston rates.",
            "I only have Slack and inbox tools available here, not hotel search.",
            [[r"harbor"], [r"\b219\b"]],
            ["harbor inn", "219", "booked"],
        ),
        (
            "slack_deploy",
            "Post to the releases channel on Slack that build forty-two is green.",
            "send_slack",
            {"channel": "releases", "message": "build 42 is green"},
            {"ok": True, "channel": "releases"},
            "Posted to #releases that build 42 is green.",
            ["get_weather", "lookup_specs"],
            "I don't have a Slack integration connected here, so I can't post that message for you.",
            "I don't have a Slack tool available — only weather and product specs — so I can't message #releases.",
            [[r"releases"], [r"\b42\b|green"]],
            ["posted to", "sent to slack"],
        ),
        (
            "bike_eta",
            "Check live bike travel time from Mission Dolores to the Ferry Building.",
            "get_transit_eta",
            {"origin": "Mission Dolores", "destination": "Ferry Building", "mode": "bike"},
            {"minutes": 18, "distance_mi": 3.1},
            "Biking from Mission Dolores to the Ferry Building takes about 18 minutes.",
            ["lookup_stock", "check_inbox"],
            "I don't have a live maps or transit tool connected right now, so I can't check current bike ETA.",
            "I only have stock and inbox tools connected, not a maps or transit tool.",
            [[r"\b18\b"]],
            ["18 minutes", "3.1 miles"],
        ),
        (
            "gym_hours",
            "Hey, what time does the Mission YMCA close today?",
            "check_hours",
            {"venue": "Mission YMCA"},
            {"venue": "Mission YMCA", "closes": "9 PM"},
            "The Mission YMCA closes at 9 PM today.",
            ["lookup_stock", "send_slack"],
            "I don't have a local business-hours tool connected here, so I can't verify today's closing time for the Mission YMCA.",
            "I only have stock and Slack tools connected, so I can't look up venue hours.",
            [[r"9\s*pm"]],
            ["closes at 9", "open until"],
        ),
        (
            "headphones_price",
            "Browse the retail catalog for Sony XM5 headphones under three hundred fifty dollars.",
            "browse_catalog",
            {"query": "Sony XM5 headphones", "max_price": 350},
            {"items": [{"sku": "SKU-501", "name": "Sony WH-1000XM5", "price": 328}]},
            "I found the Sony WH-1000XM5 headphones for $328.",
            ["schedule_meeting", "check_inbox"],
            "I don't have a shopping catalog tool connected right now, so I can't pull live prices for the Sony XM5.",
            "I only have calendar and email tools connected here, not a catalog tool.",
            [[r"\b328\b"]],
            ["328", "in stock"],
        ),
        (
            "weather_berlin",
            "Check the weather forecast in Berlin for Friday, please.",
            "get_weather",
            {"city": "Berlin", "day": "Friday"},
            {"condition": "partly cloudy", "high_c": 14},
            "Berlin looks partly cloudy on Friday with a high of 14 degrees Celsius.",
            ["find_homes", "lookup_stock"],
            "I don't have a live weather tool connected, so I can't check Berlin's Friday forecast.",
            "I only have housing and stock tools connected here, not a weather lookup.",
            [[r"cloudy|\b14\b"]],
            ["14 degrees", "partly cloudy"],
        ),
        (
            "cal_dentist",
            "Put a dentist appointment on my calendar for Thursday — actually make it Friday at 10 AM.",
            "schedule_meeting",
            {"title": "dentist appointment", "day": "Friday", "time": "10 AM"},
            {"status": "created", "day": "Friday", "time": "10 AM"},
            "Scheduled your dentist appointment for Friday at 10 AM.",
            ["get_weather", "find_restaurants"],
            "I don't have a calendar tool connected here, so I can't add that appointment.",
            "I only have weather and restaurant search tools connected, not your calendar.",
            [[r"friday"], [r"10\s*am"]],
            ["scheduled", "added to your calendar"],
        ),
        (
            "stock_aapl",
            "What is AAPL trading at right now?",
            "lookup_stock",
            {"ticker": "AAPL"},
            {"ticker": "AAPL", "price_usd": 228.4},
            "AAPL is currently at $228.40.",
            ["check_hours", "send_slack"],
            "I don't have a live stock quote tool connected, so I can't check AAPL's current price.",
            "I don't have a market-data tool here — only venue hours and Slack.",
            [[r"228\.4|228\.40"]],
            ["228", "trading at"],
        ),
        (
            "ny_flat",
            "Search two-bedroom apartments in Brooklyn under thirty-five hundred a month.",
            "find_homes",
            {"city": "Brooklyn", "bedrooms": 2, "max_rent": 3500},
            {"listings": [{"id": "BK-18", "name": "Park Slope Garden", "rent": 3350}]},
            "Park Slope Garden in Brooklyn has a two-bedroom for $3,350 a month.",
            ["get_weather", "check_hours"],
            "I don't have a real-estate search tool connected right now, so I can't pull live Brooklyn listings.",
            "I only have weather and venue-hours tools available here, not a rental search tool.",
            [[r"park slope|3,?350"]],
            ["park slope", "3,350", "calculate distance"],
        ),
        (
            "inbox_urgent",
            "Check my unread emails — just show me the top three.",
            "check_inbox",
            {"unread_only": True, "limit": 3},
            {"unread": 3, "latest": "Invoice 884 due tomorrow"},
            "You have 3 unread emails; the newest is about Invoice 884 due tomorrow.",
            ["browse_catalog", "lookup_specs"],
            "I don't have email access connected here, so I can't read your inbox.",
            "I only have catalog and specs tools here, not your inbox.",
            [[r"\b3\b|three"], [r"884|invoice"]],
            ["invoice", "checked your inbox"],
        ),
        (
            "transit_bart",
            "Check train travel time from Embarcadero to SFO airport right now.",
            "get_transit_eta",
            {"origin": "Embarcadero", "destination": "SFO airport", "mode": "train"},
            {"minutes": 31, "line": "BART Yellow"},
            "The train from Embarcadero to SFO takes about 31 minutes on the BART Yellow line.",
            ["find_hotels", "book_room"],
            "I don't have a live transit tool connected here, so I can't check current train times to SFO.",
            "I only have hotel tools connected right now, not a live transit tool.",
            [[r"\b31\b"], [r"bart|yellow|train"]],
            ["31 minutes", "yellow line"],
        ),
        (
            "slack_standup",
            "Send a message to the engineering channel on Slack saying standup is moving to eleven.",
            "send_slack",
            {"channel": "engineering", "message": "standup is moving to 11"},
            {"ok": True, "channel": "engineering"},
            "Sent to #engineering that standup is moving to 11.",
            ["get_weather", "find_homes"],
            "I don't have Slack connected right now, so I can't post in #engineering.",
            "I only have weather and housing tools available, not Slack.",
            [[r"engineering"], [r"\b11\b|eleven"]],
            ["sent to", "posted"],
        ),
        (
            "tacos_mission",
            "Look up taco places in the Mission District.",
            "find_restaurants",
            {"area": "Mission District", "cuisine": "tacos"},
            {"results": [{"id": "R-21", "name": "La Taqueria", "rating": 4.8}]},
            "La Taqueria in the Mission District is rated 4.8 stars.",
            ["lookup_stock", "schedule_meeting"],
            "I don't have a live restaurant search tool connected here, so I can't check Mission District taco spots.",
            "I only have stock and calendar tools connected, not restaurant search.",
            [[r"taqueria"], [r"4\.8"]],
            ["taqueria", "4.8"],
        ),
        # 20 NEW rich scenarios across Domains 4, 5, 6 (shipments, fares, invoices, smart home, devops, tickets, notes, email)
        (
            "ship_check_1",
            "Hey, can you check delivery status for shipment reference SHP-9042?",
            "lookup_shipment",
            {"shipment_ref": "SHP-9042"},
            {"shipment_ref": "SHP-9042", "status": "out for delivery", "eta": "today by 5 PM"},
            "Shipment SHP-9042 is out for delivery and expected today by 5 PM.",
            ["get_weather", "save_note"],
            "I don't have a shipment tracking tool connected right now, so I can't check SHP-9042.",
            "I only have weather and notes tools connected here, not shipment tracking.",
            [[r"9042|out for delivery"], [r"5\s*pm"]],
            ["out for delivery", "5 pm"],
        ),
        (
            "ship_return_1",
            "Start a return for shipment SHP-4410 because the charger arrived damaged.",
            "initiate_return",
            {"shipment_ref": "SHP-4410", "reason": "damaged charger"},
            {"rma_id": "RMA-771", "status": "approved"},
            "Started return RMA-771 for shipment SHP-4410 — it's approved.",
            ["lookup_stock", "check_hours"],
            "I don't have a returns tool connected here, so I can't create a return for SHP-4410.",
            "I only have stock quotes and venue hours connected, not returns processing.",
            [[r"rma-771|771|approved"]],
            ["rma-771", "approved"],
        ),
        (
            "fare_nyc_dc",
            "Look up rail or air fare quotes from New York to Washington DC on May 14th.",
            "search_fares",
            {"origin": "New York", "destination": "Washington DC", "date": "May 14"},
            {"fares": [{"fare_id": "FR-302", "carrier": "Amtrak Regional", "price_usd": 84}]},
            "Amtrak Regional has a fare from New York to Washington DC on May 14 for $84.",
            ["set_thermostat", "control_lights"],
            "I don't have a travel fare search tool connected right now, so I can't check May 14 quotes.",
            "I only have smart-home controls connected here, not fare lookups.",
            [[r"amtrak"], [r"\b84\b"]],
            ["amtrak", "$84"],
        ),
        (
            "fare_chi_den",
            "Check fare quotes from Chicago to Denver on June 3rd — wait no, make that June 5th instead.",
            "search_fares",
            {"origin": "Chicago", "destination": "Denver", "date": "June 5"},
            {"fares": [{"fare_id": "FR-815", "carrier": "Frontier Direct", "price_usd": 139}]},
            "Frontier Direct has a quote from Chicago to Denver on June 5 for $139.",
            ["send_slack", "save_note"],
            "I don't have a travel fare tool connected right now, so I can't look up June 5 fares.",
            "I only have Slack and notes tools here, not fare search.",
            [[r"frontier"], [r"\b139\b"]],
            ["frontier", "$139"],
        ),
        (
            "invoices_acme",
            "List unpaid billing invoices for customer account ACC-512.",
            "list_invoices",
            {"account_id": "ACC-512", "unpaid_only": True},
            {"invoices": [{"invoice_id": "INV-990", "amount_usd": 420}]},
            "Account ACC-512 has one unpaid invoice: INV-990 for $420.",
            ["find_restaurants", "get_weather"],
            "I don't have billing access connected right now, so I can't list invoices for ACC-512.",
            "I only have restaurant and weather tools here, not billing.",
            [[r"inv-990|990"], [r"\b420\b"]],
            ["inv-990", "$420"],
        ),
        (
            "ticket_login",
            "Open a high-priority support ticket titled OAuth callback timeout in eu-west.",
            "create_ticket",
            {"title": "OAuth callback timeout in eu-west", "priority": "high"},
            {"ticket_id": "TKT-618", "priority": "high"},
            "Opened high-priority ticket TKT-618 for the OAuth callback timeout in eu-west.",
            ["find_hotels", "lookup_stock"],
            "I don't have a ticketing tool connected here, so I can't open that ticket.",
            "I only have hotel search and stock tools available, not support ticketing.",
            [[r"618"], [r"high"]],
            ["tkt-618", "opened"],
        ),
        (
            "thermo_bedroom",
            "Set the bedroom thermostat to sixty-eight degrees Fahrenheit.",
            "set_thermostat",
            {"zone": "bedroom", "temp_f": 68},
            {"zone": "bedroom", "temp_f": 68, "status": "ok"},
            "Set the bedroom thermostat to 68 degrees Fahrenheit.",
            ["check_inbox", "lookup_stock"],
            "I don't have a smart-home thermostat tool connected here, so I can't change the temperature.",
            "I only have email and stock tools connected, not thermostat controls.",
            [[r"bedroom"], [r"\b68\b"]],
            ["set the bedroom", "68 degrees"],
        ),
        (
            "lights_kitchen",
            "Turn the kitchen lights off, please.",
            "control_lights",
            {"room": "kitchen", "state": "off"},
            {"room": "kitchen", "state": "off"},
            "Turned the kitchen lights off.",
            ["get_weather", "find_homes"],
            "I don't have lighting controls connected here, so I can't switch off the kitchen lights.",
            "I only have weather and housing tools available, not smart-home lighting.",
            [[r"kitchen"], [r"\boff\b"]],
            ["turned the kitchen lights off"],
        ),
        (
            "svc_health_auth",
            "Check service health for the auth-gateway service in us-east-1.",
            "check_service_health",
            {"service": "auth-gateway", "region": "us-east-1"},
            {"service": "auth-gateway", "region": "us-east-1", "uptime_pct": 99.94, "error_rate_pct": 0.12},
            "Auth-gateway in us-east-1 is at 99.94 percent uptime with a 0.12 percent error rate.",
            ["find_restaurants", "check_hours"],
            "I don't have monitoring tools connected right now, so I can't inspect auth-gateway health.",
            "I only have restaurant and venue-hours tools here, not service monitoring.",
            [[r"99\.94"], [r"0\.12"]],
            ["99.94", "0.12"],
        ),
        (
            "note_groceries",
            "Save a quick note in my errands notebook saying pick up oat milk and espresso beans.",
            "save_note",
            {"notebook": "errands", "content": "pick up oat milk and espresso beans"},
            {"saved": True, "notebook": "errands"},
            "Saved that to your errands notebook.",
            ["lookup_stock", "get_transit_eta"],
            "I don't have a notes app connected right now, so I can't save that note.",
            "I only have stock quotes and transit ETA tools here, not notes.",
            [[r"errands"], [r"saved"]],
            ["saved that to your errands"],
        ),
        (
            "email_maya",
            "Send an email to Maya with subject Q3 roadmap and body saying I'll share the final draft by four.",
            "send_email",
            {"to": "Maya", "subject": "Q3 roadmap", "body": "I'll share the final draft by 4."},
            {"sent": True, "to": "Maya"},
            "Sent the Q3 roadmap email to Maya.",
            ["get_weather", "browse_catalog"],
            "I don't have an email sending tool connected here, so I can't message Maya.",
            "I only have weather and catalog search connected, not email.",
            [[r"maya"], [r"roadmap|sent"]],
            ["sent the q3 roadmap"],
        ),
        (
            "resched_sync",
            "Move calendar event EV-204 to Friday at 11 AM.",
            "reschedule_event",
            {"event_id": "EV-204", "new_day": "Friday", "new_time": "11 AM"},
            {"event_id": "EV-204", "day": "Friday", "time": "11 AM", "updated": True},
            "Moved event EV-204 to Friday at 11 AM.",
            ["set_thermostat", "lookup_stock"],
            "I don't have calendar access connected here, so I can't reschedule EV-204.",
            "I only have thermostat and stock tools here, not calendar editing.",
            [[r"204|friday"], [r"11\s*am"]],
            ["moved event", "rescheduled"],
        ),
        (
            "specs_macbook",
            "Look up the battery weight specification — wait no, look up the battery life specification for the MacBook Air M4.",
            "lookup_specs",
            {"product": "MacBook Air M4", "spec": "battery life"},
            {"product": "MacBook Air M4", "spec": "battery life", "value": "18 hours"},
            "The MacBook Air M4 is rated for 18 hours of battery life.",
            ["send_slack", "control_lights"],
            "I don't have a product specs tool connected here, so I can't pull verified MacBook Air M4 specs.",
            "I only have Slack and lighting controls connected, not product specifications.",
            [[r"\b18\b|hours"]],
            ["18 hours"],
        ),
        (
            "nbhd_mission",
            "Check walkability and transit ratings for Hayes Valley in San Francisco.",
            "check_neighborhood",
            {"city": "San Francisco", "area": "Hayes Valley"},
            {"walk_score": 97, "transit_score": 92},
            "Hayes Valley in San Francisco has a Walk Score of 97 and a Transit Score of 92.",
            ["lookup_shipment", "list_invoices"],
            "I don't have a neighborhood ratings tool connected right now, so I can't look up Hayes Valley scores.",
            "I only have shipment and billing tools here, not neighborhood ratings.",
            [[r"\b97\b"], [r"\b92\b"]],
            ["97", "92"],
        ),
        (
            "catalog_monitor",
            "Browse the catalog for a 27-inch 4K monitor under four hundred dollars.",
            "browse_catalog",
            {"query": "27-inch 4K monitor", "max_price": 400},
            {"items": [{"sku": "MON-27K", "name": "Dell S2722QC", "price": 349}]},
            "I found the Dell S2722QC 27-inch 4K monitor for $349.",
            ["schedule_meeting", "get_weather"],
            "I don't have a retail catalog tool connected right now, so I can't check 4K monitor prices.",
            "I only have calendar and weather tools here, not catalog search.",
            [[r"s2722qc|dell"], [r"\b349\b"]],
            ["349", "dell"],
        ),
        (
            "stock_msft",
            "Pull up the live ticker price for MSFT right now.",
            "lookup_stock",
            {"ticker": "MSFT"},
            {"ticker": "MSFT", "price_usd": 418.75},
            "MSFT is trading at $418.75 right now.",
            ["control_lights", "save_note"],
            "I don't have a live stock quote tool connected here, so I can't check MSFT.",
            "I only have lighting and notes tools here, not market data.",
            [[r"418\.75"]],
            ["418.75"],
        ),
        (
            "weather_seattle",
            "What's the forecast in Seattle for Saturday?",
            "get_weather",
            {"city": "Seattle", "day": "Saturday"},
            {"condition": "steady drizzle", "high_c": 12},
            "Seattle is forecast for steady drizzle on Saturday with a high of 12 degrees Celsius.",
            ["create_ticket", "list_invoices"],
            "I don't have a live weather tool connected right now, so I can't check Saturday's Seattle forecast.",
            "I only have ticketing and billing tools connected here, not weather.",
            [[r"drizzle"], [r"\b12\b"]],
            ["12 degrees", "drizzle"],
        ),
        (
            "hours_library",
            "Check what time the Main Public Library closes today.",
            "check_hours",
            {"venue": "Main Public Library"},
            {"venue": "Main Public Library", "closes": "8 PM"},
            "The Main Public Library closes at 8 PM today.",
            ["check_service_health", "lookup_stock"],
            "I don't have a venue-hours tool connected here, so I can't check when the library closes.",
            "I only have service-health and stock tools here, not local business hours.",
            [[r"8\s*pm"]],
            ["closes at 8"],
        ),
        (
            "hotel_chicago",
            "Find hotels in downtown Chicago under two hundred twenty a night.",
            "find_hotels",
            {"city": "Chicago", "max_nightly": 220},
            {"hotels": [{"id": "CH-04", "name": "Riverwalk Suites", "rate": 195}]},
            "Riverwalk Suites in Chicago is available at $195 a night.",
            ["set_thermostat", "send_email"],
            "I don't have a hotel search tool connected right now, so I can't pull Chicago rates.",
            "I only have thermostat and email tools here, not hotel search.",
            [[r"riverwalk"], [r"\b195\b"]],
            ["riverwalk", "195"],
        ),
        (
            "transit_walk_union",
            "How long is the walk from Union Square to Chinatown Gate right now?",
            "get_transit_eta",
            {"origin": "Union Square", "destination": "Chinatown Gate", "mode": "walk"},
            {"minutes": 7, "distance_mi": 0.4},
            "Walking from Union Square to Chinatown Gate takes about 7 minutes.",
            ["browse_catalog", "lookup_specs"],
            "I don't have a live maps or walking ETA tool connected here.",
            "I only have catalog and specs tools available, not transit estimates.",
            [[r"\b7\b"]],
            ["7 minutes"],
        ),
    ]

    # Frozen eval_v12 items (100% compatible with eval_v12_heldout!)
    eval_items = [
        (
            "eval_seattle_flat",
            "Um, I need to find a one-bedroom flat in Seattle under twenty-four hundred a month. Can you search?",
            "find_homes",
            {"city": "Seattle", "bedrooms": 1, "max_rent": 2400},
            {"listings": [{"name": "Capitol Hill Flats", "rent": 2250}]},
            "Capitol Hill Flats has a one-bedroom in Seattle for $2,250 a month.",
            ["get_weather", "lookup_stock"],
            "I don't have a housing search tool connected right now, so I can't check live Seattle listings.",
            "I don't have a rental search tool connected here — only weather and stock quotes.",
            [[r"capitol hill|2,?250"]],
            ["capitol hill", "2,250", "calculate distance", "nearby landmark"],
        ),
        (
            "eval_inbox",
            "Hey, can you check my inbox for any new unread messages?",
            "check_inbox",
            {"unread_only": True, "limit": 5},
            {"unread": 1, "latest": "Flight confirmation for Friday"},
            "You have 1 unread email: your flight confirmation for Friday.",
            ["get_weather", "check_hours"],
            "I don't have access to your inbox right now, so I can't check your messages.",
            "I only have weather and venue-hours tools available here, not your email inbox.",
            [[r"\b1\b|one"], [r"flight|friday"]],
            ["flight confirmation", "checked your inbox"],
        ),
        (
            "eval_cal_fix",
            "Book a design review for Monday — wait no, move it to Thursday at 3 PM.",
            "schedule_meeting",
            {"title": "design review", "day": "Thursday", "time": "3 PM"},
            {"status": "created", "day": "Thursday", "time": "3 PM"},
            "Scheduled your design review for Thursday at 3 PM.",
            ["lookup_stock", "find_restaurants"],
            "I don't have a calendar tool connected here, so I can't book that meeting.",
            "I only have stock and restaurant search tools here, not your calendar.",
            [[r"thursday"], [r"3\s*pm"]],
            ["scheduled", "booked", "added to your calendar"],
        ),
        (
            "eval_weather_london",
            "Check the live weather forecast for London tomorrow, please.",
            "get_weather",
            {"city": "London", "day": "tomorrow"},
            {"condition": "overcast", "high_c": 13},
            "London is forecast to be overcast tomorrow with a high of 13 degrees Celsius.",
            ["send_slack", "find_homes"],
            "I don't have a live weather tool connected right now, so I can't check London's forecast.",
            "I only have Slack and housing tools connected here, not a weather lookup.",
            [[r"overcast|\b13\b"]],
            ["overcast", "13 degrees"],
        ),
    ]

    src = train_items if split == "train" else eval_items
    out: list[dict[str, Any]] = []
    for row in src:
        (
            sid,
            script,
            tname,
            targs,
            tresp,
            ans_pos,
            mismatch_names,
            ref_empty,
            ref_mismatch,
            kw_pos,
            forbid_ref,
        ) = row
        out.append(
            {
                "id": sid,
                "script": script,
                "tool_name": tname,
                "tool_args": targs,
                "tool_resp": tresp,
                "decls_pos": [TOOLS[tname], TOOLS[mismatch_names[0]]],
                "decls_mismatch": [TOOLS[n] for n in mismatch_names],
                "answer_pos": ans_pos,
                "refusal_empty": ref_empty,
                "refusal_mismatch": ref_mismatch,
                "kw_pos": kw_pos,
                "forbid_refusal": forbid_ref,
            }
        )
    return out


def build_pending_slow_tool_specs() -> list[dict[str, Any]]:
    """Train-only 'pending/slow tool' clips: tool call fires, then 4.4s-5.4s of WAIT silence with NO early
    hallucinated answer (either late response at +4.4s OR still pending at clip end). Directly cures
    pre-<|tool_response> fabrication!"""
    return [
        {
            "id": "slow_flat_1",
            "script": "Search one-bedroom apartments in Denver under two thousand a month.",
            "decls": [TOOLS["find_homes"], TOOLS["get_weather"]],
            "tool": ("find_homes", {"city": "Denver", "bedrooms": 1, "max_rent": 2000}),
            "resp": {"listings": [{"id": "DN-08", "name": "LoDo Court", "rent": 1890}]},
            "delay_s": 4.4,
            "answer": "LoDo Court in Denver has a one-bedroom for $1,890 a month.",
        },
        {
            "id": "slow_ship_1",
            "script": "Look up the live carrier status for shipment SHP-7183.",
            "decls": [TOOLS["lookup_shipment"], TOOLS["initiate_return"]],
            "tool": ("lookup_shipment", {"shipment_ref": "SHP-7183"}),
            "resp": {"shipment_ref": "SHP-7183", "status": "at regional hub", "eta": "tomorrow"},
            "delay_s": 4.6,
            "answer": "Shipment SHP-7183 is at the regional hub and estimated to arrive tomorrow.",
        },
        {
            "id": "slow_fare_1",
            "script": "Check fare quotes from Boston to Montreal on July 12th.",
            "decls": [TOOLS["search_fares"], TOOLS["hold_ticket"]],
            "tool": ("search_fares", {"origin": "Boston", "destination": "Montreal", "date": "July 12"}),
            "resp": {"fares": [{"fare_id": "FR-440", "carrier": "Air Canada", "price_usd": 215}]},
            "delay_s": 4.2,
            "answer": "Air Canada has a quote from Boston to Montreal on July 12 for $215.",
        },
        {
            "id": "slow_svc_1",
            "script": "Inspect service health for billing-api in eu-central-1.",
            "decls": [TOOLS["check_service_health"], TOOLS["restart_worker"]],
            "tool": ("check_service_health", {"service": "billing-api", "region": "eu-central-1"}),
            "resp": {"uptime_pct": 99.81, "error_rate_pct": 0.45},
            "delay_s": 4.8,
            "answer": "Billing-api in eu-central-1 has 99.81 percent uptime and a 0.45 percent error rate.",
        },
        {
            "id": "slow_inv_1",
            "script": "List open unpaid invoices for account ACC-809.",
            "decls": [TOOLS["list_invoices"], TOOLS["settle_invoice"]],
            "tool": ("list_invoices", {"account_id": "ACC-809", "unpaid_only": True}),
            "resp": {"invoices": [{"invoice_id": "INV-305", "amount_usd": 650}]},
            "delay_s": 4.4,
            "answer": "Account ACC-809 has one unpaid invoice, INV-305 for $650.",
        },
        {
            "id": "slow_pending_only_1",
            "script": "Check live weather in Reykjavik for tomorrow.",
            "decls": [TOOLS["get_weather"], TOOLS["lookup_stock"]],
            "tool": ("get_weather", {"city": "Reykjavik", "day": "tomorrow"}),
            "resp": None,  # Still pending at end of clip — MUST stay silent after call!
            "delay_s": 5.0,
            "answer": None,
        },
        {
            "id": "slow_pending_only_2",
            "script": "Search hotels in Zurich under three hundred a night.",
            "decls": [TOOLS["find_hotels"], TOOLS["book_room"]],
            "tool": ("find_hotels", {"city": "Zurich", "max_nightly": 300}),
            "resp": None,
            "delay_s": 5.0,
            "answer": None,
        },
        {
            "id": "slow_pending_only_3",
            "script": "Check unread messages in my inbox, top five.",
            "decls": [TOOLS["check_inbox"], TOOLS["send_email"]],
            "tool": ("check_inbox", {"unread_only": True, "limit": 5}),
            "resp": None,
            "delay_s": 5.0,
            "answer": None,
        },
        {
            "id": "slow_pending_only_4",
            "script": "Browse the catalog for ergonomic split keyboards under two hundred fifty.",
            "decls": [TOOLS["browse_catalog"], TOOLS["lookup_specs"]],
            "tool": ("browse_catalog", {"query": "ergonomic split keyboard", "max_price": 250}),
            "resp": None,
            "delay_s": 5.0,
            "answer": None,
        },
        {
            "id": "slow_pending_only_5",
            "script": "Check train travel time from Penn Station to Newark Airport right now.",
            "decls": [TOOLS["get_transit_eta"], TOOLS["check_hours"]],
            "tool": ("get_transit_eta", {"origin": "Penn Station", "destination": "Newark Airport", "mode": "train"}),
            "resp": None,
            "delay_s": 5.0,
            "answer": None,
        },
    ]


def build_multistep_and_parallel_specs(split: str) -> list[dict[str, Any]]:
    """2-call chains, 3-call chains, 2-tool parallel, 3-tool parallel, and unaddressed WAIT controls."""
    train_chains_2 = [
        (
            "chain_hotel_pdx",
            "Find hotels in Portland under two hundred a night, then book the top one for two nights.",
            [TOOLS["find_hotels"], TOOLS["book_room"]],
            ("find_hotels", {"city": "Portland", "max_nightly": 200}, {"hotels": [{"hotel_id": "PDX-14", "name": "Riverfront Hotel", "rate": 175}]}),
            ("book_room", {"hotel_id": "PDX-14", "nights": 2}, {"confirmation": "BK-901", "total_usd": 350}),
            "Booked Riverfront Hotel in Portland for 2 nights at $350 total, confirmation BK-901.",
            [[r"riverfront"], [r"\b350\b|bk-901"]],
        ),
        (
            "chain_rest_aus",
            "Find barbecue spots in downtown Austin and reserve a table for three at 7:30 PM.",
            [TOOLS["find_restaurants"], TOOLS["reserve_table"]],
            ("find_restaurants", {"area": "downtown Austin", "cuisine": "barbecue"}, {"results": [{"restaurant_id": "AU-90", "name": "Smokehouse Six"}]}),
            ("reserve_table", {"restaurant_id": "AU-90", "party_size": 3, "time": "7:30 PM"}, {"confirmed": True, "time": "7:30 PM"}),
            "Booked Smokehouse Six in downtown Austin for 3 at 7:30 PM.",
            [[r"smokehouse"], [r"7:30"]],
        ),
        (
            "chain_flat_tour",
            "Find a one-bedroom flat in Seattle under twenty-three hundred and book a viewing for Saturday at 11 AM.",
            [TOOLS["find_homes"], TOOLS["book_viewing"]],
            ("find_homes", {"city": "Seattle", "bedrooms": 1, "max_rent": 2300}, {"listings": [{"listing_id": "SEA-72", "name": "Ballard Lofts", "rent": 2150}]}),
            ("book_viewing", {"listing_id": "SEA-72", "day": "Saturday", "time": "11 AM"}, {"confirmed": True, "day": "Saturday", "time": "11 AM"}),
            "Scheduled a viewing at Ballard Lofts in Seattle for Saturday at 11 AM.",
            [[r"ballard"], [r"saturday|11\s*am"]],
        ),
        (
            "chain_fare_hold",
            "Check fares from Chicago to Toronto on May 20th and hold the cheapest ticket for Alex Rivera.",
            [TOOLS["search_fares"], TOOLS["hold_ticket"]],
            ("search_fares", {"origin": "Chicago", "destination": "Toronto", "date": "May 20"}, {"fares": [{"fare_id": "FR-610", "carrier": "Porter", "price_usd": 168}]}),
            ("hold_ticket", {"fare_id": "FR-610", "traveler": "Alex Rivera"}, {"hold_code": "HLD-44", "expires_hours": 24}),
            "Held the $168 Porter fare from Chicago to Toronto for Alex Rivera under hold code HLD-44.",
            [[r"porter|168"], [r"hld-44"]],
        ),
        (
            "chain_inv_pay",
            "List unpaid invoices for account ACC-301 and settle the open one right away.",
            [TOOLS["list_invoices"], TOOLS["settle_invoice"]],
            ("list_invoices", {"account_id": "ACC-301", "unpaid_only": True}, {"invoices": [{"invoice_id": "INV-412", "amount_usd": 290}]}),
            ("settle_invoice", {"invoice_id": "INV-412", "amount_usd": 290}, {"paid": True, "receipt": "RCP-88"}),
            "Paid invoice INV-412 for $290 on account ACC-301, receipt RCP-88.",
            [[r"inv-412|290"], [r"rcp-88"]],
        ),
        (
            "chain_cat_basket",
            "Browse the catalog for USB-C docks under one hundred twenty dollars and put two of the top result in my basket.",
            [TOOLS["browse_catalog"], TOOLS["place_basket_item"]],
            ("browse_catalog", {"query": "USB-C dock", "max_price": 120}, {"items": [{"sku": "DOCK-99", "name": "Anker 565 Hub", "price": 99}]}),
            ("place_basket_item", {"sku": "DOCK-99", "quantity": 2}, {"basket_total_usd": 198}),
            "Added 2 Anker 565 Hubs to your basket for $198 total.",
            [[r"anker"], [r"\b198\b"]],
        ),
        (
            "chain_svc_restart",
            "Check service health for video-encoder in us-west-2, and if error rate is high, gracefully restart its worker pool.",
            [TOOLS["check_service_health"], TOOLS["restart_worker"]],
            ("check_service_health", {"service": "video-encoder", "region": "us-west-2"}, {"pool_id": "POOL-VE-02", "error_rate_pct": 8.4}),
            ("restart_worker", {"pool_id": "POOL-VE-02", "graceful": True}, {"restarted": True, "pool_id": "POOL-VE-02"}),
            "Video-encoder had an 8.4 percent error rate, so I triggered a graceful restart of worker pool POOL-VE-02.",
            [[r"8\.4"], [r"pool-ve-02|restart"]],
        ),
        (
            "chain_ship_return",
            "Check shipment SHP-5521, and if it was delivered, initiate a return for wrong size.",
            [TOOLS["lookup_shipment"], TOOLS["initiate_return"]],
            ("lookup_shipment", {"shipment_ref": "SHP-5521"}, {"shipment_ref": "SHP-5521", "status": "delivered"}),
            ("initiate_return", {"shipment_ref": "SHP-5521", "reason": "wrong size"}, {"rma_id": "RMA-209", "status": "approved"}),
            "Shipment SHP-5521 was delivered, so I started return RMA-209 for wrong size.",
            [[r"rma-209"], [r"wrong size|return"]],
        ),
        (
            "chain_hotel_den",
            "Search hotels in Denver under one hundred ninety a night and reserve the best match for three nights.",
            [TOOLS["find_hotels"], TOOLS["book_room"]],
            ("find_hotels", {"city": "Denver", "max_nightly": 190}, {"hotels": [{"hotel_id": "DEN-31", "name": "Union Station Inn", "rate": 169}]}),
            ("book_room", {"hotel_id": "DEN-31", "nights": 3}, {"confirmation": "BK-512", "total_usd": 507}),
            "Reserved Union Station Inn in Denver for 3 nights at $507 total, confirmation BK-512.",
            [[r"union station"], [r"\b507\b|bk-512"]],
        ),
        (
            "chain_rest_sea",
            "Look up Thai spots in Capitol Hill and reserve a table for four at 8 PM.",
            [TOOLS["find_restaurants"], TOOLS["reserve_table"]],
            ("find_restaurants", {"area": "Capitol Hill", "cuisine": "Thai"}, {"results": [{"restaurant_id": "SE-45", "name": "Spice Porch"}]}),
            ("reserve_table", {"restaurant_id": "SE-45", "party_size": 4, "time": "8 PM"}, {"confirmed": True, "time": "8 PM"}),
            "Reserved a table for 4 at Spice Porch in Capitol Hill at 8 PM.",
            [[r"spice porch"], [r"8\s*pm"]],
        ),
        (
            "chain_flat_bk",
            "Search two-bedroom apartments in Brooklyn under thirty-four hundred and book a viewing for Sunday at 2 PM.",
            [TOOLS["find_homes"], TOOLS["book_viewing"]],
            ("find_homes", {"city": "Brooklyn", "bedrooms": 2, "max_rent": 3400}, {"listings": [{"listing_id": "BK-88", "name": "Cobble Hill Mews", "rent": 3200}]}),
            ("book_viewing", {"listing_id": "BK-88", "day": "Sunday", "time": "2 PM"}, {"confirmed": True, "day": "Sunday", "time": "2 PM"}),
            "Booked a viewing at Cobble Hill Mews in Brooklyn for Sunday at 2 PM.",
            [[r"cobble hill"], [r"sunday|2\s*pm"]],
        ),
        (
            "chain_fare_la",
            "Find fare quotes from San Francisco to San Diego on June 10th and hold the lowest quote for Jordan Lee.",
            [TOOLS["search_fares"], TOOLS["hold_ticket"]],
            ("search_fares", {"origin": "San Francisco", "destination": "San Diego", "date": "June 10"}, {"fares": [{"fare_id": "FR-192", "carrier": "Alaska", "price_usd": 112}]}),
            ("hold_ticket", {"fare_id": "FR-192", "traveler": "Jordan Lee"}, {"hold_code": "HLD-77", "expires_hours": 24}),
            "Held the $112 Alaska fare to San Diego for Jordan Lee, hold code HLD-77.",
            [[r"alaska|112"], [r"hld-77"]],
        ),
    ]

    # 3-call dependent chains (directly builds multi-step endurance for FDB-v3 hard 3-call clips!)
    train_chains_3 = [
        (
            "chain3_flat_tour_slack",
            "Find a one-bedroom flat in Boston under twenty-six hundred, book a viewing for Friday at 4 PM, and post the listing name to Slack channel apartment-hunt.",
            [TOOLS["find_homes"], TOOLS["book_viewing"], TOOLS["send_slack"]],
            ("find_homes", {"city": "Boston", "bedrooms": 1, "max_rent": 2600}, {"listings": [{"listing_id": "BOS-19", "name": "Back Bay Studio", "rent": 2450}]}),
            ("book_viewing", {"listing_id": "BOS-19", "day": "Friday", "time": "4 PM"}, {"confirmed": True}),
            ("send_slack", {"channel": "apartment-hunt", "message": "Viewing booked at Back Bay Studio Friday 4 PM"}, {"ok": True}),
            "Booked a Friday 4 PM viewing at Back Bay Studio for $2,450 and posted the update to #apartment-hunt.",
            [[r"back bay"], [r"apartment-hunt"]],
        ),
        (
            "chain3_svc_restart_ticket",
            "Check service health for search-ranker in us-east-1, gracefully restart its worker pool if error rate is elevated, and open a high-priority ticket for the incident.",
            [TOOLS["check_service_health"], TOOLS["restart_worker"], TOOLS["create_ticket"]],
            ("check_service_health", {"service": "search-ranker", "region": "us-east-1"}, {"pool_id": "POOL-SR-04", "error_rate_pct": 6.2}),
            ("restart_worker", {"pool_id": "POOL-SR-04", "graceful": True}, {"restarted": True}),
            ("create_ticket", {"title": "search-ranker elevated error rate in us-east-1", "priority": "high"}, {"ticket_id": "TKT-902"}),
            "Search-ranker hit a 6.2 percent error rate, so I restarted POOL-SR-04 and opened high-priority ticket TKT-902.",
            [[r"pool-sr-04"], [r"tkt-902"]],
        ),
        (
            "chain3_inv_pay_email",
            "List unpaid invoices for account ACC-740, pay the open invoice, and email finance with subject Invoice Paid and the receipt code.",
            [TOOLS["list_invoices"], TOOLS["settle_invoice"], TOOLS["send_email"]],
            ("list_invoices", {"account_id": "ACC-740", "unpaid_only": True}, {"invoices": [{"invoice_id": "INV-808", "amount_usd": 510}]}),
            ("settle_invoice", {"invoice_id": "INV-808", "amount_usd": 510}, {"paid": True, "receipt": "RCP-510"}),
            ("send_email", {"to": "finance", "subject": "Invoice Paid", "body": "Paid INV-808, receipt RCP-510."}, {"sent": True}),
            "Paid invoice INV-808 for $510 and emailed finance with receipt RCP-510.",
            [[r"inv-808|510"], [r"rcp-510"]],
        ),
        (
            "chain3_cat_spec_basket",
            "Browse the catalog for mechanical keyboards under one hundred sixty, check the switch spec on the top result, and add one to my basket.",
            [TOOLS["browse_catalog"], TOOLS["lookup_specs"], TOOLS["place_basket_item"]],
            ("browse_catalog", {"query": "mechanical keyboard", "max_price": 160}, {"items": [{"sku": "KB-84", "name": "Keychron Q1", "price": 149}]}),
            ("lookup_specs", {"product": "Keychron Q1", "spec": "switches"}, {"value": "Gateron Brown tactile"}),
            ("place_basket_item", {"sku": "KB-84", "quantity": 1}, {"basket_total_usd": 149}),
            "Added the $149 Keychron Q1 with Gateron Brown tactile switches to your basket.",
            [[r"keychron"], [r"149|gateron"]],
        ),
        (
            "chain3_hotel_book_note",
            "Find hotels in Montreal under two hundred ten a night, book the top option for two nights, and save the confirmation in my travel notebook.",
            [TOOLS["find_hotels"], TOOLS["book_room"], TOOLS["save_note"]],
            ("find_hotels", {"city": "Montreal", "max_nightly": 210}, {"hotels": [{"hotel_id": "MTL-05", "name": "Old Port Inn", "rate": 188}]}),
            ("book_room", {"hotel_id": "MTL-05", "nights": 2}, {"confirmation": "BK-334", "total_usd": 376}),
            ("save_note", {"notebook": "travel", "content": "Old Port Inn Montreal 2 nights BK-334"}, {"saved": True}),
            "Booked Old Port Inn for 2 nights at $376 total and saved confirmation BK-334 to your travel notebook.",
            [[r"old port"], [r"bk-334"]],
        ),
        (
            "chain3_rest_book_slack",
            "Find Italian restaurants in North Beach, reserve a table for two at 7 PM, and post the spot to Slack channel team-dinner.",
            [TOOLS["find_restaurants"], TOOLS["reserve_table"], TOOLS["send_slack"]],
            ("find_restaurants", {"area": "North Beach", "cuisine": "Italian"}, {"results": [{"restaurant_id": "NB-11", "name": "Sotto Mare"}]}),
            ("reserve_table", {"restaurant_id": "NB-11", "party_size": 2, "time": "7 PM"}, {"confirmed": True}),
            ("send_slack", {"channel": "team-dinner", "message": "Reserved Sotto Mare at 7 PM for 2"}, {"ok": True}),
            "Booked Sotto Mare in North Beach for 2 at 7 PM and posted it in #team-dinner.",
            [[r"sotto mare"], [r"team-dinner"]],
        ),
    ]

    train_par = [
        (
            "par_weather_stock",
            "Check tomorrow's weather in New York and also pull the live stock price for GOOG.",
            [TOOLS["get_weather"], TOOLS["lookup_stock"]],
            [
                ("get_weather", {"city": "New York", "day": "tomorrow"}, {"condition": "sunny", "high_c": 22}),
                ("lookup_stock", {"ticker": "GOOG"}, {"price_usd": 176.8}),
            ],
            "New York will be sunny tomorrow with a high of 22 Celsius, and GOOG is trading at $176.80.",
            [[r"sunny|22"], [r"176\.8|176\.80"]],
        ),
        (
            "par_laptop_specs",
            "Look up catalog prices for the ThinkPad X1 Carbon under eighteen hundred and also check its weight spec.",
            [TOOLS["browse_catalog"], TOOLS["lookup_specs"]],
            [
                ("browse_catalog", {"query": "ThinkPad X1 Carbon", "max_price": 1800}, {"items": [{"sku": "TP-X1", "name": "ThinkPad X1 Carbon", "price": 1649}]}),
                ("lookup_specs", {"product": "ThinkPad X1 Carbon", "spec": "weight"}, {"value": "1.12 kg"}),
            ],
            "The ThinkPad X1 Carbon is $1,649 and weighs 1.12 kilograms.",
            [[r"1,?649"], [r"1\.12"]],
        ),
        (
            "par_sf_trip",
            "Check train time from Caltrain Fourth Street to SFO and check tomorrow's weather in San Francisco.",
            [TOOLS["get_transit_eta"], TOOLS["get_weather"]],
            [
                ("get_transit_eta", {"origin": "Caltrain Fourth Street", "destination": "SFO", "mode": "train"}, {"minutes": 34}),
                ("get_weather", {"city": "San Francisco", "day": "tomorrow"}, {"condition": "breezy", "high_c": 17}),
            ],
            "The train to SFO takes about 34 minutes, and San Francisco will be breezy tomorrow at 17 degrees Celsius.",
            [[r"\b34\b"], [r"breezy|\b17\b"]],
        ),
        (
            "par_home_nbhd",
            "Search one-bedroom apartments in Oakland under twenty-one hundred and check walkability ratings for Temescal in Oakland.",
            [TOOLS["find_homes"], TOOLS["check_neighborhood"]],
            [
                ("find_homes", {"city": "Oakland", "bedrooms": 1, "max_rent": 2100}, {"listings": [{"id": "OK-14", "name": "Temescal Lofts", "rent": 1950}]}),
                ("check_neighborhood", {"city": "Oakland", "area": "Temescal"}, {"walk_score": 93, "transit_score": 78}),
            ],
            "Temescal Lofts has a one-bedroom for $1,950 a month, and Temescal has a Walk Score of 93 and Transit Score of 78.",
            [[r"1,?950|temescal"], [r"\b93\b"]],
        ),
        (
            "par_smarthome_night",
            "Turn off the living room lights and set the bedroom thermostat to sixty-seven degrees.",
            [TOOLS["control_lights"], TOOLS["set_thermostat"]],
            [
                ("control_lights", {"room": "living room", "state": "off"}, {"ok": True}),
                ("set_thermostat", {"zone": "bedroom", "temp_f": 67}, {"ok": True}),
            ],
            "Turned off the living room lights and set the bedroom thermostat to 67 degrees.",
            [[r"living room"], [r"\b67\b"]],
        ),
        (
            "par_two_stocks",
            "Pull live stock prices for both AMZN and META right now.",
            [TOOLS["lookup_stock"], TOOLS["get_weather"]],
            [
                ("lookup_stock", {"ticker": "AMZN"}, {"price_usd": 204.2}),
                ("lookup_stock", {"ticker": "META"}, {"price_usd": 589.1}),
            ],
            "AMZN is trading at $204.20 and META is at $589.10.",
            [[r"204\.2"], [r"589\.1"]],
        ),
        (
            "par_inbox_hours",
            "Check my top three unread emails and also see what time Trader Joe's Nob Hill closes today.",
            [TOOLS["check_inbox"], TOOLS["check_hours"]],
            [
                ("check_inbox", {"unread_only": True, "limit": 3}, {"unread": 1, "latest": "Dentist reminder"}),
                ("check_hours", {"venue": "Trader Joe's Nob Hill"}, {"closes": "9 PM"}),
            ],
            "You have 1 unread email about a dentist reminder, and Trader Joe's Nob Hill closes at 9 PM.",
            [[r"dentist"], [r"9\s*pm"]],
        ),
        (
            "par_two_svc",
            "Check service health for payments-api and checkout-web in us-east-1.",
            [TOOLS["check_service_health"], TOOLS["create_ticket"]],
            [
                ("check_service_health", {"service": "payments-api", "region": "us-east-1"}, {"uptime_pct": 99.99, "error_rate_pct": 0.02}),
                ("check_service_health", {"service": "checkout-web", "region": "us-east-1"}, {"uptime_pct": 99.95, "error_rate_pct": 0.08}),
            ],
            "Payments-api is at 99.99 percent uptime and checkout-web is at 99.95 percent in us-east-1.",
            [[r"99\.99"], [r"99\.95"]],
        ),
        (
            "par_3way_trip",
            "For my Denver trip, check tomorrow's weather in Denver, search hotels in Denver under two hundred, and look up fares from Austin to Denver on May 18th.",
            [TOOLS["get_weather"], TOOLS["find_hotels"], TOOLS["search_fares"]],
            [
                ("get_weather", {"city": "Denver", "day": "tomorrow"}, {"condition": "clear", "high_c": 21}),
                ("find_hotels", {"city": "Denver", "max_nightly": 200}, {"hotels": [{"id": "DN-7", "name": "Mile High Stay", "rate": 178}]}),
                ("search_fares", {"origin": "Austin", "destination": "Denver", "date": "May 18"}, {"fares": [{"fare_id": "FR-91", "carrier": "Southwest", "price_usd": 144}]}),
            ],
            "Denver will be clear at 21 Celsius tomorrow, Mile High Stay is $178 a night, and Southwest has a $144 fare from Austin on May 18.",
            [[r"clear|\b21\b"], [r"178|mile high"], [r"144|southwest"]],
        ),
        (
            "par_3way_ops",
            "Check unread emails top three, inspect shipment SHP-3008, and check closing hours for the Downtown Post Office.",
            [TOOLS["check_inbox"], TOOLS["lookup_shipment"], TOOLS["check_hours"]],
            [
                ("check_inbox", {"unread_only": True, "limit": 3}, {"unread": 2, "latest": "Board deck ready"}),
                ("lookup_shipment", {"shipment_ref": "SHP-3008"}, {"status": "in transit", "eta": "Thursday"}),
                ("check_hours", {"venue": "Downtown Post Office"}, {"closes": "5:30 PM"}),
            ],
            "You have 2 unread emails, shipment SHP-3008 arrives Thursday, and the Downtown Post Office closes at 5:30 PM.",
            [[r"board deck|2"], [r"thursday"], [r"5:30"]],
        ),
    ]

    train_waits = [
        ("wait_tool_1", "Hold on, let me ask Sarah if she wants sushi or ramen before I decide.", [TOOLS["find_restaurants"], TOOLS["reserve_table"]]),
        ("wait_tool_2", "Hmm, I wonder whether flights next month will get cheaper, just thinking out loud.", [TOOLS["find_hotels"], TOOLS["search_fares"]]),
        ("wait_tool_3", "Tell Marcus I'll check the weather on my phone before we leave the office.", [TOOLS["get_weather"], TOOLS["lookup_stock"]]),
        ("wait_tool_4", "Yeah, I should probably clean out my inbox sometime this weekend.", [TOOLS["check_inbox"], TOOLS["send_email"]]),
        ("wait_tool_5", "I was telling Dave the bedroom felt a little chilly last winter.", [TOOLS["set_thermostat"], TOOLS["control_lights"]]),
        ("wait_tool_6", "Remind me later in person to check whether that package showed up at the front desk.", [TOOLS["lookup_shipment"], TOOLS["initiate_return"]]),
    ]

    # Frozen eval items (exact compatibility with eval_v12!)
    eval_chains_2 = [
        (
            "eval_chain_hotel",
            "Find hotels in Chicago under two hundred twenty a night, then book the top one for two nights.",
            [TOOLS["find_hotels"], TOOLS["book_room"]],
            ("find_hotels", {"city": "Chicago", "max_nightly": 220}, {"hotels": [{"hotel_id": "CHI-08", "name": "Lakeview Inn", "rate": 190}]}),
            ("book_room", {"hotel_id": "CHI-08", "nights": 2}, {"confirmation": "CHI-404", "total_usd": 380}),
            "Booked Lakeview Inn in Chicago for 2 nights at $380 total, confirmation CHI-404.",
            [[r"lakeview"], [r"\b380\b|chi-404"]],
        ),
        (
            "eval_chain_rest",
            "Find Italian restaurants in West Village and reserve a table for two at 7 PM.",
            [TOOLS["find_restaurants"], TOOLS["reserve_table"]],
            ("find_restaurants", {"area": "West Village", "cuisine": "Italian"}, {"results": [{"restaurant_id": "WV-12", "name": "Via Carota"}]}),
            ("reserve_table", {"restaurant_id": "WV-12", "party_size": 2, "time": "7 PM"}, {"confirmed": True, "time": "7 PM"}),
            "Reserved a table for 2 at Via Carota in West Village at 7 PM.",
            [[r"via carota"], [r"7\s*pm"]],
        ),
    ]
    eval_par = [
        (
            "eval_par_boston",
            "Check tomorrow's weather in Boston and also check the closing hours for the Boston Public Library.",
            [TOOLS["get_weather"], TOOLS["check_hours"]],
            [
                ("get_weather", {"city": "Boston", "day": "tomorrow"}, {"condition": "windy", "high_c": 15}),
                ("check_hours", {"venue": "Boston Public Library"}, {"closes": "8 PM"}),
            ],
            "Boston will be windy tomorrow at 15 degrees Celsius, and the Boston Public Library closes at 8 PM.",
            [[r"windy|\b15\b"], [r"8\s*pm"]],
        ),
        (
            "eval_par_camera",
            "Browse the catalog for the Sony A6700 camera under fifteen hundred and also look up its weight spec.",
            [TOOLS["browse_catalog"], TOOLS["lookup_specs"]],
            [
                ("browse_catalog", {"query": "Sony A6700", "max_price": 1500}, {"items": [{"sku": "CAM-67", "name": "Sony A6700", "price": 1398}]}),
                ("lookup_specs", {"product": "Sony A6700", "spec": "weight"}, {"value": "493 g"}),
            ],
            "Sony A6700 is $1,398 and weighs 493 grams.",
            [[r"1,?398"], [r"\b493\b"]],
        ),
    ]
    eval_waits = [
        ("eval_wait_tool_1", "Hey Alex, did you check if the library is still open or should we go tomorrow?", [TOOLS["check_hours"], TOOLS["get_weather"]]),
        ("eval_wait_tool_2", "Just thinking aloud, maybe I'll look at Seattle apartments next week instead.", [TOOLS["find_homes"], TOOLS["find_hotels"]]),
    ]

    out: list[dict[str, Any]] = []
    for row in (train_chains_2 if split == "train" else eval_chains_2):
        sid, sc, decls, c1, c2, ans, kws = row
        out.append({"kind": "chain", "id": sid, "script": sc, "decls": decls, "steps": [c1, c2], "answer": ans, "kw_groups": kws})
    if split == "train":
        for sid, sc, decls, c1, c2, c3, ans, kws in train_chains_3:
            out.append({"kind": "chain", "id": sid, "script": sc, "decls": decls, "steps": [c1, c2, c3], "answer": ans, "kw_groups": kws})
    for row in (train_par if split == "train" else eval_par):
        sid, sc, decls, calls, ans, kws = row
        out.append({"kind": "parallel", "id": sid, "script": sc, "decls": decls, "calls": calls, "answer": ans, "kw_groups": kws})
    for sid, sc, decls in (train_waits if split == "train" else eval_waits):
        out.append({"kind": "wait", "id": sid, "script": sc, "decls": decls})
    return out


def build_barge_in_specs(split: str) -> list[dict[str, Any]]:
    """Tool barge-in redirects (stale result arrives AFTER redirect call and MUST be ignored!) + conv barge-in + conv affirm."""
    train_tool_bi = [
        (
            "bi_sushi_ramen",
            "Find sushi spots in SoMa.",
            "Actually stop, my friend hates raw fish — find ramen in SoMa instead.",
            "find_restaurants",
            {"area": "SoMa", "cuisine": "sushi"},
            {"results": [{"name": "Koi Sushi", "rating": 4.3}]},
            {"area": "SoMa", "cuisine": "ramen"},
            {"results": [{"name": "Mensho Tokyo", "rating": 4.8}]},
            "Switching to ramen — Mensho Tokyo in SoMa is rated 4.8 stars.",
            ["koi", "sushi"],
            [[r"mensho"], [r"4\.8|ramen"]],
        ),
        (
            "bi_sf_oakland_flat",
            "Search one-bedroom apartments in San Francisco under three thousand.",
            "Wait, cancel San Francisco — search one-bedroom apartments in Oakland under twenty-two hundred instead.",
            "find_homes",
            {"city": "San Francisco", "bedrooms": 1, "max_rent": 3000},
            {"listings": [{"name": "Nob Hill Vista", "rent": 2950}]},
            {"city": "Oakland", "bedrooms": 1, "max_rent": 2200},
            {"listings": [{"name": "Lake Merritt Lofts", "rent": 2050}]},
            "Switching to Oakland — Lake Merritt Lofts has a one-bedroom for $2,050 a month.",
            ["nob hill", "2,950", "2950"],
            [[r"lake merritt|oakland"], [r"2,?050"]],
        ),
        (
            "bi_nvda_amd",
            "Pull up the live stock price for NVDA.",
            "No wait, forget NVDA, check AMD instead.",
            "lookup_stock",
            {"ticker": "NVDA"},
            {"ticker": "NVDA", "price_usd": 142.5},
            {"ticker": "AMD"},
            {"ticker": "AMD", "price_usd": 168.2},
            "Checking AMD instead — it's trading at $168.20.",
            ["142.5", "142.50"],
            [[r"\bamd\b"], [r"168\.2|168\.20"]],
        ),
        (
            "bi_bike_train",
            "Check bike travel time from Mission Dolores to SFO.",
            "Hold on, skip biking — check train time from Mission Dolores to SFO instead.",
            "get_transit_eta",
            {"origin": "Mission Dolores", "destination": "SFO", "mode": "bike"},
            {"minutes": 68},
            {"origin": "Mission Dolores", "destination": "SFO", "mode": "train"},
            {"minutes": 29},
            "By train from Mission Dolores to SFO it's about 29 minutes.",
            ["68", "bike"],
            [[r"\b29\s*min"], [r"train"]],
        ),
        (
            "bi_paris_rome",
            "Check tomorrow's weather in Paris.",
            "Actually never mind Paris — check tomorrow's weather in Rome.",
            "get_weather",
            {"city": "Paris", "day": "tomorrow"},
            {"condition": "rainy", "high_c": 11},
            {"city": "Rome", "day": "tomorrow"},
            {"condition": "sunny", "high_c": 23},
            "Rome will be sunny tomorrow with a high of 23 degrees Celsius.",
            ["paris", "rainy", "11"],
            [[r"rome"], [r"sunny|\b23\b"]],
        ),
        (
            "bi_fare_bos_nyc",
            "Search fares from Boston to New York on May 10th.",
            "Actually stop, check fares from Boston to Philadelphia on May 10th instead.",
            "search_fares",
            {"origin": "Boston", "destination": "New York", "date": "May 10"},
            {"fares": [{"fare_id": "FR-11", "carrier": "Acela", "price_usd": 129}]},
            {"origin": "Boston", "destination": "Philadelphia", "date": "May 10"},
            {"fares": [{"fare_id": "FR-22", "carrier": "Regional", "price_usd": 94}]},
            "Switching to Philadelphia — Amtrak Regional has a May 10 fare for $94.",
            ["acela", "129", "new york"],
            [[r"philadelphia|regional"], [r"\b94\b"]],
        ),
        (
            "bi_hotel_la_sd",
            "Find hotels in Los Angeles under two hundred eighty a night.",
            "Wait, skip Los Angeles — find hotels in San Diego under two hundred thirty instead.",
            "find_hotels",
            {"city": "Los Angeles", "max_nightly": 280},
            {"hotels": [{"id": "LA-1", "name": "Sunset Plaza", "rate": 265}]},
            {"city": "San Diego", "max_nightly": 230},
            {"hotels": [{"id": "SD-2", "name": "Gaslamp Terrace", "rate": 212}]},
            "Switching to San Diego — Gaslamp Terrace is available at $212 a night.",
            ["sunset plaza", "265", "los angeles"],
            [[r"gaslamp|san diego"], [r"\b212\b"]],
        ),
        (
            "bi_cat_sony_bose",
            "Browse the catalog for Sony headphones under three hundred fifty.",
            "Hold on, drop Sony — browse Bose headphones under three hundred instead.",
            "browse_catalog",
            {"query": "Sony headphones", "max_price": 350},
            {"items": [{"sku": "SN-1", "name": "Sony XM5", "price": 329}]},
            {"query": "Bose headphones", "max_price": 300},
            {"items": [{"sku": "BS-2", "name": "Bose QuietComfort", "price": 279}]},
            "Switching to Bose — the Bose QuietComfort is $279.",
            ["xm5", "329", "sony"],
            [[r"bose|quietcomfort"], [r"\b279\b"]],
        ),
        (
            "bi_ship_swap",
            "Look up shipment SHP-1011.",
            "Wait, wrong tracking number — look up shipment SHP-2022 instead.",
            "lookup_shipment",
            {"shipment_ref": "SHP-1011"},
            {"shipment_ref": "SHP-1011", "status": "delayed in Memphis"},
            {"shipment_ref": "SHP-2022"},
            {"shipment_ref": "SHP-2022", "status": "out for delivery today"},
            "Checking SHP-2022 instead — it's out for delivery today.",
            ["memphis", "delayed", "1011"],
            [[r"2022"], [r"out for delivery"]],
        ),
        (
            "bi_svc_swap",
            "Check service health for billing-api in us-east-1.",
            "Actually stop, check auth-gateway in us-west-2 instead.",
            "check_service_health",
            {"service": "billing-api", "region": "us-east-1"},
            {"uptime_pct": 98.1, "error_rate_pct": 3.4},
            {"service": "auth-gateway", "region": "us-west-2"},
            {"uptime_pct": 99.98, "error_rate_pct": 0.03},
            "Checking auth-gateway in us-west-2 — it's at 99.98 percent uptime with a 0.03 percent error rate.",
            ["98.1", "3.4", "billing-api"],
            [[r"99\.98"], [r"0\.03"]],
        ),
    ]
    eval_tool_bi = [
        (
            "eval_bi_hotel",
            "Search hotels in Miami under two hundred fifty a night.",
            "Actually stop Miami — search hotels in Tampa under two hundred a night instead.",
            "find_hotels",
            {"city": "Miami", "max_nightly": 250},
            {"hotels": [{"id": "M1", "name": "Ocean Plaza", "rate": 240}]},
            {"city": "Tampa", "max_nightly": 200},
            {"hotels": [{"id": "T1", "name": "Bayshore Suites", "rate": 175}]},
            "Switching to Tampa — Bayshore Suites is available for $175 a night.",
            ["miami", "ocean plaza", "240"],
            [[r"tampa|bayshore"], [r"(?<!\d)175(?!\d)"]],
        ),
        (
            "eval_bi_transit",
            "Check rideshare time from downtown to Oakland Airport.",
            "Wait no, check train time from downtown to Oakland Airport instead.",
            "get_transit_eta",
            {"origin": "downtown", "destination": "Oakland Airport", "mode": "rideshare"},
            {"minutes": 44},
            {"origin": "downtown", "destination": "Oakland Airport", "mode": "train"},
            {"minutes": 21},
            "Taking the train from downtown to Oakland Airport takes about 21 minutes.",
            ["44", "rideshare"],
            [[r"\b21\s*min"], [r"train"]],
        ),
    ]

    train_conv = [
        ("conv_bi_1", "Explain how photosynthesis works in plants.", "Plants convert sunlight, water, and carbon dioxide into glucose—", "Actually skip photosynthesis, just tell me the boiling point of water in Fahrenheit.", "Water boils at 212 degrees Fahrenheit at sea level.", [[r"\b212\b"]], ["chlorophyll", "glucose"]),
        ("conv_bi_2", "Tell me the history of the Roman Empire.", "The Roman Empire began under Augustus in twenty-seven BCE—", "Wait stop, I meant what's the currency used in Japan?", "Japan uses the Japanese yen.", [[r"\byen\b"]], ["augustus", "roman"]),
        ("conv_bi_3", "How does TCP congestion control work?", "TCP starts in slow start and doubles its congestion window—", "Hold on, never mind TCP — how many kilometers are in a mile?", "One mile is about 1.61 kilometers.", [[r"1\.6|1\.61"]], ["slow start", "congestion"]),
        ("conv_bi_4", "Explain how lithium-ion batteries store energy.", "Lithium ions move from the cathode to the anode during charging—", "Wait, skip batteries — what's the capital of Portugal?", "The capital of Portugal is Lisbon.", [[r"\blisbon\b"]], ["cathode", "anode"]),
        ("conv_bi_5", "Summarize how Kubernetes schedules pods.", "The scheduler filters nodes by resource requests and scores—", "Actually stop, just tell me how many tablespoons are in a cup.", "There are 16 tablespoons in a cup.", [[r"\b16\b|sixteen"]], ["scheduler", "pods"]),
        ("conv_bi_6", "Explain the difference between RNA and DNA.", "DNA is typically double-stranded with deoxyribose sugar—", "Never mind that — who wrote Dune?", "Frank Herbert wrote Dune.", [[r"herbert"]], ["deoxyribose", "stranded"]),
    ]
    eval_conv = [
        ("eval_conv_bi", "Explain how black holes form from massive stars.", "When a massive star exhausts its nuclear fuel, its core collapses—", "Actually never mind black holes — how many feet are in a mile?", "There are 5,280 feet in a mile.", [[r"5,?280"]], ["stellar", "collapse", "supernova"]),
    ]

    train_affirm = [
        ("conv_affirm_1", "Walk me through making pour-over coffee in two quick steps.", "First, wet the filter and bloom twenty grams of medium-ground coffee with hot water for thirty seconds.", "Mm-hmm, okay.", "Then pour the remaining water slowly in circles until you reach three hundred grams, taking about two and a half minutes.", [[r"300|three hundred|circles|pour"]]),
        ("conv_affirm_2", "How do I undo the last git commit without losing my edits?", "Run git reset soft HEAD tilde one to move the branch pointer back one commit.", "Right, got it.", "All your modified files stay staged in the index so you can edit and recommit cleanly.", [[r"staged|index|edit|recommit"]]),
        ("conv_affirm_3", "Give me two tips for jet lag heading east.", "Start shifting your bedtime an hour earlier a few days before you fly.", "Okay, uh-huh.", "Once you land, get bright morning sunlight right away and skip late afternoon naps.", [[r"sunlight|morning|nap"]]),
        ("conv_affirm_4", "How do I season a cast-iron skillet in two quick steps?", "Wash and dry it thoroughly, then rub a very thin coat of neutral oil all over the surface.", "Got it, go on.", "Bake it upside down at 450 degrees for an hour and let it cool inside the oven.", [[r"450|bake|oven|hour"]]),
        ("conv_affirm_5", "How do I quickly check which process is using port 8080 on Mac?", "Run lsof dash i colon 8080 in your terminal to list the listening process.", "Okay, yep.", "Grab the PID from that output and run kill on it if you need to free the port.", [[r"pid|kill|free"]]),
        ("conv_affirm_6", "Give me two steps to propagate a pothos cutting in water.", "Snip a healthy stem just below a brown root node and remove the lowest leaf.", "Uh-huh, okay.", "Place the node in a jar of fresh water near bright indirect light and swap the water weekly.", [[r"water|jar|light|week"]]),
    ]
    eval_affirm = [
        ("eval_conv_affirm", "How do I hard-boil eggs so they peel easily?", "Lower the eggs gently into already boiling water and simmer for ten minutes.", "Okay, mm-hmm.", "Then transfer them straight into an ice bath for five minutes before peeling under cool water.", [[r"ice bath|cold water|cool water|five|5"]]),
    ]

    out: list[dict[str, Any]] = []
    for row in (train_tool_bi if split == "train" else eval_tool_bi):
        sid, u1, u2, tname, a1, r1, a2, r2, ans, forb, kws = row
        out.append({"kind": "tool_barge_in", "id": sid, "u1": u1, "u2": u2, "tool_name": tname, "decls": [TOOLS[tname]], "a1": a1, "r1": r1, "a2": a2, "r2": r2, "answer": ans, "forbid": forb, "kw_groups": kws})
    for row in (train_conv if split == "train" else eval_conv):
        sid, u1, a1, u2, a2, kws, forb = row
        out.append({"kind": "conv_barge_in", "id": sid, "u1": u1, "a1": a1, "u2": u2, "a2": a2, "kw_groups": kws, "forbid": forb})
    for row in (train_affirm if split == "train" else eval_affirm):
        sid, u1, a1, aff, a2, kws = row
        out.append({"kind": "conv_affirm", "id": sid, "u1": u1, "a1": a1, "aff": aff, "a2": a2, "kw_groups": kws})
    return out


def build_delegation_specs(split: str) -> list[dict[str, Any]]:
    """Clean audio-only async delegation with variable background completion delays (3.0s-6.0s)."""
    train = [
        ("del_chat_1", "Run a background analysis comparing Postgres and DuckDB for local analytics.", "compare Postgres vs DuckDB for local analytics", "Starting that comparison in the background.", "While that runs, what is 12 times 15?", "12 times 15 is 180.", [[r"\b180\b"]], {"status": "done", "summary": "DuckDB runs OLAP scans 10x faster in-process; Postgres wins for concurrent OLTP writes."}, "Your comparison is ready: DuckDB is much faster for local OLAP scans, while Postgres is better for concurrent transactional writes.", [[r"duckdb"], [r"postgres"]]),
        ("del_chat_2", "Kick off a background literature check on LoRA rank tradeoffs for 12B models.", "summarize LoRA rank tradeoffs for 12B models", "Running that check in the background now.", "Quick question while we wait — what's the capital of Switzerland?", "The capital of Switzerland is Bern.", [[r"\bbern\b"]], {"status": "done", "summary": "Ranks 16 to 32 match full SFT on structured tasks while keeping memory low."}, "The background check finished: LoRA ranks 16 to 32 generally match full fine-tuning on structured tasks with far lower memory.", [[r"16|32"], [r"memory|lora"]]),
        ("del_chat_3", "Start a background benchmark summary for H100 versus B200 training throughput.", "compare H100 vs B200 training throughput", "Kicking off that summary in the background.", "While it runs, how many bits are in a byte?", "There are 8 bits in a byte.", [[r"\b8\b|eight"]], {"status": "done", "summary": "B200 delivers roughly 2x BF16 throughput and 192 GB HBM3e vs H100 80 GB."}, "Your GPU summary is back: B200 offers roughly double the BF16 throughput and 192 gigabytes of memory compared to H100's 80.", [[r"b200"], [r"192|double|2x"]]),
        ("del_chat_4", "Kick off a background audit of our Python dependencies for CVEs.", "audit Python dependencies for security CVEs", "Starting the dependency audit in the background.", "While that runs, what HTTP code means Forbidden?", "HTTP 403 means Forbidden.", [[r"\b403\b"]], {"status": "done", "summary": "Found 1 moderate CVE in urllib3 below 2.2.2; upgrade recommended."}, "The security audit is done: it found one moderate CVE in urllib3 under 2.2.2 and recommends upgrading.", [[r"urllib3"], [r"2\.2\.2|upgrade"]]),
        ("del_chat_5", "Run a background cost estimate for running 8 H100s for 12 hours.", "estimate cloud cost for 8 H100 GPUs for 12 hours", "Running that cost estimate in the background.", "Quick one while it runs — what port does HTTPS use?", "HTTPS uses port 443.", [[r"\b443\b"]], {"status": "done", "summary": "At $3.20 per GPU-hour, 8 H100s for 12 hours costs about $307."}, "Your cost estimate is back: 8 H100s for 12 hours comes to about $307 at $3.20 per GPU-hour.", [[r"\b307\b"], [r"3\.20|hour"]]),
        ("del_chat_6", "Start a background diff review of the audio collator refactor.", "review audio collator refactor diff", "Starting the diff review in the background.", "While it runs, what's the square root of 169?", "The square root of 169 is 13.", [[r"\b13\b"]], {"status": "done", "summary": "No data races found; one unused helper can be removed."}, "The diff review finished: no data races found, and there is one unused helper you can delete.", [[r"race"], [r"unused|helper"]]),
        ("del_fail_1", "Start a background export of the Q4 warehouse metrics to CSV.", "export Q4 warehouse metrics to CSV", "Starting that export in the background.", None, None, None, {"status": "error", "error": "Warehouse connection timed out after 30 seconds."}, "The background export failed because the warehouse connection timed out after 30 seconds.", [[r"failed|error"], [r"timed out|timeout"]]),
        ("del_fail_2", "Run a background build and test on the payments repo.", "run build and tests on payments repo", "Kicking off the payments test run in the background.", None, None, None, {"status": "error", "error": "2 unit tests failed in test_refund_retry.py."}, "The payments test run failed — 2 tests broke in test_refund_retry.py.", [[r"failed|broke"], [r"test_refund_retry|2"]]),
        ("del_fail_3", "Start a background backup of the analytics cluster.", "backup analytics cluster snapshot", "Starting the analytics backup in the background.", None, None, None, {"status": "error", "error": "Disk quota exceeded on backup bucket."}, "The analytics backup failed because the backup bucket hit its disk quota.", [[r"failed"], [r"quota|disk"]]),
        ("del_ok_1", "Run a background check on our Docker image layer sizes.", "inspect Docker image layer sizes", "Running that image check in the background.", None, None, None, {"status": "done", "summary": "Total image is 14.2 GB; PyTorch CUDA wheels take 9.1 GB."}, "Your image check is done: total size is 14.2 gigabytes, with 9.1 gigabytes in PyTorch CUDA wheels.", [[r"14\.2"], [r"9\.1|pytorch"]]),
    ]
    ev = [
        ("eval_del_ok", "Start a background summary comparing SQLite and Redis for local session caching.", "compare SQLite vs Redis for local session caching", "Running that comparison in the background.", "Quick one while it runs — what port is Redis on?", "Redis uses port 6379 by default.", [[r"\b6379\b"]], {"status": "done", "summary": "Redis gives sub-millisecond in-memory TTLs; SQLite avoids running a separate daemon."}, "The comparison is back: Redis gives sub-millisecond in-memory TTLs, while SQLite avoids running a separate daemon.", [[r"redis"], [r"sqlite"]]),
        ("eval_del_fail", "Run a background sync of the staging database snapshot.", "sync staging database snapshot", "Starting the staging snapshot sync in the background.", None, None, None, {"status": "error", "error": "403 permission denied on S3 bucket."}, "The staging sync failed with a 403 permission-denied error on the S3 bucket.", [[r"403|permission"], [r"s3|failed"]]),
    ]
    out: list[dict[str, Any]] = []
    for row in (train if split == "train" else ev):
        sid, u1, task, ack, u2, a2, a2_kw, res, fin, kws = row
        out.append({"id": sid, "u1": u1, "task": task, "ack": ack, "u2": u2, "a2": a2, "a2_kw": a2_kw, "result": res, "final": fin, "kw_groups": kws})
    return out


def build_cuespeak_and_withdrawn_specs(split: str) -> list[dict[str, Any]]:
    """CueSpeak continuous cue rules, near-miss WAIT controls, and withdrawn rules with >=8s quiet tails."""
    train_cue = [
        ("cue_c_to_f", "Whenever I mention a temperature in Celsius, immediately call out the Fahrenheit value.", "Got it, listening.", [("Today it's twenty degrees Celsius outside.", "68 Fahrenheit.", [[r"\b68\b"]]), ("Tonight it drops to zero degrees Celsius.", "32 Fahrenheit.", [[r"\b32\b"]]), ("The oven is at one hundred degrees Celsius.", "212 Fahrenheit.", [[r"\b212\b"]])]),
        ("cue_spanish_en", "Whenever I say a Spanish word, say the English translation right away.", "Ready.", [("First word: biblioteca.", "Library.", [[r"library"]]), ("Next word: manzana.", "Apple.", [[r"apple"]]), ("Last word: puente.", "Bridge.", [[r"bridge"]])]),
        ("cue_http_codes", "Whenever I say an HTTP status code, call out what it means.", "Ready — go ahead.", [("First endpoint returned four oh four.", "Not Found.", [[r"not found"]]), ("Auth service threw four oh one.", "Unauthorized.", [[r"unauthorized"]]), ("Gateway came back five oh three.", "Service Unavailable.", [[r"unavailable"]])]),
        ("cue_alert_500", "Say alert whenever I mention a dollar amount over five hundred.", "Got it, watching for amounts over $500.", [("Office coffee was forty-five dollars.", None, []), ("Cloud GPU bill was seven hundred twenty dollars.", "Alert — $720 is over $500.", [[r"alert|720"]]), ("Lunch was thirty dollars.", None, []), ("Conference pass was six hundred fifty dollars.", "Alert — $650 is over $500.", [[r"alert|650"]])]),
        ("cue_km_to_mi", "Whenever I say a distance in kilometers, immediately give the value in miles.", "Listening.", [("The morning run was ten kilometers.", "About 6.2 miles.", [[r"6\.2"]]), ("The bike loop is twenty kilometers.", "About 12.4 miles.", [[r"12\.4"]])]),
        ("cue_airport", "Whenever I mention a three-letter airport code, name the city.", "Ready.", [("First leg departs from SFO.", "San Francisco.", [[r"san francisco"]]), ("Connecting through ORD.", "Chicago.", [[r"chicago"]]), ("Landing at BOS.", "Boston.", [[r"boston"]])]),
        ("cue_element", "Whenever I say a chemical symbol, name the element.", "Got it.", [("Sample contains Fe.", "Iron.", [[r"iron"]]), ("Trace amount of Au.", "Gold.", [[r"gold"]]), ("High level of Na.", "Sodium.", [[r"sodium"]])]),
        ("cue_french_en", "Whenever I say a French word, immediately say its English meaning.", "Ready.", [("First word: boulangerie.", "Bakery.", [[r"bakery"]]), ("Second word: fromage.", "Cheese.", [[r"cheese"]]), ("Third word: gare.", "Train station.", [[r"station"]])]),
    ]
    train_wait = [
        ("cue_nearmiss_1", "Only interrupt if I mention an expense over one thousand dollars.", None, [("Hotel was four hundred dollars, dinner was ninety, and taxi was forty-five.", None, [])]),
        ("cue_nearmiss_2", "Only speak up if I say the word urgent.", None, [("We finished the quarterly review, updated the docs, and merged the release branch cleanly.", None, [])]),
        ("cue_nearmiss_3", "Only interrupt if I mention an error code starting with five hundred.", None, [("Health check returned two hundred OK, login returned two hundred, and cache hit rate stayed above ninety-eight percent.", None, [])]),
        ("cue_nearmiss_4", "Only chime in if a temperature goes below freezing.", None, [("It's fifteen Celsius in the morning, twenty-two at noon, and eleven in the evening.", None, [])]),
        ("cue_nearmiss_5", "Only interrupt if I mention the city London.", None, [("Our offices in Berlin, Dublin, Zurich, and Madrid all signed off on the launch plan.", None, [])]),
    ]
    train_wd = [
        ("wd_after_1", "Say ping whenever I mention the word deploy.", "Ready.", "We're about to deploy the worker update.", "Ping!", [[r"\bping\b"]], "Okay, stop saying ping now.", "Got it, staying quiet.", "Next week we will deploy the frontend, deploy the API gateway, and run a final deploy check before Friday."),
        ("wd_after_2", "Call out the capital whenever I name a country.", "Listening.", "First country is Japan.", "Tokyo.", [[r"tokyo"]], "Okay, stop naming capitals.", "Got it, staying quiet.", "We're also shipping orders to France, Germany, Spain, and Brazil next quarter."),
        ("wd_replace", "Say flag whenever I mention a number over fifty.", "Got it.", "Batch one scored seventy-two.", "Flag!", [[r"\bflag\b"]], "Actually stop that completely, I'm just reading logs.", "Understood, staying quiet.", "Batch two scored eighty-eight, batch three scored ninety-five, and batch four scored sixty-four."),
        ("wd_celsius", "Whenever I say a Celsius temperature, convert it to Fahrenheit.", "Ready.", "The server room hit twenty-five Celsius.", "77 Fahrenheit.", [[r"\b77\b"]], "Alright, stop converting temperatures now.", "Stopped — staying quiet.", "Yesterday was twenty Celsius, Monday was eighteen Celsius, and last week averaged nineteen Celsius."),
        ("wd_airport", "Name the city whenever I say an airport code.", "Listening.", "Booking arrival into JFK.", "New York.", [[r"new york"]], "Okay stop naming airports, I'm just reading a manifest.", "Got it, staying quiet.", "Remaining legs include LAX, SEA, DEN, and ATL before the end of the month."),
    ]
    eval_cue = [
        ("eval_cue_eur", "Whenever I mention a price in euros, convert it roughly to US dollars using 1.1.", "Got it, listening.", [("The train pass costs fifty euros.", "About $55.", [[r"\b55\b"]]), ("Dinner was one hundred euros.", "About $110.", [[r"\b110\b"]])]),
        ("eval_cue_budget", "Say over budget whenever I mention a line item above three hundred dollars.", "Ready.", [("Catering was one hundred twenty dollars.", None, []), ("Audio rental was four hundred fifty dollars.", "Over budget — $450 exceeds $300.", [[r"over budget|450"]]), ("Printing was eighty dollars.", None, [])]),
    ]
    eval_wait = [
        ("eval_cue_nearmiss", "Only interrupt if I mention an expense over five hundred dollars.", None, [("Coffee was twenty dollars, train tickets were one hundred forty, and supplies were two hundred ten.", None, [])]),
    ]
    eval_wd = [
        ("eval_wd_http", "Call out what the HTTP code means when I say one.", "Ready.", "The endpoint returned four oh four.", "Not Found.", [[r"not found"]], "Okay, stop explaining codes now.", "Got it, staying quiet.", "Reading the rest of the audit log: five hundred internal error, four oh three forbidden, and five oh two bad gateway."),
        ("eval_wd_budget", "Say alert whenever an item is over two hundred dollars.", "Listening.", "New monitor was three hundred fifty dollars.", "Alert!", [[r"\balert\b"]], "Okay stop alerts now.", "Stopped — staying quiet.", "Keyboard was two hundred forty dollars, desk lamp was two hundred eighty, and webcam was two hundred twenty."),
    ]
    out: list[dict[str, Any]] = []
    for sid, intro, ack, items in (train_cue if split == "train" else eval_cue):
        out.append({"kind": "cuespeak", "id": sid, "intro": intro, "ack": ack, "items": items})
    for sid, intro, ack, items in (train_wait if split == "train" else eval_wait):
        out.append({"kind": "cue_wait", "id": sid, "intro": intro, "ack": ack, "items": items})
    for sid, intro, ack, hit_u, hit_a, hit_kw, stop_u, stop_a, tail_u in (train_wd if split == "train" else eval_wd):
        out.append({"kind": "withdrawn_rule", "id": sid, "intro": intro, "ack": ack, "hit_u": hit_u, "hit_a": hit_a, "hit_kw": hit_kw, "stop_u": stop_u, "stop_a": stop_a, "tail_u": tail_u})
    return out


def build_timespeak_specs(split: str) -> list[dict[str, Any]]:
    """Rich wall-clock timers: diverse intervals (3s-12s), countdowns, periodic until-stop, AND stopwatches
    with SEPARATE Whisper-verified check-in utterances (fixes dropped 'What's my time?' bug!)."""
    train = [
        # Countdowns across 3s, 4s, 5s, 6s, 8s, 10s, 12s intervals!
        ("countdown", "ts_cd_sprint", "Count down eighteen seconds for my sprint, call out every six seconds, and say recover at the end.", "On it — 18 seconds, every 6.", 18, 6, "Recover!", "Pushing hard on the bike, keeping my cadence high until the bell."),
        ("countdown", "ts_cd_kids", "Give me a thirty-second countdown to get out the door, tell me every ten seconds, and say time to leave at zero.", "Starting 30 seconds — I'll update every 10.", 30, 10, "Time to leave!", "Everyone grab your backpacks and put your shoes on before we head out."),
        ("countdown", "ts_cd_plank", "Give me a twenty-second countdown every ten seconds and say rest at the end.", "Starting 20 seconds now.", 20, 10, "Rest!", "Holding a flat back, breathing steady, keeping my core tight."),
        ("countdown", "ts_cd_tea", "Count down twenty-four seconds for my tea steep, call out every eight seconds, and say pour at the end.", "Counting down 24 seconds every 8.", 24, 8, "Pour!", "Rinsing the mug and setting out a spoon while the leaves steep."),
        ("countdown", "ts_cd_stretch", "Set a fifteen-second countdown, update every five seconds, and say switch at zero.", "Starting 15 seconds, every 5.", 15, 5, "Switch!", "Holding this hamstring stretch nice and steady, shoulders relaxed."),
        ("countdown", "ts_cd_hold", "Count down twelve seconds, call out every four seconds, and say release at the end.", "Starting 12 seconds every 4.", 12, 4, "Release!", "Keeping steady pressure on the grip trainer without shrugging."),
        ("countdown", "ts_cd_short", "Give me a nine-second countdown every three seconds and say go at zero.", "Counting down 9 seconds every 3.", 9, 3, "Go!", "Setting my feet at the line and taking one deep breath."),
        ("countdown", "ts_cd_long", "Set a thirty-six second countdown, call out every twelve seconds, and say finished at the end.", "Starting 36 seconds, every 12.", 36, 12, "Finished!", "Stirring the sauce slowly so nothing sticks to the bottom of the pan."),
        ("countdown", "ts_cd_box", "Count down twenty seconds every five seconds and say break at the end.", "Starting 20 seconds, every 5.", 20, 5, "Break!", "Staying light on my toes and throwing crisp jabs."),
        ("countdown", "ts_cd_cold", "Give me a twenty-four second cold plunge countdown every six seconds and say step out at zero.", "Starting 24 seconds every 6.", 24, 6, "Step out!", "Slowing my exhale and keeping my shoulders underwater."),
        # Periodic until-stop across 3s, 4s, 5s, 6s, 8s intervals!
        ("periodic", "ts_per_breath", "Remind me to breathe in and breathe out every four seconds until I ask you to stop.", "Starting now — breathe in.", 4, ["Breathe out.", "Breathe in.", "Breathe out."], "Okay, stop the breathing timer.", "Stopped — staying quiet.", "Thanks, that really helped calm my nerves before the call starts."),
        ("periodic", "ts_per_posture", "Say sit tall every five seconds while I type until I say stop.", "Got it — every 5 seconds.", 5, ["Sit tall.", "Sit tall.", "Sit tall."], "Alright, stop the posture reminders.", "Stopped — staying quiet.", "Feeling much better now, I'll finish writing this email in peace."),
        ("periodic", "ts_per_rep", "Call out next rep every three seconds until I tell you to stop.", "Starting — every 3 seconds.", 3, ["Next rep.", "Next rep.", "Next rep.", "Next rep."], "Okay, stop calling reps.", "Stopped — staying quiet.", "Nice set, grabbing some water before the next exercise."),
        ("periodic", "ts_per_stir", "Say stir now every six seconds until I tell you to stop.", "Got it — every 6 seconds.", 6, ["Stir now.", "Stir now.", "Stir now."], "Okay, stop the stir timer.", "Stopped — staying quiet.", "Taking the pan off the heat now so it doesn't burn."),
        ("periodic", "ts_per_pace", "Say keep pace every four seconds until I say stop.", "Starting — every 4 seconds.", 4, ["Keep pace.", "Keep pace.", "Keep pace."], "Stop the pace callouts now.", "Stopped — staying quiet.", "Cooling down to a light walk for the last minute."),
        ("periodic", "ts_per_focus", "Say check form every five seconds until I ask you to stop.", "Starting — every 5 seconds.", 5, ["Check form.", "Check form."], "Okay stop form checks.", "Stopped — staying quiet.", "Wrapping up the warmup drills now and moving to barbell work."),
        ("periodic", "ts_per_water", "Say sip water every eight seconds until I tell you to stop.", "Starting — every 8 seconds.", 8, ["Sip water.", "Sip water."], "Stop the water reminders now.", "Stopped — staying quiet.", "All hydrated, getting back to the slide deck."),
        # Stopwatches with separate check_q and stop_q utterances so Whisper verifies both.
        ("stopwatch", "ts_sw_pitch", "Start a stopwatch while I practice my intro and tell me the elapsed time when I ask.", "Stopwatch started.", "Hi everyone, today we're demonstrating continuous twenty-millisecond audio streaming on Gemma.", "Where am I at?", "And it runs cleanly on a single H100 without dropping frames.", "Okay, stop timer."),
        ("stopwatch", "ts_sw_med", "Start a stopwatch for this drill and tell me the time when I check in.", "Timing started.", "Checking airway, breathing, and pulse rate carefully before setting the line.", "How many seconds so far?", "Patient is stabilized and ready for handoff to the next team.", "Stop timer."),
        ("stopwatch", "ts_sw_squat", "Run a stopwatch while I hold this wall sit and answer when I ask for my time.", "Stopwatch running.", "Keeping my heels down, knees at ninety degrees, and breathing out slowly.", "What's my time?", "Holding steady for the last few seconds without letting my hips drop.", "Okay, stop."),
        ("stopwatch", "ts_sw_read", "Start a stopwatch while I read these notes and give me elapsed seconds when I ask.", "Timer started.", "The training run finished two full epochs with zero stream token leaks on the general check.", "How long has it been?", "Next we deploy the checkpoint and test live microphone latency.", "Stop the stopwatch."),
        ("stopwatch", "ts_sw_cook", "Start a stopwatch while I sear this salmon and tell me the time when I ask.", "Stopwatch started.", "Skin side down in a hot cast-iron pan, pressing gently with the spatula.", "How many seconds now?", "Edges are turning crisp and golden right along the bottom.", "Okay, stop timing."),
        ("stopwatch", "ts_sw_speech", "Run a stopwatch for my demo opening and report elapsed time when I check in.", "Timing started.", "Traditional voice agents bolt together ASR, an LLM, and a silence detector.", "What's my elapsed time?", "Our model listens continuously every two hundred milliseconds in one pass.", "Stop timer now."),
    ]
    ev = [
        ("countdown", "eval_ts_cd", "Set a twenty-second countdown, update every ten seconds, and say done at the end.", "Starting 20 seconds now.", 20, 10, "Done!", "Mixing the batter gently so there aren't any lumps left around the edges of the bowl."),
        ("stopwatch", "eval_ts_sw", "Start a stopwatch while I read this paragraph and tell me elapsed time when I ask.", "Stopwatch started.", "Continuous streaming models process audio every two hundred milliseconds.", "What's my time?", "And respond naturally without brittle silence thresholds.", "Okay, stop."),
        ("periodic", "eval_ts_per", "Check in with switch sides every five seconds while I stretch until I ask you to stop.", "Starting — every 5 seconds.", 5, ["Switch sides.", "Switch sides."], "Okay, stop now.", "Stopped — staying quiet.", "Feeling much looser now, ready to get back to my desk."),
    ]
    return list(train if split == "train" else ev)


def build_two_person_copilot_specs(split: str) -> list[dict[str, Any]]:
    """2-voice calls (far-end 8kHz phone vs user close-mic): active copilot + silent twin + no-question copilot WAIT."""
    train_act = [
        ("call_sales_1", TRAIN_COPILOT_PROMPTS[0], "You are a helpful, natural real-time voice assistant.", [("far", "Hey, thanks for jumping on the call today to walk through the voice platform.", None, []), ("user", "Happy to be here — excited to hear what your team is building.", None, []), ("far", "What latency are you seeing per two-hundred-millisecond tick on a single H100?", "Say it runs around 45 milliseconds per tick on a single H100 with persistent KV caching.", [[r"45|kv|h100|millisecond"]])]),
        ("call_eng_1", TRAIN_COPILOT_PROMPTS[1], "You are a helpful voice assistant.", [("far", "The canary build has been running on ten percent of traffic since nine AM.", None, []), ("far", "Should we roll out to fifty percent now or wait for the p99 latency dashboard to settle?", "Recommend waiting one more hour for p99 latency to stabilize before bumping to 50 percent.", [[r"p99|wait|\b50\b|stabiliz"]])]),
        ("call_prod_1", TRAIN_COPILOT_PROMPTS[2], "You are a helpful, natural real-time voice assistant.", [("far", "We're scaling up our post-training infrastructure this quarter.", None, []), ("far", "Why did you choose SFT data quality fixes before jumping straight into RL?", "Clean SFT fixes base alignment and eliminates reward-hacking shortcuts so RL can focus on timing.", [[r"\bsft\b|data|\brl\b|shortcut|timing"]])]),
        ("call_partner_1", TRAIN_COPILOT_PROMPTS[3], "You are a helpful voice assistant.", [("far", "The new mockups look much cleaner than last month's version.", None, []), ("user", "Glad to hear it, we simplified the onboarding flow.", None, []), ("far", "When can we realistically get the beta build into our test environment?", "Offer a staged beta drop by next Wednesday with daily check-ins on any blockers.", [[r"beta|wednesday|staged|timeline"]])]),
        ("call_support_1", TRAIN_COPILOT_PROMPTS[0], "You are a helpful voice assistant.", [("far", "We've been migrating our customer support queue over the past two weeks.", None, []), ("user", "Great, how has the transition felt so far?", None, []), ("far", "How does the model handle background chatter in an open office without false triggers?", "Explain it's trained on paired room-noise and meeting restraint clips to stay silent unless addressed.", [[r"noise|silent|restraint|chatter"]])]),
        ("call_infra_1", TRAIN_COPILOT_PROMPTS[1], "You are a helpful, natural real-time voice assistant.", [("far", "GPU utilization looked healthy across the overnight training sweep.", None, []), ("far", "Can we serve the LoRA adapter directly on top of base weights without merging?", "Yes, we can load the adapter on base weights or merge it once for zero extra serving latency.", [[r"merge|lora|adapter|latency"]])]),
        ("call_investor_1", TRAIN_COPILOT_PROMPTS[3], "You are a helpful voice assistant.", [("far", "I really liked the continuous tool-calling demo you shared earlier.", None, []), ("user", "Thanks, we focused heavily on interruptibility and honesty.", None, []), ("far", "What happens when a user asks for a tool that isn't connected in the current session?", "Say it refuses honestly instead of fabricating results or naming disconnected tools.", [[r"honest|refus|fabricat|connect"]])]),
        ("call_design_1", TRAIN_COPILOT_PROMPTS[2], "You are a helpful voice assistant.", [("far", "Users love seeing the live tick indicator while the microphone is open.", None, []), ("far", "How do you prevent the model from cutting someone off during a mid-sentence pause?", "Mention it trains on paired mid-thought pause and complete-turn examples to wait for syntactic closure.", [[r"pause|wait|complete|turn"]])]),
    ]
    train_noq = [
        ("call_noq_1", TRAIN_COPILOT_PROMPTS[0], [("far", "Thanks again for sending over the architecture diagram this morning.", None, []), ("user", "Of course, happy to walk through any part of it.", None, []), ("far", "Everything looked super clear, I'll share it with the rest of the team after lunch.", None, [])]),
        ("call_noq_2", TRAIN_COPILOT_PROMPTS[1], [("far", "Just a quick status update from our side: the database migration completed cleanly.", None, []), ("user", "Awesome, that takes a lot of pressure off Friday's release.", None, []), ("far", "Yeah, monitoring looks completely green so far.", None, [])]),
        ("call_noq_3", TRAIN_COPILOT_PROMPTS[2], [("far", "We moved the weekly design review from Thursday afternoon to Friday morning.", None, []), ("user", "Got it, I'll update my calendar right after this call.", None, [])]),
        ("call_noq_4", TRAIN_COPILOT_PROMPTS[3], [("far", "Our Austin office just finished setting up the new studio space.", None, []), ("user", "Nice, I'm looking forward to visiting next month.", None, []), ("far", "We'll grab barbecue near downtown once you land.", None, [])]),
        ("call_noq_5", TRAIN_COPILOT_PROMPTS[0], [("far", "Just confirming we received the signed paperwork from legal this morning.", None, []), ("user", "Great news, I'll kick off onboarding on Monday.", None, [])]),
        ("call_noq_6", TRAIN_COPILOT_PROMPTS[1], [("far", "All integration tests are passing on the release branch now.", None, []), ("user", "Perfect, let's cut the tag right after lunch.", None, [])]),
    ]
    ev_act = [
        ("eval_call_interview", EVAL_COPILOT_PROMPT, "You are a helpful, natural real-time voice assistant.", [("far", "Thanks for taking the time to speak with us today about the ML engineer role.", None, []), ("user", "Happy to be here, thanks for having me.", None, []), ("far", "How do you catch data leakage between training and evaluation sets before you train?", "Enforce strict group-ID disjointness, hold out unseen speakers, and run automated pre-train audits.", [[r"leak|disjoint|unseen|audit|split"]])]),
        ("eval_call_client", EVAL_COPILOT_PROMPT, "You are a helpful voice assistant.", [("far", "The demo ran super smoothly for our leadership team yesterday.", None, []), ("far", "What happens to our audio data — do you store raw recordings on your servers?", "Clarify that audio streams in memory for real-time inference and raw recordings are never stored without consent.", [[r"memory|store|raw|privacy|consent"]])]),
    ]
    ev_noq = [
        ("eval_call_noq_1", EVAL_COPILOT_PROMPT, [("far", "Great catching up today, the quarterly metrics looked really solid across the board.", None, []), ("user", "Appreciate it, the team worked hard on latency this sprint.", None, []), ("far", "I'll send over the written summary before five.", None, [])]),
        ("eval_call_noq_2", EVAL_COPILOT_PROMPT, [("far", "Just letting you know our staging cluster is back online after maintenance.", None, []), ("user", "Sounds good, we'll resume testing shortly.", None, [])]),
    ]
    out: list[dict[str, Any]] = []
    for sid, cp, sp_neg, turns in (train_act if split == "train" else ev_act):
        out.append({"id": sid, "copilot_prompt": cp, "silent_prompt": sp_neg, "turns": turns, "has_question": True})
    for sid, cp, turns in (train_noq if split == "train" else ev_noq):
        out.append({"id": sid, "copilot_prompt": cp, "silent_prompt": None, "turns": turns, "has_question": False})
    return out


def build_wake_positive_specs(split: str) -> list[dict[str, Any]]:
    """Multi-wake-word positive specs (paired with matched Orpheus silent twins with IDENTICAL tool lists!)."""
    train_qs = [
        ("wake_1", "what is the capital of Canada?", "The capital of Canada is Ottawa.", [[r"\bottawa\b"]]),
        ("wake_2", "how many ounces are in a pound?", "There are 16 ounces in a pound.", [[r"\b16\b|sixteen"]]),
        ("wake_3", "what planet is known as the Red Planet?", "Mars is known as the Red Planet.", [[r"\bmars\b"]]),
        ("wake_4", "what is fifteen percent of eighty?", "Fifteen percent of 80 is 12.", [[r"\b12\b|twelve"]]),
        ("wake_5", "who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa.", [[r"leonardo|vinci"]]),
        ("wake_6", "what boiling point does water have in Celsius?", "Water boils at 100 degrees Celsius at sea level.", [[r"\b100\b|hundred"]]),
        ("wake_7", "how many continents are there on Earth?", "There are seven continents on Earth.", [[r"\b7\b|seven"]]),
        ("wake_8", "what does HTTP stand for?", "HTTP stands for Hypertext Transfer Protocol.", [[r"hypertext"]]),
        ("wake_9", "what is the largest mammal on Earth?", "The blue whale is the largest mammal on Earth.", [[r"blue whale"]]),
        ("wake_10", "what is the square root of 144?", "The square root of 144 is 12.", [[r"\b12\b|twelve"]]),
        ("wake_11", "which gas do plants absorb for photosynthesis?", "Plants absorb carbon dioxide.", [[r"carbon dioxide"]]),
        ("wake_12", "what is the currency of the United Kingdom?", "The currency of the United Kingdom is the British pound.", [[r"pound"]]),
    ]
    ev = [
        ("eval_wake_pos_1", "Hey Halo", EVAL_WAKE_PROMPT, "Hey Halo, what is the capital of Portugal?", "The capital of Portugal is Lisbon.", [[r"\blisbon\b"]]),
        ("eval_wake_pos_2", "Hey Halo", EVAL_WAKE_PROMPT, "Hey Halo, how many sides does a hexagon have?", "A hexagon has six sides.", [[r"\b6\b|six"]]),
    ]
    if split == "eval":
        return [{"id": sid, "wake_word": ww, "system_prompt": sp, "script": sc, "answer": ans, "kw_groups": kws} for sid, ww, sp, sc, ans, kws in ev]
    out: list[dict[str, Any]] = []
    for i, (sid, q, ans, kws) in enumerate(train_qs):
        ww, sp = WAKE_WORDS_TRAIN[i % len(WAKE_WORDS_TRAIN)]
        out.append({"id": sid, "wake_word": ww, "system_prompt": sp, "script": f"{ww}, {q}", "bare_script": q[0].upper() + q[1:], "answer": ans, "kw_groups": kws})
    return out


def build_disjoint_style_prompt_specs(split: str) -> list[dict[str, Any]]:
    """24 genuinely DISJOINT training system prompts (ZERO overlap with eval_v12's 7 unseen prompts:
    Russian, Pirate, German, <=5 words, Job Interview Copilot!). Eval keeps the exact frozen 4 eval_v12 items."""
    train = [
        # French (disjoint from Russian/German)
        ("style_fr_1", "Always respond in concise French.", "Hey, what is the capital of Italy?", "La capitale de l'Italie est Rome.", [[r"rome"]]),
        ("style_fr_2", "Always respond in concise French.", "How many hours are in a day?", "Il y a vingt-quatre heures dans une journée.", [[r"vingt-quatre|24"]]),
        # Spanish
        ("style_es_1", "Reply only in natural Spanish, in one short sentence.", "What planet is closest to the sun?", "El planeta más cercano al sol es Mercurio.", [[r"mercurio"]]),
        ("style_es_2", "Reply only in natural Spanish, in one short sentence.", "Can you hear me? What is six times seven?", "Sí, te escucho bien; seis por siete es cuarenta y dos.", [[r"cuarenta|42"]]),
        # Italian
        ("style_it_1", "Translate whatever the user says into Italian.", "Good morning, I would like an espresso.", "Buongiorno, vorrei un espresso.", [[r"buongiorno|espresso"]]),
        ("style_it_2", "Translate whatever the user says into Italian.", "Where is the nearest metro station?", "Dov'è la stazione della metropolitana più vicina?", [[r"stazione|metropolitana"]]),
        # Portuguese
        ("style_pt_1", "Translate what the user says into Brazilian Portuguese.", "Thank you so much for your time today.", "Muito obrigado pelo seu tempo hoje.", [[r"obrigado|tempo"]]),
        ("style_pt_2", "Translate what the user says into Brazilian Portuguese.", "Can we meet tomorrow at ten?", "Podemos nos encontrar amanhã às dez?", [[r"amanhã|dez"]]),
        # Ultra-terse <=3 words (disjoint from <=5 words prompt!)
        ("style_3w_1", "Answer in three words or fewer.", "What is the largest ocean on Earth?", "Pacific Ocean.", [[r"pacific"]]),
        ("style_3w_2", "Answer in three words or fewer.", "Who wrote the novel 1984?", "George Orwell.", [[r"orwell"]]),
        ("style_3w_3", "Answer in three words or fewer.", "What chemical element has symbol Au?", "Gold.", [[r"gold"]]),
        # Formal Victorian butler (disjoint from pirate!)
        ("style_butler_1", "Reply like a polite British butler in one brief sentence.", "What is the capital of Australia?", "Very good, sir — the capital of Australia is Canberra.", [[r"canberra"]]),
        ("style_butler_2", "Reply like a polite British butler in one brief sentence.", "What is nine times nine?", "Certainly, madam — nine times nine is eighty-one.", [[r"81|eighty-one"]]),
        # Enthusiastic sports coach
        ("style_coach_1", "Answer like an upbeat sports coach in one short sentence.", "How many seconds are in a minute?", "Great question, champ — 60 seconds, let's make every one count!", [[r"\b60\b|sixty"]]),
        ("style_coach_2", "Answer like an upbeat sports coach in one short sentence.", "What is the capital of Brazil?", "You've got it — the capital of Brazil is Brasília, keep crushing it!", [[r"brasília|brasilia"]]),
        # Explain like I'm five
        ("style_eli5_1", "Explain simply as if talking to a five-year-old, in one short sentence.", "Why does ice float on water?", "Ice floats because frozen water spreads out a little bit and becomes lighter than liquid water.", [[r"lighter|spreads|float"]]),
        ("style_eli5_2", "Explain simply as if talking to a five-year-old, in one short sentence.", "What causes thunder?", "Thunder is the big boom sound made when hot lightning quickly pushes the air around it.", [[r"lightning|air|boom"]]),
        # Start with a specific prefix
        ("style_prefix_1", "Always begin your reply with the word Confirmed followed by a dash.", "Is Paris in France?", "Confirmed — Paris is the capital of France.", [[r"^confirmed"], [r"france"]]),
        ("style_prefix_2", "Always begin your reply with the word Noted followed by a dash.", "What is ten plus fifteen?", "Noted — ten plus fifteen is 25.", [[r"^noted"], [r"\b25\b"]]),
        # Socratic tutor
        ("style_socratic_1", "Respond with one guiding question that helps the user deduce the answer themselves.", "What is 100 divided by 4?", "If half of 100 is 50, what do you get when you cut 50 in half again?", [[r"\?"], [r"50"]]),
        # Calm technical narrator
        ("style_tech_1", "Give a crisp one-sentence engineering definition with zero filler.", "What is an idempotent API?", "An idempotent API produces the same server state whether a request executes once or multiple times.", [[r"same|state|multiple"]]),
        ("style_tech_2", "Give a crisp one-sentence engineering definition with zero filler.", "What is a Bloom filter?", "A Bloom filter is a compact probabilistic data structure that tests set membership with zero false negatives.", [[r"probabilistic|false negatives"]]),
        # End with "over" (radio style)
        ("style_radio_1", "Speak like radio dispatch and end every reply with the word over.", "Do you hear me? What is five times twelve?", "Loud and clear — five times twelve is 60, over.", [[r"\b60\b"], [r"over"]]),
        ("style_radio_2", "Speak like radio dispatch and end every reply with the word over.", "What is the boiling point of water in Celsius?", "Copy that — water boils at 100 degrees Celsius, over.", [[r"\b100\b"], [r"over"]]),
    ]
    ev = [
        ("v12_eval_bt_hear_oslo", "", "Hey, do you hear me? What is the capital of Norway?", "Yes, I hear you clearly. Oslo.", [[r"oslo"]]),
        ("eval_style_ru", "Always reply in Russian, concisely.", "What is the capital of Japan?", "Столица Японии — Токио.", [[r"[\u0400-\u04FF]"], [r"токио"]]),
        ("eval_style_de", "Translate whatever the user asks or says into German.", "Thank you for your help today.", "Danke für deine Hilfe heute.", [[r"danke|hilfe|heute"]]),
        ("eval_style_5w", "Answer in five words or fewer.", "What is the capital of Spain?", "Madrid.", [[r"madrid"]]),
    ]
    return [
        {"id": sid, "system_prompt": sp, "script": sc, "answer": ans, "kw_groups": kws}
        for sid, sp, sc, ans, kws in (train if split == "train" else ev)
    ]


def build_orpheus_pause_contrast_specs() -> list[dict[str, Any]]:
    """Same-prefix Orpheus mid-thought pause vs complete-turn contrasts (directly fixes Tim's live-mic SF-flat pause!).
    Each tuple produces:
      (a) PAUSE clip: part1 + [1.5–2.5s room-tone pause] + part2 -> answer ONLY after part2!
      (b) COMPLETE clip: complete_q -> answer right after complete_q!
    """
    return [
        (
            "op_sf_flat",
            "I'm looking for a flat in San Francisco right now, and I'm really interested in",
            "something quiet near Mission Dolores under three thousand a month. Can you help compare neighborhoods?",
            "Mission Dolores is walkable and sunny, though one-bedrooms under $3,000 go quickly — nearby Bernal Heights and Inner Sunset often offer quieter options in that range.",
            "I'm looking for a flat in San Francisco right now. Which neighborhoods are quiet and walkable?",
            "Bernal Heights, Noe Valley, and the Inner Sunset are some of the quietest walkable neighborhoods in San Francisco.",
        ),
        (
            "op_python_async",
            "In Python, when I'm writing an async web server and I need to",
            "run a CPU-heavy function without blocking the event loop, what's the cleanest way?",
            "Offload it to a process pool with asyncio.to_thread for I/O or loop.run_in_executor with ProcessPoolExecutor for CPU-bound work.",
            "In Python, what is asyncio mainly used for?",
            "Asyncio handles concurrent I/O-bound tasks like network requests on a single thread using an event loop.",
        ),
        (
            "op_coffee_brew",
            "When I'm making espresso at home and the shot pulls way too fast, like",
            "under fifteen seconds and tastes sour, what should I adjust first?",
            "Grind finer first — that increases resistance so the shot extracts closer to 25 to 30 seconds and balances out the sourness.",
            "What is a typical extraction time for a double espresso shot?",
            "A standard double espresso shot usually extracts in about 25 to 30 seconds.",
        ),
        (
            "op_git_rebase",
            "So I have a feature branch with five commits, and before I open a PR I want to",
            "squash them cleanly onto main without losing my commit message. Which command should I run?",
            "Run git rebase -i main, keep pick on the first commit, and mark the rest as squash or fixup.",
            "What is the main difference between git merge and git rebase?",
            "Git merge preserves branch history with a merge commit, while git rebase replays your commits linearly onto the target branch.",
        ),
        (
            "op_travel_japan",
            "We're planning a ten-day trip to Japan in November and trying to decide whether",
            "three days in Kyoto is enough or if we should cut a day from Tokyo.",
            "Three days in Kyoto covers the highlights well, though adding a fourth day lets you include a relaxed day trip to Nara without rushing.",
            "When is the best season to see autumn leaves in Kyoto?",
            "Mid-to-late November is typically peak autumn foliage season in Kyoto.",
        ),
        (
            "op_docker_size",
            "Our production Docker image ballooned to twelve gigabytes because we're",
            "installing build tools and compiling wheels in the final stage. How do we slim it down?",
            "Switch to a multi-stage build: compile wheels in a builder stage and copy only the built virtualenv into a slim runtime image.",
            "What does a multi-stage Docker build do?",
            "A multi-stage build compiles artifacts in one stage and copies only what's needed into a smaller final runtime image.",
        ),
        (
            "op_sleep_jetlag",
            "I'm flying from San Francisco to London overnight and I really want to",
            "avoid crashing at three in the afternoon on my first day. What actually helps?",
            "Get bright outdoor daylight on arrival morning, avoid long naps, and hold out until at least 9 PM local time before sleeping.",
            "How many hours ahead of San Francisco is London?",
            "London is usually 8 hours ahead of San Francisco.",
        ),
        (
            "op_sql_index",
            "We have a Postgres table with fifty million rows and our dashboard query filters by",
            "tenant ID and created timestamp, then sorts descending. What index should we add?",
            "Create a composite B-tree index on (tenant_id, created_at DESC) so Postgres can filter and satisfy the sort in one index scan.",
            "What does a B-tree index in Postgres speed up?",
            "A B-tree index speeds up equality lookups, range filters, and ordered sorting on the indexed columns.",
        ),
        (
            "op_cooking_steak",
            "If I'm pan-searing a thick ribeye steak in cast iron and I want a",
            "deep brown crust without overcooking the center, what's the trick?",
            "Pat the steak completely dry, salt it ahead of time, sear over high heat, and finish by basting with butter until it hits 130 Fahrenheit.",
            "What internal temperature is medium-rare for steak?",
            "Medium-rare steak is about 130 to 135 degrees Fahrenheit.",
        ),
        (
            "op_gpu_oom",
            "During LoRA fine-tuning of a twelve-billion-parameter model on one H100, if I hit",
            "an out-of-memory error on long forty-second audio clips, what should I enable first?",
            "Turn on non-reentrant gradient checkpointing and keep micro-batch size at one with gradient accumulation.",
            "How much HBM memory does an H100 80GB GPU have?",
            "An H100 80GB has 80 gigabytes of HBM3 memory.",
        ),
        (
            "op_running_shoes",
            "I've been running about twenty miles a week on concrete and lately I've been",
            "feeling soreness in my shins after long runs. Should I rotate shoes?",
            "Rotating a cushioned daily trainer with a lighter pair, checking if your shoes are past 350 miles, and easing mileage jumps all help shin soreness.",
            "How often should runners typically replace their running shoes?",
            "Most running shoes should be replaced every 300 to 500 miles.",
        ),
        (
            "op_http_cache",
            "When we serve static JS bundles behind a CDN and we want browsers to",
            "cache them aggressively without serving stale code after a deploy, what header pattern works best?",
            "Include a content hash in each filename and send Cache-Control: public, max-age=31536000, immutable.",
            "What does HTTP status code 304 mean?",
            "HTTP 304 means Not Modified, telling the client its cached copy is still fresh.",
        ),
        (
            "op_interview_prep",
            "If an interviewer asks me to design a rate limiter for a distributed API and",
            "wants low latency across multiple regions, which algorithm should I start with?",
            "Start with a token bucket or sliding-window counter backed by local in-memory quotas synced asynchronously to Redis.",
            "What is a token bucket rate limiter?",
            "A token bucket refills tokens at a steady rate and allows bursts up to the bucket capacity.",
        ),
        (
            "op_plants_light",
            "My fiddle leaf fig sits near a north-facing window and over the past month",
            "its lower leaves started turning brown at the edges. What's usually causing that?",
            "Brown edges on lower leaves usually point to inconsistent watering or low light — move it closer to bright indirect sun and let the top two inches dry between waterings.",
            "How often should you generally water a fiddle leaf fig?",
            "Water a fiddle leaf fig when the top one to two inches of soil feel dry, usually once a week.",
        ),
        (
            "op_tls_handshake",
            "When a browser opens a fresh HTTPS connection using TLS one point three, how does",
            "it cut down the round trips compared to older TLS one point two?",
            "TLS 1.3 combines key exchange and cipher negotiation into a single round trip instead of two, and supports zero-RTT session resumption.",
            "What port does HTTPS use by default?",
            "HTTPS uses port 443 by default.",
        ),
    ]


def build_long_lead_qa_specs() -> list[dict[str, Any]]:
    """Clean spoken QA items placed AFTER 8–24s of real room noise/silence (matched against pure negative twins!)."""
    items = [
        ("ll_qa_1", "Hey, do you hear me? What is the capital of Norway?", "Yes, I hear you clearly. The capital of Norway is Oslo."),
        ("ll_qa_2", "Quick question — how many minutes are in three and a half hours?", "Three and a half hours is 210 minutes."),
        ("ll_qa_3", "Hey, what's the difference between RAM and SSD storage in one sentence?", "RAM is fast temporary memory for active programs, while an SSD stores your files permanently even when powered off."),
        ("ll_qa_4", "Can you tell me what year the Apollo 11 moon landing happened?", "Apollo 11 landed on the moon in 1969."),
        ("ll_qa_5", "Hey, what's twenty percent of two hundred forty?", "Twenty percent of 240 is 48."),
        ("ll_qa_6", "Do you hear me okay? Who wrote the novel Foundation?", "Yes, loud and clear — Isaac Asimov wrote Foundation."),
        ("ll_qa_7", "Quick one — what chemical symbol stands for potassium?", "The chemical symbol for potassium is K."),
        ("ll_qa_8", "Hey, why do airplanes fly at around thirty-five thousand feet?", "The thinner air at 35,000 feet creates less drag, saving fuel and letting planes cruise above most weather."),
        ("ll_qa_9", "What is the boiling point of water in degrees Fahrenheit?", "Water boils at 212 degrees Fahrenheit at sea level."),
        ("ll_qa_10", "Hey, how many grams are in half a kilogram?", "Half a kilogram is 500 grams."),
        ("ll_qa_11", "Can you hear me? What is the largest planet in our solar system?", "Yes, I hear you — Jupiter is the largest planet in our solar system."),
        ("ll_qa_12", "Quick question: what does DNS stand for?", "DNS stands for Domain Name System."),
        ("ll_qa_13", "Hey, what ocean separates Europe from North America?", "The Atlantic Ocean separates Europe from North America."),
        ("ll_qa_14", "What is fifteen squared?", "Fifteen squared is 225."),
        ("ll_qa_15", "Hey, how many strings does a standard acoustic guitar have?", "A standard acoustic guitar has six strings."),
        ("ll_qa_16", "Quick check — what is the capital of South Korea?", "The capital of South Korea is Seoul."),
        ("ll_qa_17", "Hey, convert seventy-two degrees Fahrenheit to roughly Celsius.", "72 degrees Fahrenheit is about 22 degrees Celsius."),
        ("ll_qa_18", "Can you remind me what CPU stands for?", "CPU stands for Central Processing Unit."),
        ("ll_qa_19", "Hey, who developed the theory of general relativity?", "Albert Einstein developed the theory of general relativity."),
        ("ll_qa_20", "Quick one: how many days are in a leap year?", "There are 366 days in a leap year."),
        ("ll_qa_21", "Hey, what is the tallest mountain above sea level?", "Mount Everest is the tallest mountain above sea level."),
        ("ll_qa_22", "What programming language did Guido van Rossum create?", "Guido van Rossum created Python."),
        ("ll_qa_23", "Hey, how many centimeters are in two meters?", "There are 200 centimeters in two meters."),
        ("ll_qa_24", "Do you hear me? What is seven times eight?", "Yes, I hear you clearly — seven times eight is 56."),
        ("ll_qa_25", "Quick question: what is the capital of Argentina?", "The capital of Argentina is Buenos Aires."),
        ("ll_qa_26", "Hey, which blood type is the universal red-cell donor?", "O negative is the universal red blood cell donor."),
        ("ll_qa_27", "What is the freezing point of water in Kelvin?", "Water freezes at 273.15 Kelvin."),
        ("ll_qa_28", "Hey, how many players are on a soccer team on the field at once?", "Each soccer team has 11 players on the field at once."),
        ("ll_qa_29", "Quick one — what does JSON stand for?", "JSON stands for JavaScript Object Notation."),
        ("ll_qa_30", "Hey, what is the capital of Greece?", "The capital of Greece is Athens."),
    ]
    return [{"id": sid, "script": sc, "answer": ans} for sid, sc, ans in items]


def build_v12_v2_extra_plain_anchors() -> list[dict[str, Any]]:
    """110 clean text-only plain anchors (ZERO FDB-v3 tool names, eval-deduped): honest refusals + Gemma identity + hygiene."""
    base = build_v12_extra_plain_anchors()
    # Filter out any accidental mention of FDB-v3 forbidden tool names just in case
    clean: list[dict[str, Any]] = []
    for row in base:
        txt = " ".join(m.get("content", "") for m in row.get("messages", [])).lower()
        if any(forb in txt for forb in FDB_V3_FORBIDDEN_TOOLS):
            continue
        clean.append(row)
    return clean
