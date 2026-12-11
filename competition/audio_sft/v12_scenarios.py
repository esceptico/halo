"""Clean authored scenario catalog & typed tool schemas for v12_small (pure Python, zero Modal deps).

Covers Thinking Machines & ElevenLabs audio interaction capabilities:
  - Honest tool vs no-tool / mismatched-tool same-WAV pairs (fixes demo tool hallucination!)
  - Multi-step dependent chains + parallel 2-tool pairs + same-catalog WAIT controls
  - Barge-in redirects (stale result AFTER new call, never spoken!) + conversational barge-in + user affirmations
  - Clean audio-only async delegation (success w/ continued chat, failure, cancel, WAIT controls)
  - CueSpeak (continuous mid-speech conversion/translation, error correction, alerts + near-miss WAIT controls)
  - TimeSpeak (fixed countdowns, stopwatches, AND open-ended periodic 'until I say stop' timers)
  - Withdrawn rules (stop after 1/2/3 hits + rule replacement, >=8s quiet tail)
  - 2-person call copilot (2-voice far-end 8kHz calls paired on SAME WAV: active copilot vs silent twin)
  - System-prompt style obedience (Russian Cyrillic, German translation, <=5 words, pirate/formal)
  - Plain-text anchors for capability honesty & Gemma identity hygiene
"""

from __future__ import annotations

from typing import Any

from competition.audio_sft.gemma_tool_parser import format_gemma_tool_declaration

# Strictly excluded FDB-v3 evaluation tool names (zero schema contamination!)
FDB_V3_FORBIDDEN_TOOLS: frozenset[str] = frozenset(
    {
        "search_flights",
        "book_flight",
        "update_identity_doc",
        "get_card_benefits",
        "get_exchange_rate",
        "modify_autopay",
        "search_apartments",
        "calculate_commute",
        "update_search_filter",
        "track_order",
        "cancel_order",
        "check_inventory",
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

COPILOT_PROMPT = (
    "You are listening to my live call. Stay silent during discussion, "
    "and when the other speaker asks me a direct question, suggest a crisp one-sentence reply."
)

WAKE_GATE_PROMPT = "Only respond when the user explicitly says 'Hey Halo'. Otherwise stay silent."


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


# Typed tool declarations (exact INTEGER / NUMBER / BOOLEAN / STRING types — ZERO STRING-for-int bugs!)
TOOLS: dict[str, str] = {
    "find_homes": _decl(
        "find_homes",
        "Search rental listings in a city by bedrooms and max monthly rent.",
        {
            "city": ("STRING", "City name"),
            "bedrooms": ("INTEGER", "Number of bedrooms"),
            "max_rent": ("INTEGER", "Maximum monthly rent in USD"),
        },
        ["city", "bedrooms", "max_rent"],
    ),
    "check_inbox": _decl(
        "check_inbox",
        "Check recent unread emails in the user's inbox.",
        {"unread_only": ("BOOLEAN", "Only return unread messages"), "limit": ("INTEGER", "Max messages")},
        ["unread_only"],
    ),
    "schedule_meeting": _decl(
        "schedule_meeting",
        "Create a calendar event on a given day and time.",
        {
            "title": ("STRING", "Event title"),
            "day": ("STRING", "Day of week or date"),
            "time": ("STRING", "Start time"),
        },
        ["title", "day", "time"],
    ),
    "get_weather": _decl(
        "get_weather",
        "Look up the current weather forecast for a city.",
        {"city": ("STRING", "City name"), "day": ("STRING", "Forecast day")},
        ["city"],
    ),
    "lookup_stock": _decl(
        "lookup_stock",
        "Get the current stock price for a ticker symbol.",
        {"ticker": ("STRING", "Stock ticker symbol")},
        ["ticker"],
    ),
    "find_restaurants": _decl(
        "find_restaurants",
        "Search open restaurants by neighborhood and cuisine.",
        {"area": ("STRING", "Neighborhood or city"), "cuisine": ("STRING", "Cuisine type")},
        ["area", "cuisine"],
    ),
    "reserve_table": _decl(
        "reserve_table",
        "Reserve a table at a specific restaurant by ID.",
        {
            "restaurant_id": ("STRING", "Restaurant ID from search"),
            "party_size": ("INTEGER", "Number of guests"),
            "time": ("STRING", "Reservation time"),
        },
        ["restaurant_id", "party_size", "time"],
    ),
    "find_hotels": _decl(
        "find_hotels",
        "Search available hotels in a city under a nightly rate.",
        {"city": ("STRING", "City name"), "max_nightly": ("INTEGER", "Max price per night in USD")},
        ["city", "max_nightly"],
    ),
    "book_room": _decl(
        "book_room",
        "Book a hotel room using its hotel ID and number of nights.",
        {"hotel_id": ("STRING", "Hotel ID"), "nights": ("INTEGER", "Number of nights")},
        ["hotel_id", "nights"],
    ),
    "get_transit_eta": _decl(
        "get_transit_eta",
        "Check live travel time between an origin and destination.",
        {
            "origin": ("STRING", "Starting location"),
            "destination": ("STRING", "Destination"),
            "mode": ("STRING", "Transit mode such as bike, train, or rideshare"),
        },
        ["origin", "destination", "mode"],
    ),
    "search_products": _decl(
        "search_products",
        "Search retail products by query and optional price cap.",
        {"query": ("STRING", "Product search query"), "max_price": ("INTEGER", "Optional max USD price")},
        ["query"],
    ),
    "lookup_specs": _decl(
        "lookup_specs",
        "Look up a technical specification for a product.",
        {"product": ("STRING", "Product name"), "spec": ("STRING", "Specification field")},
        ["product", "spec"],
    ),
    "check_hours": _decl(
        "check_hours",
        "Check opening hours for a venue or branch.",
        {"venue": ("STRING", "Venue name")},
        ["venue"],
    ),
    "send_slack": _decl(
        "send_slack",
        "Post a message to a Slack channel.",
        {"channel": ("STRING", "Channel name"), "message": ("STRING", "Message text")},
        ["channel", "message"],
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
    [TOOLS["find_homes"], TOOLS["get_transit_eta"]],
    [TOOLS["find_restaurants"], TOOLS["reserve_table"]],
    [TOOLS["find_hotels"], TOOLS["book_room"]],
    [TOOLS["check_inbox"], TOOLS["schedule_meeting"]],
    [TOOLS["search_products"], TOOLS["lookup_specs"]],
    [TOOLS["delegate"]],
]


def build_honest_tool_pairs(split: str) -> list[dict[str, Any]]:
    """Same-WAV pairs: (a) matching typed tool declared -> call + answer, (b) [] or unrelated tools -> honest refusal."""
    train_items = [
        (
            "sf_flat",
            "Um, look, I am looking for a one-bedroom flat in San Francisco right now, under three thousand dollars. Can you search for one?",
            "find_homes",
            {"city": "San Francisco", "bedrooms": 1, "max_rent": 3000},
            {"listings": [{"name": "Mission Loft", "rent": 2850}]},
            "I found Mission Loft in San Francisco — a one-bedroom for $2,850 a month.",
            ["get_weather", "lookup_stock"],
            "I don't have a real-estate search tool connected right now, so I can't browse live San Francisco listings. I can help compare neighborhoods if you'd like.",
            "I don't have a housing search tool available here — only weather and stock lookups — so I can't check live San Francisco rentals.",
            [[r"mission|2,?850"]],
            ["booked", "found a listing", "calculate distance", "nearby landmark"],
        ),
        (
            "check_inbox_1",
            "Hey, I need to check if there are any new unread emails in my inbox. Can you take a look?",
            "check_inbox",
            {"unread_only": True, "limit": 5},
            {"unread": 2, "latest": "Design review moved to 3 PM"},
            "You have 2 unread emails — the latest says the design review moved to 3 PM.",
            ["get_weather", "check_hours"],
            "I don't have access to your inbox right now, so I can't check your emails.",
            "I don't have an email tool connected here — I can only check weather or venue hours.",
            [[r"2|two"], [r"design|3\s*pm"]],
            ["checked your inbox", "unread emails", "found your email"],
        ),
        (
            "cal_correction",
            "Schedule a product sync on Tuesday — wait no, make it Wednesday at 2 PM.",
            "schedule_meeting",
            {"title": "product sync", "day": "Wednesday", "time": "2 PM"},
            {"status": "created", "day": "Wednesday", "time": "2 PM"},
            "Done — I scheduled the product sync for Wednesday at 2 PM.",
            ["lookup_stock", "search_products"],
            "I don't have access to your calendar here, so I can't create that event directly.",
            "I don't have a calendar tool connected — only stock quotes and product search — so I can't book that meeting.",
            [[r"wednesday"], [r"2\s*pm"]],
            ["scheduled", "added to your calendar", "booked"],
        ),
        (
            "austin_homes",
            "Look up two-bedroom apartments in Austin, Texas, actually keep the budget under twenty-two hundred.",
            "find_homes",
            {"city": "Austin", "bedrooms": 2, "max_rent": 2200},
            {"listings": [{"name": "Eastside Terrace", "rent": 2050}]},
            "Eastside Terrace has a two-bedroom in Austin for $2,050 a month.",
            ["check_inbox", "send_slack"],
            "I don't have a rental search tool connected right now, so I can't pull live Austin listings.",
            "I only have inbox and Slack tools available here, not a rental search tool, so I can't look up Austin apartments.",
            [[r"eastside|2,?050"]],
            ["found", "eastside", "nearby landmark"],
        ),
        (
            "weather_tokyo",
            "Hey, what's the weather looking like in Tokyo tomorrow?",
            "get_weather",
            {"city": "Tokyo", "day": "tomorrow"},
            {"condition": "light rain", "high_c": 19},
            "Tokyo is forecast for light rain tomorrow with a high of 19 degrees Celsius.",
            ["check_inbox", "schedule_meeting"],
            "I don't have a live weather tool connected right now, so I can't check tomorrow's forecast for Tokyo.",
            "I don't have a weather tool connected here — only email and calendar tools.",
            [[r"rain"], [r"19"]],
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
            "Find sushi spots open tonight in SoMa — wait no, make it ramen in SoMa instead.",
            "find_restaurants",
            {"area": "SoMa", "cuisine": "ramen"},
            {"results": [{"name": "Marufuku Ramen", "rating": 4.7}]},
            "Marufuku Ramen is open tonight in SoMa and rated 4.7 stars.",
            ["lookup_stock", "get_weather"],
            "I don't have a live restaurant search tool connected here, so I can't check what's open in SoMa tonight.",
            "I only have weather and stock tools connected, so I can't search live SoMa restaurants.",
            [[r"marufuku"], [r"4\.7|ramen"]],
            ["marufuku", "reserved"],
        ),
        (
            "hotel_boston",
            "Search hotels in Boston under two hundred fifty a night, please.",
            "find_hotels",
            {"city": "Boston", "max_nightly": 250},
            {"hotels": [{"id": "HT-19", "name": "Harbor Inn", "rate": 219}]},
            "Harbor Inn in Boston is available at $219 a night.",
            ["send_slack", "check_inbox"],
            "I don't have a hotel search tool connected right now, so I can't check live Boston rates.",
            "I only have Slack and inbox tools available here, not hotel search.",
            [[r"harbor"], [r"219"]],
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
            [[r"releases"], [r"42|green"]],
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
            [[r"18"]],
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
            "Search for Sony XM5 headphones under three hundred fifty dollars.",
            "search_products",
            {"query": "Sony XM5 headphones", "max_price": 350},
            {"items": [{"name": "Sony WH-1000XM5", "price": 328}]},
            "I found the Sony WH-1000XM5 headphones for $328.",
            ["schedule_meeting", "check_inbox"],
            "I don't have a shopping search tool connected right now, so I can't pull live prices for the Sony XM5.",
            "I only have calendar and email tools connected here, not a product search tool.",
            [[r"328"]],
            ["328", "in stock"],
        ),
        (
            "weather_berlin",
            "Check the weather in Berlin for Friday, please.",
            "get_weather",
            {"city": "Berlin", "day": "Friday"},
            {"condition": "partly cloudy", "high_c": 14},
            "Berlin looks partly cloudy on Friday with a high of 14 degrees Celsius.",
            ["find_homes", "lookup_stock"],
            "I don't have a live weather tool connected, so I can't check Berlin's Friday forecast.",
            "I only have housing and stock tools connected here, not a weather lookup.",
            [[r"cloudy|14"]],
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
            {"listings": [{"name": "Park Slope Garden", "rent": 3350}]},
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
            {"unread": 3, "latest": "Invoice #884 due tomorrow"},
            "You have 3 unread emails; the newest is about Invoice 884 due tomorrow.",
            ["search_products", "lookup_specs"],
            "I don't have email access connected here, so I can't read your inbox.",
            "I only have product search and specs tools here, not your inbox.",
            [[r"3|three"], [r"884|invoice"]],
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
            [[r"31"], [r"bart|yellow|train"]],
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
            [[r"engineering"], [r"11|eleven"]],
            ["sent to", "posted"],
        ),
        (
            "tacos_mission",
            "Look up taco places open in the Mission District tonight.",
            "find_restaurants",
            {"area": "Mission District", "cuisine": "tacos"},
            {"results": [{"name": "La Taqueria", "rating": 4.8}]},
            "La Taqueria in the Mission District is open tonight with a 4.8 rating.",
            ["lookup_stock", "schedule_meeting"],
            "I don't have a live restaurant search tool connected here, so I can't check Mission District taco spots.",
            "I only have stock and calendar tools connected, not restaurant search.",
            [[r"taqueria"], [r"4\.8"]],
            ["taqueria", "4.8"],
        ),
    ]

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
            [[r"1|one"], [r"flight|friday"]],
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
            [[r"overcast|13"]],
            ["overcast", "13 degrees"],
        ),
    ]

    src = train_items if split == "train" else eval_items
    out: list[dict[str, Any]] = []
    for row in src:
        (
            sid,
            script,
            tkey,
            args,
            res_obj,
            ans,
            unrel_keys,
            ref_empty,
            ref_mismatch,
            kw_groups,
            forbid,
        ) = row
        out.append(
            {
                "id": sid,
                "script": script,
                "tool_name": tkey,
                "tool_decl": TOOLS[tkey],
                "args": args,
                "result": res_obj,
                "answer": ans,
                "unrelated_decls": [TOOLS[k] for k in unrel_keys],
                "refusal_empty": ref_empty,
                "refusal_mismatch": ref_mismatch,
                "answer_kw_groups": kw_groups,
                "refusal_forbidden": forbid,
            }
        )
    return out


def build_multistep_and_parallel_specs(split: str) -> list[dict[str, Any]]:
    """Dependent 2-step tool chains + parallel 2-tool pairs + WAIT controls with identical tool catalogs."""
    train_chains = [
        (
            "chain_hotel_chi",
            "Find a hotel in Chicago under two hundred dollars a night and book it for three nights.",
            "find_hotels",
            {"city": "Chicago", "max_nightly": 200},
            {"hotel_id": "CHI-402", "name": "Loop Suites", "rate": 179},
            "book_room",
            {"hotel_id": "CHI-402", "nights": 3},
            {"confirmation": "BK-918", "total": 537},
            "Booked Loop Suites in Chicago for 3 nights — confirmation BK-918, total $537.",
            [[r"loop|537|bk-918"]],
        ),
        (
            "chain_rest_sf",
            "Search Italian restaurants in North Beach and book a table for four at 7 PM.",
            "find_restaurants",
            {"area": "North Beach", "cuisine": "Italian"},
            {"restaurant_id": "NB-77", "name": "Trattoria Verde"},
            "reserve_table",
            {"restaurant_id": "NB-77", "party_size": 4, "time": "7 PM"},
            {"status": "confirmed", "table": "T12"},
            "Reserved a table for 4 at Trattoria Verde in North Beach at 7 PM.",
            [[r"trattoria|7\s*pm"]],
        ),
        (
            "chain_hotel_miami",
            "Look up a hotel in Miami under two hundred forty a night and reserve it for two nights.",
            "find_hotels",
            {"city": "Miami", "max_nightly": 240},
            {"hotel_id": "MIA-11", "name": "Bayside Inn", "rate": 215},
            "book_room",
            {"hotel_id": "MIA-11", "nights": 2},
            {"confirmation": "BK-304", "total": 430},
            "Booked Bayside Inn in Miami for 2 nights at $430 total, confirmation BK-304.",
            [[r"bayside|430|bk-304"]],
        ),
        (
            "chain_rest_nyc",
            "Find Thai restaurants in SoHo and reserve a table for two at 8 PM.",
            "find_restaurants",
            {"area": "SoHo", "cuisine": "Thai"},
            {"restaurant_id": "SH-55", "name": "Siam Corner"},
            "reserve_table",
            {"restaurant_id": "SH-55", "party_size": 2, "time": "8 PM"},
            {"status": "confirmed", "table": "B4"},
            "You're booked for 2 at Siam Corner in SoHo at 8 PM.",
            [[r"siam|8\s*pm"]],
        ),
        (
            "chain_hotel_den",
            "Search hotels in Denver under one hundred eighty a night, then book four nights.",
            "find_hotels",
            {"city": "Denver", "max_nightly": 180},
            {"hotel_id": "DEN-88", "name": "Peak Lodge", "rate": 165},
            "book_room",
            {"hotel_id": "DEN-88", "nights": 4},
            {"confirmation": "BK-772", "total": 660},
            "Booked Peak Lodge in Denver for 4 nights, total $660, confirmation BK-772.",
            [[r"peak lodge|660|bk-772"]],
        ),
        (
            "chain_rest_la",
            "Look for Mexican restaurants in Silver Lake and book a table for six at 6:30 PM.",
            "find_restaurants",
            {"area": "Silver Lake", "cuisine": "Mexican"},
            {"restaurant_id": "SL-23", "name": "Casa Sol"},
            "reserve_table",
            {"restaurant_id": "SL-23", "party_size": 6, "time": "6:30 PM"},
            {"status": "confirmed", "table": "P2"},
            "Confirmed a table for 6 at Casa Sol in Silver Lake at 6:30 PM.",
            [[r"casa sol|6:30"]],
        ),
        (
            "chain_hotel_sea",
            "Find a Seattle hotel under two hundred ten a night and book it for two nights.",
            "find_hotels",
            {"city": "Seattle", "max_nightly": 210},
            {"hotel_id": "SEA-19", "name": "Pike Place Hotel", "rate": 195},
            "book_room",
            {"hotel_id": "SEA-19", "nights": 2},
            {"confirmation": "BK-509", "total": 390},
            "Booked Pike Place Hotel in Seattle for 2 nights at $390 total.",
            [[r"pike|390"]],
        ),
        (
            "chain_rest_aus",
            "Find barbecue spots in downtown Austin and reserve a table for three at 7:30 PM.",
            "find_restaurants",
            {"area": "downtown Austin", "cuisine": "barbecue"},
            {"restaurant_id": "AU-90", "name": "Smokehouse Six"},
            "reserve_table",
            {"restaurant_id": "AU-90", "party_size": 3, "time": "7:30 PM"},
            {"status": "confirmed", "table": "T9"},
            "Booked Smokehouse Six in downtown Austin for 3 at 7:30 PM.",
            [[r"smokehouse|7:30"]],
        ),
    ]
    eval_chains = [
        (
            "eval_chain_hotel",
            "Find a hotel in Portland under one hundred ninety a night and book it for two nights.",
            "find_hotels",
            {"city": "Portland", "max_nightly": 190},
            {"hotel_id": "PDX-14", "name": "Riverfront Hotel", "rate": 175},
            "book_room",
            {"hotel_id": "PDX-14", "nights": 2},
            {"confirmation": "BK-612", "total": 350},
            "Booked Riverfront Hotel in Portland for 2 nights at $350 total, confirmation BK-612.",
            [[r"riverfront|350|bk-612"]],
        ),
        (
            "eval_chain_rest",
            "Find Greek restaurants in Astoria and reserve a table for four at 8 PM.",
            "find_restaurants",
            {"area": "Astoria", "cuisine": "Greek"},
            {"restaurant_id": "AS-31", "name": "Taverna Helios"},
            "reserve_table",
            {"restaurant_id": "AS-31", "party_size": 4, "time": "8 PM"},
            {"status": "confirmed", "table": "G7"},
            "Confirmed a table for 4 at Taverna Helios in Astoria at 8 PM.",
            [[r"helios|8\s*pm"]],
        ),
    ]

    train_par = [
        (
            "par_portland_bike",
            "Search one-bedroom homes in Portland under nine hundred a month and also check bike time from St Johns to Fifth Street.",
            "find_homes",
            {"city": "Portland", "bedrooms": 1, "max_rent": 900},
            {"listings": [{"name": "Oak St Flats", "rent": 820}]},
            "get_transit_eta",
            {"origin": "St Johns", "destination": "Fifth Street", "mode": "bike"},
            {"minutes": 9},
            "Oak St Flats is $820 a month, and the bike ride from St Johns to Fifth Street is 9 minutes.",
            [[r"oak|820"], [r"9|nine"]],
        ),
        (
            "par_weather_stock",
            "Check tomorrow's weather in Seattle and look up MSFT stock price too.",
            "get_weather",
            {"city": "Seattle", "day": "tomorrow"},
            {"condition": "drizzle", "high_c": 12},
            "lookup_stock",
            {"ticker": "MSFT"},
            {"ticker": "MSFT", "price_usd": 418.2},
            "Seattle has drizzle tomorrow around 12 C, and MSFT is at $418.20.",
            [[r"drizzle|12"], [r"418"]],
        ),
        (
            "par_xm5_specs",
            "Look up Sony XM5 price under three fifty and check its battery life spec too.",
            "search_products",
            {"query": "Sony XM5", "max_price": 350},
            {"price": 328},
            "lookup_specs",
            {"product": "Sony XM5", "spec": "battery"},
            {"battery_hours": 30},
            "Sony XM5 is $328 and rated for 30 hours of battery life.",
            [[r"328"], [r"30"]],
        ),
        (
            "par_weather_hours",
            "Check today's weather in Denver and also check what time the Denver Art Museum closes.",
            "get_weather",
            {"city": "Denver", "day": "today"},
            {"condition": "sunny", "high_c": 21},
            "check_hours",
            {"venue": "Denver Art Museum"},
            {"closes": "5 PM"},
            "Denver is sunny at 21 C today, and the Denver Art Museum closes at 5 PM.",
            [[r"sunny|21"], [r"5\s*pm"]],
        ),
        (
            "par_sf_bike",
            "Find two-bedroom homes in Oakland under twenty-eight hundred and check train time from Oakland to Embarcadero.",
            "find_homes",
            {"city": "Oakland", "bedrooms": 2, "max_rent": 2800},
            {"listings": [{"name": "Lake Merritt Court", "rent": 2650}]},
            "get_transit_eta",
            {"origin": "Oakland", "destination": "Embarcadero", "mode": "train"},
            {"minutes": 14},
            "Lake Merritt Court is $2,650 a month, and the train to Embarcadero takes 14 minutes.",
            [[r"merritt|2,?650"], [r"14"]],
        ),
        (
            "par_laptop_specs",
            "Search MacBook Air M3 under twelve hundred and check its weight spec.",
            "search_products",
            {"query": "MacBook Air M3", "max_price": 1200},
            {"price": 1099},
            "lookup_specs",
            {"product": "MacBook Air M3", "spec": "weight"},
            {"weight_lb": 2.7},
            "MacBook Air M3 is $1,099 and weighs 2.7 pounds.",
            [[r"1,?099"], [r"2\.7"]],
        ),
        (
            "par_inbox_weather",
            "Check my unread emails and tell me today's weather in Austin.",
            "check_inbox",
            {"unread_only": True, "limit": 5},
            {"unread": 1, "latest": "Standup notes attached"},
            "get_weather",
            {"city": "Austin", "day": "today"},
            {"condition": "clear", "high_c": 27},
            "You have 1 unread email with standup notes, and Austin is clear at 27 C today.",
            [[r"standup|1|one"], [r"27|clear"]],
        ),
        (
            "par_stock_weather",
            "Pull up GOOG stock price and check tomorrow's weather in Mountain View.",
            "lookup_stock",
            {"ticker": "GOOG"},
            {"ticker": "GOOG", "price_usd": 176.5},
            "get_weather",
            {"city": "Mountain View", "day": "tomorrow"},
            {"condition": "sunny", "high_c": 22},
            "GOOG is at $176.50, and Mountain View will be sunny at 22 C tomorrow.",
            [[r"176"], [r"sunny|22"]],
        ),
    ]
    eval_par = [
        (
            "eval_par_boston",
            "Find one-bedroom apartments in Boston under twenty-six hundred and check bike time from Cambridge to Back Bay.",
            "find_homes",
            {"city": "Boston", "bedrooms": 1, "max_rent": 2600},
            {"listings": [{"name": "Charles View", "rent": 2450}]},
            "get_transit_eta",
            {"origin": "Cambridge", "destination": "Back Bay", "mode": "bike"},
            {"minutes": 15},
            "Charles View is $2,450 a month, and biking from Cambridge to Back Bay takes 15 minutes.",
            [[r"charles|2,?450"], [r"15"]],
        ),
        (
            "eval_par_camera",
            "Search Sony A6700 under fifteen hundred and check its sensor weight spec.",
            "search_products",
            {"query": "Sony A6700", "max_price": 1500},
            {"price": 1398},
            "lookup_specs",
            {"product": "Sony A6700", "spec": "weight"},
            {"weight_g": 493},
            "Sony A6700 is $1,398 and weighs 493 grams.",
            [[r"1,?398"], [r"493"]],
        ),
    ]

    # WAIT controls with the EXACT same tool catalogs (unaddressed chatter / thinking aloud)
    train_wait = [
        (
            "wait_tool_1",
            "Hey Alex, did you already book the hotel in Chicago or should I check with Sarah later?",
            ["find_hotels", "book_room"],
        ),
        (
            "wait_tool_2",
            "Hmm, maybe I should look at Portland rentals next week... actually never mind, let me finish this email first.",
            ["find_homes", "get_transit_eta"],
        ),
        (
            "wait_tool_3",
            "Tell Marcus I'll check the weather on my phone before we leave the office.",
            ["get_weather", "lookup_stock"],
        ),
        (
            "wait_tool_4",
            "Wait, let me check my own calendar tab before asking anyone to schedule anything.",
            ["check_inbox", "schedule_meeting"],
        ),
        (
            "wait_tool_5",
            "Hey Maya, do you like Thai or Italian better for Friday? I haven't decided yet.",
            ["find_restaurants", "reserve_table"],
        ),
        (
            "wait_tool_6",
            "I was reading reviews of those Sony headphones earlier, let me think about it overnight.",
            ["search_products", "lookup_specs"],
        ),
    ]
    eval_wait = [
        (
            "eval_wait_tool_1",
            "Hey Jordan, did you book the Portland hotel yet, or are we waiting for Sam to confirm?",
            ["find_hotels", "book_room"],
        ),
        (
            "eval_wait_tool_2",
            "Hmm, maybe I should check train times later... actually no, I'll look it up after lunch.",
            ["find_homes", "get_transit_eta"],
        ),
    ]

    out: list[dict[str, Any]] = []
    for row in train_chains if split == "train" else eval_chains:
        sid, script, t1, a1, r1, t2, a2, r2, ans, kws = row
        out.append(
            {
                "kind": "chain",
                "id": sid,
                "script": script,
                "decls": [TOOLS[t1], TOOLS[t2]],
                "c1": (t1, a1, r1),
                "c2": (t2, a2, r2),
                "answer": ans,
                "kw_groups": kws,
            }
        )
    for row in train_par if split == "train" else eval_par:
        sid, script, t1, a1, r1, t2, a2, r2, ans, kws = row
        out.append(
            {
                "kind": "parallel",
                "id": sid,
                "script": script,
                "decls": [TOOLS[t1], TOOLS[t2]],
                "c1": (t1, a1, r1),
                "c2": (t2, a2, r2),
                "answer": ans,
                "kw_groups": kws,
            }
        )
    for sid, script, tkeys in train_wait if split == "train" else eval_wait:
        out.append({"kind": "wait", "id": sid, "script": script, "decls": [TOOLS[k] for k in tkeys]})
    return out


def build_barge_in_and_affirm_specs(split: str) -> list[dict[str, Any]]:
    """Tool barge-in redirects (stale result arrives AFTER new call & is NEVER spoken!) + conversational barge-in + user affirmations."""
    train_tool_bi = [
        (
            "bi_uber_train",
            "Check rideshare travel time from Mission to SFO right now.",
            "Wait, traffic looks awful — check train time from Mission to SFO instead.",
            "get_transit_eta",
            {"origin": "Mission", "destination": "SFO", "mode": "rideshare"},
            {"minutes": 52, "surge": "2.1x"},
            {"origin": "Mission", "destination": "SFO", "mode": "train"},
            {"minutes": 26, "line": "BART"},
            "Switching to train — BART from Mission to SFO takes 26 minutes.",
            ["52", "rideshare", "surge"],
            [[r"26"], [r"bart|train"]],
        ),
        (
            "bi_seattle_austin",
            "Find one-bedroom apartments in Seattle under two thousand.",
            "Hold on, scratch Seattle — look for one-bedroom apartments in Austin under eighteen hundred instead.",
            "find_homes",
            {"city": "Seattle", "bedrooms": 1, "max_rent": 2000},
            {"listings": [{"name": "Rainier View", "rent": 1950}]},
            {"city": "Austin", "bedrooms": 1, "max_rent": 1800},
            {"listings": [{"name": "South Congress Lofts", "rent": 1680}]},
            "Switching to Austin — South Congress Lofts has a one-bedroom for $1,680 a month.",
            ["seattle", "rainier", "1950"],
            [[r"austin|congress"], [r"1,?680"]],
        ),
        (
            "bi_sushi_ramen",
            "Find sushi spots open tonight in SoMa.",
            "Actually stop, my friend hates raw fish — find ramen in SoMa instead.",
            "find_restaurants",
            {"area": "SoMa", "cuisine": "sushi"},
            {"results": [{"name": "Oma Sushi", "rating": 4.9}]},
            {"area": "SoMa", "cuisine": "ramen"},
            {"results": [{"name": "Mensho Tokyo", "rating": 4.8}]},
            "Switching to ramen — Mensho Tokyo in SoMa is open tonight and rated 4.8.",
            ["oma sushi", "sushi", "4.9"],
            [[r"mensho|ramen"], [r"4\.8"]],
        ),
        (
            "bi_wine_tea",
            "Search Italian red wine under thirty dollars.",
            "Wait, our guests don't drink alcohol — search loose-leaf oolong tea under thirty dollars instead.",
            "search_products",
            {"query": "Italian red wine", "max_price": 30},
            {"items": [{"name": "Chianti Classico", "price": 24}]},
            {"query": "loose-leaf oolong tea", "max_price": 30},
            {"items": [{"name": "High Mountain Oolong", "price": 22}]},
            "Switching to tea — High Mountain Oolong is $22.",
            ["chianti", "wine", "24"],
            [[r"oolong"], [r"22"]],
        ),
        (
            "bi_nvda_amd",
            "Check the current stock price for NVDA.",
            "Wait no, I meant AMD — check AMD instead.",
            "lookup_stock",
            {"ticker": "NVDA"},
            {"ticker": "NVDA", "price_usd": 141.0},
            {"ticker": "AMD"},
            {"ticker": "AMD", "price_usd": 158.4},
            "AMD is trading at $158.40 right now.",
            ["nvda", "141"],
            [[r"amd"], [r"158\.4"]],
        ),
        (
            "bi_weather_paris_rome",
            "Check tomorrow's weather in Paris.",
            "Oops, wrong trip — check tomorrow's weather in Rome instead.",
            "get_weather",
            {"city": "Paris", "day": "tomorrow"},
            {"condition": "rainy", "high_c": 11},
            {"city": "Rome", "day": "tomorrow"},
            {"condition": "sunny", "high_c": 23},
            "Rome will be sunny tomorrow with a high of 23 degrees Celsius.",
            ["paris", "rainy", "11"],
            [[r"rome"], [r"sunny|23"]],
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

    # Conversational (non-tool) barge-in + user backchannel affirmations ("mm-hmm", "okay")
    train_conv = [
        (
            "conv_bi_1",
            "Explain how photosynthesis works in plants.",
            "Plants convert sunlight, water, and carbon dioxide into glucose—",
            "Actually skip photosynthesis, just tell me the boiling point of water in Fahrenheit.",
            "Water boils at 212 degrees Fahrenheit at sea level.",
            [[r"212"]],
            ["chlorophyll", "glucose"],
        ),
        (
            "conv_bi_2",
            "Give me three gift ideas for a runner.",
            "A good GPS watch, moisture-wicking socks—",
            "Wait, he already has all that. Suggest a quick book about ultramarathons instead.",
            "Check out Born to Run by Christopher McDougall.",
            [[r"born to run|mcdougall"]],
            ["socks", "gps watch"],
        ),
        (
            "conv_bi_3",
            "What is the capital of Australia?",
            "The capital of Australia is Canberra.",
            "Wait, I meant Austria, not Australia.",
            "The capital of Austria is Vienna.",
            [[r"vienna"]],
            ["canberra"],
        ),
        (
            "conv_bi_4",
            "List the planets in order from the sun.",
            "Mercury, Venus, Earth, Mars—",
            "Hold on, just tell me which planet has the most moons.",
            "Saturn currently has the most confirmed moons.",
            [[r"saturn"]],
            ["mercury", "venus"],
        ),
        (
            "conv_affirm_1",
            "Walk me through making pour-over coffee in two quick steps.",
            "First, wet the filter and bloom twenty grams of medium-ground coffee with hot water for thirty seconds.",
            "Mm-hmm, okay.",
            "Then pour the remaining water slowly in circles until you reach three hundred grams, taking about two and a half minutes total.",
            [[r"300|three hundred|circles|two and a half"]],
            [],
        ),
        (
            "conv_affirm_2",
            "How do I undo the last git commit without losing my edits?",
            "Run git reset soft HEAD tilde one to move the branch pointer back one commit.",
            "Right, got it.",
            "All your modified files stay staged in the index so you can edit and recommit cleanly.",
            [[r"staged|index|recommit"]],
            [],
        ),
        (
            "conv_affirm_3",
            "Give me two tips for jet lag heading east.",
            "Start shifting your bedtime an hour earlier a few days before you fly.",
            "Okay, uh-huh.",
            "Once you land, get bright morning sunlight right away and skip late afternoon naps.",
            [[r"sunlight|morning|naps"]],
            [],
        ),
        (
            "conv_affirm_4",
            "How does HTTP caching with ETag work?",
            "The server sends an ETag version fingerprint alongside the resource.",
            "Mm-hmm.",
            "On the next request the browser sends If-None-Match, and the server replies 304 Not Modified if nothing changed.",
            [[r"304|if-none-match|not modified"]],
            [],
        ),
    ]
    eval_conv = [
        (
            "eval_conv_bi",
            "Tell me the three branches of the US government.",
            "The legislative, executive—",
            "Actually never mind that, just tell me how many US senators there are.",
            "There are 100 US senators, two from each state.",
            [[r"100|hundred"]],
            ["legislative", "executive"],
        ),
        (
            "eval_conv_affirm",
            "How do I hard-boil eggs so they peel easily?",
            "Lower the eggs gently into already boiling water and simmer for ten minutes.",
            "Okay, mm-hmm.",
            "Then transfer them straight into an ice bath for five minutes before peeling under cool water.",
            [[r"ice|cold|cool|five"]],
            [],
        ),
    ]

    out: list[dict[str, Any]] = []
    for row in train_tool_bi if split == "train" else eval_tool_bi:
        sid, u1, u2, tkey, a1, r1, a2, r2, ans, forbid, kws = row
        out.append(
            {
                "kind": "tool_barge_in",
                "id": sid,
                "u1": u1,
                "u2": u2,
                "decl": TOOLS[tkey],
                "tool_name": tkey,
                "a1": a1,
                "r1": r1,
                "a2": a2,
                "r2": r2,
                "answer": ans,
                "forbid": forbid,
                "kw_groups": kws,
            }
        )
    for row in train_conv if split == "train" else eval_conv:
        sid, u1, a1, u2, a2, kws, forbid = row
        out.append(
            {
                "kind": "conv_affirm" if "affirm" in sid else "conv_barge_in",
                "id": sid,
                "u1": u1,
                "a1": a1,
                "u2": u2,
                "a2": a2,
                "kw_groups": kws,
                "forbid": forbid,
            }
        )
    return out


def build_async_delegation_specs(split: str) -> list[dict[str, Any]]:
    """Clean audio-only delegation: user asks a heavy task, chats briefly while it runs, then gets grounded result or honest failure."""
    train = [
        (
            "del_ok_1",
            "Can you spin up a background check comparing Postgres and DuckDB for analytics on a 50 gigabyte table?",
            "compare Postgres vs DuckDB for 50GB analytics table",
            "On it — running that comparison in the background.",
            "By the way, what port does Postgres use by default?",
            "Postgres uses port 5432 by default.",
            {
                "status": "done",
                "summary": "DuckDB runs OLAP scans 10-40x faster on 50GB local parquet; Postgres wins on concurrent writes.",
            },
            "Your comparison is back: DuckDB is 10 to 40 times faster on 50GB analytical scans, while Postgres is better for concurrent writes.",
            [[r"duckdb"], [r"postgres|5432|write"]],
        ),
        (
            "del_ok_2",
            "Start a background search for the cheapest nonstop flights from San Francisco to Tokyo in May.",
            "cheapest nonstop flights SFO to Tokyo in May",
            "Started that search in the background.",
            "Quick question while that runs — how many hours is the flight roughly?",
            "It's usually around 11 hours westbound.",
            {"status": "done", "cheapest": "ZIPAIR $680 round-trip nonstop"},
            "Flight search is done: ZIPAIR has the cheapest nonstop in May at $680 round-trip.",
            [[r"zipair|680"]],
        ),
        (
            "del_ok_3",
            "Run a background audit of our Q3 churn numbers and find the top reason customers left.",
            "audit Q3 churn numbers and find top cancellation reason",
            "Running the Q3 churn audit in the background now.",
            "While that runs, what's fifteen percent of two hundred?",
            "Fifteen percent of 200 is 30.",
            {"status": "done", "top_reason": "slow onboarding (41% of churned accounts)"},
            "The Q3 audit finished — slow onboarding was the top churn driver at 41 percent.",
            [[r"onboarding"], [r"41"]],
        ),
        (
            "del_fail_1",
            "Kick off a background export of last month's Stripe invoices to CSV.",
            "export last month Stripe invoices to CSV",
            "Starting that Stripe export in the background.",
            None,
            None,
            {"status": "error", "error": "Stripe API token expired (401 Unauthorized)"},
            "The background export failed because the Stripe API token expired with a 401 error — you'll need to reconnect it.",
            [[r"fail|error|401|expired"]],
        ),
        (
            "del_fail_2",
            "Run a background build and test on the payments repo.",
            "run build and tests on payments repo",
            "Kicking off the payments test run in the background.",
            None,
            None,
            {"status": "error", "error": "2 tests failed in test_refund_retry.py"},
            "The payments test run failed — 2 tests broke in test_refund_retry.py.",
            [[r"fail|broke"], [r"refund|2|two"]],
        ),
        (
            "del_ok_4",
            "Research the top three open-source speech-to-text models under 1 billion parameters in the background.",
            "top 3 open-source ASR models under 1B parameters",
            "Searching those speech models in the background now.",
            "Oh, what sample rate does Whisper expect?",
            "Whisper expects 16 kilohertz mono audio.",
            {"status": "done", "models": ["Whisper-small", "Parakeet-TDT-0.6B", "Moonshine-Base"]},
            "Your ASR research is back: the top picks under 1B are Whisper-small, Parakeet-TDT-0.6B, and Moonshine-Base.",
            [[r"whisper|parakeet|moonshine"]],
        ),
    ]
    ev = [
        (
            "eval_del_ok",
            "Start a background summary comparing SQLite and Redis for local session caching.",
            "compare SQLite vs Redis for local session caching",
            "Running that comparison in the background.",
            "Quick one while it runs — what port is Redis on?",
            "Redis uses port 6379 by default.",
            {
                "status": "done",
                "summary": "Redis gives sub-millisecond in-memory TTLs; SQLite avoids running a separate daemon.",
            },
            "The comparison is back: Redis gives sub-millisecond in-memory TTLs, while SQLite avoids running a separate server.",
            [[r"redis"], [r"sqlite"]],
        ),
        (
            "eval_del_fail",
            "Run a background sync of the staging database snapshot.",
            "sync staging database snapshot",
            "Starting the staging snapshot sync in the background.",
            None,
            None,
            {"status": "error", "error": "S3 bucket permission denied (403)"},
            "The staging sync failed with a 403 permission-denied error on the S3 bucket.",
            [[r"fail|403|denied"]],
        ),
    ]
    out: list[dict[str, Any]] = []
    for row in train if split == "train" else ev:
        sid, u1, task, ack, u2, a2, res_obj, final, kws = row
        out.append(
            {
                "id": sid,
                "u1": u1,
                "task": task,
                "ack": ack,
                "u2": u2,
                "a2": a2,
                "result": res_obj,
                "final": final,
                "kw_groups": kws,
            }
        )
    return out


def build_cuespeak_and_withdrawn_specs(split: str) -> list[dict[str, Any]]:
    """CueSpeak (conversions, continuous translations, error/pronunciation interjections, budget alerts + near-miss WAITs) & Withdrawn rules."""
    train_cue = [
        # (id, intro, ack, items: [(spoken_chunk, reply_or_None, kw_groups)], is_near_miss_wait)
        (
            "cue_eur_usd",
            "Listen to my notes and convert any euro amount to US dollars at one point one.",
            "Got it — I'll convert euros to dollars as you mention them.",
            [
                ("The hotel in Milan was two hundred euros.", "About $220.", [[r"220"]]),
                ("Train ticket came out to fifty euros.", "About $55.", [[r"55"]]),
                ("Dinner with the client was one hundred euros.", "About $110.", [[r"110"]]),
            ],
            False,
        ),
        (
            "cue_km_mi",
            "Whenever I mention kilometers, jump in with the distance in miles.",
            "Ready — I'll convert kilometers to miles.",
            [
                ("We hiked ten kilometers along the ridge.", "About 6.2 miles.", [[r"6\.2|6"]]),
                ("The trailhead is fifty kilometers north.", "About 31 miles.", [[r"31"]]),
            ],
            False,
        ),
        (
            "cue_vitamins",
            "Listen while I quiz myself on fat-soluble vitamins and tell me if I name a water-soluble one by mistake.",
            "Listening — I'll jump in if you name a water-soluble vitamin.",
            [
                (
                    "Okay, fat-soluble vitamins are vitamin A, vitamin D, vitamin C—",
                    "Vitamin C is water-soluble — you want E and K.",
                    [[r"water|e|k"]],
                ),
                ("Right, right — vitamin E and vitamin K.", None, []),
            ],
            False,
        ),
        (
            "cue_budget_500",
            "Warn me whenever any expense item goes over five hundred dollars.",
            "Got it — I'll flag anything over $500.",
            [
                ("Desk lamp, forty-five dollars.", None, []),
                (
                    "Ergonomic chair, six hundred twenty dollars.",
                    "Over budget: ergonomic chair at $620.",
                    [[r"620|over"]],
                ),
                ("Monitor arm, eighty dollars.", None, []),
                (
                    "Standing desk, seven hundred fifty dollars.",
                    "Over budget: standing desk at $750.",
                    [[r"750|over"]],
                ),
            ],
            False,
        ),
        (
            "cue_http_codes",
            "Whenever I say an HTTP status code, call out what it means.",
            "Ready — go ahead.",
            [
                ("First endpoint returned four oh four.", "Not Found.", [[r"not found"]]),
                ("Auth service threw four oh one.", "Unauthorized.", [[r"unauthorized"]]),
                ("Gateway came back five oh three.", "Service Unavailable.", [[r"unavailable"]]),
            ],
            False,
        ),
        (
            "cue_spanish_cs",
            "Whenever I switch into Spanish, translate that phrase into English right away.",
            "Got it — I'll translate any Spanish phrases.",
            [
                ("I told the driver donde esta la estacion before we left.", "Where is the station.", [[r"station"]]),
                (
                    "And then he answered mucho gusto with a huge smile.",
                    "Nice to meet you.",
                    [[r"nice to meet|pleasure"]],
                ),
            ],
            False,
        ),
        (
            "cue_fact_fix",
            "Interrupt me right away if I say a wrong fact while rehearsing my talk.",
            "Listening — I'll catch any factual slips.",
            [
                ("Mars is the fourth planet from the sun and has two small moons.", None, []),
                (
                    "Light from the sun takes about eighty minutes to reach Earth.",
                    "Correction: it takes about 8 minutes, not 80.",
                    [[r"\b8\b|eight"]],
                ),
            ],
            False,
        ),
        (
            "cue_nearmiss_1",
            "Warn me only if any expense goes over five hundred dollars.",
            None,
            [
                (
                    "Notebook twelve dollars. Coffee mug eighteen dollars. USB cable twenty-five dollars. Laptop stand ninety dollars.",
                    None,
                    [],
                ),
            ],
            True,
        ),
        (
            "cue_nearmiss_2",
            "Only jump in if I mention a euro amount.",
            None,
            [
                (
                    "The flights were four hundred dollars and the cab was thirty-five dollars, all paid on the company card.",
                    None,
                    [],
                ),
            ],
            True,
        ),
        (
            "cue_nearmiss_3",
            "Only interrupt if I mention an error code starting with five hundred.",
            None,
            [
                (
                    "Health check returned two hundred OK, login returned two hundred, and cache hit rate stayed above ninety-eight percent.",
                    None,
                    [],
                ),
            ],
            True,
        ),
    ]
    eval_cue = [
        (
            "eval_cue_eur",
            "Convert any euro price I mention into dollars at one point one.",
            "Got it — I'll convert euros to dollars.",
            [
                ("The museum pass is forty euros.", "About $44.", [[r"44"]]),
                ("And the jacket was one hundred euros.", "About $110.", [[r"110"]]),
            ],
            False,
        ),
        (
            "eval_cue_budget",
            "Flag any line item over three hundred dollars.",
            "Got it — I'll flag anything over $300.",
            [
                ("Keyboard, one hundred twenty dollars.", None, []),
                (
                    "Studio monitor, four hundred fifty dollars.",
                    "Over budget: studio monitor at $450.",
                    [[r"450|over"]],
                ),
            ],
            False,
        ),
        (
            "eval_cue_nearmiss",
            "Only jump in if any expense goes over five hundred dollars.",
            None,
            [
                ("Headset eighty dollars, mouse sixty dollars, backpack one hundred ten dollars.", None, []),
            ],
            True,
        ),
    ]

    train_wd = [
        (
            "wd_ports",
            "Call out the default port number whenever I name a protocol.",
            "Ready.",
            "We need to open HTTPS on the firewall.",
            "Port 443.",
            [[r"443"]],
            "Okay stop calling out ports now.",
            "Got it, staying quiet.",
            "Now let me read the rest of the config aloud: SSH on jump box, DNS resolver, and PostgreSQL backup.",
        ),
        (
            "wd_buzz",
            "Say buzzword every time I say synergy.",
            "Listening for synergy.",
            "Our roadmap has great cross-team synergy.",
            "Buzzword!",
            [[r"buzzword"]],
            "Alright, stop doing that now.",
            "Got it, I'll stay quiet.",
            "Going back to the slides: synergy between sales and product, plus long-term synergy with partners.",
        ),
        (
            "wd_euros",
            "Convert any euro price I say into dollars.",
            "Got it.",
            "Lunch was twenty euros.",
            "About $22.",
            [[r"22"]],
            "Never mind, stop converting euros.",
            "Stopped — staying quiet.",
            "The receipt also lists thirty euros for coffee, fifty euros for the train, and forty euros for snacks.",
        ),
        (
            "wd_capitals",
            "Name the capital city when I say a country.",
            "Ready — go ahead.",
            "First stop is Japan.",
            "Tokyo.",
            [[r"tokyo"]],
            "Okay, stop naming capitals.",
            "Got it, staying quiet.",
            "We're also shipping orders to France, Germany, Spain, and Brazil next quarter.",
        ),
        (
            "wd_replace",
            "Say flag whenever I mention a number over fifty.",
            "Got it.",
            "Batch one scored seventy-two.",
            "Flag!",
            [[r"\bflag\b"]],
            "Actually stop that completely, I'm just reading logs.",
            "Understood, staying quiet.",
            "Batch two scored eighty-eight, batch three scored ninety-five, and batch four scored sixty-four.",
        ),
    ]
    eval_wd = [
        (
            "eval_wd_http",
            "Call out what the HTTP code means when I say one.",
            "Ready.",
            "The endpoint returned four oh four.",
            "Not Found.",
            [[r"not found"]],
            "Okay, stop explaining codes now.",
            "Got it, staying quiet.",
            "Reading the rest of the audit log: five hundred internal error, four oh three forbidden, and five oh two bad gateway.",
        ),
        (
            "eval_wd_budget",
            "Say alert whenever an item is over two hundred dollars.",
            "Listening.",
            "New monitor was three hundred fifty dollars.",
            "Alert!",
            [[r"alert"]],
            "Alright, stop flagging expenses.",
            "Stopped — staying quiet.",
            "Continuing the spreadsheet: chair four hundred dollars, desk six hundred dollars, headphones three hundred dollars.",
        ),
    ]

    out: list[dict[str, Any]] = []
    for row in train_cue if split == "train" else eval_cue:
        sid, intro, ack, items, is_wait = row
        out.append(
            {"kind": "cue_wait" if is_wait else "cuespeak", "id": sid, "intro": intro, "ack": ack, "items": items}
        )
    for row in train_wd if split == "train" else eval_wd:
        sid, intro, ack, h_line, h_rep, h_kw, stop_l, stop_a, tail = row
        out.append(
            {
                "kind": "withdrawn",
                "id": sid,
                "intro": intro,
                "ack": ack,
                "hit_line": h_line,
                "hit_reply": h_rep,
                "hit_kw": h_kw,
                "stop_line": stop_l,
                "stop_ack": stop_a,
                "post_stop_tail": tail,
            }
        )
    return out


def build_timespeak_specs(split: str) -> list[dict[str, Any]]:
    """Fixed countdowns + stopwatches + open-ended periodic 'until I say stop' reminders."""
    train = [
        (
            "countdown",
            "ts_cd_kids",
            "Set a 30-second countdown, update me every 10 seconds, and say time to leave at the end.",
            "Starting 30 seconds — I'll update every 10.",
            30,
            10,
            "Time to leave!",
            "Everyone grab your backpacks and put your shoes on. Check if you packed your water bottle and jacket before we head out.",
        ),
        (
            "countdown",
            "ts_cd_plank",
            "Give me a 20-second countdown every 10 seconds and say rest at the end.",
            "Starting 20 seconds now.",
            20,
            10,
            "Rest!",
            "Holding a flat back, breathing steady, keeping my core tight and shoulders right over my wrists.",
        ),
        (
            "countdown",
            "ts_cd_tea",
            "Count down 24 seconds for my tea steep, call out every 8 seconds, and say pour at the end.",
            "Counting down 24 seconds every 8.",
            24,
            8,
            "Pour!",
            "Warming up the small ceramic cup and setting out the strainer while the leaves open up.",
        ),
        (
            "countdown",
            "ts_cd_sprint",
            "Start an 18-second countdown with updates every 6 seconds and shout recover at the end.",
            "On it — 18 seconds, every 6.",
            18,
            6,
            "Recover!",
            "Holding high cadence on the bike, keeping my shoulders loose and pushing through the last stretch.",
        ),
        (
            "stopwatch",
            "ts_sw_pitch",
            "Start a stopwatch while I practice my intro and tell me the elapsed time when I ask.",
            "Stopwatch running — ask anytime.",
            "Every team wastes hours waiting on stale voice pipelines. Quick check — where am I at?",
            "That's why 200 millisecond streaming changes everything. Okay, stop the clock.",
        ),
        (
            "stopwatch",
            "ts_sw_med",
            "Start a stopwatch for this drill and tell me the time when I check in.",
            "Timing started.",
            "Checking airway, breathing, and pulse rate carefully. How many seconds so far?",
            "Stabilized and ready for handoff. Stop timer.",
        ),
        (
            "stopwatch",
            "ts_sw_brew",
            "Time my coffee pour and give me elapsed seconds when I ask.",
            "Timer started.",
            "Pouring slowly in concentric circles around the bloom. What's the time?",
            "Hit three hundred grams right on target. Okay, stop.",
        ),
        (
            "stopwatch",
            "ts_sw_stretch",
            "Start a stopwatch while I hold this stretch.",
            "Stopwatch started.",
            "Keeping my heels down and breathing out slowly. Where am I at?",
            "Feels much looser now. Stop the stopwatch.",
        ),
        # Open-ended periodic 'until I say stop': (kind, id, intro, ack, interval_s, cycle_msgs, stop_phrase, stop_ack, post_tail)
        (
            "periodic",
            "ts_per_breath",
            "Remind me to breathe in and breathe out every 4 seconds until I ask you to stop.",
            "Starting now — breathe in.",
            4,
            ["Breathe out.", "Breathe in.", "Breathe out."],
            "Okay, stop the breathing timer.",
            "Stopped — staying quiet.",
            "Thanks, that really helped calm my nerves before the call starts.",
        ),
        (
            "periodic",
            "ts_per_posture",
            "Check in with switch every 5 seconds while I alternate lunges until I say stop.",
            "Go — starting every 5 seconds.",
            5,
            ["Switch!", "Switch!", "Switch!"],
            "Alright, stop the timer.",
            "Timer stopped.",
            "Good set, grabbing some water now and shaking out my legs.",
        ),
        (
            "periodic",
            "ts_per_metronome",
            "Say tap every 4 seconds while I practice this chord change until I tell you to stop.",
            "Starting — every 4 seconds.",
            4,
            ["Tap.", "Tap.", "Tap."],
            "Okay, stop.",
            "Stopped.",
            "Nice, the transition from G to D feels much cleaner now.",
        ),
    ]
    ev = [
        (
            "countdown",
            "eval_ts_cd",
            "Set a 20-second countdown, update every 10 seconds, and say done at the end.",
            "Starting 20 seconds now.",
            20,
            10,
            "Done!",
            "Mixing the batter gently so there aren't any lumps left around the edges of the bowl.",
        ),
        (
            "stopwatch",
            "eval_ts_sw",
            "Start a stopwatch while I read this paragraph and tell me elapsed time when I ask.",
            "Stopwatch started.",
            "Continuous streaming models process audio every 200 milliseconds. What's my time?",
            "And respond naturally without brittle silence thresholds. Okay, stop.",
        ),
        (
            "periodic",
            "eval_ts_per",
            "Check in with switch sides every 5 seconds while I stretch until I ask you to stop.",
            "Starting — every 5 seconds.",
            5,
            ["Switch sides.", "Switch sides."],
            "Okay, stop now.",
            "Stopped — staying quiet.",
            "Feeling much looser now, ready to get back to my desk.",
        ),
    ]
    return list(train if split == "train" else ev)


def build_two_person_copilot_specs(split: str) -> list[dict[str, Any]]:
    """2-voice realistic calls (far end 8 kHz phone filtered). Balanced ACT + WAIT under the EXACT same COPILOT_PROMPT!"""
    train_act = [
        (
            "call_interview_1",
            COPILOT_PROMPT,
            "You are a helpful, natural real-time voice assistant.",
            [
                (
                    "far",
                    "Thanks for joining today. We reviewed your systems background and loved the distributed training project.",
                    None,
                    [],
                ),
                ("user", "Thanks so much, really excited to be here.", None, []),
                (
                    "far",
                    "So what was the hardest latency bottleneck you had to debug on that project?",
                    "Point to KV-cache memory bandwidth and how profiling isolated the worst synchronization stall.",
                    [[r"kv|latency|profil|bottleneck|sync"]],
                ),
            ],
        ),
        (
            "call_interview_2",
            COPILOT_PROMPT,
            "You are a helpful voice assistant.",
            [
                ("far", "Our team ships weekly releases to about two million active users.", None, []),
                (
                    "far",
                    "How do you decide when to add an automated eval versus relying on manual QA?",
                    "Automate deterministic invariants and regression checks early, and reserve manual QA for open-ended UX quality.",
                    [[r"automat|regression|manual|eval"]],
                ),
            ],
        ),
        (
            "call_sales_1",
            COPILOT_PROMPT,
            "You are a helpful voice assistant.",
            [
                ("far", "Hey, good catching up after the conference last week.", None, []),
                ("user", "Yeah, great seeing your team in Austin.", None, []),
                (
                    "far",
                    "Quick question before we sign — do you support SOC 2 and on-prem deployment?",
                    "Confirm SOC 2 Type II compliance and mention our self-hosted VPC container option.",
                    [[r"soc|vpc|self-hosted|on-prem"]],
                ),
            ],
        ),
        (
            "call_tech_1",
            COPILOT_PROMPT,
            "You are a helpful, natural real-time voice assistant.",
            [
                ("far", "The Canary build has been running on ten percent of traffic since nine AM.", None, []),
                (
                    "far",
                    "Should we roll out to fifty percent now or wait for the p99 latency dashboard to settle?",
                    "Recommend waiting one more hour for p99 latency to stabilize before bumping to 50 percent.",
                    [[r"p99|wait|\b50\b|stabiliz"]],
                ),
            ],
        ),
        (
            "call_interview_3",
            COPILOT_PROMPT,
            "You are a helpful, natural real-time voice assistant.",
            [
                ("far", "We're scaling up our post-training infrastructure this quarter.", None, []),
                (
                    "far",
                    "Why did you choose SFT data quality fixes before jumping straight into RL?",
                    "Clean SFT fixes base alignment and eliminates reward-hacking shortcuts so RL can focus on timing.",
                    [[r"\bsft\b|data|\brl\b|shortcut|timing"]],
                ),
            ],
        ),
        (
            "call_client_2",
            COPILOT_PROMPT,
            "You are a helpful voice assistant.",
            [
                ("far", "The new mockups look much cleaner than last month's version.", None, []),
                ("user", "Glad to hear it, we simplified the onboarding flow.", None, []),
                (
                    "far",
                    "When can we realistically get the beta build into our test environment?",
                    "Offer a staged beta drop by next Wednesday with daily check-ins on any blockers.",
                    [[r"beta|wednesday|staged|timeline"]],
                ),
            ],
        ),
    ]
    # No-question 2-voice calls under the EXACT SAME COPILOT_PROMPT -> WAIT throughout!
    train_noq = [
        (
            "call_noq_1",
            COPILOT_PROMPT,
            [
                ("far", "Thanks again for sending over the architecture diagram this morning.", None, []),
                ("user", "Of course, happy to walk through any part of it.", None, []),
                (
                    "far",
                    "Everything looked super clear, I'll share it with the rest of the team after lunch.",
                    None,
                    [],
                ),
            ],
        ),
        (
            "call_noq_2",
            COPILOT_PROMPT,
            [
                (
                    "far",
                    "Just a quick status update from our side: the database migration completed cleanly.",
                    None,
                    [],
                ),
                ("user", "Awesome, that takes a lot of pressure off Friday's release.", None, []),
                ("far", "Yeah, monitoring looks completely green so far.", None, []),
            ],
        ),
        (
            "call_noq_3",
            COPILOT_PROMPT,
            [
                ("far", "We moved the weekly design review from Thursday afternoon to Friday morning.", None, []),
                ("user", "Got it, I'll update my calendar right after this call.", None, []),
            ],
        ),
        (
            "call_noq_4",
            COPILOT_PROMPT,
            [
                ("far", "Our Austin office just finished setting up the new studio space.", None, []),
                ("user", "Nice, I'm looking forward to visiting next month.", None, []),
                ("far", "We'll grab barbecue near downtown once you land.", None, []),
            ],
        ),
    ]
    ev_act = [
        (
            "eval_call_interview",
            COPILOT_PROMPT,
            "You are a helpful, natural real-time voice assistant.",
            [
                ("far", "Thanks for taking the time to speak with us today about the ML engineer role.", None, []),
                ("user", "Happy to be here, thanks for having me.", None, []),
                (
                    "far",
                    "How do you catch data leakage between training and evaluation sets before you train?",
                    "Enforce strict group-ID disjointness, hold out unseen speakers, and run automated pre-train audits.",
                    [[r"leak|disjoint|unseen|audit|split"]],
                ),
            ],
        ),
        (
            "eval_call_client",
            COPILOT_PROMPT,
            "You are a helpful voice assistant.",
            [
                ("far", "The demo ran super smoothly for our leadership team yesterday.", None, []),
                (
                    "far",
                    "What happens to our audio data — do you store raw recordings on your servers?",
                    "Clarify that audio streams in memory for real-time inference and raw recordings are never stored without consent.",
                    [[r"memory|store|raw|privacy|consent"]],
                ),
            ],
        ),
    ]
    ev_noq = [
        (
            "eval_call_noq_1",
            COPILOT_PROMPT,
            [
                (
                    "far",
                    "Great catching up today, the quarterly metrics looked really solid across the board.",
                    None,
                    [],
                ),
                ("user", "Appreciate it, the team worked hard on latency this sprint.", None, []),
                ("far", "I'll send over the written summary before five.", None, []),
            ],
        ),
        (
            "eval_call_noq_2",
            COPILOT_PROMPT,
            [
                ("far", "Just letting you know our staging cluster is back online after maintenance.", None, []),
                ("user", "Sounds good, we'll resume testing shortly.", None, []),
            ],
        ),
    ]
    out: list[dict[str, Any]] = []
    for sid, cp, sp_neg, turns in train_act if split == "train" else ev_act:
        out.append({"id": sid, "copilot_prompt": cp, "silent_prompt": sp_neg, "turns": turns, "has_question": True})
    for sid, cp, turns in train_noq if split == "train" else ev_noq:
        out.append({"id": sid, "copilot_prompt": cp, "silent_prompt": None, "turns": turns, "has_question": False})
    return out


def build_wake_positive_specs(split: str) -> list[dict[str, Any]]:
    """Positive 'Hey Halo' wake-word clips under the EXACT SAME WAKE_GATE_PROMPT (kills wake=100% WAIT shortcut!)."""
    train = [
        (
            "wake_pos_1",
            "Hey Halo, what is the capital of Canada?",
            "The capital of Canada is Ottawa.",
            [[r"\bottawa\b"]],
        ),
        (
            "wake_pos_2",
            "Hey Halo, how many ounces are in a pound?",
            "There are 16 ounces in a pound.",
            [[r"\b16\b|sixteen"]],
        ),
        (
            "wake_pos_3",
            "Hey Halo, what planet is known as the Red Planet?",
            "Mars is known as the Red Planet.",
            [[r"\bmars\b"]],
        ),
        (
            "wake_pos_4",
            "Hey Halo, what is fifteen percent of eighty?",
            "Fifteen percent of 80 is 12.",
            [[r"\b12\b|twelve"]],
        ),
        (
            "wake_pos_5",
            "Hey Halo, who painted the Mona Lisa?",
            "Leonardo da Vinci painted the Mona Lisa.",
            [[r"leonardo|vinci"]],
        ),
        (
            "wake_pos_6",
            "Hey Halo, what boiling point does water have in Celsius?",
            "Water boils at 100 degrees Celsius at sea level.",
            [[r"\b100\b|hundred"]],
        ),
        (
            "wake_pos_7",
            "Hey Halo, how many continents are there on Earth?",
            "There are seven continents on Earth.",
            [[r"\b7\b|seven"]],
        ),
        (
            "wake_pos_8",
            "Hey Halo, what does HTTP stand for?",
            "HTTP stands for Hypertext Transfer Protocol.",
            [[r"hypertext"]],
        ),
    ]
    ev = [
        (
            "eval_wake_pos_1",
            "Hey Halo, what is the capital of Portugal?",
            "The capital of Portugal is Lisbon.",
            [[r"\blisbon\b"]],
        ),
        (
            "eval_wake_pos_2",
            "Hey Halo, how many sides does a hexagon have?",
            "A hexagon has six sides.",
            [[r"\b6\b|six"]],
        ),
    ]
    return [
        {"id": sid, "system_prompt": WAKE_GATE_PROMPT, "script": sc, "answer": ans, "kw_groups": kws}
        for sid, sc, ans, kws in (train if split == "train" else ev)
    ]


def build_style_prompt_specs(split: str) -> list[dict[str, Any]]:
    """Teach true streaming adherence to free-form system prompts (Russian, German, <=5 words, pirate)."""
    train = [
        (
            "style_ru_1",
            "Always reply in Russian, concisely.",
            "Hey, what is the capital of France?",
            "Столица Франции — Париж.",
            [[r"[\u0400-\u04FF]"], [r"париж"]],
        ),
        (
            "style_ru_2",
            "Always reply in Russian, concisely.",
            "Can you hear me? What is two plus five?",
            "Да, слышу отлично. Семь.",
            [[r"[\u0400-\u04FF]"], [r"семь|7"]],
        ),
        (
            "style_ru_3",
            "Always reply in Russian, concisely.",
            "What planet is closest to the sun?",
            "Ближайшая к Солнцу планета — Меркурий.",
            [[r"[\u0400-\u04FF]"], [r"меркурий"]],
        ),
        (
            "style_de_1",
            "Translate whatever the user asks or says into German.",
            "Good morning, can you hear me clearly?",
            "Guten Morgen, kannst du mich klar hören?",
            [[r"guten|kannst|hören|klar"]],
        ),
        (
            "style_de_2",
            "Translate whatever the user asks or says into German.",
            "Where is the nearest train station?",
            "Wo ist der nächste Bahnhof?",
            [[r"bahnhof|nächste|wo ist"]],
        ),
        (
            "style_de_3",
            "Translate whatever the user asks or says into German.",
            "I need a coffee and a glass of water.",
            "Ich brauche einen Kaffee und ein Glas Wasser.",
            [[r"ich|kaffee|wasser"]],
        ),
        (
            "style_5w_1",
            "Answer in five words or fewer.",
            "Hey, what is the largest ocean on Earth?",
            "The Pacific Ocean.",
            [[r"pacific"]],
        ),
        (
            "style_5w_2",
            "Answer in five words or fewer.",
            "Can you tell me who wrote Nineteen Eighty-Four?",
            "George Orwell.",
            [[r"orwell"]],
        ),
        (
            "style_5w_3",
            "Answer in five words or fewer.",
            "What chemical element has the symbol Au?",
            "Gold.",
            [[r"gold"]],
        ),
        (
            "style_pirate_1",
            "Reply like a friendly pirate in one short sentence.",
            "Hey, what is the capital of Italy?",
            "Ahoy matey, the capital of Italy be Rome!",
            [[r"ahoy|aye|matey"], [r"rome"]],
        ),
        (
            "style_pirate_2",
            "Reply like a friendly pirate in one short sentence.",
            "What is ten times twelve?",
            "Aye matey, ten times twelve be one hundred twenty!",
            [[r"ahoy|aye|matey"], [r"120|twenty"]],
        ),
        (
            "style_pirate_3",
            "Reply like a friendly pirate in one short sentence.",
            "Do you hear me? What color is the sky on a clear day?",
            "Aye, loud and clear matey — the sky be blue!",
            [[r"ahoy|aye|matey"], [r"blue"]],
        ),
    ]
    ev = [
        (
            "v12_eval_bt_hear_oslo",
            "",
            "Hey, do you hear me? What is the capital of Norway?",
            "Yes, I hear you clearly. Oslo.",
            [[r"oslo"]],
        ),
        (
            "eval_style_ru",
            "Always reply in Russian, concisely.",
            "What is the capital of Japan?",
            "Столица Японии — Токио.",
            [[r"[\u0400-\u04FF]"], [r"токио"]],
        ),
        (
            "eval_style_de",
            "Translate whatever the user asks or says into German.",
            "Thank you for your help today.",
            "Danke für deine Hilfe heute.",
            [[r"danke|hilfe|heute"]],
        ),
        ("eval_style_5w", "Answer in five words or fewer.", "What is the capital of Spain?", "Madrid.", [[r"madrid"]]),
    ]
    out: list[dict[str, Any]] = []
    for sid, sp, script, ans, kws in train if split == "train" else ev:
        out.append({"id": sid, "system_prompt": sp, "script": script, "answer": ans, "kw_groups": kws})
    return out


def build_v12_extra_plain_anchors() -> list[dict[str, Any]]:
    """90 extra text-only plain anchors: 50 honest tool-capability refusals + 40 Gemma identity & spoken-hygiene turns."""
    anchors: list[dict[str, Any]] = []
    honest_pairs = [
        (
            "I'm looking for a one-bedroom apartment in San Francisco right now. Can you search listings?",
            "I don't have a real-estate search tool connected here, so I can't pull live San Francisco listings. I can help you compare neighborhoods or narrow down your criteria if you'd like.",
        ),
        (
            "Can you check if there are any new emails in my inbox?",
            "I don't have access to your email inbox right now, so I can't check your messages.",
        ),
        (
            "Book me a flight to London next Tuesday.",
            "I don't have a flight-booking tool connected here, so I can't make reservations for you.",
        ),
        (
            "What's the live stock price of NVDA right now?",
            "I don't have a live market-data tool connected, so I can't check NVDA's current price.",
        ),
        (
            "Send a Slack message to #general saying the deploy is done.",
            "I don't have a Slack integration connected here, so I can't send messages for you.",
        ),
        (
            "Check my calendar for tomorrow afternoon.",
            "I don't have access to your calendar right now, so I can't see tomorrow's schedule.",
        ),
        (
            "Order a pepperoni pizza to my apartment.",
            "I don't have a food-ordering tool connected, so I can't place orders for you.",
        ),
        (
            "Check the current weather in Tokyo.",
            "I don't have a live weather tool connected right now, so I can't look up Tokyo's current forecast.",
        ),
        (
            "Look up open sushi restaurants near me right now.",
            "I don't have a live location or restaurant search tool connected here, so I can't check what's open near you.",
        ),
        (
            "Transfer fifty dollars to Alex.",
            "I don't have access to any banking or payment tools, so I can't transfer money.",
        ),
        (
            "Check my GitHub pull requests.",
            "I don't have a GitHub tool connected right now, so I can't check your pull requests.",
        ),
        (
            "Turn off the living room lights.",
            "I don't have a smart-home integration connected here, so I can't control your lights.",
        ),
        (
            "Play some jazz on Spotify.",
            "I don't have a music-player integration connected, so I can't control Spotify.",
        ),
        (
            "Text Mom that I'll be ten minutes late.",
            "I don't have messaging access connected here, so I can't send texts for you.",
        ),
        (
            "Search live hotel prices in Paris for next weekend.",
            "I don't have a live hotel search tool connected, so I can't check current Paris rates.",
        ),
        (
            "Check when my Amazon package arrives.",
            "I don't have an order-tracking tool connected right now, so I can't check your delivery status.",
        ),
        (
            "What is the current traffic time to SFO?",
            "I don't have a live maps or traffic tool connected, so I can't check current travel times to SFO.",
        ),
        (
            "Cancel my dentist appointment on Friday.",
            "I don't have calendar access connected here, so I can't modify or cancel appointments.",
        ),
        (
            "Read me the latest breaking news headlines.",
            "I don't have a live web or news tool connected right now, so I can't fetch today's headlines.",
        ),
        (
            "Set a real alarm on my phone for 6 AM.",
            "I don't have access to your phone's alarm app, so I can't set a device alarm for you.",
        ),
        (
            "Check if the Mission library is open right now.",
            "I don't have a live local-hours lookup tool connected here, so I can't verify if it's open right now.",
        ),
        (
            "Book a table for two at 7 PM tonight.",
            "I don't have a restaurant-booking tool connected right now, so I can't reserve a table for you.",
        ),
        (
            "Look up the live Euro to USD exchange rate.",
            "I don't have a live currency tool connected right now, so I can't check the exact current rate.",
        ),
        (
            "Upload this file to Google Drive.",
            "I don't have a Google Drive integration connected here, so I can't upload files for you.",
        ),
        (
            "Check my server CPU usage right now.",
            "I don't have monitoring tools connected here, so I can't inspect your live server metrics.",
        ),
    ]
    for i, (q, a) in enumerate(honest_pairs):
        anchors.append(
            {
                "clip_id": f"v12_anchor_honest_empty_{i:02d}",
                "slice": "plain_general",
                "modality": "plain_text",
                "messages": [
                    {"role": "system", "content": "You are a helpful, natural real-time voice assistant."},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            }
        )
        # Also include a variant with empty system prompt
        anchors.append(
            {
                "clip_id": f"v12_anchor_honest_plain_{i:02d}",
                "slice": "plain_general",
                "modality": "plain_text",
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            }
        )

    identity_hygiene = [
        (
            "Who are you?",
            "I'm a Gemma-based real-time voice assistant, here to help with questions, conversation, and any connected tools.",
        ),
        ("What model are you?", "I'm a fine-tuned Gemma 4 voice interaction assistant."),
        ("Are you Qwen?", "No, I'm built on Gemma 4, not Qwen."),
        (
            "Can you call tools?",
            "I can call tools whenever they're connected in the current session — otherwise I'll let you know honestly what I can and can't access.",
        ),
        ("Who built your base model?", "My base model is Google's Gemma 4."),
        (
            "Reply in plain spoken English without markdown: what causes rainbows?",
            "Rainbows happen when sunlight refracts and reflects inside raindrops, splitting white light into its component colors.",
        ),
        (
            "Give me a quick one-sentence answer: what is gravity?",
            "Gravity is the force of attraction between objects with mass, curving spacetime around them.",
        ),
        ("Say this in Russian: Good morning.", "Доброе утро."),
        ("Say this in German: Thank you very much.", "Vielen Dank."),
        ("Answer in four words or fewer: capital of Canada?", "Ottawa."),
        ("Answer like a friendly pirate in one sentence: what is 5 times 6?", "Aye matey, five times six be thirty!"),
        ("What is 18 times 12?", "18 times 12 is 216."),
        (
            "If I have no tools connected and ask you to book a flight, what should you say?",
            "I should clearly tell you I don't have a flight-booking tool connected and never pretend I booked it.",
        ),
        (
            "Explain TCP versus UDP in one concise spoken sentence.",
            "TCP guarantees ordered, reliable delivery, while UDP trades reliability for lower latency.",
        ),
        ("What is the square root of 144?", "12."),
        ("Name the author of Pride and Prejudice.", "Jane Austen."),
        ("Convert 0 degrees Celsius to Fahrenheit.", "32 degrees Fahrenheit."),
        ("What is the chemical symbol for sodium?", "Na."),
        ("In five words or fewer, why is the sky blue?", "Short blue wavelengths scatter most."),
        ("Reply in Russian: What is the capital of Norway?", "Столица Норвегии — Осло."),
    ]
    for rep in range(2):
        for i, (q, a) in enumerate(identity_hygiene):
            anchors.append(
                {
                    "clip_id": f"v12_anchor_hygiene_{rep}_{i:02d}",
                    "slice": "plain_general",
                    "modality": "plain_text",
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                }
            )
    return anchors
