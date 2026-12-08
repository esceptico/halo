"""Deterministic 400-row plain non-streaming general-capabilities anchor generator.

Produces synthetic instruction-following, general-knowledge, math, and standard native Gemma 4
tool-use rows (`modality: "plain_text"`, `slice: "plain_general"`) strictly disjoint from
`general_check.py`, `eval_v1`, and `eval_v3`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from halo.data.audio_stream import CALL_CLOSE, CALL_OPEN, TOOL_CLOSE, TOOL_OPEN, TOOL_QUOTE


def _q(val: str) -> str:
    return f"{TOOL_QUOTE}{val}{TOOL_QUOTE}"


def _decl(name: str, desc: str, props: dict[str, tuple[str, str]], required: list[str]) -> str:
    prop_parts = [
        f"{k}:{{description:{_q(pdesc)},type:{_q(ptype)}}}" for k, (ptype, pdesc) in props.items()
    ]
    req_parts = ",".join(_q(r) for r in required)
    return (
        f"{TOOL_OPEN}declaration:{name}{{description:{_q(desc)},"
        f"parameters:{{properties:{{{','.join(prop_parts)}}},required:[{req_parts}],type:{_q('OBJECT')}}}}}{TOOL_CLOSE}"
    )


def _row(idx: int, sub: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "clip_id": f"plain_gen_{sub}_{idx:04d}",
        "slice": "plain_general",
        "sub_slice": sub,
        "modality": "plain_text",
        "source": "synthetic_plain_anchor_v9",
        "messages": messages,
    }


def generate_plain_anchors(seed: int = 2026) -> list[dict[str, Any]]:
    """Build 400 deterministic plain-text anchor rows (100 per FAQ domain)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # 1. Instruction following (100 rows: strict JSON, bullet lists, negative constraints, word limits)
    cities = [
        ("Vienna", "Austria"), ("Prague", "Czechia"), ("Oslo", "Norway"), ("Seoul", "South Korea"),
        ("Ottawa", "Canada"), ("Lima", "Peru"), ("Nairobi", "Kenya"), ("Bangkok", "Thailand"),
        ("Dublin", "Ireland"), ("Warsaw", "Poland"), ("Athens", "Greece"), ("Helsinki", "Finland"),
        ("Santiago", "Chile"), ("Bogota", "Colombia"), ("Rabat", "Morocco"), ("Tunis", "Tunisia"),
        ("Bern", "Switzerland"), ("Brussels", "Belgium"), ("Hanoi", "Vietnam"), ("Manila", "Philippines"),
        ("Reykjavik", "Iceland"), ("Tallinn", "Estonia"), ("Riga", "Latvia"), ("Vilnius", "Lithuania"),
        ("Zagreb", "Croatia"),
    ]
    for i, (city, country) in enumerate(cities):
        rows.append(
            _row(
                i,
                "if_json",
                [
                    {
                        "role": "user",
                        "content": f'Return ONLY a valid JSON object with keys "capital" and "nation" for {country}.',
                    },
                    {"role": "assistant", "content": json.dumps({"capital": city, "nation": country})},
                ],
            )
        )

    bullet_sets = [
        ("seasons of the year", ["Spring", "Summer", "Autumn", "Winter"]),
        ("cardinal directions", ["North", "South", "East", "West"]),
        ("states of matter", ["Solid", "Liquid", "Gas"]),
        ("noble gases", ["Helium", "Neon", "Argon"]),
        ("terrestrial planets", ["Mercury", "Venus", "Earth", "Mars"]),
        ("oceans", ["Pacific", "Atlantic", "Indian"]),
        ("string instruments", ["Violin", "Cello", "Guitar"]),
        ("programming paradigms", ["Imperative", "Functional", "Object-oriented"]),
        ("citrus fruits", ["Orange", "Lemon", "Lime"]),
        ("layers of Earth", ["Crust", "Mantle", "Core"]),
        ("basic arithmetic operations", ["Addition", "Subtraction", "Multiplication", "Division"]),
        ("chess pieces", ["King", "Queen", "Rook"]),
        ("continents", ["Africa", "Asia", "Europe"]),
        ("woodwind instruments", ["Flute", "Clarinet", "Oboe"]),
        ("types of rocks", ["Igneous", "Sedimentary", "Metamorphic"]),
        ("human senses", ["Sight", "Hearing", "Touch"]),
        ("renewable energy sources", ["Solar", "Wind", "Hydro"]),
        ("metric prefixes", ["Kilo", "Mega", "Giga"]),
        ("HTTP methods", ["GET", "POST", "DELETE"]),
        ("triangle types by side", ["Equilateral", "Isosceles", "Scalene"]),
        ("cloud types", ["Cumulus", "Stratus", "Cirrus"]),
        ("data structures", ["Array", "Hash map", "Binary tree"]),
        ("sorting algorithms", ["Merge sort", "Quicksort", "Heapsort"]),
        ("database normal forms", ["First normal form", "Second normal form", "Third normal form"]),
        ("git commands", ["git status", "git commit", "git push"]),
    ]
    for i, (topic, items) in enumerate(bullet_sets):
        n = len(items)
        rows.append(
            _row(
                i,
                "if_bullets",
                [
                    {
                        "role": "user",
                        "content": f"List exactly {n} {topic} as markdown bullets starting with '- '. Output nothing else.",
                    },
                    {"role": "assistant", "content": "\n".join(f"- {x}" for x in items)},
                ],
            )
        )

    neg_items = [
        ("desert", "sand", "Dry dunes bake under a harsh sun across the arid plain."),
        ("forest", "tree", "Tall evergreens and dense ferns shade the mossy woodland trail."),
        ("winter", "snow", "Biting frost coats the silent pines every January morning."),
        ("library", "book", "Quiet shelves hold thousands of bound volumes and journals."),
        ("kitchen", "food", "Copper pans and sharp knives line the clean marble counter."),
        ("bicycle", "wheel", "Pedals spin a steel chain that drives the narrow frame forward."),
        ("river", "river", "A winding stream carves a deep canyon through limestone cliffs."),
        ("moon", "night", "Our rocky satellite orbits Earth every twenty-seven days."),
        ("mountain", "peak", "Granite ridges rise above the alpine timberline into thin air."),
        ("bakery", "bread", "Warm croissants and crusty sourdough loaves cool on wire racks."),
        ("airport", "plane", "Jets taxi along concrete runways toward busy departure gates."),
        ("garden", "flower", "Green herbs and blooming tulips brighten the stone courtyard."),
        ("coffee", "bean", "Dark espresso fills the ceramic cup with rich roasted aroma."),
        ("clock", "time", "Brass gears advance two slender hands around twelve numerals."),
        ("concert", "music", "Violins and cellos fill the timber hall with resonant harmony."),
        ("train", "track", "Steel carriages glide smoothly between regional stations."),
        ("volcano", "lava", "Molten rock erupts from a deep vent beneath the caldera."),
        ("compass", "north", "A magnetized needle aligns itself with Earth's magnetic field."),
        ("lighthouse", "light", "A rotating beacon guides coastal ships past jagged reefs."),
        ("bridge", "bridge", "Twin suspension cables carry commuter traffic across the bay."),
        ("cloud", "rain", "White vapor billows high in the troposphere before dusk."),
        ("telescope", "star", "Polished mirrors gather faint photons from distant galaxies."),
        ("camera", "photo", "Glass lenses focus crisp scenes onto a digital sensor."),
        ("harbor", "ship", "Wooden piers shelter fishing vessels from rough coastal swells."),
        ("storm", "wind", "Dark thunderheads crackle with bright lightning over the plains."),
    ]
    for i, (topic, forbid, ans) in enumerate(neg_items):
        assert forbid.lower() not in ans.lower()
        rows.append(
            _row(
                i,
                "if_negative",
                [
                    {
                        "role": "user",
                        "content": f"Write one concise sentence about a {topic} without using the word '{forbid}'.",
                    },
                    {"role": "assistant", "content": ans},
                ],
            )
        )

    short_expl = [
        ("photosynthesis", "Plants convert sunlight, CO2, and water into chemical energy."),
        ("evaporation", "Liquid molecules gain enough heat to escape as vapor."),
        ("mitosis", "One cell divides into two genetically identical daughter cells."),
        ("osmosis", "Solvent diffuses across a semipermeable membrane toward higher concentration."),
        ("encryption", "Algorithms scramble readable data into ciphertext using secret keys."),
        ("recursion", "A function solves a problem by calling itself on smaller inputs."),
        ("caching", "Storing frequent results in fast memory avoids repeated work."),
        ("hashing", "A deterministic function maps arbitrary input into a fixed-size digest."),
        ("inertia", "Objects resist changes in motion unless an external force acts."),
        ("friction", "Contact between surfaces opposes relative sliding motion."),
        ("inflation", "General price levels rise, reducing each currency unit's purchasing power."),
        ("compiler", "A compiler translates source code into executable machine instructions."),
        ("index in SQL", "An index speeds up table lookups using sorted key pointers."),
        ("DNS", "DNS translates human-readable domain names into numeric IP addresses."),
        ("TLS", "TLS encrypts and authenticates network traffic between client and server."),
        ("gradient descent", "Parameters step opposite the loss gradient to minimize error."),
        ("overfitting", "A model memorizes training noise and generalizes poorly to new data."),
        ("tokenization", "Text is split into subword units mapped to integer IDs."),
        ("load balancer", "A load balancer distributes incoming requests across healthy backend servers."),
        ("deadlock", "Two processes wait forever for locks held by each other."),
        ("polymorphism", "Different types share one interface while implementing their own behavior."),
        ("acid rain", "Atmospheric sulfur and nitrogen oxides acidify precipitation."),
        ("plate tectonics", "Rigid crustal plates slowly drift over Earth's convecting mantle."),
        ("resonance", "A system oscillates strongly when driven near its natural frequency."),
        ("catalysis", "A catalyst accelerates a chemical reaction without being consumed."),
    ]
    for i, (concept, ans) in enumerate(short_expl):
        assert len(ans.split()) <= 12
        rows.append(
            _row(
                i,
                "if_word_limit",
                [
                    {"role": "user", "content": f"Explain {concept} in at most 12 words."},
                    {"role": "assistant", "content": ans},
                ],
            )
        )

    # 2. General knowledge (100 rows, strictly disjoint from general_check.py)
    gk_pairs = [
        ("What is the chemical symbol for silver?", "Ag."),
        ("What is the chemical symbol for iron?", "Fe."),
        ("What is the chemical symbol for sodium?", "Na."),
        ("What is the chemical symbol for potassium?", "K."),
        ("What is the chemical symbol for copper?", "Cu."),
        ("What is the chemical symbol for mercury?", "Hg."),
        ("What is the chemical symbol for lead?", "Pb."),
        ("What is the chemical symbol for tin?", "Sn."),
        ("What is the chemical symbol for tungsten?", "W."),
        ("What is the chemical symbol for carbon?", "C."),
        ("Which planet is closest to the Sun?", "Mercury."),
        ("Which planet is known as the Red Planet?", "Mars."),
        ("What is the largest planet in our solar system?", "Jupiter."),
        ("Which planet rotates on its side at roughly 98 degrees?", "Uranus."),
        ("What is the farthest known major planet from the Sun?", "Neptune."),
        ("Which galaxy is the closest spiral neighbor to the Milky Way?", "The Andromeda Galaxy."),
        ("What gas makes up about 78 percent of Earth's atmosphere?", "Nitrogen."),
        ("What is the hardest naturally occurring mineral on the Mohs scale?", "Diamond."),
        ("What is the boiling point of water at standard atmospheric pressure in Celsius?", "100 degrees Celsius."),
        ("What is absolute zero in Celsius?", "-273.15 degrees Celsius."),
        ("Who formulated the three laws of motion?", "Isaac Newton."),
        ("Who proposed the theory of general relativity?", "Albert Einstein."),
        ("Who discovered penicillin in 1928?", "Alexander Fleming."),
        ("Who won Nobel Prizes in both Physics and Chemistry?", "Marie Curie."),
        ("Who invented the World Wide Web in 1989?", "Tim Berners-Lee."),
        ("Who wrote 'Pride and Prejudice'?", "Jane Austen."),
        ("Who wrote 'The Odyssey'?", "Homer."),
        ("Who wrote 'Crime and Punishment'?", "Fyodor Dostoevsky."),
        ("Who wrote 'One Hundred Years of Solitude'?", "Gabriel Garcia Marquez."),
        ("Who wrote 'Frankenstein'?", "Mary Shelley."),
        ("Who painted 'The Starry Night'?", "Vincent van Gogh."),
        ("Who painted 'Guernica'?", "Pablo Picasso."),
        ("Who composed the 'Moonlight Sonata'?", "Ludwig van Beethoven."),
        ("Who composed 'The Four Seasons'?", "Antonio Vivaldi."),
        ("What is the longest river in South America?", "The Amazon River."),
        ("What is the longest river in Africa?", "The Nile River."),
        ("What is the largest desert in the world by area, including polar deserts?", "Antarctica."),
        ("What is the largest hot desert in the world?", "The Sahara Desert."),
        ("What is the deepest known trench in Earth's oceans?", "The Mariana Trench."),
        ("What is the highest mountain above sea level?", "Mount Everest."),
        ("Which country has the city of Kyoto?", "Japan."),
        ("Which strait separates Europe and Africa at the western Mediterranean?", "The Strait of Gibraltar."),
        ("What is the capital of Canada?", "Ottawa."),
        ("What is the capital of Brazil?", "Brasilia."),
        ("What is the capital of Egypt?", "Cairo."),
        ("What is the capital of Turkey?", "Ankara."),
        ("What is the capital of Switzerland?", "Bern."),
        ("What is the capital of New Zealand?", "Wellington."),
        ("What is the capital of Argentina?", "Buenos Aires."),
        ("What is the capital of South Korea?", "Seoul."),
        ("How many bones are in the typical adult human body?", "206."),
        ("Which organ pumps blood through the human circulatory system?", "The heart."),
        ("What molecule carries genetic instructions in living organisms?", "DNA."),
        ("What organelle is primarily responsible for producing ATP in eukaryotic cells?", "The mitochondrion."),
        ("Which vitamin is synthesized when human skin is exposed to UVB sunlight?", "Vitamin D."),
        ("What blood cells carry oxygen using hemoglobin?", "Red blood cells."),
        ("What is the SI unit of electrical resistance?", "The ohm."),
        ("What is the SI unit of force?", "The newton."),
        ("What is the SI unit of frequency?", "The hertz."),
        ("What is the SI unit of energy?", "The joule."),
        ("What is the SI unit of power?", "The watt."),
        ("What is the SI unit of pressure?", "The pascal."),
        ("What is the speed of light in vacuum, roughly in km/s?", "About 300,000 km/s."),
        ("What particle carries a negative elementary electric charge?", "The electron."),
        ("What is the pH of pure neutral water at 25 degrees Celsius?", "7."),
        ("In what year did humans first land on the Moon?", "1969."),
        ("In what year did the Berlin Wall fall?", "1989."),
        ("In what year did World War II end?", "1945."),
        ("Which ancient civilization built Machu Picchu?", "The Inca civilization."),
        ("Which ancient Greek mathematician wrote 'Elements'?", "Euclid."),
        ("What is the binary representation of decimal 13?", "1101."),
        ("How many bits are in one byte?", "8."),
        ("What HTTP status code means 'Not Found'?", "404."),
        ("What HTTP status code means 'OK'?", "200."),
        ("What port does HTTPS use by default?", "443."),
        ("What port does SSH use by default?", "22."),
        ("In Git, what command creates and switches to a new branch in modern syntax?", "git switch -c <branch>."),
        ("What is the time complexity of binary search on a sorted array of length n?", "O(log n)."),
        ("What is the average time complexity of a hash table lookup?", "O(1)."),
        ("What data structure follows First-In, First-Out order?", "A queue."),
        ("What data structure follows Last-In, First-Out order?", "A stack."),
        ("What is the derivative of sin(x) with respect to x?", "cos(x)."),
        ("What is the integral of 1/x with respect to x (for x > 0)?", "ln(x) + C."),
        ("How many degrees are in the interior angles of a triangle?", "180 degrees."),
        ("What is the sum of interior angles of a hexagon?", "720 degrees."),
        ("What is the smallest prime number?", "2."),
        ("What is the square root of 144?", "12."),
        ("What is 2 raised to the 10th power?", "1024."),
        ("Which ocean lies between the Americas and Europe?", "The Atlantic Ocean."),
        ("Which continent has the most countries?", "Africa."),
        ("What currency is used in Japan?", "The Japanese yen."),
        ("What currency is used in the United Kingdom?", "The British pound sterling."),
        ("What language has the most native speakers worldwide?", "Mandarin Chinese."),
        ("What instrument measures atmospheric pressure?", "A barometer."),
        ("What instrument measures earthquake waves?", "A seismograph."),
        ("What is the study of fungi called?", "Mycology."),
        ("What is the study of birds called?", "Ornithology."),
        ("What metal is liquid at standard room temperature?", "Mercury."),
        ("What process turns liquid water into ice?", "Freezing."),
        ("Which planet has the Great Red Spot?", "Jupiter."),
    ]
    for i, (q, a) in enumerate(gk_pairs):
        rows.append(_row(i, "gk", [{"role": "user", "content": q}, {"role": "assistant", "content": a}]))

    # 3. Math (100 rows: arithmetic, linear equations, percentages, word problems; disjoint from general_check.py)
    for i in range(25):
        a = rng.randint(13, 49)
        b = rng.randint(11, 29)
        if (a, b) == (27, 14):
            a = 29
        rows.append(
            _row(
                i,
                "math_mul",
                [
                    {"role": "user", "content": f"Compute {a} * {b}. Give the final answer clearly."},
                    {"role": "assistant", "content": f"{a} * {b} = {a * b}."},
                ],
            )
        )
    for i in range(25):
        coef = rng.randint(2, 9)
        x_val = rng.randint(3, 19)
        offset = rng.randint(4, 25)
        if (coef, offset, x_val) == (3, 7, 7):
            x_val = 9
        rhs = coef * x_val + offset
        rows.append(
            _row(
                i,
                "math_algebra",
                [
                    {"role": "user", "content": f"Solve for x: {coef}x + {offset} = {rhs}."},
                    {
                        "role": "assistant",
                        "content": f"Subtract {offset} from both sides: {coef}x = {rhs - offset}. Divide by {coef}: x = {x_val}.",
                    },
                ],
            )
        )
    for i in range(25):
        pct = rng.choice([5, 10, 12, 20, 25, 30, 40, 60, 75])
        base = rng.choice([80, 120, 160, 200, 280, 320, 360, 400, 500])
        val = (pct * base) // 100
        rows.append(
            _row(
                i,
                "math_percent",
                [
                    {"role": "user", "content": f"What is {pct}% of {base}?"},
                    {"role": "assistant", "content": f"{pct}% of {base} is {val}."},
                ],
            )
        )
    for i in range(25):
        s1 = rng.choice([45, 50, 55, 60, 70, 75, 90])
        t1 = rng.randint(2, 4)
        s2 = rng.choice([40, 50, 60, 70, 85, 95])
        t2 = rng.randint(2, 4)
        total = s1 * t1 + s2 * t2
        rows.append(
            _row(
                i,
                "math_word",
                [
                    {
                        "role": "user",
                        "content": (
                            f"A car travels {s1} km/h for {t1} hours and then {s2} km/h for {t2} hours. "
                            "What is the total distance in km?"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"First leg: {s1} * {t1} = {s1 * t1} km. "
                            f"Second leg: {s2} * {t2} = {s2 * t2} km. "
                            f"Total distance: {total} km."
                        ),
                    },
                ],
            )
        )

    # 4. Standard non-streaming tool use (100 rows: 75 exact tool calls ending cleanly in <tool_call|><turn|> + 25 direct no-tool controls)
    stock_decl = _decl(
        "get_stock_price",
        "Fetch latest stock price for a ticker symbol.",
        {"ticker": ("STRING", "Stock ticker symbol.")},
        ["ticker"],
    )
    flight_decl = _decl(
        "search_flights",
        "Search direct flights between two airport codes.",
        {"origin": ("STRING", "Origin IATA code."), "destination": ("STRING", "Destination IATA code.")},
        ["origin", "destination"],
    )
    docs_decl = _decl(
        "search_docs",
        "Search technical documentation by query.",
        {"query": ("STRING", "Search query.")},
        ["query"],
    )
    unit_decl = _decl(
        "convert_units",
        "Convert a numeric measurement between units.",
        {
            "value": ("NUMBER", "Numeric value."),
            "from_unit": ("STRING", "Source unit."),
            "to_unit": ("STRING", "Target unit."),
        },
        ["value", "from_unit", "to_unit"],
    )

    tickers = [
        "AAPL", "GOOGL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "NFLX", "AMD", "INTC",
        "ORCL", "CRM", "ADBE", "IBM", "CSCO", "QCOM", "AVGO", "TXN", "UBER", "SHOP",
        "SPOT", "PYPL", "SQ", "SNOW", "DDOG",
    ]
    for i, ticker in enumerate(tickers):
        rows.append(
            _row(
                i,
                "tool_stock",
                [
                    {"role": "system", "content": f"Use tools when live data is needed.\n{stock_decl}\n{docs_decl}"},
                    {"role": "user", "content": f"What is the current share price of {ticker}?"},
                    {
                        "role": "assistant",
                        "content": f"{CALL_OPEN}call:get_stock_price{{ticker:{_q(ticker)}}}{CALL_CLOSE}<turn|>",
                    },
                ],
            )
        )

    routes = [
        ("SFO", "JFK"), ("LAX", "ORD"), ("LHR", "CDG"), ("FRA", "AMS"), ("NRT", "ICN"),
        ("SIN", "SYD"), ("DXB", "BOM"), ("YYZ", "YVR"), ("MIA", "ATL"), ("SEA", "DEN"),
        ("BOS", "DCA"), ("MAD", "BCN"), ("FCO", "MXP"), ("ZRH", "VIE"), ("IST", "ATH"),
        ("HKG", "TPE"), ("MEL", "AKL"), ("GRU", "EZE"), ("MEX", "CUN"), ("JNB", "CPT"),
        ("HEL", "ARN"), ("CPH", "OSL"), ("DUB", "EDI"), ("LIS", "OPO"), ("PRG", "BUD"),
    ]
    for i, (orig, dest) in enumerate(routes):
        rows.append(
            _row(
                i,
                "tool_flight",
                [
                    {"role": "system", "content": f"Use tools when needed.\n{flight_decl}\n{stock_decl}"},
                    {"role": "user", "content": f"Find direct flights from {orig} to {dest}."},
                    {
                        "role": "assistant",
                        "content": (
                            f"{CALL_OPEN}call:search_flights{{destination:{_q(dest)},origin:{_q(orig)}}}{CALL_CLOSE}<turn|>"
                        ),
                    },
                ],
            )
        )

    unit_cases = [
        (10, "km", "miles"), (25, "celsius", "fahrenheit"), (5, "kg", "pounds"),
        (12, "inches", "cm"), (3, "liters", "gallons"), (100, "meters", "feet"),
        (60, "mph", "kph"), (2, "hours", "seconds"), (500, "grams", "ounces"),
        (18, "feet", "meters"), (4, "miles", "km"), (80, "fahrenheit", "celsius"),
        (7, "pounds", "kg"), (30, "cm", "inches"), (9, "gallons", "liters"),
        (15, "knots", "mph"), (45, "minutes", "seconds"), (250, "ml", "cups"),
        (6, "yards", "meters"), (120, "kph", "mph"), (14, "ounces", "grams"),
        (50, "acres", "hectares"), (8, "bar", "psi"), (32, "gigabytes", "megabytes"),
        (20, "newtons", "lbf"),
    ]
    for i, (val, fu, tu) in enumerate(unit_cases):
        rows.append(
            _row(
                i,
                "tool_units",
                [
                    {"role": "system", "content": f"Use tools when needed.\n{unit_decl}\n{docs_decl}"},
                    {"role": "user", "content": f"Convert {val} {fu} to {tu} using the tool."},
                    {
                        "role": "assistant",
                        "content": (
                            f"{CALL_OPEN}call:convert_units{{from_unit:{_q(fu)},to_unit:{_q(tu)},value:{val}}}{CALL_CLOSE}<turn|>"
                        ),
                    },
                ],
            )
        )

    direct_no_tool = [
        ("What is 14 + 29?", "43."),
        ("What is 9 * 8?", "72."),
        ("What is 100 - 37?", "63."),
        ("What is 81 / 9?", "9."),
        ("Name one primary color.", "Blue."),
        ("How many days are in a standard week?", "7."),
        ("How many months are in a year?", "12."),
        ("What is the opposite of 'hot'?", "Cold."),
        ("What is the past tense of 'go'?", "Went."),
        ("What is the plural of 'child'?", "Children."),
        ("What is 15 + 26?", "41."),
        ("What is 7 * 11?", "77."),
        ("What is 64 / 8?", "8."),
        ("What is 50 - 18?", "32."),
        ("Is 17 a prime number?", "Yes, 17 is a prime number."),
        ("Is 24 even or odd?", "Even."),
        ("What letter comes after M in the English alphabet?", "N."),
        ("How many sides does a pentagon have?", "5."),
        ("How many sides does an octagon have?", "8."),
        ("What is 11 squared?", "121."),
        ("What is 13 squared?", "169."),
        ("What is half of 90?", "45."),
        ("What is double 34?", "68."),
        ("What is 6 * 12?", "72."),
        ("What is 45 + 55?", "100."),
    ]
    for i, (q, a) in enumerate(direct_no_tool):
        rows.append(
            _row(
                i,
                "tool_direct",
                [
                    {"role": "system", "content": f"Use tools only when live data is needed.\n{stock_decl}\n{flight_decl}"},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            )
        )

    rng.shuffle(rows)
    return rows


def write_plain_anchors(output_path: Path, seed: int = 2026) -> int:
    rows = generate_plain_anchors(seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/mnt/data/halo_audio_v4/plain_general_anchors.jsonl")
    parser.add_argument("--seed", type=int, default=2026)
    ns = parser.parse_args()
    n = write_plain_anchors(Path(ns.output), seed=ns.seed)
    print(f"Wrote {n} plain general anchor rows to {ns.output}")  # noqa: T201
