import json
import random
import os

random.seed(42)

NAMES = [
    "Rahul", "Amit", "Priya", "Neha", "Suresh", "Vikram", "Anjali", "Deepak",
    "Ravi", "Pooja", "Sachin", "Meena", "Arun", "Kavita", "Rajesh", "Sunita",
    "Mohit", "Sanjay", "Rekha", "Gaurav", "Manish", "Divya", "Harsh", "Nisha",
    "Kiran", "Sunil", "Anita", "Rohit", "Pankaj", "Swati", "Vikas", "Geeta",
    "Ramesh", "Preeti", "Ashok", "Sapna", "Mukesh", "Rani", "Dinesh", "Komal",
]

LOCATIONS = [
    "HSR Layout", "Koramangala", "Indiranagar", "Whitefield", "JP Nagar",
    "BTM Layout", "Electronic City", "Marathahalli", "Jayanagar", "Basavanagudi",
    "MG Road", "Hebbal", "Yelahanka", "Banashankari", "Rajajinagar",
    "Malleswaram", "RT Nagar", "Banaswadi", "Bellandur", "Sarjapur Road",
    "Domlur", "Ulsoor", "Frazer Town", "Shivajinagar", "Majestic",
]

TIMES = [
    "5 min", "10 min", "15 min", "20 min", "aadha ghanta",
    "5 minute", "10 minute", "das min", "paanch min", "thodi der",
    "ek ghanta", "half hour", "25 min",
]

ORDER_REFS = [
    "next order", "current order", "ye order", "last order", "pichla order",
    "ye wala", "new order", "abhi wala", "is order", "naya order",
]

ISSUES = [
    "wrong item", "item missing", "packet damaged", "cold food",
    "galat order", "saman nahi hai", "packet tuta", "khana thanda",
    "extra item nahi", "drink missing",
]

REASONS = [
    "traffic", "rain", "signal", "road block", "puncture",
    "petrol khatam", "wrong route", "restaurant late",
]

FILLERS = ["bhai", "boss", "sir", "yaar", "arre", "bro", "", "", ""]

TEMPLATES = {
    "get_address": [
        "{f} {oref} ka address batao",
        "{oref} ka address kya hai",
        "address dikhao {oref} ka",
        "kahan deliver karna hai",
        "{oref} kidhar le jaana hai",
        "address chahiye {oref} ka",
        "delivery location batao",
        "{f} pickup address kya hai",
        "{oref} ka location dikhao",
        "kahan jaana hai {f}",
        "{f} address bata do {oref} ka",
        "customer ka address kya hai",
        "drop location batao {f}",
        "{oref} ki delivery kahan hai",
        "location bata {oref} wala",
        "address de do {oref} ka",
        "pickup point kahan hai",
        "{f} mujhe address chahiye",
        "{oref} delivery ka address dikhao",
        "{f} kahan pohochna hai",
    ],
    "call_customer": [
        "{name} ko call karo",
        "{f} customer ko phone lagao",
        "{name} ko call kar do",
        "customer ka number dikhao",
        "call karna hai {name} ko",
        "{name} se baat karni hai",
        "{f} customer ko ring karo",
        "phone karo {name} ko",
        "{name} ka number de do",
        "{f} call laga do customer ko",
        "{name} ko contact karo",
        "customer ka phone number chahiye",
        "{f} {name} ko dial karo",
        "call kar do customer ko",
        "{f} ek call lagani hai {name} ko",
        "customer se baat karo",
        "{name} ka number chahiye {f}",
        "phone milao {name} ko",
    ],
    "mark_delivered": [
        "order deliver ho gaya",
        "{oref} delivered mark karo",
        "{f} delivery complete hai",
        "order de diya hai",
        "deliver kar diya {oref}",
        "{f} {oref} done hai",
        "delivery ho gayi",
        "customer ko de diya order",
        "{f} delivered ho gaya",
        "{oref} deliver ho gaya hai",
        "order complete karo",
        "{f} de diya {oref}",
        "delivery done mark karo",
        "order pahuncha diya {f}",
        "{oref} delivery complete",
        "customer ne le liya order",
        "order hand over ho gaya {f}",
    ],
    "mark_picked_up": [
        "order pick kar liya",
        "{oref} pickup done",
        "{f} restaurant se le liya",
        "pick up ho gaya {oref}",
        "order mil gaya",
        "{f} pickup complete",
        "{oref} le liya",
        "order utha liya hai",
        "{f} {oref} pick kar liya",
        "restaurant se nikal gaya",
        "order ready tha le liya",
        "{f} picked up ho gaya",
        "nikal raha hoon restaurant se",
        "{oref} collect kar liya",
        "restaurant se order le liya {f}",
        "order haath mein hai {f}",
        "picked up {oref} {f}",
    ],
    "report_delay": [
        "late ho jayega {time}",
        "{f} traffic hai {loc} pe",
        "delay hoga {time}",
        "{f} late running hun",
        "{time} late ho jayega",
        "time lagega aur {time}",
        "{f} stuck in traffic",
        "{reason} ki wajah se late",
        "aur {time} lagega",
        "{f} delay ho raha hai",
        "{loc} pe jam hai",
        "pohochne mein time lagega",
        "{f} {time} aur chahiye",
        "thoda late ho jaunga {f}",
        "{reason} hai route pe",
        "jaam hai bahut {f}",
        "late delivery hogi {time}",
    ],
    "navigation_help": [
        "{loc} kaise jaana hai",
        "{f} route batao {loc} ka",
        "directions chahiye {loc}",
        "{loc} ka rasta dikhao",
        "{f} navigate karo {loc}",
        "kaise pahunche {loc}",
        "{loc} kidhar hai {f}",
        "map dikhao {loc} ka",
        "{f} {loc} jaana hai",
        "shortest route kya hai {loc}",
        "{loc} ka rasta batao",
        "{f} gps chalao {loc}",
        "{loc} konsa taraf hai",
        "navigation start karo {loc}",
        "{f} {loc} ka map dikhao",
        "rasta batao {loc} tak",
    ],
    "order_issue": [
        "{f} order mein problem hai",
        "{issue} hai",
        "galat order hai ye",
        "{issue} {oref} mein",
        "{f} order damaged hai",
        "{oref} mein issue hai",
        "customer bol raha {issue}",
        "{f} kuch gadbad hai order mein",
        "{issue} ho gaya hai",
        "order sahi nahi hai",
        "{f} {oref} cancel karo",
        "item galat diya restaurant ne",
        "{f} complaint hai {oref} ke liye",
        "order mein dikkat hai {f}",
        "{issue} problem hai",
        "restaurant ne {issue} bheja",
    ],
    "customer_unavailable": [
        "customer nahi mil raha",
        "{name} phone nahi utha raha",
        "{f} door pe koi nahi hai",
        "customer not responding",
        "koi nahi khol raha",
        "{name} available nahi hai",
        "{f} customer ka phone band hai",
        "gate pe koi nahi mil raha",
        "{name} nahi aa raha",
        "{f} customer ka darwaza band hai",
        "koi response nahi aa raha",
        "{name} se contact nahi ho raha",
        "{f} waiting for customer",
        "bahut der se wait kar raha hoon",
        "{name} ghar pe nahi hai",
        "customer phone nahi pick kar raha",
        "koi nahi hai yahaan {f}",
    ],
}

COMBOS = [
    ("mark_picked_up", "get_address"),
    ("mark_picked_up", "navigation_help"),
    ("get_address", "report_delay"),
    ("navigation_help", "report_delay"),
    ("order_issue", "call_customer"),
    ("customer_unavailable", "call_customer"),
    ("customer_unavailable", "report_delay"),
    ("order_issue", "report_delay"),
    ("get_address", "navigation_help"),
    ("mark_delivered", "call_customer"),
]

JOINERS = ["aur", "phir", "ab", "bhi", "lekin", "toh"]


def fill(tpl, intent):
    text = tpl
    slots = {}

    if "{name}" in text:
        n = random.choice(NAMES)
        text = text.replace("{name}", n)
        slots["customer"] = n

    if "{oref}" in text:
        r = random.choice(ORDER_REFS)
        text = text.replace("{oref}", r)
        slots["order_ref"] = r

    if "{loc}" in text:
        loc = random.choice(LOCATIONS)
        text = text.replace("{loc}", loc)
        slots["location"] = loc

    if "{time}" in text:
        t = random.choice(TIMES)
        text = text.replace("{time}", t)
        slots["time_ref"] = t

    if "{issue}" in text:
        iss = random.choice(ISSUES)
        text = text.replace("{issue}", iss)
        slots["issue"] = iss

    if "{reason}" in text:
        rsn = random.choice(REASONS)
        text = text.replace("{reason}", rsn)
        slots["issue"] = rsn

    if "{f}" in text:
        text = text.replace("{f}", random.choice(FILLERS))

    words = [w for w in text.split() if w]
    tags = ["O"] * len(words)

    for stype, sval in slots.items():
        swords = sval.split()
        for i in range(len(words) - len(swords) + 1):
            if words[i:i + len(swords)] == swords:
                tags[i] = f"B-{stype}"
                for j in range(1, len(swords)):
                    tags[i + j] = f"I-{stype}"
                break

    return {"text": " ".join(words), "intents": [intent], "tokens": words, "slots": tags}


NEARBY_KEYS = {
    'a': 'sq', 'b': 'vn', 'c': 'xv', 'd': 'sf', 'e': 'wr', 'f': 'dg',
    'g': 'fh', 'h': 'gj', 'i': 'uo', 'j': 'hk', 'k': 'jl', 'l': 'k',
    'm': 'n', 'n': 'bm', 'o': 'ip', 'p': 'o', 'r': 'et', 's': 'ad',
    't': 'ry', 'u': 'yi', 'v': 'cb', 'w': 'qe', 'y': 'tu', 'z': 'x',
}


def typo_word(w, p=0.15):
    if len(w) < 3:
        return w
    chars = list(w)
    out = []
    for ch in chars:
        if random.random() > p or not ch.isalpha():
            out.append(ch)
            continue
        roll = random.random()
        if roll < 0.25 and len(out) >= 1:
            out[-1], ch = ch, out[-1]
            out.append(ch)
        elif roll < 0.5:
            continue
        elif roll < 0.75:
            out.append(ch)
            out.append(ch)
        else:
            lc = ch.lower()
            if lc in NEARBY_KEYS:
                rep = random.choice(NEARBY_KEYS[lc])
                out.append(rep if ch.islower() else rep.upper())
            else:
                out.append(ch)
    return "".join(out) if out else w


def augment(ex, typo_rate=0.12):
    tokens = list(ex["tokens"])
    tags = list(ex["slots"])
    noisy_tokens = []
    for tok, tag in zip(tokens, tags):
        if tag == "O" and random.random() < typo_rate:
            noisy_tokens.append(typo_word(tok))
        else:
            noisy_tokens.append(tok)
    return {
        "text": " ".join(noisy_tokens),
        "intents": ex["intents"],
        "tokens": noisy_tokens,
        "slots": tags,
    }


def slot_types(ex):
    return {t.split("-")[1] for t in ex["slots"] if t != "O"}


def make_compounds(singles, n=200):
    by_intent = {}
    for ex in singles:
        by_intent.setdefault(ex["intents"][0], []).append(ex)

    compounds = []
    tries = 0
    while len(compounds) < n and tries < n * 10:
        tries += 1
        i1, i2 = random.choice(COMBOS)
        ex1 = random.choice(by_intent[i1])
        ex2 = random.choice(by_intent[i2])

        if slot_types(ex1) & slot_types(ex2):
            continue

        joiner = random.choice(JOINERS)
        tokens = list(ex1["tokens"]) + [joiner] + list(ex2["tokens"])
        tags = list(ex1["slots"]) + ["O"] + list(ex2["slots"])

        compounds.append({
            "text": " ".join(tokens),
            "intents": sorted(set([i1, i2])),
            "tokens": tokens,
            "slots": tags,
        })
    return compounds


def generate(n_per_intent=280, typo_frac=0.15):
    singles = []
    for intent, tmpls in TEMPLATES.items():
        for _ in range(n_per_intent):
            tpl = random.choice(tmpls)
            ex = fill(tpl, intent)

            if random.random() < typo_frac:
                ex = augment(ex)

            if random.random() < 0.3:
                ex["tokens"] = [t.lower() for t in ex["tokens"]]
                ex["text"] = " ".join(ex["tokens"])

            singles.append(ex)

    compounds = make_compounds(singles, n=200)

    data = singles + compounds
    random.shuffle(data)
    return data


if __name__ == "__main__":
    data = generate()
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "generated.json")
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    from collections import Counter

    n_single = sum(1 for ex in data if len(ex["intents"]) == 1)
    n_multi = sum(1 for ex in data if len(ex["intents"]) > 1)
    print(f"generated {len(data)} samples ({n_single} single-intent, {n_multi} multi-intent)")

    intent_counts = Counter()
    for ex in data:
        for it in ex["intents"]:
            intent_counts[it] += 1
    for k, v in sorted(intent_counts.items()):
        print(f"  {k}: {v}")

    lens = [len(ex["tokens"]) for ex in data]
    print(f"avg length: {sum(lens)/len(lens):.1f} tokens")
    print(f"max length: {max(lens)} tokens")

    slot_counts = Counter()
    for ex in data:
        for t in ex["slots"]:
            if t != "O":
                slot_counts[t.split("-")[1]] += 1
    print("slot distribution:")
    for k, v in slot_counts.most_common():
        print(f"  {k}: {v}")
