# Data Documentation

## Overview

2440 examples total — 2240 single-intent + 200 multi-intent compound commands. 8 intents, 5 slot types. All generated programmatically, no external datasets.

## How I built the dataset

### Step 1: Templates

Wrote 16-20 Hinglish command templates per intent. Each has placeholders for slots and optional filler words:

- `"{f} {oref} ka address batao"` → get_address
- `"{name} ko call karo"` → call_customer
- `"late ho jayega {time}"` → report_delay

Tried to capture how delivery partners actually talk — short, informal, mixing Hindi and English mid-sentence. Some templates have no slots (like "kahan jaana hai") since real commands aren't always complete.

### Step 2: Slot value pools

| Slot type | Pool size | Examples |
|-----------|-----------|----------|
| customer | 40 | Rahul, Priya, Vikram, Komal... |
| location | 25 | HSR Layout, Koramangala, Whitefield... |
| order_ref | 10 | next order, ye wala, pichla order... |
| time_ref | 13 | 5 min, aadha ghanta, thodi der... |
| issue | 10 | wrong item, packet damaged, cold food... |

Locations are all real Bangalore neighborhoods.

### Step 3: Compound (multi-intent) examples

Generated 200 compound commands by joining two single-intent examples with natural connectors ("aur", "phir", "ab", "bhi", "lekin", "toh"). Only combined intents that make real-world sense:

- mark_picked_up + get_address: "order pick kar liya ab address batao"
- navigation_help + report_delay: "Koramangala kaise jaana hai aur late ho jayega 10 min"
- customer_unavailable + call_customer: "customer nahi mil raha toh call karo Rahul ko"
- order_issue + report_delay: "wrong item hai lekin delay hoga 15 min"

Filtered out combinations where both parts have the same slot type to avoid BIO tag conflicts.

### Step 4: Augmentation

1. **Typos (15% of examples)**: Character-level noise on non-slot tokens only — adjacent char swap, char drop, char duplicate, nearby-key substitution. Only corrupt non-slot words to keep BIO alignment valid.

2. **Case variation (30%)**: Full lowercasing. Real users type in all sorts of case patterns.

### Step 5: Split

80/10/10 split → 1952 train, 244 val, 244 test. Shuffled before splitting.

## Data format

Each example:
```json
{
  "text": "order pick kar liya ab Indiranagar kaise jaana hai",
  "intents": ["mark_picked_up", "navigation_help"],
  "tokens": ["order", "pick", "kar", "liya", "ab", "Indiranagar", "kaise", "jaana", "hai"],
  "slots": ["O", "O", "O", "O", "O", "B-location", "O", "O", "O"]
}
```

`intents` is always a list — single-intent examples have one element, compounds have two.

BIO tagging scheme for slots. 11 tags total: O + 5 slot types x {B, I}.

## Distribution

Roughly balanced across intents. Compound examples boost intents that participate in more combinations (report_delay, call_customer appear more often).

```
Slot distribution:
  order_ref:  978
  location:   484
  issue:      302
  time_ref:   298
  customer:   284
```

Average sentence length: 5.1 tokens. Max: 15 tokens (compound commands).

## What I'd do differently with more time

- Add Devanagari script mixed in (real users sometimes switch scripts mid-sentence)
- Collect a small set of real partner messages for validation (with consent)
- Add more regional Hindi variations (UP vs Mumbai vs South India style)
- Generate adversarial examples targeting slot boundary confusion
- Add 3-intent compound commands (rare but possible in real usage)
