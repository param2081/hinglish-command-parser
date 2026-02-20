import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
EXPORT_DIR = os.path.join(BASE_DIR, "export")

INTENTS = [
    "get_address", "call_customer", "mark_delivered", "mark_picked_up",
    "report_delay", "navigation_help", "order_issue", "customer_unavailable"
]

SLOT_TAGS = [
    "O",
    "B-order_ref", "I-order_ref",
    "B-customer", "I-customer",
    "B-location", "I-location",
    "B-time_ref", "I-time_ref",
    "B-issue", "I-issue",
]

INTENT2IDX = {v: i for i, v in enumerate(INTENTS)}
IDX2INTENT = {i: v for i, v in enumerate(INTENTS)}
SLOT2IDX = {v: i for i, v in enumerate(SLOT_TAGS)}
IDX2SLOT = {i: v for i, v in enumerate(SLOT_TAGS)}

VOCAB_SZ = 1500
MAX_LEN = 48
D_MODEL = 256
N_HEADS = 4
N_LAYERS = 3
D_FF = 512
DROP = 0.15
PAD_IDX = 0

BS = 64
LR = 3e-4
EPOCHS = 40
WARMUP = 200
INTENT_WT = 1.0
SLOT_WT = 0.5
INTENT_THRESH = 0.5
