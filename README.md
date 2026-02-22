# Hinglish Command Parser

On-device intent + slot extraction for delivery partner commands. Takes Hinglish text, outputs structured JSON with intent and extracted entities. Supports multi-intent (compound commands like "pickup done ab address batao").

Challenge 1A.

## Setup

```bash
pip install -r requirements.txt

python3 generate_data.py
python3 prepare_data.py
python3 train.py
python3 inference.py          # demo
python3 inference.py -i       # interactive mode
python3 evaluate.py           # test metrics
python3 export_onnx.py        # onnx + quantization
python3 analyze_data.py       # data distribution plots
python3 baseline.py           # bilstm vs transformer comparison
```

## Approach

I started with single-intent classification but quickly realized delivery partners combine actions in one message — "order pick kar liya ab address batao" is both a pickup confirmation and an address request. So I switched to multi-label (sigmoid per intent instead of softmax). The code change is small but the model becomes much more useful.

Architecture is a 3-layer transformer encoder with two heads — one for intent (multi-label), one for slot extraction (BIO tagging). I tried a BiLSTM first (see baseline comparison below) but the transformer handles Hinglish word order better. Hindi-origin syntax is pretty flexible — "Rahul ko call karo" and "call karo Rahul ko" both work. Self-attention doesn't care about order, BiLSTM does.

2M params total. I initially tried 4 layers with 512 FFN dim (~5M params) but it was overkill for this task — same accuracy, just slower. Settled on 3 layers, 256d, 4 heads.

Tokenizer is SentencePiece BPE with ~1500 subwords. Went with subword over word-level because it handles typos and unseen names much better — if the model sees "Zoya" for the first time, it can still partially understand it from subword pieces. The annoying part was aligning BIO tags with subword tokens — first piece gets the word's tag, rest get continuation tags.

Training: AdamW, linear warmup + cosine decay, BCE loss for intents + CE for slots (weighted 1.0 and 0.5). Converges around epoch 10-12, ran 40 to be safe.

## What I tried that didn't work

- **Word-level tokenizer first**: built a simple vocab from training data. Worked fine until inference on unseen names — every new name was UNK. Switched to SentencePiece.
- **4-layer 512d model**: 5M params, same accuracy as 3-layer 256d. Wasted time on this before checking if the smaller model was sufficient.
- **Equal loss weighting**: started with 1.0 for both intent and slot loss. Slot loss dominated early training and intent accuracy was slow to improve. Dropped slot weight to 0.5 and it converged much faster.
- **Softmax for intents**: worked great for single-intent, broke on compound commands. Had to regenerate data with multi-intent labels and switch to sigmoid + BCE.

## Results

Test set (244 examples):

```
Intent exact match accuracy: 99.6%
Slot entity-level F1: 0.997

Per-intent F1:
  get_address           1.000
  call_customer         1.000
  mark_delivered        1.000
  mark_picked_up        1.000
  report_delay          1.000
  navigation_help       0.987
  order_issue           1.000
  customer_unavailable  1.000
```

These numbers are high because the test data comes from the same template distribution as training. Real-world accuracy would be lower with more diverse input.

Model size: 7.8 MB full precision, **2.1 MB quantized** (int8). Latency: **0.72 ms** median on CPU. All well within the <50MB / <100ms constraints.

## Qualitative Examples

```
> bhai next order ka address batao
  get_address (100%)  |  order_ref: "next order"

> order pick kar liya ab Indiranagar kaise jaana hai
  mark_picked_up (100%), navigation_help (100%)  |  location: "Indiranagar"

> customer nahi mil raha aur 10 min late ho jayega
  customer_unavailable (100%), report_delay (100%)  |  time_ref: "10 min"

> wrong item hai current order mein
  order_issue (100%)  |  issue: "wrong item", order_ref: "current order"

> HSR Layout kaise jaana hai
  navigation_help (100%)  |  location: "HSR Layout"
```

## Baseline Comparison

Trained a BiLSTM (2-layer bidirectional LSTM, 128d hidden) on the same data to compare:

```
BiLSTM:      98.8% test accuracy, 888K params
Transformer: 99.2% test accuracy, 2M params
```

Gap is small on template data. But the transformer's advantage shows on compound commands and flexible word order. BiLSTM reads sequentially so it's sensitive to word position — the transformer isn't.

BiLSTM is half the size though. If I were really tight on model size, it'd be a reasonable choice. Since we're way under 15M params, I went with the slightly more accurate transformer.

Run `python3 baseline.py` to reproduce.

## Known Limitations

- Model is overconfident on garbage input (gibberish gets 100% confidence on some intent). Would need OOD detection for production.
- Slot boundaries sometimes bleed into neighboring words on edge cases.
- Template-based data doesn't capture the full messiness of real partner messages.
- No Devanagari support — everything is romanized.

## Files

```
config.py             hyperparams + label maps
generate_data.py      template-based data generation
prepare_data.py       splits + tokenizer training
model.py              transformer encoder
dataset.py            pytorch dataset
train.py              training loop
inference.py          inference + interactive mode
evaluate.py           test metrics + confusion matrix
export_onnx.py        onnx export + quantization
analyze_data.py       data distribution charts
baseline.py           bilstm comparison
```

## What I'd do next

- OOD detection for garbage/unrecognizable input
- Real partner message samples for validation
- TFLite export for Android ML Kit integration
- Context from previous messages for ambiguous commands
