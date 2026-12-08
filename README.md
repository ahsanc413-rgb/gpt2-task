# GPT-2 style model from scratch

Lab task: a small GPT (decoder-only transformer) built step by step in PyTorch, following Andrej Karpathy's video
[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).

## Files
- `gpt2_from_scratch.ipynb` - the full notebook with outputs (data, bigram baseline, self-attention, GPT, training, generation)
- `gpt.py` - the same GPT model as a single script (`python gpt.py`)
- `input.txt` - Tiny Shakespeare dataset

## What's inside
1. Character-level tokenizer and train/val split
2. Bigram language model as a baseline
3. Self-attention math trick (averaging, masking with tril, softmax, scaled attention) and layer norm
4. GPT model: multi-head attention, feed forward, residual connections, layer norm, dropout
5. Training loop and text generation

## Run
Open the notebook in Google Colab or Jupyter and run all cells. Needs `torch`.
Settings are small so it trains on CPU in a few minutes; on a GPU you can raise `n_embd`, `n_layer` and `block_size`.

Submitted by: Ahsan
