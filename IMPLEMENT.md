# AI Model for Gmail Drafting: Implementation Plan

> **Generated from the project plan doc on 2027-01-01.**
> Source: [Project plan (Claude Doc)](https://claude.ai/artifact/4xoNKWGMf8eVzp5hGvA9kG)
>
> This file lives in the project folder so you can read it any time without opening the doc.

---

We are building a small GPT-style language model from scratch in PyTorch, on your MacBook, and then teaching it to draft Gmail replies. The target is about 30 million parameters. The real goal is that you understand every part: every formula, every line of code, and why it is there. No pretrained weights, no fine-tuning.

---

## The big idea

The whole model does one job: **look at some text and guess the next piece**. Everything else in this plan is a way to make that guess better.

For example, the model sees `Hello, how ar` and should guess `e`. To write a full reply, it guesses one piece, adds it to the end, and guesses again. Words and sentences appear because it repeats this hundreds of times.

```
start:     "Thanks for your em"
guess 1:   "a"   ->  "Thanks for your ema"
guess 2:   "i"   ->  "Thanks for your emai"
guess 3:   "l"   ->  "Thanks for your email"
...and so on, one guess at a time
```

**Why guessing the next piece is enough.** To guess well, the model has to learn spelling, grammar, and what a normal reply looks like. Nobody programs these rules in. The model discovers them because they make its guesses more correct.

**What the model is made of.** Inside, the model is only a large set of decimal numbers, called **parameters** or **weights**. At the start they are random, so the guesses are random. Training nudges them, millions of times, until the guesses are good. "30 million parameters" means 30 million of these numbers.

**How one guess travels through the model.** Text goes in at the top as numbers. It passes through a few stages, and a list of chances for the next piece comes out at the bottom:

```
  text          "c a t"
    |
    v
  1. IDs         [41, 39, 58]              each character gets a whole-number ID
    |
    v
  2. Embeddings  3 rows of 128 decimals    each ID becomes a row of numbers the model can learn
    |            + position rows           so it knows what the character is AND where it sits
    v
  3. Blocks x4   attention  -> characters share information with earlier characters
    |            MLP        -> each character "thinks" about what it collected
    v
  4. Output      65 scores for the next character
    |
    v
  5. Softmax     65 chances that add to 100%, for example " " 31%, "s" 12%, ...
```

Stage 3 is repeated 4 times in Phase 1 and 8 times in the 30M model. Each repeat lets the model build a deeper understanding of the text. The sections below explain each stage on its own, with real numbers.

---

## The roadmap

We build the model small first, where you can see every number, and then scale the same code up. The design is the same at every size. A 30M model is the same recipe as the tiny one, with bigger numbers.

```
Phase 1          Phase 2          Phase 3            Phase 4             Phase 5
Tiny model  -->  Real 30M    -->  Learn English -->  Learn Gmail    -->  Improve
~0.83M params    model            ~600M tokens       replies             (maybe 1B)
Shakespeare      word-piece       public text        email pairs
  ^ WE ARE HERE  tokenizer
```

| Phase | What we build | What you learn | Output you will see |
|-------|--------------|----------------|---------------------|
| 1. Tiny model | A character model of about 0.83M parameters, trained on Shakespeare | Every part of a GPT: embeddings, attention, MLP, loss, backpropagation, training, sampling | Fake Shakespeare text, rough but readable |
| 2. Real 30M model | The same code, bigger, with a word-piece tokenizer | Tokenizers, scaling, how size changes speed and memory | A real speed number (tokens per second) on your Mac |
| 3. Learn English | Train the 30M model on about 600M tokens of public text | Long training runs, learning-rate schedules, checkpoints, overfitting | A model that writes fluent but generic English |
| 4. Learn Gmail replies | Train on (email, reply) pairs | Data formatting, special tokens, evaluation | Draft replies to emails it has never seen |
| 5. Improve | Better data, better tokenizer, maybe a bigger model | How to tell what is holding a model back | Better drafts, and a real decision on 1B |

**Why this order.** If something breaks in a 30M model, it is hard to find the bug among 30 million numbers and hours of training. In a 0.83M model, a training run takes minutes and you can print every shape. So we learn and debug small, then scale.

**Why Phase 1 uses Shakespeare and not emails.** The Shakespeare file is 1.1 MB and public, so it loads in a second and trains in minutes. It is only for learning the mechanics. The Phase 1 model will never write emails.

**Where we are right now.** Phase 1, step 2. The embeddings and attention are written and tested. The MLP is explained and waits for your "go". See the checklist at the end.

---

## Hard rules

Each rule protects the learning goal. If we broke one, parts of the model would become a black box again.

| Rule | Why it exists |
|------|---------------|
| No pretrained weights, no fine-tuning, no Hugging Face models, no Ollama | Fine-tuning starts from someone else's trained numbers. You would never see how the model learned in the first place. |
| Write attention by hand. No `nn.MultiheadAttention`, `nn.TransformerEncoder` or `nn.TransformerEncoderLayer` | Those classes hide the most important part of a GPT inside one line. We write it ourselves so every multiplication is visible. |
| Allowed building blocks: `torch`, `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `F.softmax`, `F.gelu`, `F.cross_entropy`, `torch.optim.AdamW` | These are small and simple enough to explain fully. Each one is one formula from the table near the end. |
| One step at a time. Explain the idea first, then you say "go", then the code is written | Understanding comes before code. You should be able to predict what the code will print before it runs. |
| Stop after each step and report the real numbers | If a shape or a loss looks wrong, we catch it at once, not three steps later. |
| Be honest about limits. Say "slow" when it is slow, not "impossible" | You make the decisions, so you need the true numbers. |
| Leave the `C program` folder alone | It holds an unrelated file. The project lives only in `~/Documents/VsCode/from-scratch-llm/`. |

**Machine:** MacBook Pro M5, 24 GB RAM, 1 TB disk. The model runs on the Mac's GPU through Apple's **MPS** backend. MPS (Metal Performance Shaders) is how PyTorch talks to Apple's GPU, the same way CUDA is for Nvidia GPUs.

---

## What your Mac can do

The 30M model should train in roughly **18 hours to 2 days** on your M5. A 1B model would take about **2 years**. Here is where those numbers come from.

### What the benchmark measured

On Dec 31 the builder ran a speed test with a big 937M-parameter model, at 512 tokens per sequence:

| Test | Result | Peak memory |
|------|--------|-------------|
| 4 sequences per step | Crashed: ran out of memory | 20.8 GB |
| 1 sequence per step | **304 tokens per second** | 20.1 GB |

At 304 tokens per second, the 20 billion tokens a 1B model needs would take about **761 days**. So the code runs, but it is far too slow. That is why we use 30M.

### Two rules of thumb behind the maths

**Rule 1: a model needs about 20 training tokens per parameter.** This comes from research on how big a model should be for a given amount of training (the "Chinchilla" study, 2022). Fewer tokens and the model stays undertrained. For us: 30M parameters × 20 = **600M tokens**, about 450M words.

**Rule 2: training costs about 6 calculations per parameter per token.** For every token, each weight is multiplied and added once in the forward pass (2 calculations). Working out the gradients in the backward pass costs about twice that (4 more). So 2 + 4 = 6.

### Working it out for the 30M model

```
Step 1. How fast is the Mac, in calculations per second?
        6 x 937,000,000 params x 304 tokens/s  =  about 1.7 trillion per second

Step 2. How many tokens per second would a 30M model get?
        1.7 trillion / (6 x 30,000,000)        =  about 9,500 tokens/s

Step 3. How long for 600M tokens?
        600,000,000 / 9,500                    =  about 63,000 s  =  about 17.5 hours
```

This is an estimate, not a promise. Small models often use the GPU less fully than big ones, so the real number may be slower, maybe up to 2 days. In Phase 2 we measure the real speed of the 30M model before training for real.

### Memory

Training with AdamW needs about **16 bytes per parameter**: 4 for the weight itself, 4 for its gradient, and 8 for the two running averages AdamW keeps. On top of that come the in-between results of each layer.

| Model | Weights + training state | Fits in 24 GB? |
|-------|-------------------------|----------------|
| 0.83M (Phase 1) | about 13 MB | Easily |
| 30M (Phase 2 to 4) | about 480 MB | Easily |
| 937M (benchmark) | about 15 GB, 20 GB measured | Only one sequence at a time |

So memory is not the problem for 30M. Time is the only real limit, and 30M fits it.

---

## Phase 1, steps 0 and 1: benchmark and text to numbers

Both steps are done. Step 0 gave the speed numbers above. Step 1 turned Shakespeare into numbers, in `data.py`.

### Why text must become numbers

A GPU can only multiply and add numbers. It cannot read the letter "c". So before anything else, every character gets a whole-number **ID**, like a seat number in a cinema. The ID only says *which* character it is. ID 47 is not "bigger" or "better" than ID 18.

### How the IDs are chosen

The code collects every different character that appears in the file, sorts them, and numbers them from 0. Shakespeare uses exactly **65** different characters:

| IDs | Characters |
|-----|------------|
| 0 | new line |
| 1 | space |
| 2 to 12 | `! $ & ' , - . 3 : ; ?` (11 characters; the digit 3 is the only digit in the file) |
| 13 to 38 | `A` to `Z` |
| 39 to 64 | `a` to `z` |

So `F` is 13 + 5 = **18**, and `i` is 39 + 8 = **47**. The word `cat` becomes `[41, 39, 58]`.

### encode and decode

Two small functions do the conversion:

```python
stoi = {ch: i for i, ch in enumerate(chars)}   # "string to integer": {'\n': 0, ' ': 1, ...}
itos = {i: ch for i, ch in enumerate(chars)}   # "integer to string": the same table, reversed

def encode(s):                  # text in, list of IDs out
    return [stoi[ch] for ch in s]

def decode(ids):                # list of IDs in, text out
    return ''.join(itos[i] for i in ids)
```

- `enumerate(chars)` walks the sorted character list and gives each one its position number.
- `encode("cat")` looks up each letter and returns `[41, 39, 58]`.
- `decode([41, 39, 58])` looks up each ID and returns `"cat"`.

The test `decode(encode(text)) == text` passed for the whole file. That proves the conversion loses nothing.

### The 90 / 10 split

The file has 1,115,394 characters. We cut it in two:

```
|<---------------- 90%: training, 1,003,854 chars ---------------->|<- 10%: validation, 111,540 ->|
            the model learns from this part                             never learned from, only tested on
```

**Why hide 10%?** Think of an exam. A student who memorised 100 practice answers scores 100% on those same questions, but fails new ones. A student who learned the subject passes both. If we only tested the model on text it trained on, we could not tell which kind of student it is. The hidden 10% is the "new questions". If the loss on it keeps falling, the model is learning real patterns of English, not copying.

**Why step 1 took only seconds.** It is just reading and sorting 1 MB of text. No model and no GPU are involved yet. The slow part is training, in step 3.

---

## Phase 1, step 2: the five parts of the model

The Phase 1 model has about **826,000 parameters**, built from five parts. Parts 1 and 2 are done, part 3 is done but not connected yet, part 4 is next.

Settings: 65 characters, 128 numbers per character (`n_embd`), up to 128 characters at a time (`block_size`), 4 attention heads, 4 blocks.

A note on **shapes**. We always send 4 pieces of text at once (a **batch**), each 8 characters long in the tests. So a shape like `(4, 8, 128)` means: 4 texts, 8 characters each, 128 numbers per character.

### Part 1: token embedding (done, 8,320 parameters)

**What:** a table with 65 rows (one per character) and 128 columns. The ID picks a row.

**Why:** an ID like 41 is just a label. It carries no meaning, and the model cannot learn anything from it. A row of 128 decimals *can* carry meaning, because training can change each decimal. After training, characters that behave alike (for example `a` and `e`) end up with similar rows.

```
ID 41 ("c")  -->  row 41:  [-0.667, -0.085, 0.479, 0.305, -1.054, ... 128 numbers]
```

The rows start random. Size: 65 × 128 = **8,320** parameters. Shape: `(4, 8)` of IDs in, `(4, 8, 128)` out.

### Part 2: position embedding (done, 16,384 parameters)

**What:** a second table, with one row per position (0 to 127), each with 128 numbers.

**Why:** without it, `cat` and `act` look identical to the model: the same three rows in a different order, and attention (part 3) does not see order on its own.

**How:** for every character, add its character row and its position row, number by number. Tiny example with 3 numbers instead of 128:

```
row for "a":       1.0   2.0   3.0
row for position 1: 0.4   0.5   0.6
                   ----------------  +
"a at position 1":  1.4   2.5   3.6
```

In `baa`, both `a`s share the same character row, but they get different position rows (1 and 2), so the model can tell them apart. Size: 128 × 128 = **16,384**. Total so far: **24,704**.

### Part 3: causal self-attention (written and tested, 66,048 parameters)

**What:** the step where characters share information. Each character looks back at itself and the characters before it, and collects a mix of their information.

**Why:** after parts 1 and 2, each character only knows *itself*. To guess what comes after `th`, the model at `h` must know a `t` came before it. Attention is how that information travels.

**How, step by step.** Each character makes three new vectors from its row, using learned weights:

- **query** (q): "what am I looking for?"
- **key** (k): "what do I contain?"
- **value** (v): "what I pass on if someone picks me"

A tiny example: 3 characters, vectors of size 2. Character 3 is looking back.

```
            key       value
char 1:    [1, 0]    [10,  0]
char 2:    [0, 1]    [ 0, 10]
char 3:    [1, 1]    [ 5,  5]

query of char 3: [1, 0]
```

1. **Score** = query · key (multiply matching numbers, add them up):
   - char 1: 1×1 + 0×0 = **1**
   - char 2: 1×0 + 0×1 = **0**
   - char 3: 1×1 + 0×1 = **1**
2. **Scale:** divide by √(vector size) = √2 ≈ 1.41, giving 0.71, 0, 0.71. This keeps scores small. With big scores, softmax puts almost all weight on one character and learning slows down.
3. **Softmax** turns scores into shares that add to 1: **0.40, 0.20, 0.40**.
4. **Weighted sum of values:** 0.40×[10, 0] + 0.20×[0, 10] + 0.40×[5, 5] = **[6, 4]**.

So char 3's new vector `[6, 4]` is mostly made of char 1 and itself, because their keys matched its query best.

**The causal mask.** When predicting, the model must not see the future, because the future is what it guesses. So char 2 may look at chars 1 and 2, but not 3. Before softmax, the score for every future position is set to minus infinity, and softmax turns that into exactly 0:

```
            looks at ->  1     2     3
char 1               [ 1.00  0     0   ]
char 2               [ 0.37  0.63  0   ]
char 3               [ 0.42  0.27  0.31]     every row adds to 1, upper right is always 0
```

**Heads.** Our model does this 4 times side by side, with 4 sets of weights, each on 32 of the 128 numbers (128 / 4 = 32). One head might learn to watch the previous letter, another the last space. Their results are joined back to 128 numbers and mixed by one more layer. In the real code the scale is √32 ≈ 5.66. (An earlier chat message said √64 = 8. That was wrong for our settings.)

Size: the q, k, v layer is 128 × 384 + 384 = 49,536, and the output layer 128 × 128 + 128 = 16,512. Total **66,048**. Shape: `(4, 8, 128)` in, `(4, 8, 128)` out.

### Part 4: the MLP (explained, waiting for your "go", 131,712 parameters)

**What:** a small network that works on each character alone: 128 numbers in, 512 in the middle, 128 out.

**Why:** attention only *collects and blends* information. The MLP *reacts* to the combination, like "I am `h` and a `t` came before me, so `e` is likely next". If attention is listening in a meeting, the MLP is going back to your desk and thinking about what you heard.

**How:** `output = W2 × GELU(W1 × x + b1) + b2`

1. **Expand** 128 to 512. Each of the 512 numbers is a weighted sum of all 128, so each can detect a different pattern.
2. **GELU** bends the numbers: positive ones pass almost unchanged, negative ones are squashed towards 0. For example 3 becomes 2.996, and -1 becomes -0.159.
3. **Shrink** 512 back to 128, because the next block expects 128.

**Why the bend matters.** Without it, two layers in a row collapse into one: multiplying by 2 and then by 3 is the same as multiplying by 6. The second layer would add nothing. The bend stops that.

Size: 128 × 512 + 512 = 66,048, plus 512 × 128 + 128 = 65,664. Total **131,712**.

### Part 5: the block and the full model (not built yet)

A **block** wraps attention and the MLP with two helpers:

```
x ---> LayerNorm ---> attention ---> (+) ---> LayerNorm ---> MLP ---> (+) ---> out
|                                     ^   |                             ^
+---------- skip connection ----------+   +------ skip connection ------+
```

**LayerNorm** rescales a character's 128 numbers so their average is 0 and their spread is 1, then applies a learned scale and shift. Example with 3 numbers: `[2, 4, 6]` has average 4, so it becomes about `[-1.22, 0, 1.22]`. **Why:** after many layers numbers can grow huge or shrink to nothing, and training breaks. LayerNorm keeps them in a steady range. It has 128 + 128 = 256 parameters.

**The skip connection** (also called residual) means `output = x + layer(x)`. The layer only has to learn a *change* to add, not rebuild everything. It also gives the error signal a direct path back to early layers during training, so deep models still learn.

The **full model**:

```
IDs (4, 8)
 -> token rows + position rows        (4, 8, 128)
 -> block 1 -> block 2 -> block 3 -> block 4   (4, 8, 128)
 -> final LayerNorm                    (4, 8, 128)
 -> output layer 128 -> 65             (4, 8, 65)   one score per possible next character
```

| Part | Parameters |
|------|-----------|
| Token embedding | 8,320 |
| Position embedding | 16,384 |
| 4 blocks × 198,272 (attention 66,048 + MLP 131,712 + 2 LayerNorms 512) | 793,088 |
| Final LayerNorm | 256 |
| Output layer (128 × 65 + 65) | 8,385 |
| **Total** | **826,433** |

The test at the end of step 2: random IDs of shape `(32, 128)` go in, and `(32, 128, 65)` must come out, with the parameter count printed.

---

## Phase 1, step 3: training

Training is one loop, repeated about 5,000 times: **guess, measure how wrong, find which numbers caused it, nudge them**. Each part is below.

### 1. Making a training example

Pick a random spot in the training text and cut out 129 characters. The first 128 are the input `x`. The same text shifted by one is the target `y`:

```
text:   H  e  l  l  o  ,
x:      H  e  l  l  o          input
y:      e  l  l  o  ,          "the right next character" at each position
```

So one cut gives 128 questions at once: after `H` comes `e`, after `He` comes `l`, and so on. Causal masking (part 3) makes sure each position can only see its own past, so this is fair. We cut 32 such pieces per step: `x` has shape `(32, 128)`.

### 2. Measuring how wrong: cross-entropy loss

The model gives 65 chances for the next character. The **loss** only looks at the chance it gave the *correct* one:

```
loss = -ln(chance given to the correct character)
```

| Chance given to the right answer | Loss | Meaning |
|----------------------------------|------|---------|
| 0.01 (1%) | 4.61 | Very wrong |
| 1/65 (random guess) | 4.17 | Knows nothing |
| 0.50 (50%) | 0.69 | Getting there |
| 0.90 (90%) | 0.11 | Very good |

**Why -ln?** It gives zero loss for a perfect guess (ln 1 = 0), and the loss grows fast as the chance goes towards 0, so confident wrong guesses are punished hard. The loss is averaged over all 32 × 128 positions.

**First sanity check:** before any training, the loss must be close to **4.17**, because random weights give every character about 1/65. If it is far from that, something is broken, and we stop.

**Perplexity** = e^loss. It reads as "the model is as unsure as if it were picking from N characters". A loss of 4.17 is perplexity 65. A loss of 1.5 is perplexity 4.5.

### 3. Finding who is to blame: backpropagation

The loss is one number, but it depends on all 826,433 weights. **Backpropagation** works out, for every weight, "if I raise this weight a tiny bit, does the loss go up or down, and by how much?" That answer is the weight's **gradient**. It uses the **chain rule** from calculus: if A affects B and B affects the loss, then the effect of A on the loss = (effect of A on B) × (effect of B on the loss).

A worked example with one weight:

```
model:   y = w × x          w = 0.5,  x = 2,  so y = 1
target:  3
loss:    (y - 3)^2 = (1 - 3)^2 = 4

chain rule:
  how loss changes with y:   2 × (y - 3) = -4
  how y changes with w:      x           =  2
  how loss changes with w:   -4 × 2      = -8     <- the gradient

nudge:   w = 0.5 - 0.01 × (-8) = 0.58
check:   y = 0.58 × 2 = 1.16,  loss = (1.16 - 3)^2 = 3.39    lower than 4, it learned
```

The gradient is negative, so raising `w` lowers the loss, so we raise it. PyTorch does exactly this for every weight when we call `loss.backward()`, working back from the loss through every layer. We work through it by hand once so it is not magic.

### 4. Nudging: learning rate and AdamW

The **learning rate** (0.01 above, 3e-4 = 0.0003 in our model) sets the size of each nudge. Too big and the weights jump past the good value and the loss bounces or explodes. Too small and training takes forever.

**AdamW** is a smarter nudge than "weight minus learning rate × gradient":

- It keeps a **running average of recent gradients**, so one noisy batch does not throw a weight off course. Like a heavy ball rolling downhill, it keeps its direction.
- It keeps a **running average of squared gradients**, and divides by its square root. Weights with huge gradients get smaller steps, weights with tiny gradients get bigger ones. Every weight moves at a sensible speed.
- **Weight decay** (the W) shrinks every weight a tiny bit each step, so no weight grows huge. This helps against memorising.

### 5. The loop in code

```python
for step in range(5000):
    x, y = get_batch('train')                  # 32 random pieces of text
    logits = model(x)                          # guess: (32, 128, 65) scores
    loss = F.cross_entropy(logits.view(-1, 65), y.view(-1))   # how wrong, one number
    optimizer.zero_grad()                      # clear the old gradients
    loss.backward()                            # backpropagation: a gradient for every weight
    optimizer.step()                           # AdamW nudges every weight
```

- `logits.view(-1, 65)` flattens 32 × 128 positions into 4,096 rows of 65 scores, because `cross_entropy` wants one row per question.
- `zero_grad()` is needed because PyTorch *adds* new gradients to old ones unless we clear them.

### 6. Watching for memorising

Every 500 steps we check the validation loss. If the training loss keeps falling but the validation loss starts rising, the model is memorising the training text instead of learning patterns. Possible fixes: stop early, add dropout, or get more training data.

---

## Phase 1, steps 4 and 5: generating text and notes

### Generating text (step 4)

After training, we generate text like this:

1. Start with a short prompt, for example `"ROMEO:"`.
2. The model gives 65 chances for the next character.
3. Pick a character by rolling a 65-sided die, weighted by those chances.
4. Add that character to the text.
5. Go to step 2.

**Temperature** controls how bold the sampling is. Before softmax, divide all scores by a temperature number T:

| Temperature T | Effect | Example: chances were 66% / 24% / 10% |
|---------------|--------|---------------------------------------|
| 0.5 (cold) | Sharpens: the top choice wins more | 86% / 12% / 2% |
| 1.0 (normal) | No change | 66% / 24% / 10% |
| 2.0 (hot) | Flattens: long shots get a real chance | 44% / 32% / 24% |

Low temperature gives safe, repetitive text. High temperature gives creative but sometimes nonsensical text. Start at 1.0 and experiment.

---

## Phase 2: BPE tokenizer and 30M model

Phase 1 uses characters: each letter or space is one token. That is simple, but slow, because the model must look at 128 characters to see about 20 words. Real language models use **BPE (Byte Pair Encoding)**, which merges the most common character pairs into tokens:

```
Original:   l o w e r
After BPE:  lo  wer       (2 tokens instead of 5)
```

This cuts the number of tokens per sentence, so the model sees more text in the same window.

### Suggested Phase 2 settings (open to change after the speed test)

| Setting | Phase 1 | Phase 2 |
|---------|---------|---------|
| Vocabulary | 65 characters | 8,192 word pieces |
| `n_embd` | 128 | 512 |
| `block_size` | 128 | 512 |
| Heads | 4 | 8 |
| Blocks | 4 | 8 |
| MLP hidden | 512 | 2,048 |
| Parameters | 826,433 | ~29.6M |

**Weight tying:** the token embedding table (8,192 × 512) and the output layer (512 × 8,192) can share the same numbers. This saves about 4M parameters and often helps.

**Step 1 of Phase 2:** build the 30M model, load it on MPS, and time one training step. That gives us the real tokens per second. If it is too slow, we make it smaller before training for real.

---

## Phase 3: learning English

**What:** train the 30M model on about 600M tokens of public English text (books, Wikipedia, web pages).

**Why:** we need the model to understand how English works before teaching it how emails work. A model trained only on emails would be smaller and slower to learn, because emails are too short and too narrow to teach good English.

**How long:** at the estimated 9,500 tokens per second, 600M tokens takes about 17.5 hours. Real time may be up to 2 days.

**New training ideas for long runs:**

- **Warm-up:** start with a very small learning rate and raise it over the first ~2,000 steps. This prevents early training from ruining the weights before the model finds a good direction.
- **Cosine decay:** after warm-up, shrink the learning rate smoothly, following a cosine curve, until it reaches near zero. This squeezes out the last gains.
- **Gradient clipping:** if a gradient is huge (some rare text produced a big loss), cap it. This prevents training from blowing up.
- **Checkpoints:** save the model every hour so we can resume if something crashes.
- **Lower precision:** use `bfloat16` or `float16` to halve memory and speed up training. The GPU does less work per number.

---

## Phase 4: learning Gmail replies

**What:** continue training the Phase 3 model on (email, reply) pairs.

**The data:** a public email collection such as the Enron email corpus, which was released publicly during a legal investigation. We pull out emails that have a reply, and pair them. If you later want it to write like *you*, you could add your own sent mail, exported from Gmail. That data stays on your Mac, and other people's messages are never shared.

**The format.** We add three special tokens to the vocabulary, so the model can see where each part starts and ends:

```
<|email|> Hi Kirthik, can we move the meeting to Friday? Thanks, Sam
<|reply|> Hi Sam, Friday works for me. See you then. Kirthik
<|end|>
```

**Only learning from the reply part.** We want the model to learn to *write replies*, not to write incoming emails. So the loss is only counted at the reply positions:

```
tokens:        <|email|> Hi Kirthik , can ... <|reply|> Hi Sam , Friday works ... <|end|>
count loss?       no     no    no   no  no ...    no      yes yes yes  yes   yes ...   yes
```

The model still *reads* the email through attention. It is just not graded on guessing it.

**Using it:** to draft a reply, we give it `<|email|> ...the real email... <|reply|>` and let it generate (step 4 of Phase 1) until it writes `<|end|>`.

**Checking it works:** we keep about 50 email pairs hidden. After training we compare the validation loss on replies, and read the drafts against a short checklist: does it greet the right person, answer the actual question, sign off, and avoid inventing facts?

**Honest expectation:** at 30M parameters, the drafts should have the right shape and tone (greeting, a short answer, a sign-off), but they will often be generic and will sometimes make things up. You will need to check each draft before sending. That is normal for a model this size, and seeing exactly *why* is part of the learning.

---

## Phase 5: improving it, and the 1B question

We keep the same model and make it better. The key skill here is finding **what is holding it back**, because the fix depends on the cause:

| What you see | Likely cause | Fix |
|-------------|-------------|-----|
| Training and validation loss both still falling at the end | Not trained long enough | Train on more tokens |
| Both losses stopped falling, high | Model too small for the task | More blocks or a bigger `n_embd` |
| Training loss falls, validation loss rises | Memorising, too little data | More or more varied data, or a smaller model |
| Loss looks fine, but drafts are poor | Bad or messy reply data | Clean the (email, reply) pairs |

**The 1B question.** A 1B model is the same code with bigger settings, about `n_embd` 2,048 and 16 blocks. It would need about 20 billion tokens, which is about 761 days on your Mac at the measured 304 tokens per second. So it is possible in principle, but not practical on this machine. The realistic route is renting a cloud GPU for that one run. We decide after Phase 4, when we know how much the 30M model is actually missing, and we check real cloud prices at that time.

---

## All the formulas in one place

These 14 formulas are the whole project. Everything else in the code is bookkeeping around them: cutting text, reshaping, looping.

| # | Formula | Plain meaning | Tiny example | Where |
|---|---------|--------------|--------------|-------|
| 1 | Embedding lookup: row = table[ID] | Each ID picks its own row of numbers | ID 41 gives row 41 | Part 1, 2 |
| 2 | Linear layer: y = xW + b | Every output is a weighted sum of all inputs, plus an offset | x = [1, 2], W column = [3, 4], b = 1: y = 1×3 + 2×4 + 1 = 12 | Almost every layer |
| 3 | Score = q · k / √d | How well a query matches a key | [1, 0] · [1, 1] / √2 = 0.71 | Attention |
| 4 | Causal mask: future score = −∞ | No looking ahead | after softmax it becomes 0 | Attention |
| 5 | Softmax: e^s / sum of all e^s | Scores become chances that add to 1 | [2, 1, 0.1] gives [0.66, 0.24, 0.10] | Attention, output |
| 6 | Weighted sum: out = weights × V | Mix the values by their shares | 0.4×10 + 0.6×20 = 16 | Attention |
| 7 | LayerNorm: (x − mean) / spread, then × scale + shift | Keep numbers in a steady range | [2, 4, 6] gives [−1.22, 0, 1.22] | Every block |
| 8 | GELU | Smooth bend: keeps positives, squashes negatives | 3 gives 2.996, −1 gives −0.159 | MLP |
| 9 | Skip connection: out = x + layer(x) | The layer only adds a change | x = 5, layer adds 0.3: 5.3 | Every block |
| 10 | Cross-entropy: −ln(chance of the right answer) | How wrong the guess was | chance 0.5 gives 0.69 | Training |
| 11 | Perplexity: e^loss | "Unsure between N choices" | loss 4.17 gives 65 | Reporting |
| 12 | Chain rule: effect of A on loss = (A on B) × (B on loss) | Finds each weight's gradient | −4 × 2 = −8 | Backpropagation |
| 13 | AdamW step | Nudge each weight by averaged gradients, at a sensible size, shrinking it slightly | w goes 0.5 to 0.58 (plain version) | Training |
| 14 | Temperature: softmax(scores / T) | Safer or more creative sampling | T = 0.5 makes 66% into 86% | Generating |

The two "rules of thumb" from the Mac section (20 tokens per parameter, 6 calculations per parameter per token) and the parameter formula (12 × blocks × n_embd² + vocabulary × n_embd) are for planning, not inside the model.

---

## Progress

- [x] Step 0: benchmark (937M model, 304 tokens per second at 1 sequence per step)
- [x] Step 1: text to numbers (65 characters, 90 / 10 split, round trip passes)
- [x] Step 2, part 1: token embedding (8,320 parameters)
- [x] Step 2, part 2: position embedding (16,384 parameters, 24,704 total)
- [x] Step 2, part 3: causal self-attention written and tested (66,048 parameters), not yet connected to the model
- [ ] Step 2, part 4: MLP, explained, waiting for your "go"
- [ ] Step 2, part 5: blocks, LayerNorm, skip connections, full model (expect 826,433 parameters)
- [ ] Step 3: training loop
- [ ] Step 4: generating text
- [ ] Step 5: notes.md
- [ ] Phase 2: BPE tokenizer, 30M model, speed test
- [ ] Phase 3: learn English (about 600M tokens)
- [ ] Phase 4: learn Gmail replies
- [ ] Phase 5: improve, decide on 1B

### What this version adds to the original plan

The original plan (the chat of Dec 29 to 31) set the phases, the rules, the 30M size, the Phase 1 settings and the 14 formulas. This version adds:

- Worked number examples for every part, and the exact Phase 1 parameter count (826,433).
- The time estimate for 30M worked out from the real benchmark (about 18 hours to 2 days).
- A correction: attention divides by √32 ≈ 5.66 in our code, not √64 = 8 as one chat message said.
- Suggested Phase 2 settings (8,192 word pieces, `n_embd` 512, 8 blocks, 512 tokens) and weight tying. These are suggestions, open to change after the speed test.
- The Phase 3 training ideas (warm-up, cosine decay, clipping, checkpoints) and the Phase 4 format (special tokens, loss on replies only).
- The Phase 5 table for finding what holds the model back.
