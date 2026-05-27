import os
import pandas as pd
from vllm import LLM, SamplingParams

def generate_reasoning(file_prefix="train"):
    # Read SLURM environment variables to split the dataset across multiple jobs/tasks
    node_id = int(os.environ.get("SLURM_PROCID", 0))
    nnodes = int(os.environ.get("SLURM_NTASKS", 1))
    
    # Load data
    df = pd.read_csv(f"{file_prefix}.csv")
    
    # Partition data based on node
    chunk_size = len(df) // nnodes
    start_idx = node_id * chunk_size
    end_idx = start_idx + chunk_size if node_id < nnodes - 1 else len(df)
    df_chunk = df.iloc[start_idx:end_idx].copy()
    
    print(f"Node {node_id}/{nnodes}: Processing {len(df_chunk)} samples out of {len(df)} (indices {start_idx} to {end_idx})")

    # DeepSeek-R1-Distill-Qwen-14B or similar smaller models
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

    # Initialize vLLM with tensor parallel size matching the number of GPUs per node (4)
    # This runs securely single-node multi-GPU layout while SLURM handles multi-node via srun 
    llm = LLM(
        model=model_id,
        tensor_parallel_size=1,
        dtype="bfloat16",
        trust_remote_code=True
    )
    
    sampling_params = SamplingParams(
        temperature=0.6, 
        top_p=0.9, 
        max_tokens=8192
    )

    prompts = []
    
    # Using DeepSeek-R1 chat template without system prompt

    SENTIMENT_LABELS = {
        "highly negative": -2,
        "negative": -1,
        "neutral": 0,
        "positive": 1,
        "highly positive": 2,
    }

    ASPECT_CATEGORIES = [
        "build_quality", "performance", "price_value", "usability",
        "reliability", "delivery_packaging", "customer_support", "aesthetics", "other"
    ]

    for review in df_chunk['sentence']:
        user_prompt = f"""You are an expert multilingual sentiment analyst specializing in consumer product reviews in English and German.

Your task is to produce a rich, structured reasoning trace that will be used to train a smaller model. The quality and depth of your trace directly determines the smaller model's accuracy — be thorough and precise.

---

**STEP 1 — Language & Register Detection**
Identify the language (EN/DE or mixed), formality level (casual/formal), and any code-switching.

**STEP 2 — Discourse Segmentation**
Split the review into semantic segments (e.g., "opening claim", "elaboration", "concession", "conclusion"). Note the segment boundaries verbatim.

**STEP 3 — Sentiment Marker Extraction**
For each marker in the ORIGINAL language, annotate:
  - `marker`: the exact phrase
  - `translation`: English gloss (if German)
  - `aspect`: one of [{', '.join(ASPECT_CATEGORIES)}]
  - `polarity`: score from -2 (strongly negative) to +2 (strongly positive)
  - `type`: [explicit | implicit]
  - `modifier`: any negation/intensifier/diminisher that shifts polarity (e.g., "nicht", "sehr", "etwas", "leider")
  - `modified_polarity`: final effective polarity after modifier is applied

**STEP 4 — Discourse Marker Analysis**
Identify contrastive/concessive connectors (e.g., "aber", "trotzdem", "leider", "although", "however", "despite").
For each: note which sentiment segments it bridges and whether it signals a pivot from positive→negative or negative→positive.

**STEP 5 — Sentiment Trajectory**
Describe the arc of sentiment across the review as a sequence, e.g.:
  neutral_opening → strong_positive → concession_negative → positive_recovery

**STEP 6 — Weighted Aggregation Reasoning**
Explain how you weight and combine the per-aspect sentiments to arrive at the overall label.
Consider: aspect importance (e.g., core function outweighs cosmetics), marker count per polarity, trajectory endpoint.

**STEP 7 — Final Classification**
  - `overall_sentiment`: one of [highly negative | negative | neutral | positive | highly positive]
  - `sentiment_score`: integer from -2 to +2
  - `confidence`: float from 0.0 to 1.0
  - `dominant_aspect`: the aspect that most drove the final label
  - `key_pivot`: the single most influential marker or discourse connector

---

**Examples**

Input:
Review: "Tolle Powerbank! Sie lädt mein Handy sehr schnell auf und fühlt sich wertig an. Leider ist sie etwas schwerer als erwartet. Trotzdem ein solider Kauf."

Output:
**Step 1 — Language & Register**
Language: German (DE). Register: casual-positive. No code-switching.

**Step 2 — Discourse Segmentation**
[S1] "Tolle Powerbank!" — opening exclamatory claim
[S2] "Sie lädt mein Handy sehr schnell auf und fühlt sich wertig an." — elaboration of positives
[S3] "Leider ist sie etwas schwerer als erwartet." — concession introducing a negative
[S4] "Trotzdem ein solider Kauf." — concluding positive reaffirmation

**Step 3 — Sentiment Markers**
| Marker | Translation | Aspect | Polarity | Type | Modifier | Modified Polarity |
|---|---|---|---|---|---|---|
| "Tolle Powerbank!" | "Great powerbank!" | build_quality | +2 | explicit | — | +2 |
| "sehr schnell auflädt" | "charges very fast" | performance | +1 | explicit | "sehr" (intensifier, ×1.3) | +2 |
| "wertig" | "premium feel" | aesthetics | +1 | explicit | — | +1 |
| "etwas schwerer als erwartet" | "a bit heavier than expected" | build_quality | -1 | explicit | "etwas" (diminisher, ×0.5) | -0.5 |
| "solider Kauf" | "solid purchase" | other | +1 | explicit | — | +1 |

**Step 4 — Discourse Markers**
- "Leider" (unfortunately): negative-anticipatory marker. Signals a pivot from [S2] positive → [S3] negative. Weight: mild (diminisher "etwas" reduces the negativity).
- "Trotzdem" (nevertheless): concessive connector. Bridges [S3] negative → [S4] positive recovery. Strong positive rebound signal.

**Step 5 — Sentiment Trajectory**
strong_positive → elaborated_positive → mild_concession → positive_recovery

**Step 6 — Weighted Aggregation**
Performance and build_quality markers are high-salience for a powerbank (core function). The single negative marker is explicitly diminished by "etwas" and countered by "trotzdem". The trajectory endpoint is positive. Positive markers: 4 (avg +1.5), Negative markers: 1 (effective -0.5). Net strongly positive.

**Step 7 — Final Classification**
overall_sentiment: positive
sentiment_score: 1
confidence: 0.88
dominant_aspect: performance
key_pivot: "Trotzdem" (concessive rebound negates the weight of the single negative)

---

Input:
Review: "The battery life is decent but the screen scratches way too easily. I wouldn't recommend it despite the low price."

Output:
**Step 1 — Language & Register**
Language: English (EN). Register: measured/evaluative. No code-switching.

**Step 2 — Discourse Segmentation**
[S1] "The battery life is decent" — qualified positive opening
[S2] "but the screen scratches way too easily." — contrastive negative pivot
[S3] "I wouldn't recommend it despite the low price." — negative conclusion with concessive clause

**Step 3 — Sentiment Markers**
| Marker | Translation | Aspect | Polarity | Type | Modifier | Modified Polarity |
|---|---|---|---|---|---|---|
| "decent" | — | performance | +1 | explicit | — | +1 |
| "scratches way too easily" | — | build_quality | -2 | explicit | "way too" (intensifier, ×1.5) | -2 |
| "wouldn't recommend" | — | other | -2 | explicit | "wouldn't" (negation) | -2 |
| "low price" | — | price_value | +1 | explicit | — | +1 (overridden by concession) |

**Step 4 — Discourse Markers**
- "but": strong contrastive pivot. [S1] positive → [S2] intensified negative. Signals the negative outweighs the opening.
- "despite": concessive; "low price" (positive) is explicitly framed as insufficient to overcome the negatives.

**Step 5 — Sentiment Trajectory**
qualified_positive → strong_negative_pivot → negative_conclusion (concession absorbed)

**Step 6 — Weighted Aggregation**
Build quality is a high-salience aspect for a device. The intensified negative ("way too") and the explicit non-recommendation are the two heaviest signals. The low price concession is syntactically subordinated by "despite", reducing its weight. The trajectory endpoint is definitively negative.

**Step 7 — Final Classification**
overall_sentiment: negative
sentiment_score: -1
confidence: 0.91
dominant_aspect: build_quality
key_pivot: "but the screen scratches way too easily" (intensified negative pivot)

---

Now analyze:
Review: "{review}"
"""
        prompt = f"<｜User｜>{user_prompt}<｜Assistant｜><think>\n"
        prompts.append(prompt)

#     for review in df_chunk['sentence']:
#         user_prompt = f"""You are an expert multilingual sentiment analyzer.
# Analyze the sentiment of the following review (English or German).
# Evaluate the overall sentiment (highly negative, negative, neutral, positive, highly positive).
# Identify the core sentiment markers in the original language.
# Provide a structured "Reasoning Trace" focusing on the sentiment markers and their implications.

# Example Input:
# Review: "Tolle Powerbank! Sie lädt mein Handy sehr schnell auf und fühlt sich wertig an. Leider ist sie etwas schwerer als erwartet. Trotzdem ein solider Kauf."

# Example Output:
# **Core Sentiment Markers:**
# - "Tolle Powerbank!" (Great powerbank) - Indicates strong initial satisfaction.
# - "sehr schnell" (very fast) - Positive performance attribute.
# - "wertig" (premium) - Positive build quality.
# - "etwas schwerer" (a bit heavier) - Minor negative observation.
# - "solider Kauf" (solid purchase) - Reaffirms the positive overall impression.

# Review: "{review}"
# """
#         prompt = f"<｜User｜>{user_prompt}<｜Assistant｜><think>\n"
#         prompts.append(prompt)

    # Batched generation - vLLM handles maximum throughput optimization
    print(f"Node {node_id}: Started generating reasoning traces...")
    outputs = llm.generate(prompts, sampling_params)
    
    reasonings = [output.outputs[0].text.strip() for output in outputs]
    df_chunk['reasoning'] = reasonings

    output_dir = "reasoning_v4_mini"
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = f"{file_prefix}_with_reasoning_node{node_id}.csv"
    df_chunk.to_csv(os.path.join(output_dir, output_file), index=False)
    print(f"Node {node_id}: Phase 1 Complete. Saved intermediate logic to {output_file}.")

if __name__ == "__main__":
    generate_reasoning(file_prefix="train")
    generate_reasoning(file_prefix="test")