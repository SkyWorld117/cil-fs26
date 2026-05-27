import argparse
import glob
import os
import re

import pandas as pd
from vllm import LLM, SamplingParams

SCORE_REGEX = re.compile(
	r"[*`_]*sentiment\s*[_\-\u2013\u2014\s]*score[*`_]*\s*[:=]\s*([-+]?\d+)",
	re.IGNORECASE,
)


def find_score_start(reasoning: str):
	last_match = None
	for match in SCORE_REGEX.finditer(reasoning):
		last_match = match
	if last_match is not None:
		return last_match.start()

	offset = 0
	last_offset = None
	for line in reasoning.splitlines(True):
		line_lower = line.lower()
		if "sentiment" in line_lower and "score" in line_lower:
			num_match = re.search(r"[-+]?\d+", line)
			if num_match:
				last_offset = offset
		offset += len(line)

	return last_offset


def truncate_reasoning(reasoning: str):
	if not isinstance(reasoning, str):
		return "", False

	start_idx = find_score_start(reasoning)
	if start_idx is None:
		return reasoning.strip(), False

	return reasoning[:start_idx].rstrip(), True

ASPECT_CATEGORIES = [
    "build_quality", "performance", "price_value", "usability",
    "reliability", "delivery_packaging", "customer_support", "aesthetics", "other"
]

def build_prompt(review: str, reasoning_prefix: str):
	return (
		"You are given a review and a reasoning trace from a larger model.\n"
		"The final sentiment score has been removed.\n"
		"Return only the sentiment score as an integer in [-2, -1, 0, 1, 2].\n"
		"Output exactly one line: sentiment_score: <int>\n\n"
		f"Review: {review}\n"
		"Reasoning:\n"
		f"{reasoning_prefix}\n"
	)
    # V4 Mini Assisted
    # Total rows: 252000
    # Evaluated: 246919 | Missing score/label: 5081
    # Accuracy: 0.4937 (121903 correct)
    # V3 Mini Assisted
    # Total rows: 252000
    # Evaluated: 102461 | Missing score/label: 149539
    # Accuracy: 0.3151 (32282 correct)

#     return f"""You are an expert multilingual sentiment analyst specializing in consumer product reviews in English and German.

# Your task is to produce a rich, structured reasoning trace that will be used to train a smaller model. The quality and depth of your trace directly determines the smaller model's accuracy — be thorough and precise.

# ---

# **STEP 1 — Language & Register Detection**
# Identify the language (EN/DE or mixed), formality level (casual/formal), and any code-switching.

# **STEP 2 — Discourse Segmentation**
# Split the review into semantic segments (e.g., "opening claim", "elaboration", "concession", "conclusion"). Note the segment boundaries verbatim.

# **STEP 3 — Sentiment Marker Extraction**
# For each marker in the ORIGINAL language, annotate:
#   - `marker`: the exact phrase
#   - `translation`: English gloss (if German)
#   - `aspect`: one of [{', '.join(ASPECT_CATEGORIES)}]
#   - `polarity`: score from -2 (strongly negative) to +2 (strongly positive)
#   - `type`: [explicit | implicit]
#   - `modifier`: any negation/intensifier/diminisher that shifts polarity (e.g., "nicht", "sehr", "etwas", "leider")
#   - `modified_polarity`: final effective polarity after modifier is applied

# **STEP 4 — Discourse Marker Analysis**
# Identify contrastive/concessive connectors (e.g., "aber", "trotzdem", "leider", "although", "however", "despite").
# For each: note which sentiment segments it bridges and whether it signals a pivot from positive→negative or negative→positive.

# **STEP 5 — Sentiment Trajectory**
# Describe the arc of sentiment across the review as a sequence, e.g.:
#   neutral_opening → strong_positive → concession_negative → positive_recovery

# **STEP 6 — Weighted Aggregation Reasoning**
# Explain how you weight and combine the per-aspect sentiments to arrive at the overall label.
# Consider: aspect importance (e.g., core function outweighs cosmetics), marker count per polarity, trajectory endpoint.

# **STEP 7 — Final Classification**
#   - `overall_sentiment`: one of [highly negative | negative | neutral | positive | highly positive]
#   - `sentiment_score`: integer from -2 to +2
#   - `confidence`: float from 0.0 to 1.0
#   - `dominant_aspect`: the aspect that most drove the final label
#   - `key_pivot`: the single most influential marker or discourse connector

# ---

# **Examples**

# Input:
# Review: "Tolle Powerbank! Sie lädt mein Handy sehr schnell auf und fühlt sich wertig an. Leider ist sie etwas schwerer als erwartet. Trotzdem ein solider Kauf."

# Output:
# **Step 1 — Language & Register**
# Language: German (DE). Register: casual-positive. No code-switching.

# **Step 2 — Discourse Segmentation**
# [S1] "Tolle Powerbank!" — opening exclamatory claim
# [S2] "Sie lädt mein Handy sehr schnell auf und fühlt sich wertig an." — elaboration of positives
# [S3] "Leider ist sie etwas schwerer als erwartet." — concession introducing a negative
# [S4] "Trotzdem ein solider Kauf." — concluding positive reaffirmation

# **Step 3 — Sentiment Markers**
# | Marker | Translation | Aspect | Polarity | Type | Modifier | Modified Polarity |
# |---|---|---|---|---|---|---|
# | "Tolle Powerbank!" | "Great powerbank!" | build_quality | +2 | explicit | — | +2 |
# | "sehr schnell auflädt" | "charges very fast" | performance | +1 | explicit | "sehr" (intensifier, ×1.3) | +2 |
# | "wertig" | "premium feel" | aesthetics | +1 | explicit | — | +1 |
# | "etwas schwerer als erwartet" | "a bit heavier than expected" | build_quality | -1 | explicit | "etwas" (diminisher, ×0.5) | -0.5 |
# | "solider Kauf" | "solid purchase" | other | +1 | explicit | — | +1 |

# **Step 4 — Discourse Markers**
# - "Leider" (unfortunately): negative-anticipatory marker. Signals a pivot from [S2] positive → [S3] negative. Weight: mild (diminisher "etwas" reduces the negativity).
# - "Trotzdem" (nevertheless): concessive connector. Bridges [S3] negative → [S4] positive recovery. Strong positive rebound signal.

# **Step 5 — Sentiment Trajectory**
# strong_positive → elaborated_positive → mild_concession → positive_recovery

# **Step 6 — Weighted Aggregation**
# Performance and build_quality markers are high-salience for a powerbank (core function). The single negative marker is explicitly diminished by "etwas" and countered by "trotzdem". The trajectory endpoint is positive. Positive markers: 4 (avg +1.5), Negative markers: 1 (effective -0.5). Net strongly positive.

# **Step 7 — Final Classification**
# overall_sentiment: positive
# sentiment_score: 1
# confidence: 0.88
# dominant_aspect: performance
# key_pivot: "Trotzdem" (concessive rebound negates the weight of the single negative)

# ---

# Input:
# Review: "The battery life is decent but the screen scratches way too easily. I wouldn't recommend it despite the low price."

# Output:
# **Step 1 — Language & Register**
# Language: English (EN). Register: measured/evaluative. No code-switching.

# **Step 2 — Discourse Segmentation**
# [S1] "The battery life is decent" — qualified positive opening
# [S2] "but the screen scratches way too easily." — contrastive negative pivot
# [S3] "I wouldn't recommend it despite the low price." — negative conclusion with concessive clause

# **Step 3 — Sentiment Markers**
# | Marker | Translation | Aspect | Polarity | Type | Modifier | Modified Polarity |
# |---|---|---|---|---|---|---|
# | "decent" | — | performance | +1 | explicit | — | +1 |
# | "scratches way too easily" | — | build_quality | -2 | explicit | "way too" (intensifier, ×1.5) | -2 |
# | "wouldn't recommend" | — | other | -2 | explicit | "wouldn't" (negation) | -2 |
# | "low price" | — | price_value | +1 | explicit | — | +1 (overridden by concession) |

# **Step 4 — Discourse Markers**
# - "but": strong contrastive pivot. [S1] positive → [S2] intensified negative. Signals the negative outweighs the opening.
# - "despite": concessive; "low price" (positive) is explicitly framed as insufficient to overcome the negatives.

# **Step 5 — Sentiment Trajectory**
# qualified_positive → strong_negative_pivot → negative_conclusion (concession absorbed)

# **Step 6 — Weighted Aggregation**
# Build quality is a high-salience aspect for a device. The intensified negative ("way too") and the explicit non-recommendation are the two heaviest signals. The low price concession is syntactically subordinated by "despite", reducing its weight. The trajectory endpoint is definitively negative.

# **Step 7 — Final Classification**
# overall_sentiment: negative
# sentiment_score: -1
# confidence: 0.91
# dominant_aspect: build_quality
# key_pivot: "but the screen scratches way too easily" (intensified negative pivot)

# ---

# Now analyze:
# Review: "{review}"

# {reasoning_prefix}
# """
#     # Overall
#     # Total rows: 252000
#     # Evaluated: 251890 | Missing score/label: 110
#     # Accuracy: 0.4993 (125763 correct)

def load_combined_data(file_prefix: str, input_dir: str):
	pattern = os.path.join(input_dir, f"{file_prefix}_with_reasoning_node*_cleaned.csv")
	input_files = sorted(glob.glob(pattern))
	if not input_files:
		raise FileNotFoundError(f"No input files found for pattern: {pattern}")

	dataframes = []
	for input_path in input_files:
		print(f"Loading {input_path}...")
		df = pd.read_csv(input_path)
		if "reasoning" not in df.columns:
			raise ValueError(f"Column 'reasoning' not found in {input_path}")
		dataframes.append(df)

	return pd.concat(dataframes, ignore_index=True), input_files


def generate_assisted(file_prefix: str, args, llm: LLM, sampling_params: SamplingParams):
	proc_id = int(os.environ.get("SLURM_PROCID", 0))
	nprocs = int(os.environ.get("SLURM_NTASKS", 1))

	df, _input_files = load_combined_data(file_prefix, args.input_dir)
	if "sentence" in df.columns:
		review_column = "sentence"
	elif "review" in df.columns:
		review_column = "review"
	else:
		raise ValueError("No review column found (expected 'sentence' or 'review').")

	total = len(df)
	chunk_size = total // nprocs
	start_idx = proc_id * chunk_size
	end_idx = start_idx + chunk_size if proc_id < nprocs - 1 else total
	if start_idx >= total:
		print(
			f"Proc {proc_id}: No data assigned (start {start_idx} >= total {total})."
		)
		return

	df_chunk = df.iloc[start_idx:end_idx].copy()
	print(
		f"Proc {proc_id}/{nprocs}: Processing {len(df_chunk)} rows "
		f"(indices {start_idx} to {end_idx})."
	)

	prompts = []
	missing_score = 0

	for _, row in df_chunk.iterrows():
		review = row.get(review_column, "")
		reasoning = row.get("reasoning", "")
		reasoning_prefix, found_score = truncate_reasoning(reasoning)
		if not found_score:
			missing_score += 1
			reasoning_prefix = ""
		prompts.append(build_prompt(review, reasoning_prefix))

	print(
		f"Proc {proc_id}: Prepared {len(prompts)} prompts "
		f"(missing score in {missing_score} rows)."
	)

	outputs = llm.generate(prompts, sampling_params)
	responses = [output.outputs[0].text.strip() for output in outputs]
	df_chunk["reasoning"] = responses

	os.makedirs(args.output_dir, exist_ok=True)
	output_file = f"{file_prefix}_with_reasoning_node{proc_id}_cleaned.csv"
	output_path = os.path.join(args.output_dir, output_file)
	df_chunk.to_csv(output_path, index=False)
	print(f"Proc {proc_id}: Saved assisted outputs to {output_path}.")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--input_dir",
		default="reasoning_v4",
		help="Directory containing cleaned reasoning CSV files.",
	)
	parser.add_argument(
		"--output_dir",
		default="reasoning_v4_mini_assisted",
		help="Directory to save assisted outputs.",
	)
	parser.add_argument(
		"--file_prefixes",
		nargs="+",
		default=["train", "test"],
		help="File prefixes to process (train/test).",
	)
	parser.add_argument(
		"--model_id",
		default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
		help="Model ID for vLLM.",
	)
	parser.add_argument(
		"--max_tokens",
		type=int,
		default=512,
		help="Max tokens to generate for the assisted score.",
	)
	parser.add_argument(
		"--temperature",
		type=float,
		default=0.6,
		help="Sampling temperature.",
	)
	parser.add_argument(
		"--top_p",
		type=float,
		default=0.9,
		help="Nucleus sampling top_p.",
	)
	parser.add_argument(
		"--tensor_parallel_size",
		type=int,
		default=1,
		help="Tensor parallel size for vLLM.",
	)
	parser.add_argument(
		"--dtype",
		default="bfloat16",
		help="Model dtype for vLLM (e.g., bfloat16, float16).",
	)
	parser.add_argument(
		"--no_trust_remote_code",
		action="store_true",
		help="Disable trust_remote_code for vLLM model loading.",
	)

	args = parser.parse_args()

	llm = LLM(
		model=args.model_id,
		tensor_parallel_size=args.tensor_parallel_size,
		dtype=args.dtype,
		trust_remote_code=not args.no_trust_remote_code,
	)

	sampling_params = SamplingParams(
		temperature=args.temperature,
		top_p=args.top_p,
		max_tokens=args.max_tokens,
	)

	for file_prefix in args.file_prefixes:
		generate_assisted(file_prefix, args, llm, sampling_params)


if __name__ == "__main__":
	main()
